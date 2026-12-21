mod qwen35_vision_weight_prefix_tests {
    use mlx_core::engine::persistence::strip_qwen35_vision_weight_prefix;

    #[test]
    fn recognizes_official_and_converted_vision_layouts() {
        for (key, expected) in [
            (
                "model.visual.blocks.0.attn.qkv.weight",
                "blocks.0.attn.qkv.weight",
            ),
            (
                "model.vision_tower.blocks.0.attn.qkv.weight",
                "blocks.0.attn.qkv.weight",
            ),
            ("visual.patch_embed.proj.weight", "patch_embed.proj.weight"),
            ("vision_tower.pos_embed.weight", "pos_embed.weight"),
        ] {
            assert_eq!(strip_qwen35_vision_weight_prefix(key), Some(expected));
        }
    }

    #[test]
    fn rejects_language_model_and_substring_false_positives() {
        for key in [
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "some.model.visual.blocks.0.attn.qkv.weight",
            "visual_encoder.blocks.0.attn.qkv.weight",
        ] {
            assert_eq!(strip_qwen35_vision_weight_prefix(key), None);
        }
    }
}

mod safetensors_loading_tests {
    use std::collections::HashMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use mlx_core::array::MxArray;
    use mlx_core::engine::persistence::load_all_safetensors;
    use mlx_core::utils::safetensors::save_safetensors;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_model_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "load_all_safetensors_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp model dir");
        dir
    }

    fn save_one(path: &Path, key: &str, value: f32) {
        let mut tensors = HashMap::from([(
            key.to_string(),
            MxArray::from_float32(&[value], &[1]).expect("create test tensor"),
        )]);
        save_safetensors(path, &mut tensors, None).expect("save test safetensors");
    }

    #[test]
    fn single_checkpoint_loads_vision_sidecar_only_when_requested() {
        let dir = temp_model_dir("single_vision");
        save_one(&dir.join("model.safetensors"), "text.weight", 1.0);
        save_one(&dir.join("vision.safetensors"), "vision.weight", 2.0);

        let text_only = load_all_safetensors(&dir, false).expect("load text-only checkpoint");
        assert!(text_only.contains_key("text.weight"));
        assert!(!text_only.contains_key("vision.weight"));

        let with_vision = load_all_safetensors(&dir, true).expect("load vision checkpoint");
        assert!(with_vision.contains_key("text.weight"));
        assert!(with_vision.contains_key("vision.weight"));

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn sharded_checkpoint_appends_vision_sidecar() {
        let dir = temp_model_dir("sharded_vision");
        save_one(
            &dir.join("model-00001-of-00002.safetensors"),
            "text.0.weight",
            1.0,
        );
        save_one(
            &dir.join("model-00002-of-00002.safetensors"),
            "text.1.weight",
            2.0,
        );
        save_one(&dir.join("vision.safetensors"), "vision.weight", 3.0);

        let text_only = load_all_safetensors(&dir, false).expect("load sharded text checkpoint");
        assert_eq!(text_only.len(), 2);
        assert!(!text_only.contains_key("vision.weight"));

        let with_vision = load_all_safetensors(&dir, true).expect("load sharded vision checkpoint");
        assert!(with_vision.contains_key("text.0.weight"));
        assert!(with_vision.contains_key("text.1.weight"));
        assert!(with_vision.contains_key("vision.weight"));

        fs::remove_dir_all(dir).ok();
    }
}

mod symmetric_bias_expansion_tests {
    use std::collections::HashMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use mlx_core::array::MxArray;
    use mlx_core::engine::persistence::{expand_symmetric_affine_biases, load_all_safetensors};
    use mlx_core::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY;
    use mlx_core::utils::gguf::derived_symmetric_bias_bits;
    use mlx_core::utils::safetensors::save_safetensors;
    use napi::bindgen_prelude::Error;
    use serde_json::Value;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// f16 scales spanning subnormal, normal and the largest magnitude whose
    /// `-8 *` product is still finite, so a reconstruction that only works in
    /// the easy middle of the range cannot pass.
    const SCALE_BITS: [u16; 6] = [0x0001, 0x0200, 0x0400, 0x25c0, 0x3c00, 0x6fff];

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "symmetric_bias_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp model dir");
        dir
    }

    /// A checkpoint holding one affine group at `key`, plus whatever extra
    /// tensors the caller wants, and the given `quantization` config block.
    fn write_checkpoint(dir: &Path, key: &str, extra: &[(String, MxArray)], quant: Value) {
        let n = SCALE_BITS.len() as i64;
        let mut tensors: HashMap<String, MxArray> = HashMap::from([
            (
                format!("{key}.weight"),
                MxArray::from_uint32(&vec![0x1234_5678u32; SCALE_BITS.len() * 4], &[n, 4])
                    .expect("weight"),
            ),
            (
                format!("{key}.scales"),
                MxArray::from_float16(&SCALE_BITS, &[n, 1]).expect("scales"),
            ),
        ]);
        for (k, v) in extra {
            tensors.insert(k.clone(), v.clone());
        }
        save_safetensors(dir.join("model.safetensors"), &mut tensors, None).expect("save");
        fs::write(
            dir.join("config.json"),
            serde_json::to_string(&serde_json::json!({ "quantization": quant })).unwrap(),
        )
        .expect("write config.json");
    }

    fn q4_0_block() -> Value {
        serde_json::json!({
            "bits": 4,
            "group_size": 32,
            "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
        })
    }

    /// The `.biases` companion the pre-symmetric converter would have written.
    fn historical_bias_bits(zero_point: i32) -> Vec<u16> {
        SCALE_BITS
            .iter()
            .map(|&s| derived_symmetric_bias_bits(s, zero_point))
            .collect()
    }

    /// `MxArray` has no `Debug`, so `expect_err` cannot be used directly.
    fn expect_load_error(dir: &Path, label: &str) -> Error {
        match load_all_safetensors(dir, false) {
            Ok(params) => panic!("{label}: loaded {} tensors instead", params.len()),
            Err(e) => e,
        }
    }

    fn bias_bits(params: &HashMap<String, MxArray>, key: &str) -> Vec<u16> {
        params
            .get(&format!("{key}.biases"))
            .unwrap_or_else(|| panic!("{key}.biases was not rebuilt"))
            .to_uint16_native()
            .expect("read f16 bits")
    }

    #[test]
    fn top_level_marker_rebuilds_the_historical_bias_bitwise() {
        let dir = temp_dir("top_level");
        let key = "model.layers.0.mlp.down_proj";
        write_checkpoint(&dir, key, &[], q4_0_block());

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(8));

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn config_names_survive_the_wrapper_prefix_mismatch() {
        // config.json writes `language_model.model.layers.N...` while the
        // safetensors key is `model.layers.N...`; both normalize to the same
        // prefix, and a per-tensor entry has to be found across that gap.
        let dir = temp_dir("prefix");
        let key = "model.layers.3.self_attn.q_proj";
        write_checkpoint(
            &dir,
            key,
            &[],
            serde_json::json!({
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "language_model.model.layers.3.self_attn.q_proj": q4_0_block(),
            }),
        );

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(8));

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn q8_0_marker_uses_its_own_zero_point() {
        let dir = temp_dir("q8");
        let key = "model.layers.0.mlp.up_proj";
        write_checkpoint(
            &dir,
            key,
            &[],
            serde_json::json!({
                "bits": 8,
                "group_size": 32,
                "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 128,
            }),
        );

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(128));
        assert_ne!(
            historical_bias_bits(128),
            historical_bias_bits(8),
            "the two zero points must produce different arrays or this proves nothing"
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn an_unmarked_checkpoint_is_untouched() {
        // Two shapes an unmarked file legitimately has, both of which a
        // "rebuild whenever a bias is missing" rule would corrupt: an affine
        // group that stores its own bias, and an mxfp4 group that has uint8
        // scales and no bias at all.
        let dir = temp_dir("unmarked");
        let key = "model.layers.0.mlp.down_proj";
        let stored = MxArray::from_float16(&[0x1234u16; 6], &[6, 1]).expect("biases");
        let mxfp_scales = MxArray::from_uint8(&[0x7fu8; 6], &[6, 1]).expect("mxfp scales");
        write_checkpoint(
            &dir,
            key,
            &[
                (format!("{key}.biases"), stored),
                (
                    "model.layers.1.mlp.down_proj.scales".to_string(),
                    mxfp_scales,
                ),
            ],
            serde_json::json!({
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "language_model.model.layers.1.mlp.down_proj": {
                    "bits": 4, "group_size": 32, "mode": "mxfp4",
                },
            }),
        );

        let mut params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(
            expand_symmetric_affine_biases(&dir, &mut params).expect("expand"),
            0,
            "a checkpoint with no zero point must have nothing rebuilt"
        );
        assert_eq!(bias_bits(&params, key), vec![0x1234u16; 6]);
        assert!(
            !params.contains_key("model.layers.1.mlp.down_proj.biases"),
            "an mxfp4 group must never be handed a synthesised bias"
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_marked_group_that_also_stores_its_bias_is_rejected() {
        let dir = temp_dir("contradictory");
        let key = "model.layers.0.mlp.down_proj";
        let stored = MxArray::from_float16(&[0x1234u16; 6], &[6, 1]).expect("biases");
        write_checkpoint(
            &dir,
            key,
            &[(format!("{key}.biases"), stored)],
            q4_0_block(),
        );

        let err = expect_load_error(&dir, "must reject a contradictory checkpoint");
        assert!(
            err.reason.contains(key) && err.reason.contains("derived or stored"),
            "unexpected message: {}",
            err.reason
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_non_symmetric_override_shadows_the_top_level_marker() {
        // A K-quant tensor in an otherwise-symmetric file stores its float16
        // super-block scale in `.biases`. Inheriting the top-level zero point
        // would both collide with that companion and misdescribe the tensor.
        let dir = temp_dir("shadow");
        let key = "model.layers.0.mlp.down_proj";
        let kq_scales = MxArray::from_float16(&SCALE_BITS, &[6, 1]).expect("scales");
        let mxfp_scales = MxArray::from_uint8(&[0x7fu8; 6], &[6, 1]).expect("mxfp scales");
        write_checkpoint(
            &dir,
            key,
            &[
                ("model.embed_tokens.scales".to_string(), kq_scales),
                (
                    "model.layers.1.mlp.down_proj.scales".to_string(),
                    mxfp_scales,
                ),
            ],
            serde_json::json!({
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 8,
                "language_model.model.embed_tokens": {
                    "bits": 6, "group_size": 16, "mode": "q6k",
                },
                "language_model.model.layers.1.mlp.down_proj": {
                    "bits": 4, "group_size": 32, "mode": "mxfp4",
                },
            }),
        );

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(8));
        assert!(
            !params.contains_key("model.embed_tokens.biases"),
            "a q6k override must not inherit the top-level zero point"
        );
        assert!(
            !params.contains_key("model.layers.1.mlp.down_proj.biases"),
            "an mxfp4 override must not inherit the top-level zero point"
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn an_illegal_zero_point_is_rejected() {
        for (label, quant) in [
            (
                "wrong value for the bit width",
                serde_json::json!({
                    "bits": 4, "group_size": 32, "mode": "affine",
                    SYMMETRIC_ZERO_POINT_KEY: 128,
                }),
            ),
            (
                "declared on a non-affine mode",
                serde_json::json!({
                    "bits": 6, "group_size": 16, "mode": "q6k",
                    SYMMETRIC_ZERO_POINT_KEY: 32,
                }),
            ),
        ] {
            let dir = temp_dir("illegal");
            write_checkpoint(&dir, "model.layers.0.mlp.down_proj", &[], quant);
            let err = expect_load_error(&dir, label);
            assert!(
                err.reason.contains(SYMMETRIC_ZERO_POINT_KEY),
                "{label}: unexpected message: {}",
                err.reason
            );
            fs::remove_dir_all(dir).ok();
        }
    }

    #[test]
    fn converted_muse_target_language_model_keys_match_scoped_override_not_draft() {
        // Converted SafeTensors store Muse-Glimmer target weights as
        // `language_model.model.layers.*` while companion configs scope target
        // overrides under `language_model.model.language_model.layers.*`
        // (normalized to `language_model.layers.*`) and draft overrides under
        // `language_model.model.layers.*` (normalized to `layers.*`).
        // All `language_model.`-wrapped target key forms must consult the
        // `language_model.layers.*` entry first, while bare `layers.*` and
        // `model.layers.*` draft keys must keep using the bare draft entry.
        let dir = temp_dir("muse_scoped_target_vs_draft");
        fs::create_dir_all(&dir).expect("mkdir");
        let config = serde_json::json!({
            "model_type": "muse_glimmer",
            "quantization": {
                "bits": 4,
                "group_size": 32,
                "mode": "q4k",
                "language_model.model.language_model.layers.4.self_attn.q_proj": {
                    "bits": 4,
                    "group_size": 32,
                    "mode": "q4k"
                },
                "language_model.model.layers.4.self_attn.q_proj": {
                    "bits": 8,
                    "group_size": 32,
                    "mode": "affine",
                    SYMMETRIC_ZERO_POINT_KEY: 128
                }
            }
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&config).expect("serialize config"),
        )
        .expect("write config");

        let mut params = HashMap::from([
            // Converted SafeTensors raw target key (regression: previously stripped
            // to bare `layers.4.*` and collided with the draft's zero_point=128).
            (
                "language_model.model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.5, 1.0], &[2]).expect("scales"),
            ),
            (
                "language_model.model.layers.4.self_attn.q_proj.biases".to_string(),
                MxArray::from_float32(&[-3.5, -7.25], &[2]).expect("biases"),
            ),
            // Canonical / GGUF target key.
            (
                "model.language_model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.25, 0.75], &[2]).expect("scales"),
            ),
            (
                "model.language_model.layers.4.self_attn.q_proj.biases".to_string(),
                MxArray::from_float32(&[-1.5, -2.5], &[2]).expect("biases"),
            ),
            // Triple-wrapped HF VLM target key.
            (
                "model.language_model.model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.5, 0.5], &[2]).expect("scales"),
            ),
            (
                "model.language_model.model.layers.4.self_attn.q_proj.biases".to_string(),
                MxArray::from_float32(&[-2.0, -3.0], &[2]).expect("biases"),
            ),
            // Single-wrapped target key.
            (
                "language_model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[1.0, 2.0], &[2]).expect("scales"),
            ),
            (
                "language_model.layers.4.self_attn.q_proj.biases".to_string(),
                MxArray::from_float32(&[-4.0, -5.0], &[2]).expect("biases"),
            ),
            // Bare and `model.`-only draft keys: must still inherit the draft's 128.
            (
                "layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[0.5, 2.0], &[2]).expect("draft scales"),
            ),
            (
                "model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[1.0, 0.25], &[2]).expect("model draft scales"),
            ),
        ]);

        let expanded = expand_symmetric_affine_biases(&dir, &mut params)
            .expect("language_model.model.layers.* target must not inherit draft zero point");
        assert_eq!(expanded, 2, "only the two draft keys should expand");
        assert_eq!(
            params["language_model.model.layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[-3.5, -7.25]
        );
        assert_eq!(
            params["layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[-64.0, -256.0]
        );
        assert_eq!(
            params["model.layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[-128.0, -32.0]
        );

        // Second check: symmetric target (128) alongside symmetric draft (8).
        let config_sym = serde_json::json!({
            "model_type": "muse_glimmer",
            "quantization": {
                "bits": 8,
                "group_size": 32,
                "mode": "affine",
                "language_model.model.language_model.layers.4.self_attn.q_proj": {
                    "bits": 8,
                    "group_size": 32,
                    "mode": "affine",
                    SYMMETRIC_ZERO_POINT_KEY: 128
                },
                "language_model.model.layers.4.self_attn.q_proj": {
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                    SYMMETRIC_ZERO_POINT_KEY: 8
                }
            }
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&config_sym).expect("serialize config_sym"),
        )
        .expect("write config_sym");

        let mut sym_params = HashMap::from([
            (
                "language_model.model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[1.0], &[1]).expect("target scales"),
            ),
            (
                "layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[1.0], &[1]).expect("draft scales"),
            ),
            (
                "model.layers.4.self_attn.q_proj.scales".to_string(),
                MxArray::from_float32(&[1.0], &[1]).expect("model draft scales"),
            ),
        ]);
        let expanded_sym = expand_symmetric_affine_biases(&dir, &mut sym_params)
            .expect("symmetric target and draft must each pick their own zero point");
        assert_eq!(expanded_sym, 3);
        assert_eq!(
            sym_params["language_model.model.layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[-128.0]
        );
        assert_eq!(
            sym_params["layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[-8.0]
        );
        assert_eq!(
            sym_params["model.layers.4.self_attn.q_proj.biases"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[-8.0]
        );

        fs::remove_dir_all(dir).ok();
    }
}

mod prewarm_tests {
    use std::fs;
    use std::path::Path;

    use mlx_core::engine::persistence::{
        collect_safetensors, partition_prewarm_files, standard_checkpoint_dirs,
    };

    fn touch(p: &Path) {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(p, b"").expect("touch");
    }

    // The set of files we warm MUST cover every safetensors location a loader
    // can later mmap — the model dir AND the MTP head layouts (`mtp-drafter/`,
    // `mtp/`, sibling `<name>-mtp/`) plus an explicit non-standard sidecar
    // passed as an `extra_file`. Missing any of these re-opens the cold-mmap
    // GPU-watchdog hole the prewarm exists to close.
    #[test]
    fn collect_safetensors_covers_mtp_sidecar_and_drafter_layouts() {
        let root = std::env::temp_dir().join(format!("prewarm_cover_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model = root.join("my-model");

        let top = model.join("model.safetensors");
        let mtp_subdir = model.join("mtp").join("weights.safetensors");
        let drafter = model.join("mtp-drafter").join("model.safetensors");
        let sibling = root.join("my-model-mtp").join("model.safetensors");
        let custom = model.join("custom").join("mtp-sidecar.safetensors");
        for p in [&top, &mtp_subdir, &drafter, &sibling, &custom] {
            touch(p);
        }
        // A non-existent extra candidate (e.g. an unmatched sidecar name) and a
        // non-safetensors file must both be excluded.
        let absent = model.join("nope.safetensors");
        touch(&model.join("config.json"));

        let found = collect_safetensors(
            &standard_checkpoint_dirs(&model),
            &[custom.clone(), absent.clone()],
        );

        for p in [&top, &mtp_subdir, &drafter, &sibling, &custom] {
            assert!(found.contains(p), "prewarm set missing {}", p.display());
        }
        assert!(!found.contains(&absent), "non-existent extra leaked in");
        assert!(
            !found.iter().any(|p| p.ends_with("config.json")),
            "non-safetensors file leaked in"
        );

        // De-dup: a path reachable both via the dir scan and as an explicit
        // extra appears exactly once.
        let with_dup = collect_safetensors(
            &standard_checkpoint_dirs(&model),
            std::slice::from_ref(&top),
        );
        assert_eq!(
            with_dup.iter().filter(|p| **p == top).count(),
            1,
            "top-level shard duplicated"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn partition_prewarm_files_skips_nocache_shards_above_threshold() {
        let root =
            std::env::temp_dir().join(format!("prewarm_nocache_part_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let tiny = root.join("tiny.safetensors");
        let big = root.join("big.safetensors");
        fs::write(&tiny, vec![0u8; 512]).unwrap();
        fs::write(&big, vec![0u8; 4096]).unwrap();
        let all = vec![tiny.clone(), big.clone()];

        // Disabled (u64::MAX): all files warmed.
        let (warm, skipped) = partition_prewarm_files(&all, u64::MAX);
        assert_eq!(warm, all);
        assert_eq!(skipped, 0);

        // Threshold 1024: big skipped, tiny warmed.
        let (warm, skipped) = partition_prewarm_files(&all, 1024);
        assert_eq!(warm, vec![tiny.clone()]);
        assert_eq!(skipped, 1);

        // Forced (0): all files skipped.
        let (warm, skipped) = partition_prewarm_files(&all, 0);
        assert!(warm.is_empty());
        assert_eq!(skipped, 2);

        let _ = fs::remove_dir_all(&root);
    }
}

mod generation_defaults_tests {
    use std::fs;
    use std::path::PathBuf;

    use mlx_core::engine::persistence::parse_generation_defaults;

    /// Write a `generation_config.json` with the given body into a fresh temp
    /// dir and return the dir (kept alive by the returned `PathBuf` root).
    fn write_gen_config(body: &str) -> PathBuf {
        let mut root = std::env::temp_dir();
        root.push(format!(
            "mlx_gen_defaults_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&root).expect("create temp dir");
        fs::write(root.join("generation_config.json"), body).expect("write gen config");
        root
    }

    #[test]
    fn missing_file_yields_default() {
        let mut root = std::env::temp_dir();
        root.push(format!("mlx_gen_defaults_missing_{}", std::process::id()));
        // Do NOT create the file.
        let d = parse_generation_defaults(&root);
        assert!(d.temperature.is_none());
        assert!(d.top_k.is_none());
        assert!(d.top_p.is_none());
        assert!(d.min_p.is_none());
        assert!(d.repetition_penalty.is_none());
        assert!(d.eos_token_ids.is_empty());
    }

    #[test]
    fn unparseable_file_yields_default() {
        let root = write_gen_config("{ this is not valid json ");
        let d = parse_generation_defaults(&root);
        assert!(d.temperature.is_none());
        assert!(d.eos_token_ids.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scalar_eos_token_id_becomes_single_vec() {
        let root = write_gen_config(r#"{"eos_token_id": 151645}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.eos_token_ids, vec![151645]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn array_eos_token_id_becomes_vec() {
        let root = write_gen_config(r#"{"eos_token_id": [151645, 151643, 7]}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.eos_token_ids, vec![151645, 151643, 7]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn out_of_range_ints_are_dropped() {
        // top_k above i32::MAX and an eos id above u32::MAX must be DROPPED
        // (try_from), never wrapped via a lossy cast. In-range values survive.
        let root = write_gen_config(r#"{"top_k": 5000000000, "eos_token_id": [5000000000, 42]}"#);
        let d = parse_generation_defaults(&root);
        assert!(
            d.top_k.is_none(),
            "out-of-i32-range top_k dropped, not wrapped"
        );
        assert_eq!(d.eos_token_ids, vec![42], "out-of-u32-range eos id dropped");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn negative_eos_ids_are_filtered() {
        let root = write_gen_config(r#"{"eos_token_id": [-1, 5, -42, 9]}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.eos_token_ids, vec![5, 9]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sampling_fields_parsed_when_present() {
        let root = write_gen_config(
            r#"{"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.05,
                "repetition_penalty": 1.1, "do_sample": true, "bos_token_id": 1}"#,
        );
        let d = parse_generation_defaults(&root);
        assert_eq!(d.temperature, Some(0.6));
        assert_eq!(d.top_k, Some(20));
        assert_eq!(d.top_p, Some(0.95));
        assert_eq!(d.min_p, Some(0.05));
        assert_eq!(d.repetition_penalty, Some(1.1));
        assert_eq!(d.do_sample, Some(true));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn do_sample_false_is_parsed() {
        let root = write_gen_config(r#"{"do_sample": false, "temperature": 0.7}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.do_sample, Some(false));
        assert_eq!(d.temperature, Some(0.7));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn absent_sampling_field_stays_none() {
        // Only top_p present; the others must stay None.
        let root = write_gen_config(r#"{"top_p": 0.9}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.top_p, Some(0.9));
        assert!(d.temperature.is_none());
        assert!(d.top_k.is_none());
        assert!(d.min_p.is_none());
        assert!(d.repetition_penalty.is_none());
        assert!(d.do_sample.is_none());
        let _ = fs::remove_dir_all(&root);
    }

    /// Pins the Muse-Glimmer-30B checkpoint's declared stop set. Three files in
    /// that checkpoint disagree about eos and only `generation_config.json` is
    /// right, so the fixture below is its verbatim body.
    ///
    /// * `200001` (`<|end_of_text|>`) is the one id all three sources agree on.
    /// * `200008` (`<|eot|>`) is the token the chat template emits to end every
    ///   user-facing turn, yet it appears in NEITHER `tokenizer_config.json`'s
    ///   `eos_token` NOR `config.json`'s `text_config.eos_token_id` — both of
    ///   those give `200001` alone. A loader trusting either trap never stops,
    ///   so every turn runs to `max_tokens`.
    /// * `200007` (`<|eom|>`) ends a MESSAGE, not a turn: it closes the
    ///   reasoning block before the answer within one `generate()` call.
    ///   Admitting it to the stop set would truncate every
    ///   reasoning-then-answer turn down to just the reasoning.
    ///
    /// This pins the parser only. The stop-set WIRING lives in `ChatBackend`
    /// (`session_eos_id` / `extra_eos_ids`) and lands with M1.
    #[test]
    fn muse_glimmer_generation_defaults_declare_both_stops() {
        let root = write_gen_config(
            r#"{"bos_token_id":200000,"eos_token_id":[200001,200008],"pad_token_id":200018,"max_length":131072,"do_sample":false}"#,
        );
        let d = parse_generation_defaults(&root);
        assert!(
            d.eos_token_ids.contains(&200001),
            "<|end_of_text|> (200001) missing: {:?}",
            d.eos_token_ids
        );
        assert!(
            d.eos_token_ids.contains(&200008),
            "<|eot|> (200008) missing — tokenizer_config.json / text_config.eos_token_id trusted instead: {:?}",
            d.eos_token_ids
        );
        assert!(
            !d.eos_token_ids.contains(&200007),
            "<|eom|> (200007) must NOT be a stop — it ends a message, not a turn: {:?}",
            d.eos_token_ids
        );
        let _ = fs::remove_dir_all(&root);
    }
}

mod rename_spec_tests {
    use std::collections::HashMap;

    use mlx_core::array::{DType, MxArray};
    use mlx_core::engine::persistence::{
        KeyRule, RenameSpec, WRAPPER_STRIP_PREFIXES, apply_rename_spec, cast_f32_tensors_to_bf16,
    };

    fn dummy() -> MxArray {
        MxArray::from_float32(&[0.0], &[1]).expect("dummy")
    }

    /// `WRAPPER_STRIP_PREFIXES` must strip exactly the same string as the
    /// authoritative `mtp_drafter::strip_wrapper_prefix` chain — the longest-
    /// first ordering exists to keep `model.language_model.model.` from being
    /// eaten by the bare `model.` arm.
    #[test]
    fn wrapper_strip_prefixes_match_mtp_drafter_chain() {
        for key in [
            "model.language_model.model.mtp.fc.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "language_model.model.embed_tokens.weight",
            "language_model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "lm_head.weight",
        ] {
            let expected = mlx_core::models::mtp_drafter::strip_wrapper_prefix(key);
            let actual = WRAPPER_STRIP_PREFIXES
                .iter()
                .find_map(|p| key.strip_prefix(p))
                .unwrap_or(key);
            assert_eq!(actual, expected, "strip mismatch for '{key}'");
        }
    }

    #[test]
    fn spec_strips_renames_drops_and_preserves_tensor_identity() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[
                KeyRule::DropContains("rotary_emb"),
                KeyRule::RenamePrefix {
                    from: "embed_tokens.",
                    to: "embedding.",
                },
                KeyRule::RenameExact {
                    from: "norm.weight",
                    to: "final_norm.weight",
                },
            ],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let w = dummy();
        let w_ptr = w.as_raw_ptr();
        params.insert("model.embed_tokens.weight".into(), w);
        params.insert("model.norm.weight".into(), dummy());
        params.insert(
            "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
            dummy(),
        );
        params.insert("untouched.key".into(), dummy());

        let out = apply_rename_spec(params, &spec).expect("apply");
        assert_eq!(out.len(), 3);
        // The spec moves VALUES verbatim — the same MxArray handle, not a copy.
        assert_eq!(out["embedding.weight"].as_raw_ptr(), w_ptr);
        assert!(out.contains_key("final_norm.weight"));
        assert!(out.contains_key("untouched.key"));
    }

    #[test]
    fn raw_rules_are_first_match_and_terminal() {
        let spec = RenameSpec {
            raw_rules: &[
                KeyRule::DropPrefix("model.visual"),
                KeyRule::RenamePrefix {
                    from: "language_model.model.",
                    to: "",
                },
            ],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[KeyRule::DropContains("must_not_be_seen")],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.visual.patch.weight".into(), dummy());
        params.insert(
            "language_model.model.layers.0.must_not_be_seen.weight".into(),
            dummy(),
        );
        let out = apply_rename_spec(params, &spec).expect("apply");
        // raw Rewrite is terminal: `rules` never saw the renamed key.
        assert!(out.contains_key("layers.0.must_not_be_seen.weight"));
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn rules_require_strip_gates_renames_on_matched_prefix() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: true,
            rules: &[KeyRule::ReplaceIfPrefixed {
                scope: "embed_tokens.",
                from: "embed_tokens",
                to: "embedding",
            }],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.embed_tokens.weight".into(), dummy());
        params.insert("embed_tokens.weight".into(), dummy());
        let out = apply_rename_spec(params, &spec).expect("apply");
        assert!(out.contains_key("embedding.weight"));
        // The unprefixed key skipped the rule chain entirely.
        assert!(out.contains_key("embed_tokens.weight"));
    }

    #[test]
    fn keep_if_prefix_short_circuits_later_drops() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[
                KeyRule::KeepIfPrefix("vision_tower."),
                KeyRule::DropContains("input_min"),
            ],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.vision_tower.q_proj.input_min".into(), dummy());
        params.insert("model.layers.0.q_proj.input_min".into(), dummy());
        let out = apply_rename_spec(params, &spec).expect("apply");
        assert!(out.contains_key("vision_tower.q_proj.input_min"));
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn duplicate_output_key_errors_when_rejected() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[],
            reject_duplicate_keys_as: Some("Test-Family"),
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.layers.0.weight".into(), dummy());
        params.insert("layers.0.weight".into(), dummy());
        let err = apply_rename_spec(params, &spec)
            .err()
            .expect("duplicate canonical key must error");
        assert!(
            format!("{err}").contains("duplicate canonical tensor 'layers.0.weight'"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn cast_f32_exempts_sym8_scales_and_named_extras() {
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let f32_arr = |n: i64, shape: &[i64]| {
            MxArray::from_float32(&vec![0.5f32; n as usize], shape).unwrap()
        };
        params.insert(
            "layers.0.q_proj.weight".into(),
            f32_arr(8, &[2, 4]).astype(DType::Int8).unwrap(),
        );
        params.insert("layers.0.q_proj.scales".into(), f32_arr(2, &[2]));
        params.insert("layers.0.expert_bias".into(), f32_arr(2, &[2]));
        params.insert("norm.weight".into(), f32_arr(4, &[4]));

        cast_f32_tensors_to_bf16(&mut params, |k| k.ends_with(".expert_bias"));

        let dt = |k: &str| params[k].dtype().unwrap();
        assert_eq!(dt("layers.0.q_proj.scales"), DType::Float32);
        assert_eq!(dt("layers.0.expert_bias"), DType::Float32);
        assert_eq!(dt("norm.weight"), DType::BFloat16);
    }
}

mod checkpoint_tests {
    use std::fs;
    use std::path::Path;

    use mlx_core::engine::checkpoint_source::CheckpointSource;
    use mlx_core::engine::persistence::{load_all_safetensors, load_checkpoint};
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, NativeGgufFamily};
    use mlx_core::utils::gguf_import::{GgufPreload, gate::manifest};
    use mlx_core::utils::gguf_test_fixtures::{
        ImportFixture, ImportFixtureFamily, build_minimal_gguf, convert_import_fixture,
        fixture_bytes, fixture_payload,
    };

    fn write_gguf(
        path: &Path,
        arch: &[(&str, GgufMetaValue)],
        tensors: &[(&str, &[u64], GgufTensorType)],
    ) {
        let data: Vec<Vec<u8>> = tensors
            .iter()
            .enumerate()
            .map(|(i, (_, dims, ty))| {
                let elements = dims.iter().product::<u64>() as usize;
                let seed = 700 + i as u64;
                if *ty != GgufTensorType::Q4_1 {
                    return fixture_payload(*ty, elements, seed);
                }
                let mut data = fixture_bytes(seed, elements / 32 * 20);
                for block in data.as_chunks_mut::<20>().0 {
                    block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                    block[2..4]
                        .copy_from_slice(&half::f16::from_f32(-0.05).to_bits().to_le_bytes());
                }
                data
            })
            .collect();
        let descriptors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
            .iter()
            .zip(&data)
            .map(|((name, dims, ty), bytes)| (*name, *dims, *ty, bytes.as_slice()))
            .collect();
        fs::write(path, build_minimal_gguf(arch, &descriptors)).unwrap();
    }

    /// Gemma main imported from Q4_0 (zero point 8, the config's top-level
    /// default) beside an mmproj whose Q4_1 tensor stores its own biases. A
    /// secondary output cannot carry a symmetric type, so this is the pairing
    /// in which the derived-bias order is observable.
    fn q4_0_main_q4_1_mmproj(dir: &Path) -> ImportFixture {
        use GgufTensorType::*;
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"gemma4_unified","text_config":{"num_hidden_layers":0},"vision_config":{}}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let main = dir.join("gemma-q4_0.gguf");
        write_gguf(
            &main,
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".into()),
            )],
            &[
                ("token_embd.weight", &[256, 64], Q6K),
                ("output.weight", &[256, 64], Q4_0),
                ("blk.0.attn_norm.weight", &[256], F32),
                ("blk.0.ffn_up.weight", &[256, 64], Q4_0),
                ("blk.0.ffn_down.weight", &[256, 64], Q4_0),
                ("blk.0.attn_q.weight", &[256, 32], Q4_0),
            ],
        );
        let companion = dir.join("mmproj-gemma.gguf");
        write_gguf(
            &companion,
            &[
                ("general.architecture", GgufMetaValue::String("clip".into())),
                (
                    "clip.vision.projector_type",
                    GgufMetaValue::String("gemma4uv".into()),
                ),
            ],
            &[("mm.input_projection.weight", &[64, 32], Q4_1)],
        );
        ImportFixture {
            name: "gemma-q4_0-q4_1-mmproj",
            family: ImportFixtureFamily::Gemma4,
            main,
            companion: Some(companion),
        }
    }

    #[tokio::test]
    async fn load_checkpoint_preload_equals_dir_load() {
        if !mlx_core::test_support::in_own_process(
            "persistence::checkpoint_tests::load_checkpoint_preload_equals_dir_load",
        ) {
            return;
        }
        let work = std::env::temp_dir().join(format!("mlx-load-ckpt-{}", uuid::Uuid::new_v4()));
        let fx = q4_0_main_q4_1_mmproj(&work.join("src"));

        let converted = convert_import_fixture(&fx, &work.join("converted")).await;
        let want = manifest(&load_all_safetensors(&converted, true).unwrap());

        let source = CheckpointSource::resolve_in(
            &fx.main,
            NativeGgufFamily::Gemma4,
            Some(&work.join("cache")),
        )
        .await
        .unwrap();
        let CheckpointSource::Gguf(ckpt) = &source else {
            panic!("the GGUF resolved to a plain directory");
        };
        ckpt.check_asset_config().unwrap();
        let mut preload = GgufPreload::load(&ckpt.preload_input(true)).unwrap();
        let loaded = load_checkpoint(&ckpt.asset_dir, true, Some(&mut preload));
        assert!(
            loaded.is_ok(),
            "load_checkpoint refused the pair: {}",
            loaded
                .as_ref()
                .err()
                .map(|e| e.reason.as_str())
                .unwrap_or_default()
        );
        let got = manifest(&loaded.unwrap());
        assert!(preload.companion.is_empty(), "companion left behind");

        for key in [
            "model.layers.0.mlp.up_proj.biases",
            "model.embed_vision.embedding_projection.biases",
        ] {
            assert!(
                want.contains_key(key),
                "dir load has no {key}: {:?}",
                want.keys()
            );
        }
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>(),
            "tensor names"
        );
        for (name, want) in &want {
            assert_eq!(&got[name], want, "tensor {name}");
        }
        source.release_lease();
        fs::remove_dir_all(&work).ok();
    }
}

mod small_metal_prefault_tests {
    use mlx_core::engine::persistence::should_prefault_small_metal_pool_for;

    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;
    const CI_VM_WORKING_SET: u64 = 5_010_305_024; // ~4.67 GiB
    const QWEN3_UNCAPPED_POOL: u64 = 1_921_997_824; // ~1.79 GiB

    #[test]
    fn non_metal_never_prefaults() {
        assert!(!should_prefault_small_metal_pool_for(
            false,
            Some(CI_VM_WORKING_SET),
            QWEN3_UNCAPPED_POOL,
        ));
        assert!(!should_prefault_small_metal_pool_for(
            false,
            Some(8 * GIB),
            GIB,
        ));
    }

    #[test]
    fn working_set_bounds_gate_prefault() {
        assert!(!should_prefault_small_metal_pool_for(
            true,
            None,
            QWEN3_UNCAPPED_POOL,
        ));
        assert!(!should_prefault_small_metal_pool_for(
            true,
            Some(0),
            QWEN3_UNCAPPED_POOL,
        ));
        assert!(should_prefault_small_metal_pool_for(
            true,
            Some(CI_VM_WORKING_SET),
            QWEN3_UNCAPPED_POOL,
        ));
        assert!(should_prefault_small_metal_pool_for(
            true,
            Some(16 * GIB - 1),
            GIB,
        ));
        assert!(!should_prefault_small_metal_pool_for(
            true,
            Some(16 * GIB),
            QWEN3_UNCAPPED_POOL,
        ));
        assert!(!should_prefault_small_metal_pool_for(
            true,
            Some(48 * GIB),
            QWEN3_UNCAPPED_POOL,
        ));
    }

    #[test]
    fn pool_size_threshold_keeps_small_pools_lazy() {
        assert!(!should_prefault_small_metal_pool_for(
            true,
            Some(CI_VM_WORKING_SET),
            256 * MIB,
        ));
        assert!(!should_prefault_small_metal_pool_for(
            true,
            Some(CI_VM_WORKING_SET),
            741 * MIB,
        ));
        assert!(!should_prefault_small_metal_pool_for(
            true,
            Some(CI_VM_WORKING_SET),
            GIB - 1,
        ));
        assert!(should_prefault_small_metal_pool_for(
            true,
            Some(CI_VM_WORKING_SET),
            GIB,
        ));
        assert!(should_prefault_small_metal_pool_for(
            true,
            Some(CI_VM_WORKING_SET),
            QWEN3_UNCAPPED_POOL,
        ));
    }
}
