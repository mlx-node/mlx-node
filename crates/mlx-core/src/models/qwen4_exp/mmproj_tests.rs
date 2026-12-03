use super::*;
use crate::array::DType;
use crate::engine::plan::{MediaCapabilities, TurnPath};
use crate::engine::session::{TurnKind, admit_paged_turn, session_continue, session_start};
use crate::engine::types::ChatConfig;
use crate::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
use crate::utils::gguf_test_fixtures::build_minimal_gguf;
use std::collections::HashMap;
use std::fs;
use std::io::Cursor;

struct TestDir(PathBuf);
impl TestDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("qwen4-mmproj-{tag}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Build a valid Qwen3-VL `mmproj-*.gguf` matching the tiny `qwen4-exp`
/// fixture (`projection_dim = 32` by default), using the real
/// `Qwen3.8-Flash-Next/mmproj-BF16.gguf` tensor layout:
/// - split 4D F32 NCHW `v.patch_embd.weight` + `v.patch_embd.weight.1`
/// - F32 biases, norms, and `v.position_embd.weight`
/// - BF16 2D projections (`v.blk.0.*`, `mm.0.weight`, `mm.2.weight`)
fn build_qwen4_mmproj_gguf(
    projection_dim: u32,
    deepstack: Option<Vec<bool>>,
    quantized_linear: bool,
    split_count: Option<u32>,
    include_patch_1: bool,
    extra_unknown_tensor: bool,
) -> Vec<u8> {
    let h = 16usize; // vision hidden_size (num_heads=2 -> head_dim=8, divisible by 4)
    let inter = 32usize;
    let out_dim = projection_dim as usize;
    let merge_in = h * 4; // spatial_merge_size = 2 -> 2*2*h = 64

    let mut meta: Vec<(&str, GgufMetaValue)> = vec![
        ("general.architecture", GgufMetaValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".into()),
        ),
        (
            "clip.vision.embedding_length",
            GgufMetaValue::Uint32(h as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufMetaValue::Uint32(inter as u32),
        ),
        ("clip.vision.attention.head_count", GgufMetaValue::Uint32(2)),
        ("clip.vision.block_count", GgufMetaValue::Uint32(1)),
        ("clip.vision.patch_size", GgufMetaValue::Uint32(16)),
        ("clip.vision.spatial_merge_size", GgufMetaValue::Uint32(2)),
        ("clip.vision.image_size", GgufMetaValue::Uint32(64)),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(projection_dim),
        ),
    ];
    if let Some(flags) = deepstack {
        meta.push((
            "clip.vision.is_deepstack_layers",
            GgufMetaValue::ArrayBool(flags),
        ));
    }
    if let Some(count) = split_count {
        meta.push(("split.count", GgufMetaValue::Uint32(count)));
    }

    let f32_fill = |len: usize, val: f32| -> Vec<u8> {
        (0..len)
            .flat_map(|i| (val + (i % 7) as f32 * 0.001).to_le_bytes())
            .collect()
    };
    let bf16_fill = |len: usize, val: f32| -> Vec<u8> {
        (0..len)
            .flat_map(|i| {
                half::bf16::from_f32(val + (i % 5) as f32 * 0.001)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect()
    };
    let ones_f32 =
        |len: usize| -> Vec<u8> { (0..len).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let mut owned: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = vec![
        // Split 4D NCHW patch embeddings: GGUF dims [kW=16, kH=16, C=3, H=16]
        // -> MLX shape [16, 3, 16, 16].
        (
            "v.patch_embd.weight".into(),
            vec![16, 16, 3, h as u64],
            GgufTensorType::F32,
            f32_fill(h * 3 * 16 * 16, 0.01),
        ),
        (
            "v.patch_embd.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        // Position embeddings for image_size=64, patch_size=16 -> (64/16)^2 = 16 positions.
        (
            "v.position_embd.weight".into(),
            vec![h as u64, 16],
            GgufTensorType::F32,
            f32_fill(16 * h, 0.005),
        ),
        // Block 0 (norm1, norm2, attn qkv/out, mlp fc1/fc2).
        (
            "v.blk.0.ln1.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones_f32(h),
        ),
        (
            "v.blk.0.ln1.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.blk.0.ln2.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones_f32(h),
        ),
        (
            "v.blk.0.ln2.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.blk.0.attn_qkv.weight".into(),
            vec![h as u64, (3 * h) as u64],
            GgufTensorType::BF16,
            bf16_fill(3 * h * h, 0.02),
        ),
        (
            "v.blk.0.attn_qkv.bias".into(),
            vec![(3 * h) as u64],
            GgufTensorType::F32,
            f32_fill(3 * h, 0.0),
        ),
        (
            "v.blk.0.attn_out.weight".into(),
            vec![h as u64, h as u64],
            GgufTensorType::BF16,
            bf16_fill(h * h, 0.02),
        ),
        (
            "v.blk.0.attn_out.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.blk.0.ffn_up.weight".into(),
            vec![h as u64, inter as u64],
            GgufTensorType::BF16,
            bf16_fill(inter * h, 0.02),
        ),
        (
            "v.blk.0.ffn_up.bias".into(),
            vec![inter as u64],
            GgufTensorType::F32,
            f32_fill(inter, 0.0),
        ),
        (
            "v.blk.0.ffn_down.weight".into(),
            vec![inter as u64, h as u64],
            GgufTensorType::BF16,
            bf16_fill(h * inter, 0.02),
        ),
        (
            "v.blk.0.ffn_down.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        // Spatial merger (post_ln + mm.0 + mm.2).
        (
            "v.post_ln.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones_f32(h),
        ),
        (
            "v.post_ln.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "mm.0.weight".into(),
            vec![merge_in as u64, merge_in as u64],
            if quantized_linear {
                GgufTensorType::Q8_0
            } else {
                GgufTensorType::BF16
            },
            if quantized_linear {
                vec![0u8; (merge_in * merge_in / 32) * 34]
            } else {
                bf16_fill(merge_in * merge_in, 0.01)
            },
        ),
        (
            "mm.0.bias".into(),
            vec![merge_in as u64],
            GgufTensorType::F32,
            f32_fill(merge_in, 0.0),
        ),
        (
            "mm.2.weight".into(),
            vec![merge_in as u64, out_dim as u64],
            GgufTensorType::BF16,
            bf16_fill(out_dim * merge_in, 0.01),
        ),
        (
            "mm.2.bias".into(),
            vec![out_dim as u64],
            GgufTensorType::F32,
            f32_fill(out_dim, 0.0),
        ),
    ];
    if include_patch_1 {
        owned.push((
            "v.patch_embd.weight.1".into(),
            vec![16, 16, 3, h as u64],
            GgufTensorType::F32,
            f32_fill(h * 3 * 16 * 16, 0.02),
        ));
    }
    if extra_unknown_tensor {
        owned.push((
            "unknown.extra.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ));
    }

    let descriptors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned
        .iter()
        .map(|(n, d, ty, data)| (n.as_str(), d.as_slice(), *ty, data.as_slice()))
        .collect();
    build_minimal_gguf(&meta, &descriptors)
}

fn encode_solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

/// Clone the `bf16/paged/model.gguf` fixture with expanded `vocab_size`
/// (> `IMAGE_TOKEN_ID = 248056`), `context_length = 256`, and
/// `qwen4exp.rope.dimension_sections = [1, 1, 0, 0]` so real multimodal image
/// turns run end-to-end without relaxing production vocab checks.
fn write_multimodal_qwen4_gguf(dst: &Path) {
    let src = fixture().join("bf16/paged/model.gguf");
    let parsed = parse_gguf(&src).unwrap();
    let raw_file = fs::read(&src).unwrap();
    let target_vocab = 248_064usize;

    let mut metadata: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| {
            if k == "qwen4exp.context_length" {
                (k.clone(), GgufMetaValue::Uint32(256))
            } else if k == "qwen4exp.ple.layer_multipliers" {
                // Released Qwen3.8-Flash-Next multipliers keep `248056 * mult <= i64::MAX`.
                (
                    k.clone(),
                    GgufMetaValue::ArrayU64(vec![
                        23_703_573_157_769,
                        20_109_073_645_365,
                        8_052_911_324_071,
                    ]),
                )
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect();
    metadata.push((
        "qwen4exp.rope.dimension_sections".into(),
        GgufMetaValue::ArrayI32(vec![1, 1, 0, 0]),
    ));

    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let len = t.data_size().unwrap() as usize;
        let slice = &raw_file[start..start + len];
        if t.name == "token_embd.weight" || t.name == "output.weight" {
            let width = t.dims[0] as usize;
            let row_bytes = width * t.tensor_type.type_size();
            let mut expanded = vec![0u8; target_vocab * row_bytes];
            expanded[..slice.len()].copy_from_slice(slice);
            owned_tensors.push((
                t.name.clone(),
                vec![t.dims[0], target_vocab as u64],
                t.tensor_type,
                expanded,
            ));
        } else {
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                slice.to_vec(),
            ));
        }
    }

    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
        .iter()
        .map(|(n, d, ty, data)| (n.as_str(), d.as_slice(), *ty, data.as_slice()))
        .collect();
    fs::write(dst, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();
}

/// Tokenizer matching the expanded multimodal fixture: every generated token id
/// (`0..64`) decodes cleanly and `<|image_pad|>` is mapped to `IMAGE_TOKEN_ID`
/// (`248056`).
fn multimodal_test_tokenizer(dir: &Path) -> Arc<Qwen3Tokenizer> {
    let mut vocab = serde_json::Map::new();
    for i in 0..64u32 {
        let tok = match i {
            0 => "<|im_start|>".to_string(),
            1 => "<|im_end|>".to_string(),
            2 => "<eos>".to_string(),
            3 => "user".to_string(),
            4 => "assistant".to_string(),
            5 => "describe".to_string(),
            6 => "followup".to_string(),
            7 => "<unk>".to_string(),
            _ => format!("t{i}"),
        };
        vocab.insert(tok, serde_json::json!(i));
    }
    vocab.insert("<|image_pad|>".to_string(), serde_json::json!(248056u32));
    let added = serde_json::json!([
        {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248056, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ]);
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let template = "{% for message in messages %}<|im_start|> {{ message.role }} {% if message.content is string %}{{ message.content }}{% else %}{% for item in message.content %}{% if item.type == 'image' %}<|image_pad|> {% else %}{{ item.text }} {% endif %}{% endfor %}{% endif %} <|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}";
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&serde_json::json!({"chat_template": template})).unwrap(),
    )
    .unwrap();
    let tok_path = dir.join("tokenizer.json");
    fs::write(&tok_path, serde_json::to_vec(&tokenizer_json).unwrap()).unwrap();
    let tok = Arc::new(Qwen3Tokenizer::load_from_file_sync(tok_path.to_str().unwrap()).unwrap());
    assert_eq!(
        tok.encode_sync("<|image_pad|>", Some(false)).unwrap(),
        vec![IMAGE_TOKEN_ID as u32]
    );
    tok
}

#[test]
fn sibling_mmproj_attaches_casts_bf16_prices_inventory_and_skips_store_cache() {
    let dir = TestDir::new("sibling");
    let model_path = dir.0.join("Qwen3.8-Flash-Next-Q4.gguf");
    fs::copy(fixture().join("bf16/paged/model.gguf"), &model_path).unwrap();
    let mmproj_path = dir.0.join("mmproj-BF16.gguf");
    fs::write(
        &mmproj_path,
        build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false),
    )
    .unwrap();

    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let identity_before = store.checkpoint_identity().map(str::to_owned);
    let mut cfg = gguf::config(&store).unwrap();

    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert!(raw.get("vision_config").is_some());
    assert_eq!(raw["vision_config"]["temporal_patch_size"], 2);
    assert_eq!(raw["vision_config"]["out_hidden_size"], 32);
    assert_eq!(
        raw["vision_config"]["deepstack_visual_indexes"],
        serde_json::json!([])
    );
    // Main GGUF DirectGgufSource identity must remain untouched by mmproj attachment.
    assert_eq!(
        store.checkpoint_identity().map(str::to_owned),
        identity_before
    );
    assert!(store.tensors.contains_key("visual.patch_embed.proj.weight"));
    assert!(
        store
            .tensors
            .contains_key("visual.patch_embed.proj.weight.1")
    );
    assert_eq!(
        store.tensors["visual.patch_embed.proj.weight"].shape,
        vec![16, 3, 16, 16]
    );
    assert_eq!(
        store.tensors["visual.patch_embed.proj.weight.1"].shape,
        vec![16, 3, 16, 16]
    );

    let mut vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());

    // Inventory prices every visual.* tensor at 2 bytes/element (BF16).
    let expected_vision_bytes: u64 = store
        .tensors
        .iter()
        .filter(|(k, _)| k.starts_with("visual."))
        .map(|(_, t)| t.shape.iter().product::<usize>() as u64 * 2)
        .sum();
    let inv_vision = store.load_inventory(&cfg, true).unwrap();
    let inv_text = store.load_inventory(&cfg, false).unwrap();
    assert_eq!(inv_vision.vision_bytes, expected_vision_bytes);
    assert!(inv_vision.vision_bytes > 0);
    assert_eq!(inv_text.vision_bytes, 0);

    // Lazy load materializes QwenVisionEncoder in BF16 without polluting Store.cache/protected.
    let mmproj_header = parse_gguf(&mmproj_path).unwrap();
    let expected_read_bytes: u64 = mmproj_header
        .tensors
        .iter()
        .map(|t| t.data_size().unwrap())
        .sum();
    assert_eq!(store.bytes_read, 0);
    vision.load_for_test(&mut store).unwrap();
    assert_eq!(store.bytes_read, expected_read_bytes);
    assert_eq!(
        store.cached_bytes(),
        0,
        "Vision::load must not retain visual.* tensors inside Store.cache"
    );
    assert_eq!(
        store.protected_bytes(),
        0,
        "Vision::load must not retain visual.* tensors inside Store.protected"
    );
    assert!(!store.lru_holds("visual.merger.linear_fc1.weight"));
    assert!(!store.protected_holds("visual.merger.linear_fc1.weight"));
    assert!(!store.protected_holds("visual.blk.0.attn.qkv.weight"));

    let encoder = vision.encoder().expect("vision encoder should be loaded");
    let params = encoder.get_parameters();
    assert!(!params.is_empty());
    for (name, arr) in &params {
        assert_eq!(
            arr.dtype().unwrap(),
            DType::BFloat16,
            "GGUF-sourced vision parameter '{name}' must be cast to BF16"
        );
    }
    let pe = &params["visual.patch_embed.proj.weight"];
    assert_eq!(pe.shape().unwrap().as_ref(), &[16, 16, 16, 3]);
}

#[test]
fn discovery_rules_parent_precedence_filtering_ties_and_explicit_auxiliary() {
    // 1. Parent-dir discovery matching real `UD-Q4_K_XL/...gguf` + `../mmproj-BF16.gguf`.
    let root = TestDir::new("parent-layout");
    let quant_dir = root.0.join("UD-Q4_K_XL");
    fs::create_dir_all(&quant_dir).unwrap();
    let model_path = quant_dir.join("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf");
    fs::copy(fixture().join("bf16/paged/model.gguf"), &model_path).unwrap();
    let parent_mmproj = root.0.join("mmproj-BF16.gguf");
    fs::write(
        &parent_mmproj,
        build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false),
    )
    .unwrap();

    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert!(raw.get("vision_config").is_some());
    assert!(
        media::Vision::metadata(&raw, &store, &cfg)
            .unwrap()
            .available()
    );

    // 2. Sibling takes precedence over parent (even if sibling is lower dtype tier F16).
    // Distinguish sibling by setting image_size = 512 (still valid; parent has 64).
    let sibling_mmproj = quant_dir.join("mmproj-F16.gguf");
    let sibling_bytes = {
        let parsed = parse_gguf(&parent_mmproj).unwrap();
        let raw_parent = fs::read(&parent_mmproj).unwrap();
        let meta: Vec<(String, GgufMetaValue)> = parsed
            .metadata
            .iter()
            .map(|(k, v)| {
                if k == "clip.vision.image_size" {
                    (k.clone(), GgufMetaValue::Uint32(512))
                } else {
                    (k.clone(), v.clone())
                }
            })
            .collect();
        let meta_refs: Vec<(&str, GgufMetaValue)> =
            meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = parsed
            .tensors
            .iter()
            .map(|t| {
                let s = (parsed.data_offset + t.offset) as usize;
                let n = t.data_size().unwrap() as usize;
                (
                    t.name.as_str(),
                    t.dims.as_slice(),
                    t.tensor_type,
                    &raw_parent[s..s + n],
                )
            })
            .collect();
        build_minimal_gguf(&meta_refs, &tensors)
    };
    fs::write(&sibling_mmproj, &sibling_bytes).unwrap();
    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 512,
        "sibling mmproj must take precedence over parent mmproj"
    );

    // 3. Within the same directory, BF16 beats F16; same-tier tie fails closed.
    let sibling_bf16 = quant_dir.join("mmproj-BF16.gguf");
    fs::write(
        &sibling_bf16,
        build_qwen4_mmproj_gguf(32, None, false, None, true, false),
    )
    .unwrap();
    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 64,
        "BF16 tier must beat F16 tier within the same directory"
    );

    let sibling_bf16_dup = quant_dir.join("mmproj-alt-BF16.gguf");
    fs::write(
        &sibling_bf16_dup,
        build_qwen4_mmproj_gguf(32, None, false, None, true, false),
    )
    .unwrap();
    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let err = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap_err();
    assert!(
        err.reason.contains("Ambiguous Qwen4Exp mmproj"),
        "expected fail-closed ambiguity error, got: {}",
        err.reason
    );

    // 4. Reject/ignore mismatched projection_dim, DeepStack=true, quantized, and split mmproj.
    for (case, bytes) in [
        (
            "mismatched-dim",
            build_qwen4_mmproj_gguf(64, None, false, None, true, false),
        ),
        (
            "deepstack-true",
            build_qwen4_mmproj_gguf(32, Some(vec![true]), false, None, true, false),
        ),
        (
            "quantized-q8",
            build_qwen4_mmproj_gguf(32, None, true, None, true, false),
        ),
        (
            "split-mmproj",
            build_qwen4_mmproj_gguf(32, None, false, Some(2), true, false),
        ),
    ] {
        let isolated = TestDir::new(case);
        let m = isolated.0.join("model.gguf");
        fs::copy(fixture().join("bf16/paged/model.gguf"), &m).unwrap();
        fs::write(isolated.0.join("mmproj-BF16.gguf"), bytes).unwrap();
        let mut s = weights::Store::open_fixture(&m, None).unwrap();
        let mut c = gguf::config(&s).unwrap();
        let r = load_plan::attach_auxiliary(&mut s, &mut c, &m, None).unwrap();
        assert_eq!(
            r,
            serde_json::Value::Null,
            "{case}: invalid mmproj must be skipped for text-only fallback"
        );
        assert!(!s.tensors.keys().any(|k| k.starts_with("visual.")));
    }

    // 5. Unexpected tensor in an optional mmproj is skipped during discovery
    // (text-only fallback), while direct `attach_gguf_vision` still fails
    // atomically without leaving partial `visual.*` keys.
    {
        let isolated = TestDir::new("unknown-tensor");
        let m = isolated.0.join("model.gguf");
        fs::copy(fixture().join("bf16/paged/model.gguf"), &m).unwrap();
        let mm = isolated.0.join("mmproj-BF16.gguf");
        fs::write(
            &mm,
            build_qwen4_mmproj_gguf(32, None, false, None, true, true),
        )
        .unwrap();
        let mut s = weights::Store::open_fixture(&m, None).unwrap();
        let mut c = gguf::config(&s).unwrap();
        let r = load_plan::attach_auxiliary(&mut s, &mut c, &m, None).unwrap();
        assert_eq!(
            r,
            serde_json::Value::Null,
            "optional mmproj with unexpected tensor must be skipped for text-only fallback"
        );
        assert!(
            !s.tensors.keys().any(|k| k.starts_with("visual.")),
            "skipped invalid mmproj must not attach any visual.* tensors"
        );
        let header = parse_gguf(&mm).unwrap();
        let err = s.attach_gguf_vision(&mm, &header).unwrap_err();
        assert!(
            err.reason.contains("Unexpected Qwen4 vision mmproj tensor"),
            "unexpected error: {}",
            err.reason
        );
        assert!(
            !s.tensors.keys().any(|k| k.starts_with("visual.")),
            "failed attach_gguf_vision must not leave partial visual.* tensors"
        );
    }

    // 6. Single 4D patch_embed without `.1` is skipped during optional
    // discovery (text-only fallback) and still rejected directly by Vision::metadata.
    {
        let isolated = TestDir::new("missing-patch-1");
        let m = isolated.0.join("model.gguf");
        fs::copy(fixture().join("bf16/paged/model.gguf"), &m).unwrap();
        let mm = isolated.0.join("mmproj-BF16.gguf");
        fs::write(
            &mm,
            build_qwen4_mmproj_gguf(32, None, false, None, false, false),
        )
        .unwrap();
        let mut s = weights::Store::open_fixture(&m, None).unwrap();
        let mut c = gguf::config(&s).unwrap();
        let r = load_plan::attach_auxiliary(&mut s, &mut c, &m, None).unwrap();
        assert_eq!(
            r,
            serde_json::Value::Null,
            "optional mmproj missing v.patch_embd.weight.1 must be skipped for text-only fallback"
        );
        assert!(!s.tensors.keys().any(|k| k.starts_with("visual.")));
        let header = parse_gguf(&mm).unwrap();
        s.attach_gguf_vision(&mm, &header).unwrap();
        let raw_missing_patch1 = serde_json::json!({
            "vision_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "depth": 1,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "out_hidden_size": 32,
                "image_size": 64,
                "temporal_patch_size": 2,
                "deepstack_visual_indexes": []
            }
        });
        assert!(media::Vision::metadata(&raw_missing_patch1, &s, &c).is_err());
    }

    // 7. Explicit auxiliary_model_path takes precedence over sibling mmproj (no duplicate keys).
    {
        let isolated = TestDir::new("explicit-aux");
        let m = isolated.0.join("model.gguf");
        fs::copy(fixture().join("bf16/paged/model.gguf"), &m).unwrap();
        fs::write(
            isolated.0.join("mmproj-BF16.gguf"),
            build_qwen4_mmproj_gguf(32, None, false, None, true, false),
        )
        .unwrap();
        // Copy bf16/paged HF auxiliary and align its partial_rotary_factor to match model.gguf.
        let aux_dir = isolated.0.join("hf-aux");
        fs::create_dir_all(&aux_dir).unwrap();
        let src_aux = fixture().join("bf16/paged");
        let mut aux_cfg: serde_json::Value =
            serde_json::from_slice(&fs::read(src_aux.join("config.json")).unwrap()).unwrap();
        aux_cfg["text_config"]["rope_parameters"]["partial_rotary_factor"] =
            serde_json::json!(0.125);
        fs::write(
            aux_dir.join("config.json"),
            serde_json::to_vec(&aux_cfg).unwrap(),
        )
        .unwrap();
        fs::copy(
            src_aux.join("model.safetensors"),
            aux_dir.join("model.safetensors"),
        )
        .unwrap();
        let mut s = weights::Store::open_fixture(&m, None).unwrap();
        let mut c = gguf::config(&s).unwrap();
        let r = load_plan::attach_auxiliary(&mut s, &mut c, &m, Some(aux_dir.to_str().unwrap()))
            .unwrap();
        // Explicit HF auxiliary (`bf16/paged`) has MTP weights and no vision_config;
        // companion mmproj must NOT have been attached.
        assert!(r.get("vision_config").is_none());
        assert!(s.tensors.keys().any(|k| k.starts_with("mtp.")));
        assert!(!s.tensors.keys().any(|k| k.starts_with("visual.")));
    }
}

#[test]
fn gguf_mmproj_image_turn_and_live_continuation_reuse_without_reencoding_vision() {
    let dir = TestDir::new("e2e-image-continue");
    let quant_dir = dir.0.join("UD-Q4_K_XL");
    fs::create_dir_all(&quant_dir).unwrap();
    let model_path = quant_dir.join("model.gguf");
    write_multimodal_qwen4_gguf(&model_path);
    // Place mmproj in the parent directory (real Unsloth layout).
    let mmproj_path = dir.0.join("mmproj-BF16.gguf");
    fs::write(
        &mmproj_path,
        build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false),
    )
    .unwrap();

    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    assert_eq!(
        cfg.rope_parameters["mrope_section"],
        serde_json::json!([1, 1, 0])
    );
    assert_eq!(cfg.rope_parameters["mrope_interleaved"], true);

    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    let vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());

    let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    let tokenizer = multimodal_test_tokenizer(&dir.0);
    let mut inner = Inner {
        decoder,
        tokenizer,
        defaults: Default::default(),
        saved_history: Vec::new(),
        rows: HashMap::new(),
        row_access_seq: 0,
        row_last_used: HashMap::new(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: crate::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(Vec::new()),
        prefill_runs: HashMap::new(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
    };

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let blue_png = encode_solid_png(64, 64, [30, 30, 220]);
    let make_turn1_user = || ChatMessage {
        role: "user".into(),
        content: "describe".into(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: Some(vec![red_png.clone().into()]),
        audio: None,
    };
    let turn_cfg = ChatConfig {
        max_new_tokens: Some(3),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let cancelled = Arc::new(AtomicBool::new(false));

    // Turn 1: image prompt runs QwenVisionEncoder from parent mmproj-BF16.gguf.
    let turn1 = session_start(
        &mut inner,
        vec![make_turn1_user()],
        turn_cfg.clone(),
        &cancelled,
    )
    .unwrap();
    assert!(inner.vision.encoder().is_some());
    assert_eq!(inner.session_media(), MediaCapabilities::IMAGES);
    assert!(inner.session_media_matches_payloads(std::slice::from_ref(&red_png), &[]));
    assert!(!inner.session_media_matches_payloads(std::slice::from_ref(&blue_png), &[]));
    assert!(
        !inner.decoder.positions.is_empty(),
        "image turn must populate 3-axis M-RoPE positions"
    );
    assert!(
        !inner
            .decoder
            .weights
            .lru_holds("visual.merger.linear_fc1.weight")
            && !inner
                .decoder
                .weights
                .protected_holds("visual.merger.linear_fc1.weight"),
        "visual.* tensors must stay out of Store.cache and Store.protected"
    );
    let turn1_history = inner.saved_history.clone();
    let turn1_digests = inner.decoder.media_digests.clone();
    assert!(!turn1_digests.is_empty());
    assert!(turn1_history.contains(&(IMAGE_TOKEN_ID as u32)));

    // Build Turn 2 transcript: [user(image), assistant(turn1 reply), user(text follow-up)].
    let make_turn2_messages = || {
        vec![
            make_turn1_user(),
            ChatMessage {
                role: "assistant".into(),
                content: turn1.text.clone(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "followup".into(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            },
        ]
    };

    // Confirm Turn 2 admission resolves to a live delta continuation on TurnPath::Paged
    // (NOT TurnPath::Multimodal) and reuses Turn 1's expanded image token prefix.
    let admitted = admit_paged_turn(
        &mut inner,
        make_turn2_messages(),
        turn_cfg.clone(),
        TurnKind::Continue,
        false,
    )
    .unwrap();
    assert!(
        admitted.plan.is_delta,
        "Turn 2 with matching ImageCacheDigest must be admitted as a live continuation"
    );
    assert_eq!(
        admitted.plan.path(),
        TurnPath::Paged,
        "Turn 2 text follow-up must route to TurnPath::Paged, not re-run TurnPath::Multimodal"
    );
    assert!(admitted.images.is_empty());
    assert!(admitted.tokens.starts_with(&turn1_history));
    assert!(admitted.tokens.len() > turn1_history.len());

    // Remove mmproj file on disk AND drop vision encoder before Turn 2: if Turn 2
    // attempted to re-encode the image it would fail immediately.
    // Truncate before unlinking so any cached file descriptor inside `Store`
    // also hits EOF when fallback lazy `Vision::load` tries to read weights.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    inner.vision =
        media::Vision::metadata(&serde_json::Value::Null, &inner.decoder.weights, &cfg).unwrap();
    assert!(!inner.vision.available());

    let turn2 = session_continue(&mut inner, make_turn2_messages(), turn_cfg, &cancelled).unwrap();
    assert!(!turn2.raw_text.is_empty() || turn2.num_tokens > 0);
    assert!(inner.saved_history.starts_with(&turn1_history));
    assert!(inner.saved_history.len() > turn1_history.len());
    assert_eq!(inner.decoder.media_digests, turn1_digests);
}

/// Rebuild `bytes` with `clip.vision.image_size` overridden so two valid
/// projectors can be distinguished cleanly after discovery.
fn mmproj_with_image_size(base_bytes: &[u8], image_size: u32) -> Vec<u8> {
    let parsed = crate::utils::gguf::parse_gguf_reader(std::io::Cursor::new(base_bytes)).unwrap();
    let meta: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| {
            if k == "clip.vision.image_size" {
                (k.clone(), GgufMetaValue::Uint32(image_size))
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect();
    let meta_refs: Vec<(&str, GgufMetaValue)> =
        meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = parsed
        .tensors
        .iter()
        .map(|t| {
            let s = (parsed.data_offset + t.offset) as usize;
            let n = t.data_size().unwrap() as usize;
            (
                t.name.as_str(),
                t.dims.as_slice(),
                t.tensor_type,
                &base_bytes[s..s + n],
            )
        })
        .collect();
    build_minimal_gguf(&meta_refs, &tensors)
}

#[test]
fn truncated_bf16_mmproj_is_skipped_in_favor_of_valid_f16() {
    let dir = TestDir::new("truncated-bf16-fallback-f16");
    let model_path = dir.0.join("Qwen3.8-Flash-Next-Q4.gguf");
    fs::copy(fixture().join("bf16/paged/model.gguf"), &model_path).unwrap();

    // Intact header, truncated tensor payload for the higher-priority BF16 candidate.
    let valid_bf16 = build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false);
    let truncated_bf16 = &valid_bf16[..valid_bf16.len() - 64];
    fs::write(dir.0.join("mmproj-BF16.gguf"), truncated_bf16).unwrap();

    // Valid F16 candidate (distinguished by image_size = 512).
    let valid_f16 = mmproj_with_image_size(&valid_bf16, 512);
    fs::write(dir.0.join("mmproj-F16.gguf"), &valid_f16).unwrap();

    // Sanity check: the truncated file's header parses cleanly on its own.
    assert!(parse_gguf(dir.0.join("mmproj-BF16.gguf")).is_ok());

    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 512,
        "truncated BF16 candidate must be skipped so valid F16 wins"
    );
    let mut vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());
    vision.load_for_test(&mut store).unwrap();
    assert!(vision.encoder().is_some());
}

#[test]
fn sole_truncated_mmproj_falls_back_cleanly_to_text_only_and_context_estimate() {
    let dir = TestDir::new("sole-truncated-mmproj");
    let model_path = dir.0.join("Qwen3.8-Flash-Next-Q4.gguf");
    fs::copy(fixture().join("bf16/paged/model.gguf"), &model_path).unwrap();

    let valid_bf16 = build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false);
    let truncated_bf16 = &valid_bf16[..valid_bf16.len() - 64];
    let mmproj_path = dir.0.join("mmproj-BF16.gguf");
    fs::write(&mmproj_path, truncated_bf16).unwrap();
    assert!(parse_gguf(&mmproj_path).is_ok());

    // 1. Store attachment + Vision::metadata degrades cleanly to text-only.
    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert_eq!(
        raw,
        serde_json::Value::Null,
        "sole truncated mmproj must degrade cleanly to text-only Value::Null"
    );
    assert!(!store.tensors.keys().any(|k| k.starts_with("visual.")));
    let vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(
        !vision.available(),
        "supports_images must be false when only a truncated mmproj is present"
    );

    // 2. Load-free context estimation also succeeds cleanly without failing on the truncated mmproj.
    // Use a deterministic fixture working-set budget so low-RAM CI VMs (~3 GiB
    // Metal working set) don't fail the memory-plan floor check before exercising
    // the truncated-mmproj fallback.
    let fixture_live = crate::engine::memory_plan::LiveMemory {
        working_set_bytes: 16 << 30,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let est = load_plan::estimate_context_window_with_live(
        &model_path,
        &Qwen4ExpLoadOptions::default(),
        fixture_live,
    )
    .expect("estimate_context_window_with_live must not fail on a truncated optional mmproj");
    assert!(est.window_tokens > 0);
    if memory::live_memory().is_some_and(|live| live.working_set_bytes >= 8 << 30) {
        let async_est = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(estimate_qwen4_exp_context_window(
                model_path.to_string_lossy().into_owned(),
                None,
            ))
            .expect(
                "estimate_qwen4_exp_context_window must not fail on a truncated optional mmproj",
            );
        if let Some(estimate) = async_est {
            assert!(estimate.window_tokens > 0);
        }
    }
}

#[cfg(unix)]
#[test]
fn symlinked_shard_discovers_mmproj_in_logical_parent_dir() {
    let root = TestDir::new("symlink-logical-parent");
    let external_blobs = root.0.join("external/blobs");
    let published_root = root.0.join("published");
    let published_quant = published_root.join("UD-Q4_K_XL");
    fs::create_dir_all(&external_blobs).unwrap();
    fs::create_dir_all(&published_quant).unwrap();

    // Actual shard lives in an external directory without any mmproj.
    let external_shard = external_blobs.join("model-blob.gguf");
    fs::copy(fixture().join("bf16/paged/model.gguf"), &external_shard).unwrap();

    // Published logical layout: symlinked shard in `published/UD-Q4_K_XL/`
    // and valid `mmproj-BF16.gguf` in the published logical parent `published/`.
    let symlink_shard = published_quant.join("Qwen3.8-Flash-Next-Q4.gguf");
    std::os::unix::fs::symlink(&external_shard, &symlink_shard).unwrap();

    let valid_bf16 = build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false);
    let logical_parent_mmproj = mmproj_with_image_size(&valid_bf16, 256);
    fs::write(
        published_root.join("mmproj-BF16.gguf"),
        &logical_parent_mmproj,
    )
    .unwrap();

    let mut store = weights::Store::open_fixture(&symlink_shard, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &symlink_shard, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 256,
        "symlinked shard must discover mmproj in its logical parent directory"
    );
    let mut vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());
    vision.load_for_test(&mut store).unwrap();
    assert!(vision.encoder().is_some());

    // Sibling-before-parent priority: a canonical sibling in `external/blobs/`
    // beats the logical parent, and a logical sibling in `published/UD-Q4_K_XL/`
    // beats the canonical sibling.
    let canonical_sibling_mmproj = mmproj_with_image_size(&valid_bf16, 384);
    fs::write(
        external_blobs.join("mmproj-F16.gguf"),
        &canonical_sibling_mmproj,
    )
    .unwrap();
    let mut store = weights::Store::open_fixture(&symlink_shard, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &symlink_shard, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 384,
        "canonical sibling must take precedence over logical parent"
    );

    let logical_sibling_mmproj = mmproj_with_image_size(&valid_bf16, 512);
    fs::write(
        published_quant.join("mmproj-F16.gguf"),
        &logical_sibling_mmproj,
    )
    .unwrap();
    let mut store = weights::Store::open_fixture(&symlink_shard, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &symlink_shard, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 512,
        "logical sibling must take precedence over canonical sibling"
    );
}

/// Rebuild a GGUF projector with one named tensor removed so incomplete
/// projector validation can be exercised without corrupting file bounds.
fn mmproj_without_tensor(base_bytes: &[u8], omit_name: &str) -> Vec<u8> {
    let parsed = crate::utils::gguf::parse_gguf_reader(std::io::Cursor::new(base_bytes)).unwrap();
    let meta_refs: Vec<(&str, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = parsed
        .tensors
        .iter()
        .filter(|t| t.name != omit_name)
        .map(|t| {
            let s = (parsed.data_offset + t.offset) as usize;
            let n = t.data_size().unwrap() as usize;
            (
                t.name.as_str(),
                t.dims.as_slice(),
                t.tensor_type,
                &base_bytes[s..s + n],
            )
        })
        .collect();
    assert_eq!(
        tensors.len() + 1,
        parsed.tensors.len(),
        "expected to omit exactly one tensor named '{omit_name}'"
    );
    build_minimal_gguf(&meta_refs, &tensors)
}

/// Rebuild a GGUF projector with one named tensor's GGUF dimensions and payload
/// replaced (staying fully in-bounds) to test shape-mismatch rejection.
fn mmproj_with_tensor_shape(
    base_bytes: &[u8],
    target_name: &str,
    new_dims: &[u64],
    new_data: &[u8],
) -> Vec<u8> {
    let parsed = crate::utils::gguf::parse_gguf_reader(std::io::Cursor::new(base_bytes)).unwrap();
    let meta_refs: Vec<(&str, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let mut replaced = false;
    let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = parsed
        .tensors
        .iter()
        .map(|t| {
            if t.name == target_name {
                replaced = true;
                (t.name.as_str(), new_dims, t.tensor_type, new_data)
            } else {
                let s = (parsed.data_offset + t.offset) as usize;
                let n = t.data_size().unwrap() as usize;
                (
                    t.name.as_str(),
                    t.dims.as_slice(),
                    t.tensor_type,
                    &base_bytes[s..s + n],
                )
            }
        })
        .collect();
    assert!(replaced, "expected to replace tensor '{target_name}'");
    build_minimal_gguf(&meta_refs, &tensors)
}

#[test]
fn incomplete_bf16_mmproj_missing_merger_is_skipped_in_favor_of_complete_f16() {
    let dir = TestDir::new("incomplete-bf16-fallback-f16");
    let model_path = dir.0.join("Qwen3.8-Flash-Next-Q4.gguf");
    fs::copy(fixture().join("bf16/paged/model.gguf"), &model_path).unwrap();

    // Higher-tier BF16 projector: valid header, in-bounds payloads, valid patch
    // embed, valid block 0, but missing `mm.2.weight` (`visual.merger.linear_fc2.weight`).
    let complete_bf16 = build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false);
    let incomplete_bf16 = mmproj_without_tensor(&complete_bf16, "mm.2.weight");
    fs::write(dir.0.join("mmproj-BF16.gguf"), &incomplete_bf16).unwrap();

    // Complete lower-tier F16 projector (distinguished by image_size = 512).
    let complete_f16 = mmproj_with_image_size(&complete_bf16, 512);
    fs::write(dir.0.join("mmproj-F16.gguf"), &complete_f16).unwrap();

    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    assert_eq!(
        raw["vision_config"]["image_size"], 512,
        "incomplete BF16 projector missing mm.2.weight must be skipped so complete F16 wins"
    );
    let mut vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());
    vision.load_for_test(&mut store).unwrap();
    assert!(vision.encoder().is_some());
}

#[test]
fn incomplete_or_mismatched_shape_sole_mmproj_degrades_cleanly_to_text_only() {
    let complete = build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false);
    // Non-square pos_embed: GGUF dims [H=16, num_pos=15] -> MLX shape [15, 16].
    let bad_pos_data = vec![0u8; 15 * 16 * 4];
    // Wrong merger fc2 input dim: GGUF dims [32, 32] -> MLX shape [32, 32] instead of [32, 64].
    let bad_fc2_data = vec![0u8; 32 * 32 * 2];
    let cases: [(&str, Vec<u8>); 4] = [
        (
            "missing-mm2-weight",
            mmproj_without_tensor(&complete, "mm.2.weight"),
        ),
        (
            "missing-blk0-ffn-down",
            mmproj_without_tensor(&complete, "v.blk.0.ffn_down.weight"),
        ),
        (
            "wrong-mm2-shape",
            mmproj_with_tensor_shape(&complete, "mm.2.weight", &[32, 32], &bad_fc2_data),
        ),
        (
            "non-square-pos-embed",
            mmproj_with_tensor_shape(
                &complete,
                "v.position_embd.weight",
                &[16, 15],
                &bad_pos_data,
            ),
        ),
    ];

    for (label, bad_bytes) in cases {
        let dir = TestDir::new(label);
        let model_path = dir.0.join("model.gguf");
        fs::copy(fixture().join("bf16/paged/model.gguf"), &model_path).unwrap();
        fs::write(dir.0.join("mmproj-BF16.gguf"), &bad_bytes).unwrap();

        let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
        let mut cfg = gguf::config(&store).unwrap();
        let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
        assert_eq!(
            raw,
            serde_json::Value::Null,
            "{label}: invalid projector must degrade cleanly to text-only Value::Null"
        );
        assert!(
            !store.tensors.keys().any(|k| k.starts_with("visual.")),
            "{label}: rejected projector must not leave any visual.* tensors"
        );
        let vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
        assert!(
            !vision.available(),
            "{label}: supports_images must stay false"
        );
    }
}

/// Write a multimodal GGUF checkpoint from a source GGUF (either BF16 stock or
/// direct-bank Q5_1 routed experts) by expanding `token_embd.weight` /
/// `output.weight` past `IMAGE_TOKEN_ID` and setting `context_length = 256`
/// plus M-RoPE `dimension_sections = [1, 1, 0, 0]`.
fn write_multimodal_qwen4_gguf_from(src: &Path, dst: &Path) {
    let parsed = parse_gguf(src).unwrap();
    let raw_file = fs::read(src).unwrap();
    let target_vocab = 248_064usize;

    let mut metadata: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| {
            if k == "qwen4exp.context_length" {
                (k.clone(), GgufMetaValue::Uint32(256))
            } else if k == "qwen4exp.ple.layer_multipliers" {
                (
                    k.clone(),
                    GgufMetaValue::ArrayU64(vec![
                        23_703_573_157_769,
                        20_109_073_645_365,
                        8_052_911_324_071,
                    ]),
                )
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect();
    if !metadata
        .iter()
        .any(|(k, _)| k == "qwen4exp.rope.dimension_sections")
    {
        metadata.push((
            "qwen4exp.rope.dimension_sections".into(),
            GgufMetaValue::ArrayI32(vec![1, 1, 0, 0]),
        ));
    }

    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let len = t.data_size().unwrap() as usize;
        let slice = &raw_file[start..start + len];
        if t.name == "token_embd.weight" || t.name == "output.weight" {
            let width = t.dims[0] as usize;
            let row_bytes = width * t.tensor_type.type_size();
            let mut expanded = vec![0u8; target_vocab * row_bytes];
            expanded[..slice.len()].copy_from_slice(slice);
            owned_tensors.push((
                t.name.clone(),
                vec![t.dims[0], target_vocab as u64],
                t.tensor_type,
                expanded,
            ));
        } else {
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                slice.to_vec(),
            ));
        }
    }
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
        .iter()
        .map(|(n, d, ty, data)| (n.as_str(), d.as_slice(), *ty, data.as_slice()))
        .collect();
    fs::write(dst, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();
}

fn build_multimodal_inner(name: &str, direct: bool) -> (TestDir, PathBuf, config::Config, Inner) {
    let dir = TestDir::new(name);
    let model_path = dir.0.join("model.gguf");
    if direct {
        let base = dir.0.join("base-direct.gguf");
        let _ = super::write_direct_gguf_fixture(&base);
        write_multimodal_qwen4_gguf_from(&base, &model_path);
    } else {
        write_multimodal_qwen4_gguf(&model_path);
    }
    let mmproj_path = dir.0.join("mmproj-BF16.gguf");
    fs::write(
        &mmproj_path,
        build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false),
    )
    .unwrap();

    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    let vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());

    let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    if direct {
        super::go_live(&mut decoder, 0);
        assert!(decoder.weights.plan.direct);
        let probe = MxArray::from_uint32(&[0], &[1]).unwrap();
        for layer in 0..decoder.config.num_hidden_layers {
            decoder
                .weights
                .device_expert_slots(layer, &probe)
                .unwrap()
                .expect("direct layer banks filled");
        }
        decoder.weights.start_direct_fill().unwrap();
        decoder.weights.publish_live();
    }
    let tokenizer = multimodal_test_tokenizer(&dir.0);
    // Assistant opening `<|im_start|> assistant` matches `multimodal_test_tokenizer`.
    let open = vec![0u32, 4u32];
    let inner = Inner {
        decoder,
        tokenizer,
        defaults: Default::default(),
        saved_history: Vec::new(),
        rows: HashMap::new(),
        row_access_seq: 0,
        row_last_used: HashMap::new(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: crate::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(open),
        prefill_runs: HashMap::new(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
    };
    (dir, mmproj_path, cfg, inner)
}

struct MultimodalDriver {
    state: crate::engine::hybrid_scheduler::HybridSchedulerState<Inner>,
    sender: tokio::sync::mpsc::UnboundedSender<ModelCommand>,
    receiver: tokio::sync::mpsc::UnboundedReceiver<ModelCommand>,
}

impl MultimodalDriver {
    fn new(inner: Inner) -> Self {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        Self {
            state: crate::engine::hybrid_scheduler::HybridSchedulerState::new(inner).unwrap(),
            sender,
            receiver,
        }
    }

    fn drive_chat(
        &mut self,
        mut rx: tokio::sync::oneshot::Receiver<Result<crate::engine::types::ChatResult>>,
    ) -> Result<crate::engine::types::ChatResult> {
        for _ in 0..4096 {
            if let Ok(result) = rx.try_recv() {
                return result;
            }
            assert!(matches!(
                self.state.drive(&mut self.receiver),
                crate::model_thread::LoopControl::Continue
            ));
        }
        panic!("multimodal scheduler turn did not finish");
    }

    fn session_start(
        &mut self,
        owner: &str,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> Result<crate::engine::types::ChatResult> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        let cmd = crate::engine::cmd::ChatCmd::SessionStart {
            messages,
            config: ChatConfig {
                cache_owner_id: Some(owner.to_string()),
                ..config
            },
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        self.sender.send(ModelCommand::from_chat(cmd)).unwrap();
        self.drive_chat(rx)
    }

    fn session_continue(
        &mut self,
        owner: &str,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> Result<crate::engine::types::ChatResult> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        let cmd = crate::engine::cmd::ChatCmd::SessionContinue {
            messages,
            config: ChatConfig {
                cache_owner_id: Some(owner.to_string()),
                ..config
            },
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        self.sender.send(ModelCommand::from_chat(cmd)).unwrap();
        self.drive_chat(rx)
    }

    fn release_owner(&mut self, owner: &str) {
        let (reply, mut rx) = tokio::sync::oneshot::channel();
        let cmd = crate::engine::cmd::ChatCmd::ReleaseCacheOwner {
            owner_id: owner.to_string(),
            reply,
        };
        self.sender.send(ModelCommand::from_chat(cmd)).unwrap();
        for _ in 0..64 {
            if rx.try_recv().is_ok() {
                return;
            }
            assert!(matches!(
                self.state.drive(&mut self.receiver),
                crate::model_thread::LoopControl::Continue
            ));
        }
        panic!("release_owner did not finish");
    }
}

fn long_user_prompt_text() -> String {
    // 36 known tokens after the 64-token image so total prompt > 96 tokens
    // and the replay boundary at row 96 lies strictly past the image run.
    (8..44u32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn image_user_message(png: &[u8], text: String) -> ChatMessage {
    ChatMessage {
        role: "user".into(),
        content: text,
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: Some(vec![png.to_vec().into()]),
        audio: None,
    }
}

fn text_message(role: &str, content: String) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content,
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

/// `/v1/messages` style fresh `cacheOwnerId` + `release_owner` every turn:
/// Turn 2 hits Turn 1's image-keyed prefix state (`cached_tokens >= 96`),
/// skips `Vision::load` and `QwenVisionEncoder::forward` even after `mmproj`
/// and the vision encoder + vision cache are dropped, and produces exact
/// greedy output matching a cold Turn 2.
#[test]
fn image_prefix_cache_hits_across_fresh_owners_skips_vit_and_matches_cold_turn2() {
    let _host = memory::scoped_fixture_host();
    let (_dir, mmproj_path, _cfg, inner) =
        build_multimodal_inner("image-prefix-fresh-owner", false);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let turn_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // Place the image in Turn 1's first user message followed by >= 32 tokens
    // of conversation text so `last_image_end < 96 < prompt_len`: Turn 1
    // publishes a prefill replay point at row 96 strictly past the image.
    let make_turn1_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let turn1 = driver
        .session_start("req-1", make_turn1_msgs(), turn_cfg.clone())
        .unwrap();
    assert_eq!(turn1.cached_tokens, 0);
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    assert!(
        driver.state.inner.prefix_states.counters.published >= 1,
        "Turn 1 image prompt must publish an image-keyed prefix state"
    );

    // Simulate `/v1/messages` `disposeSession` releasing the live owner.
    driver.release_owner("req-1");

    // Delete `mmproj` AND drop the loaded vision encoder + vision cache while
    // keeping `vision.available() == true`: if Turn 2 tried to reload `mmproj`
    // or run `QwenVisionEncoder::forward`, it would fail immediately.
    // Truncate before unlinking so any cached file descriptor inside `Store`
    // also hits EOF when fallback lazy `Vision::load` tries to read weights.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", turn1.text.clone()),
            text_message("user", "followup t15 t16".into()),
        ]
    };
    let turn2_warm = driver
        .session_start("req-2", make_turn2_msgs(), turn_cfg.clone())
        .unwrap();
    assert!(
        turn2_warm.cached_tokens >= 96,
        "fresh-owner Turn 2 must reuse Turn 1's image prefix state (got cached_tokens={})",
        turn2_warm.cached_tokens
    );
    assert!(
        driver.state.inner.vision.encoder().is_none(),
        "Turn 2 must not reload the vision encoder when all images are inside the cached prefix"
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);

    // Compare against a completely cold Turn 2 on a fresh model.
    let (_cold_dir, _, _, cold_inner) = build_multimodal_inner("image-prefix-cold-turn2", false);
    let mut cold_driver = MultimodalDriver::new(cold_inner);
    let turn2_cold = cold_driver
        .session_start("cold-req", make_turn2_msgs(), turn_cfg)
        .unwrap();
    assert_eq!(turn2_cold.cached_tokens, 0);
    assert_eq!(
        turn2_warm.text, turn2_cold.text,
        "warm image prefix-resumed Turn 2 must match cold Turn 2 greedy output"
    );
    assert_eq!(turn2_warm.raw_text, turn2_cold.raw_text);
}

/// Decode rows must NEVER publish image prefix states (matching text turns'
/// cold-prefill-only invariant): when Turn 1's image spans across row 64 and
/// decode crosses block boundary 96, only the cold prefill replay at row 64 is
/// published. Turn 2 resumes from row 64, cold-prefills past the image and
/// publishes row 96, and Turn 3 (fresh owner, with `mmproj` removed) hits
/// `cached_tokens >= 96` and skips ViT completely with exact cold parity.
#[test]
fn image_decode_rows_do_not_publish_prefix_state_and_cold_turn2_enables_vit_skip() {
    let _host = memory::scoped_fixture_host();
    let (_dir, mmproj_path, _cfg, inner) = build_multimodal_inner("image-no-decode-publish", false);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    // 22 text tokens + 64 image tokens + 5 template tokens = 91 prompt tokens
    // (`last_image_end = 88 < 96`, prefill replay point = 64 < 88). Generating
    // 8 reply tokens crosses block boundary 96 during decode.
    let prompt_text = (8..30u32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let turn1 = driver
        .session_start(
            "req-1",
            vec![image_user_message(&red_png, prompt_text.clone())],
            ChatConfig {
                max_new_tokens: Some(8),
                temperature: Some(0.0),
                reuse_cache: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    let depths: Vec<usize> = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .map(|e| e.depth())
        .collect();
    assert!(
        depths.contains(&64) && !depths.contains(&96),
        "Turn 1 decode must not publish decode-row depth 96; only prefill depth 64 should exist (depths={depths:?})"
    );
    assert_eq!(turn1.cached_tokens, 0);
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("req-1");

    // Turn 2 with a fresh owner resumes at Turn 1's cold prefill point (64),
    // cold-prefills the remaining image tail + Turn 1's reply + Turn 2's
    // prompt, and publishes the cold prefill replay point at >= 96.
    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, prompt_text.clone()),
            text_message("assistant", turn1.text.clone()),
            text_message("user", "followup t10 t11".into()),
        ]
    };
    let turn_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let turn2 = driver
        .session_start("req-2", make_turn2_msgs(), turn_cfg.clone())
        .unwrap();
    assert_eq!(
        turn2.cached_tokens, 64,
        "Turn 2 must resume at Turn 1's prefill replay point 64"
    );
    let depths_after_t2: Vec<usize> = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .map(|e| e.depth())
        .collect();
    assert!(
        depths_after_t2.iter().any(|&d| d >= 96),
        "Turn 2 cold prefill must publish a prefix state at >= 96 (depths={depths_after_t2:?})"
    );
    driver.release_owner("req-2");

    // Verify Turn 2 matches a completely cold run.
    let (_cold2_dir, _, _, cold2_inner) = build_multimodal_inner("image-no-decode-cold-t2", false);
    let mut cold2_driver = MultimodalDriver::new(cold2_inner);
    let cold_turn2 = cold2_driver
        .session_start("cold-2", make_turn2_msgs(), turn_cfg.clone())
        .unwrap();
    assert_eq!(turn2.text, cold_turn2.text);
    assert_eq!(turn2.raw_text, cold_turn2.raw_text);

    // Delete `mmproj` and drop vision encoder/cache before Turn 3: Turn 3 hits
    // Turn 2's cold prefill replay point (>= 96 >= last_image_end) and skips
    // ViT completely with exact cold parity.
    // Truncate before unlinking so any cached file descriptor inside `Store`
    // also hits EOF when fallback lazy `Vision::load` tries to read weights.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());
    let calls_before_t3 = driver.state.inner.vision.encoder_forward_calls();

    let make_turn3_msgs = || {
        vec![
            image_user_message(&red_png, prompt_text.clone()),
            text_message("assistant", turn1.text.clone()),
            text_message("user", "followup t10 t11".into()),
            text_message("assistant", turn2.text.clone()),
            text_message("user", "followup t12 t13".into()),
        ]
    };
    let turn3 = driver
        .session_start("req-3", make_turn3_msgs(), turn_cfg.clone())
        .unwrap();
    assert!(
        turn3.cached_tokens >= 96,
        "Turn 3 must hit Turn 2's cold prefill replay point >= 96 (got {})",
        turn3.cached_tokens
    );
    assert!(
        driver.state.inner.vision.encoder().is_none(),
        "Turn 3 must skip Vision::load completely"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        calls_before_t3
    );

    let (_cold3_dir, _, _, cold3_inner) = build_multimodal_inner("image-no-decode-cold-t3", false);
    let mut cold3_driver = MultimodalDriver::new(cold3_inner);
    let cold_turn3 = cold3_driver
        .session_start("cold-3", make_turn3_msgs(), turn_cfg)
        .unwrap();
    assert_eq!(turn3.text, cold_turn3.text);
    assert_eq!(turn3.raw_text, cold_turn3.raw_text);
}

/// An interleaved text subagent turn between image Turn 1 and image Turn 2
/// must not evict or collide with Turn 1's image-keyed prefix state.
#[test]
fn image_prefix_cache_survives_interleaved_text_subagent_turn() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, _cfg, inner) = build_multimodal_inner("image-prefix-subagent", false);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let turn_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    let turn1 = driver
        .session_start(
            "main-1",
            vec![image_user_message(&red_png, long_user_prompt_text())],
            turn_cfg.clone(),
        )
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("main-1");

    // Interleaved text-only subagent turn with fresh owner.
    let subagent = driver
        .session_start(
            "subagent-1",
            vec![text_message("user", long_user_prompt_text())],
            turn_cfg.clone(),
        )
        .unwrap();
    assert_eq!(subagent.cached_tokens, 0);
    driver.release_owner("subagent-1");

    // Turn 2 on a fresh main owner still hits Turn 1's image prefix state and
    // skips `QwenVisionEncoder::forward`.
    let turn2 = driver
        .session_start(
            "main-2",
            vec![
                image_user_message(&red_png, long_user_prompt_text()),
                text_message("assistant", turn1.text.clone()),
                text_message("user", "followup t15 t16".into()),
            ],
            turn_cfg,
        )
        .unwrap();
    assert!(
        turn2.cached_tokens >= 96,
        "Turn 2 after interleaved subagent must still hit cached image prefix (got {})",
        turn2.cached_tokens
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        1,
        "Turn 2 must skip ViT completely after interleaved subagent"
    );
}

/// Different image bytes with identical dimensions and identical expanded
/// token IDs must NEVER hit Turn 1's cached image state (cross-image
/// isolation).
#[test]
fn different_image_bytes_with_identical_tokens_does_not_hit_cached_image_state() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, _cfg, inner) = build_multimodal_inner("image-prefix-isolation", false);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let blue_png = encode_solid_png(64, 64, [30, 30, 220]);
    let turn_cfg = ChatConfig {
        max_new_tokens: Some(3),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    let turn1 = driver
        .session_start(
            "owner-red",
            vec![image_user_message(&red_png, long_user_prompt_text())],
            turn_cfg.clone(),
        )
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("owner-red");

    let turn2 = driver
        .session_start(
            "owner-blue",
            vec![
                image_user_message(&blue_png, long_user_prompt_text()),
                text_message("assistant", turn1.text),
                text_message("user", "followup".into()),
            ],
            turn_cfg,
        )
        .unwrap();
    assert_eq!(
        turn2.cached_tokens, 0,
        "different image payload must never reuse cached prefix state"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        2,
        "different image payload must run ViT"
    );
}

fn multimodal_draft(cfg: &config::Config) -> Arc<crate::models::qwen3_5::dflash2::DFlash2Model> {
    let target = crate::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: cfg.vocab_size as i32,
        hidden_size: cfg.hidden_size as i32,
        num_layers: cfg.num_hidden_layers as i32,
        num_heads: cfg.num_attention_heads as i32,
        num_kv_heads: cfg.num_key_value_heads as i32,
        intermediate_size: 64,
        rms_norm_eps: cfg.rms_norm_eps,
        head_dim: cfg.head_dim as i32,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings: 256,
        pad_token_id: 0,
        eos_token_id: 2,
        bos_token_id: 1,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    unsafe { mlx_sys::mlx_seed(0x5EED_0E5A) };
    Arc::new(
        crate::models::qwen3_5::dflash2::tiny_dflash2_model_with_block(
            &target,
            crate::models::qwen3_5::dflash2::DFLASH2_DRAFT_PROPOSALS,
        )
        .unwrap(),
    )
}

/// Multimodal image turns with an attached DFlash2 draft model run DFlash2
/// speculative decoding (`mtp_cycles > 0`) on BOTH cold Turn 1 and
/// prefix-resumed Turn 2, matching greedy autoregressive output exactly.
#[test]
fn multimodal_image_turn_runs_dflash2_speculative_decode_and_matches_greedy_ar() {
    let _host = memory::scoped_fixture_host();
    let (_spec_dir, _, cfg, mut spec_inner) = build_multimodal_inner("image-dflash2-spec", true);
    spec_inner.set_draft(Some(multimodal_draft(&cfg))).unwrap();
    let plan = spec_inner.execution_plan();
    let spec_plan = plan
        .speculative
        .expect("draft-attached inner must publish a speculative execution plan");
    assert_eq!(spec_plan.supported_input_media, MediaCapabilities::IMAGES);
    assert_eq!(spec_plan.supported_context_media, MediaCapabilities::IMAGES);

    let mut spec_driver = MultimodalDriver::new(spec_inner);
    let (_ar_dir, _, _, ar_inner) = build_multimodal_inner("image-dflash2-ar", true);
    let mut ar_driver = MultimodalDriver::new(ar_inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let spec_cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        report_performance: Some(true),
        ..Default::default()
    };
    let ar_cfg = ChatConfig {
        enable_mtp: Some(false),
        ..spec_cfg.clone()
    };

    // Turn 1 (cold image prompt with >= 32 tokens after image so row 96 is
    // strictly past `last_image_end`): DFlash2 runs speculative cycles and
    // matches greedy AR.
    let make_turn1_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let spec_t1 = spec_driver
        .session_start("spec-1", make_turn1_msgs(), spec_cfg.clone())
        .unwrap();
    let ar_t1 = ar_driver
        .session_start("ar-1", make_turn1_msgs(), ar_cfg.clone())
        .unwrap();
    let perf_t1 = spec_t1
        .performance
        .as_ref()
        .expect("report_performance must populate metrics");
    assert!(
        perf_t1.mtp_cycles.unwrap_or(0) > 0,
        "Turn 1 image turn with DFlash2 must execute speculative cycles (got {:?})",
        perf_t1.mtp_cycles
    );
    assert_eq!(
        spec_t1.text, ar_t1.text,
        "Turn 1 DFlash2 image output must match greedy AR"
    );
    assert_eq!(spec_t1.raw_text, ar_t1.raw_text);

    // Release owners, drop vision encoder + cache, and run Turn 2 with fresh
    // owners: DFlash2 resumes from image prefix cache, skips Vision::load/ViT
    // completely, runs speculative cycles, and matches AR.
    spec_driver.release_owner("spec-1");
    ar_driver.release_owner("ar-1");
    spec_driver
        .state
        .inner
        .vision
        .drop_encoder_and_cache_for_test();
    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", spec_t1.text.clone()),
            text_message("user", "followup t15 t16".into()),
        ]
    };
    let spec_t2 = spec_driver
        .session_start("spec-2", make_turn2_msgs(), spec_cfg)
        .unwrap();
    let ar_t2 = ar_driver
        .session_start("ar-2", make_turn2_msgs(), ar_cfg)
        .unwrap();
    assert!(
        spec_t2.cached_tokens >= 96,
        "Turn 2 DFlash2 image turn must reuse Turn 1's cached prefix (got {})",
        spec_t2.cached_tokens
    );
    assert!(
        spec_driver.state.inner.vision.encoder().is_none(),
        "Turn 2 DFlash2 image turn must not reload vision encoder"
    );
    assert_eq!(
        spec_driver.state.inner.vision.encoder_forward_calls(),
        1,
        "Turn 2 DFlash2 image turn must skip ViT"
    );
    let perf_t2 = spec_t2
        .performance
        .as_ref()
        .expect("Turn 2 report_performance must populate metrics");
    assert!(
        perf_t2.mtp_cycles.unwrap_or(0) > 0,
        "Turn 2 prefix-resumed image turn with DFlash2 must execute speculative cycles (got {:?})",
        perf_t2.mtp_cycles
    );
    assert_eq!(
        spec_t2.text, ar_t2.text,
        "Turn 2 DFlash2 image output must match greedy AR"
    );
    assert_eq!(spec_t2.raw_text, ar_t2.raw_text);
}

/// When 4 idle parked owners occupy all `LANES` slots, an incoming exclusive
/// image turn evicts the LRU idle owner cleanly instead of erroring with
/// `"Qwen4 exclusive owner capacity reached"`.
#[test]
fn exclusive_image_turn_evicts_idle_parked_owner_when_four_owners_parked() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, _cfg, inner) = build_multimodal_inner("image-evict-parked", false);
    let mut driver = MultimodalDriver::new(inner);

    let text_cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    for i in 1..=4 {
        let _ = driver
            .session_start(
                &format!("parked-{i}"),
                vec![text_message("user", format!("describe t{}", 10 + i))],
                text_cfg.clone(),
            )
            .unwrap();
    }
    assert_eq!(driver.state.inner.rows.len(), 4);

    // 5th owner is an exclusive image turn: must succeed by evicting an idle
    // parked row rather than returning an exclusive owner capacity error.
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let img_turn = driver
        .session_start(
            "image-5",
            vec![image_user_message(&red_png, "describe t20 t21".into())],
            text_cfg,
        )
        .expect("5th exclusive image turn must evict an idle parked owner instead of erroring");
    assert!(img_turn.num_tokens > 0);
    assert!(
        driver.state.inner.rows.len() + usize::from(driver.state.inner.active_seq.is_some())
            <= super::LANES
    );
}

/// Build a multimodal GGUF checkpoint widened to `head_dim = 128` so an actual
/// Int8 paged KV pool serves full-attention layers alongside `mmproj-BF16.gguf`.
fn write_int8_multimodal_qwen4_gguf(dst: &Path) {
    let src = fixture().join("bf16/paged/model.gguf");
    let parsed = parse_gguf(&src).unwrap();
    let raw_file = fs::read(&src).unwrap();
    let target_vocab = 248_064usize;
    let wide_hd = 128usize;

    let meta_map: HashMap<&str, &GgufMetaValue> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let h = meta_map["qwen4exp.embedding_length"].as_u64().unwrap() as usize;
    let nh = meta_map["qwen4exp.attention.head_count"].as_u64().unwrap() as usize;
    let kh = meta_map["qwen4exp.attention.head_count_kv"]
        .as_u64()
        .unwrap() as usize;

    let mut metadata: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| {
            if k == "qwen4exp.context_length" {
                (k.clone(), GgufMetaValue::Uint32(256))
            } else if k == "qwen4exp.attention.key_length" || k == "qwen4exp.attention.value_length"
            {
                (k.clone(), GgufMetaValue::Uint32(wide_hd as u32))
            } else if k == "qwen4exp.ple.layer_multipliers" {
                (
                    k.clone(),
                    GgufMetaValue::ArrayU64(vec![
                        23_703_573_157_769,
                        20_109_073_645_365,
                        8_052_911_324_071,
                    ]),
                )
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect();
    metadata.push((
        "qwen4exp.rope.dimension_sections".into(),
        GgufMetaValue::ArrayI32(vec![1, 1, 0, 0]),
    ));

    let fill_tensor = |name: &str, count: usize, scale: f32, ty: GgufTensorType| -> Vec<u8> {
        let seed = name
            .bytes()
            .fold(7u64, |a, b| a.wrapping_mul(31).wrapping_add(b.into()));
        (0..count as u64)
            .flat_map(|i| {
                let x = (i.wrapping_add(seed)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                let val = if scale == 0.0 {
                    1.0
                } else {
                    ((x % 2001) as f32 / 1000.0 - 1.0) * scale
                };
                match ty {
                    GgufTensorType::F32 => val.to_le_bytes().to_vec(),
                    GgufTensorType::BF16 => {
                        half::bf16::from_f32(val).to_bits().to_le_bytes().to_vec()
                    }
                    other => panic!("unexpected tensor type {other:?} for {name}"),
                }
            })
            .collect()
    };

    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let len = t.data_size().unwrap() as usize;
        let slice = &raw_file[start..start + len];
        if t.name == "token_embd.weight" || t.name == "output.weight" {
            let width = t.dims[0] as usize;
            let row_bytes = width * t.tensor_type.type_size();
            let mut expanded = vec![0u8; target_vocab * row_bytes];
            expanded[..slice.len()].copy_from_slice(slice);
            owned_tensors.push((
                t.name.clone(),
                vec![t.dims[0], target_vocab as u64],
                t.tensor_type,
                expanded,
            ));
        } else if t.name.ends_with(".attn_q.weight") {
            let dims = vec![h as u64, (nh * 2 * wide_hd) as u64];
            let payload = fill_tensor(&t.name, h * nh * 2 * wide_hd, 0.25, t.tensor_type);
            owned_tensors.push((t.name.clone(), dims, t.tensor_type, payload));
        } else if t.name.ends_with(".attn_k.weight") || t.name.ends_with(".attn_v.weight") {
            let dims = vec![h as u64, (kh * wide_hd) as u64];
            let payload = fill_tensor(&t.name, h * kh * wide_hd, 0.25, t.tensor_type);
            owned_tensors.push((t.name.clone(), dims, t.tensor_type, payload));
        } else if t.name.ends_with(".attn_output.weight") {
            let dims = vec![(nh * wide_hd) as u64, h as u64];
            let payload = fill_tensor(&t.name, nh * wide_hd * h, 0.0625, t.tensor_type);
            owned_tensors.push((t.name.clone(), dims, t.tensor_type, payload));
        } else if t.name.ends_with(".attn_q_norm.weight") || t.name.ends_with(".attn_k_norm.weight")
        {
            let dims = vec![wide_hd as u64];
            let payload = fill_tensor(&t.name, wide_hd, 0.0, t.tensor_type);
            owned_tensors.push((t.name.clone(), dims, t.tensor_type, payload));
        } else {
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                slice.to_vec(),
            ));
        }
    }

    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
        .iter()
        .map(|(n, d, ty, data)| (n.as_str(), d.as_slice(), *ty, data.as_slice()))
        .collect();
    fs::write(dst, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();
}

/// Rebuild a GGUF projector with identical metadata, tensor shapes, and file
/// size, perturbing BF16 `mm.2.weight` entries so two same-geometry projectors
/// produce distinct visual embeddings and distinct vision identities.
fn mmproj_with_perturbed_merger(base_bytes: &[u8]) -> Vec<u8> {
    let parsed = crate::utils::gguf::parse_gguf_reader(std::io::Cursor::new(base_bytes)).unwrap();
    let meta_refs: Vec<(&str, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let mut perturbed = Vec::new();
    let mut found = false;
    for t in &parsed.tensors {
        let s = (parsed.data_offset + t.offset) as usize;
        let n = t.data_size().unwrap() as usize;
        if t.name == "mm.2.weight" {
            found = true;
            assert_eq!(t.tensor_type, GgufTensorType::BF16);
            perturbed = base_bytes[s..s + n]
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|pair| {
                    let bits = u16::from_le_bytes(*pair);
                    let val = half::bf16::from_bits(bits).to_f32() + 0.25;
                    half::bf16::from_f32(val).to_bits().to_le_bytes()
                })
                .collect();
        }
    }
    assert!(found, "expected mm.2.weight in fixture mmproj");
    let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = parsed
        .tensors
        .iter()
        .map(|t| {
            let s = (parsed.data_offset + t.offset) as usize;
            let n = t.data_size().unwrap() as usize;
            let data = if t.name == "mm.2.weight" {
                perturbed.as_slice()
            } else {
                &base_bytes[s..s + n]
            };
            (t.name.as_str(), t.dims.as_slice(), t.tensor_type, data)
        })
        .collect();
    build_minimal_gguf(&meta_refs, &tensors)
}

fn open_int8_multimodal_inner_at(dir: &Path, grid: usize) -> Inner {
    let model_path = dir.join("model.gguf");
    let mut store = weights::Store::open_fixture(&model_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    cfg.kv_format = crate::transformer::KvFormat::Int8;
    let raw = load_plan::attach_auxiliary(&mut store, &mut cfg, &model_path, None).unwrap();
    let vision = media::Vision::metadata(&raw, &store, &cfg).unwrap();
    assert!(vision.available());

    let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    decoder.prefill_window_pin = Some(grid);
    decoder.refresh_prefill_window();
    let tokenizer = multimodal_test_tokenizer(dir);
    let open = vec![0u32, 4u32];
    Inner {
        decoder,
        tokenizer,
        defaults: Default::default(),
        saved_history: Vec::new(),
        rows: HashMap::new(),
        row_access_seq: 0,
        row_last_used: HashMap::new(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: crate::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(open),
        prefill_runs: HashMap::new(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
    }
}

fn build_int8_multimodal_inner(name: &str, grid: usize) -> (TestDir, PathBuf, Inner) {
    let dir = TestDir::new(name);
    let model_path = dir.0.join("model.gguf");
    write_int8_multimodal_qwen4_gguf(&model_path);
    let mmproj_path = dir.0.join("mmproj-BF16.gguf");
    fs::write(
        &mmproj_path,
        build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false),
    )
    .unwrap();
    let inner = open_int8_multimodal_inner_at(&dir.0, grid);
    (dir, mmproj_path, inner)
}

/// Helper to prime + prefill a multimodal chat turn directly and return
/// `(cached_tokens, prefill_logits_f32)` for bit-exact int8 KV parity checks.
fn prefill_multimodal_logits(
    inner: &mut Inner,
    seq: u32,
    messages: Vec<ChatMessage>,
    reuse: bool,
) -> (usize, Vec<f32>) {
    use crate::engine::backend::{PagedBackend, PagedPrefix};
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
    use crate::engine::session::{TurnKind, admit_paged_turn};
    use crate::vision::qwen::prompt::{IMAGE_TOKEN_ID, get_rope_index, inject_image_placeholders};

    inner.activate_paged_seq(seq).unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(1),
        temperature: Some(0.0),
        reuse_cache: Some(reuse),
        ..Default::default()
    };
    let admitted = admit_paged_turn(inner, messages, cfg, TurnKind::Start, false).unwrap();
    let processor = media::image_processor();
    let refs: Vec<_> = admitted.images.iter().map(Vec::as_slice).collect();
    let digests = crate::engine::cache::compute_image_cache_keys(&admitted.images).1;
    let (grids_thw, counts) = processor.plan_grids_and_token_counts(&refs, 2).unwrap();
    let tokens = inject_image_placeholders(&admitted.tokens, &counts).unwrap();
    let mut image_runs = Vec::new();
    let mut pos = 0usize;
    for &count in &counts {
        while tokens[pos] != IMAGE_TOKEN_ID as u32 {
            pos += 1;
        }
        image_runs.push((pos, pos + count));
        pos += count;
    }
    let last_image_end = image_runs.last().map_or(0, |&(_, end)| end);
    let image_token_positions = crate::engine::cache::map_expanded_image_token_positions(
        &tokens,
        IMAGE_TOKEN_ID as u32,
        &counts,
        &digests,
    )
    .unwrap();
    let grid_flat: Vec<i32> = grids_thw.iter().flat_map(|g| g.iter().copied()).collect();
    let grid_arr = MxArray::from_int32(&grid_flat, &[grids_thw.len() as i64, 3]).unwrap();
    let ids = MxArray::from_uint32(&tokens, &[1, tokens.len() as i64]).unwrap();
    let (positions_arr, delta) = get_rope_index(&ids, Some(&grid_arr), 2, IMAGE_TOKEN_ID).unwrap();
    let positions_flat = positions_arr.to_int32().unwrap();
    let positions: Vec<[i64; 3]> = (0..tokens.len())
        .map(|i| {
            [
                positions_flat[i] as i64,
                positions_flat[tokens.len() + i] as i64,
                positions_flat[2 * tokens.len() + i] as i64,
            ]
        })
        .collect();
    inner.media_prefill = Some(media::Prepared {
        raw_images: admitted.images,
        grids_thw,
        counts,
        suffix_embeddings: None,
        positions,
        delta,
        digests,
        image_runs,
        image_token_positions,
        last_image_end,
    });
    let prefix = inner
        .prime_prefix_state(&tokens, reuse, 32, &[], 0)
        .unwrap();
    let cached = prefix.effective_cached_prefix_len();
    let logits = inner
        .paged_prefill(
            &tokens[cached..],
            &prefix,
            crate::stream::Stream::default(crate::stream::DeviceType::Gpu),
        )
        .unwrap();
    let out = super::f32s(&logits);
    inner.media_prefill = None;
    (cached, out)
}

/// Finding 1 regression: on an actual Int8 paged KV pool with multi-pass
/// prefill (`grid = 64`):
/// 1. Warm Turn 2 (longer prompt sharing Turn 1's prefix passes `[0, 64), [64, 96)`)
///    hits row 96, skips ViT completely, and matches a completely cold Turn 2's
///    prefill logits AND greedy step logits bit-for-bit.
/// 2. Decode rows crossing a block boundary never publish a prefix state.
/// 3. A prompt with incompatible pass cuts inside `[0, 96)` (`[32, 96)` instead
///    of `[64, 96)`) refuses to pair with Turn 1's cached KV/recurrent state
///    and still matches cold logits bit-for-bit.
#[test]
fn int8_kv_image_prefix_warm_vs_cold_logits_parity_and_pass_cut_isolation() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let (_warm_dir, mmproj_path, mut warm) = build_int8_multimodal_inner("int8-img-warm", 64);
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);

    // Turn 1: image at [3..67] (`last_image_end = 67`), followed by text past
    // row 96 so `cuts = [64, 96]`, `ends = [64, 96, 115]`, replay = 96 >= 67.
    let make_turn1_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let (cached1, logits1) = prefill_multimodal_logits(&mut warm, 1, make_turn1_msgs(), true);
    assert_eq!(cached1, 0);
    assert_eq!(warm.vision.encoder_forward_calls(), 1);
    // Advance 20 decode tokens so `history.len()` crosses block boundary 128
    // during decode, then finalize: decode rows MUST NOT publish depth 128.
    let mut last_tok = logits1
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    for _ in 0..20 {
        let step = super::f32s(&warm.decoder.step(last_tok).unwrap());
        last_tok = step
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
    }
    assert!(warm.decoder.history.len() >= 128);
    warm.finalize_paged_turn(true, 0);
    let depths: Vec<usize> = warm
        .prefix_states
        .store
        .entries()
        .map(|e| e.depth())
        .collect();
    assert_eq!(
        depths,
        vec![96],
        "only prefill replay row 96 may be published; decode rows must not publish (depths={depths:?})"
    );

    // Release seq 1 and remove mmproj + drop encoder/cache before Turn 2.
    warm.decoder
        .paged
        .as_mut()
        .unwrap()
        .release_request_for(1)
        .unwrap();
    warm.release_scheduled_recurrent_for(1);
    // Truncate before unlinking so any cached file descriptor inside `Store`
    // also hits EOF when fallback lazy `Vision::load` tries to read weights.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    warm.vision.drop_encoder_and_cache_for_test();

    // Turn 2: fresh seq 2, longer prompt (~150 tokens) with same prefix passes
    // `[0, 64), [64, 96)` -> hits row 96 >= last_image_end (67), skips ViT,
    // and matches cold logits bit-for-bit!
    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", "t13 t14 t15 t16 t17".into()),
            text_message(
                "user",
                "followup t20 t21 t22 t23 t24 t25 t26 t27 t28 t29 t30 t31 t32".into(),
            ),
        ]
    };
    let (cached2, warm_logits2) = prefill_multimodal_logits(&mut warm, 2, make_turn2_msgs(), true);
    assert_eq!(cached2, 96, "int8 Turn 2 must hit Turn 1's replay row 96");
    assert!(warm.vision.encoder().is_none(), "Turn 2 must not load ViT");
    assert_eq!(warm.vision.encoder_forward_calls(), 1);
    let warm_step_tok = warm_logits2
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let warm_decode_logits = super::f32s(&warm.decoder.step(warm_step_tok).unwrap());

    let (_cold_dir, _, mut cold) = build_int8_multimodal_inner("int8-img-cold", 64);
    let (cold_cached2, cold_logits2) =
        prefill_multimodal_logits(&mut cold, 1, make_turn2_msgs(), true);
    assert_eq!(cold_cached2, 0);
    let cold_decode_logits = super::f32s(&cold.decoder.step(warm_step_tok).unwrap());
    assert_eq!(
        warm_logits2, cold_logits2,
        "int8 warm image prefix-resumed prefill logits must match cold bit-for-bit"
    );
    assert_eq!(
        warm_decode_logits, cold_decode_logits,
        "int8 warm image prefix-resumed decode logits must match cold bit-for-bit"
    );

    // Incompatible pass-cut isolation UNDER THE SAME `grid = 64`: enabling
    // `host_prefill_scratch` halves pass rows past row 64 (`ends = [64, 80, 96, 105]`
    // instead of `[64, 96, 105]`) while keeping `cell.grid == 64` unchanged, so
    // `prune(adapter, 64)` keeps the stored state and ONLY `pass_keys` inside
    // `image_block_keys` prevents pairing incompatible pass cuts with KV pages.
    let (_cut_dir, _, mut cut_warm) = build_int8_multimodal_inner("int8-img-cut", 64);
    let _ = prefill_multimodal_logits(&mut cut_warm, 1, make_turn1_msgs(), true);
    cut_warm.finalize_paged_turn(true, 0);
    cut_warm
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .release_request_for(1)
        .unwrap();
    cut_warm.release_scheduled_recurrent_for(1);
    let scratch_cfg = Arc::clone(&cut_warm.decoder.config);
    let halved_scratch = Some(memory::prefill_scratch(&scratch_cfg, 32, 64));
    cut_warm.decoder.host_prefill_scratch = halved_scratch;
    assert!(
        cut_warm.decoder.prefill_rows_at(64) < 32,
        "halved scratch must split pass [64, 96) under the same grid=64"
    );
    let (cut_cached, cut_logits) =
        prefill_multimodal_logits(&mut cut_warm, 2, make_turn1_msgs(), true);
    assert_eq!(
        cut_cached, 0,
        "same-grid image prompt with different pass cuts must never reuse an incompatible recurrent cell"
    );
    let (_cut_cold_dir, _, mut cut_cold) = build_int8_multimodal_inner("int8-img-cut-cold", 64);
    cut_cold.decoder.host_prefill_scratch = halved_scratch;
    let (_, cut_cold_logits) = prefill_multimodal_logits(&mut cut_cold, 1, make_turn1_msgs(), true);
    assert_eq!(
        cut_logits, cut_cold_logits,
        "same-grid pass-cut fallback must match cold logits bit-for-bit on int8 KV"
    );
}

/// Finding 2 regression: same-owner image `SessionStart` extending the old
/// prompt under a NEW `cache_salt` rejects live continuation inside
/// `prime_prefix_state` and lazily prepares image embeddings from row 0 inside
/// `paged_prefill`, succeeding with exact cold parity (never failing with
/// `"Qwen4 media prefill skipped image embeddings before last image end"`).
#[test]
fn same_owner_image_session_start_with_new_cache_salt_falls_back_cleanly_with_cold_parity() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, _cfg, inner) = build_multimodal_inner("image-salt-change", false);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let turn1_msgs = vec![
        image_user_message(&red_png, "describe".into()),
        text_message("assistant", long_user_prompt_text()),
        text_message("user", "t10 t11 t12".into()),
    ];
    let turn1 = driver
        .session_start(
            "same-owner",
            turn1_msgs,
            ChatConfig {
                max_new_tokens: Some(4),
                temperature: Some(0.0),
                reuse_cache: Some(true),
                cache_salt: Some("salt-101".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(turn1.cached_tokens, 0);
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    // Keep `"same-owner"` LIVE (do NOT release) and drop the loaded vision
    // encoder + feature cache to prove lazy ViT reload works after live
    // continuation is rejected for the new `cache_salt`.
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", turn1.text.clone()),
            text_message("user", "followup t15 t16".into()),
        ]
    };
    let salt2_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        cache_salt: Some("salt-202".to_string()),
        ..Default::default()
    };
    let turn2 = driver
        .session_start("same-owner", make_turn2_msgs(), salt2_cfg.clone())
        .expect("same-owner image SessionStart with a new cache_salt must not fail due to stale ViT skip");
    assert_eq!(
        turn2.cached_tokens, 0,
        "new cache_salt must reject old live prefix and run cold"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        2,
        "rejected live prefix must lazily reload and invoke ViT"
    );

    // Compare against a completely cold run under salt 202.
    let (_cold_dir, _, _, cold_inner) = build_multimodal_inner("image-salt-change-cold", false);
    let mut cold_driver = MultimodalDriver::new(cold_inner);
    let cold_turn2 = cold_driver
        .session_start("cold-owner", make_turn2_msgs(), salt2_cfg.clone())
        .unwrap();
    assert_eq!(turn2.text, cold_turn2.text);
    assert_eq!(turn2.raw_text, cold_turn2.raw_text);

    // Follow-up Turn 3 on a fresh owner with the SAME new salt (202) now hits
    // Turn 2's published prefix state (>= 96 >= last_image_end = 67) and skips
    // ViT cleanly.
    driver.release_owner("same-owner");
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    let turn3_msgs = vec![
        image_user_message(&red_png, "describe".into()),
        text_message("assistant", long_user_prompt_text()),
        text_message("user", "t10 t11 t12".into()),
        text_message("assistant", turn1.text),
        text_message("user", "followup t15 t16".into()),
        text_message("assistant", turn2.text),
        text_message("user", "followup t17 t18".into()),
    ];
    let turn3 = driver
        .session_start("fresh-202", turn3_msgs, salt2_cfg)
        .unwrap();
    assert!(
        turn3.cached_tokens >= 96,
        "fresh owner under salt 202 must hit Turn 2's prefix state (got {})",
        turn3.cached_tokens
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);
}

/// Finding 3 regression: at full owner capacity (`LANES == 4`), BOTH a
/// rejected invalid image `SessionStart` AND an unknown-owner `SessionContinue`
/// fail cleanly while preserving the LRU victim's model row, KV block table,
/// and scheduler owner records so the victim can continue normally afterwards.
#[test]
fn rejected_barrier_commands_at_full_capacity_preserve_lru_victim_session() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, _cfg, inner) = build_multimodal_inner("barrier-reject-preserve", false);
    let mut driver = MultimodalDriver::new(inner);

    let text_cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let mut victim_turn1_text = String::new();
    for i in 1..=super::LANES {
        let res = driver
            .session_start(
                &format!("parked-{i}"),
                vec![text_message("user", format!("describe t{}", 10 + i))],
                text_cfg.clone(),
            )
            .unwrap();
        if i == 1 {
            victim_turn1_text = res.text;
        }
    }
    assert_eq!(driver.state.inner.rows.len(), super::LANES);
    assert_eq!(driver.state.owner_sequences.len(), super::LANES);
    let victim_seq = driver.state.owner_sequences["parked-1"];
    let victim_saved_before = driver.state.owner_states["parked-1"].clone();
    let victim_tokens_before = driver
        .state
        .inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_table_for(victim_seq)
        .expect("victim KV block table must exist")
        .num_tokens();
    assert!(victim_tokens_before > 0);

    // 1. Rejected invalid-image SessionStart for a 5th owner must fail without
    // evicting `parked-1` (or any other live owner).
    let invalid_img = vec![0u8, 1, 2, 3];
    let bad_img_err = driver
        .session_start(
            "bad-img-5",
            vec![image_user_message(&invalid_img, "describe".into())],
            text_cfg.clone(),
        )
        .unwrap_err();
    assert!(
        !bad_img_err.reason.is_empty(),
        "invalid image SessionStart must fail"
    );
    assert!(!driver.state.owner_sequences.contains_key("bad-img-5"));
    assert!(!driver.state.owner_states.contains_key("bad-img-5"));
    assert_eq!(
        driver.state.owner_sequences.get("parked-1"),
        Some(&victim_seq)
    );
    assert_eq!(
        driver.state.owner_states.get("parked-1"),
        Some(&victim_saved_before)
    );
    assert!(
        driver.state.inner.rows.contains_key(&victim_seq),
        "rejected invalid image start must preserve LRU victim's recurrent row"
    );
    assert_eq!(
        driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(victim_seq)
            .map(|t| t.num_tokens()),
        Some(victim_tokens_before),
        "rejected invalid image start must preserve LRU victim's KV block table"
    );

    // 2. Rejected unknown-owner SessionContinue for a 5th owner must fail
    // without evicting `parked-1` (or any other live owner).
    let unknown_err = driver
        .session_continue(
            "unknown-continue-5",
            vec![text_message("user", "followup".into())],
            text_cfg.clone(),
        )
        .unwrap_err();
    assert!(
        unknown_err.reason.contains("initialized session"),
        "expected unknown-owner continue error, got: {}",
        unknown_err.reason
    );
    assert!(
        !driver
            .state
            .owner_sequences
            .contains_key("unknown-continue-5")
    );
    assert!(!driver.state.owner_states.contains_key("unknown-continue-5"));
    assert_eq!(
        driver.state.owner_sequences.get("parked-1"),
        Some(&victim_seq)
    );
    assert_eq!(
        driver.state.owner_states.get("parked-1"),
        Some(&victim_saved_before)
    );
    assert!(
        driver.state.inner.rows.contains_key(&victim_seq),
        "rejected unknown-owner continue must preserve LRU victim's recurrent row"
    );
    assert_eq!(
        driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(victim_seq)
            .map(|t| t.num_tokens()),
        Some(victim_tokens_before),
        "rejected unknown-owner continue must preserve LRU victim's KV block table"
    );

    // 3. Victim `parked-1` continues normally afterwards with live prefix reuse!
    let victim_turn2 = driver
        .session_continue(
            "parked-1",
            vec![
                text_message("user", "describe t11".into()),
                text_message("assistant", victim_turn1_text),
                text_message("user", "followup".into()),
            ],
            text_cfg,
        )
        .expect("preserved LRU victim must continue normally after rejected barrier commands");
    assert_eq!(
        victim_turn2.cached_tokens,
        victim_saved_before.len() as u32,
        "preserved LRU victim must reuse its full live KV + recurrent state"
    );
    assert!(victim_turn2.num_tokens > 0);
}

/// Round 2 Finding 1 regression: changing `cache_salt` on an image
/// `SessionContinue` must NEVER silently drop vision conditioning and embed
/// `<|image_pad|>` as plain text.
/// - End-to-end `SessionContinue`: `session_media_matches_payloads` detects
///   the salt mismatch before `admit_paged_turn` strips images, forcing a cold
///   multimodal replay via `run_media` with full ViT conditioning that matches
///   a cold run bit-for-bit.
/// - Direct `prime_prefix_state` hard invariant: if an expanded image-delta
///   token slice ever reaches `prime_prefix_state` without `media_prefill`
///   when `!warm`, it returns an explicit `Err` without resetting the live row.
#[test]
fn changed_cache_salt_on_image_session_continue_never_drops_vision() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, _cfg, inner) = build_multimodal_inner("image-continue-salt-change", false);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let turn1 = driver
        .session_start(
            "img-owner",
            vec![image_user_message(&red_png, "describe".into())],
            ChatConfig {
                max_new_tokens: Some(4),
                temperature: Some(0.0),
                reuse_cache: Some(true),
                cache_salt: Some("salt-a".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(turn1.cached_tokens, 0);
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    // Continue the SAME image owner under a NEW `cache_salt`: must NOT strip
    // images and cold-prefill `<|image_pad|>` as plain text; must cold-replay
    // through ViT and match a completely cold Turn 2 bit-for-bit.
    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", turn1.text.clone()),
            text_message("user", "followup t15 t16".into()),
        ]
    };
    let salt_b_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        cache_salt: Some("salt-b".to_string()),
        ..Default::default()
    };
    let turn2 = driver
        .session_continue("img-owner", make_turn2_msgs(), salt_b_cfg.clone())
        .expect("changed-salt image SessionContinue must cleanly cold-replay through ViT");
    assert_eq!(
        turn2.cached_tokens, 0,
        "changed cache_salt must reject live continuation under the old salt"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        2,
        "changed-salt image SessionContinue must run ViT rather than dropping vision"
    );

    let (_cold_dir, _, _, cold_inner) =
        build_multimodal_inner("image-continue-salt-change-cold", false);
    let mut cold_driver = MultimodalDriver::new(cold_inner);
    let cold_turn2 = cold_driver
        .session_start("cold-owner", make_turn2_msgs(), salt_b_cfg)
        .unwrap();
    assert_eq!(
        turn2.text, cold_turn2.text,
        "changed-salt image SessionContinue must match cold image output bit-for-bit"
    );
    assert_eq!(turn2.raw_text, cold_turn2.raw_text);

    // Direct hard-invariant check on `prime_prefix_state`: an expanded
    // image-token delta without `media_prefill` under a mismatched salt must
    // return an explicit error instead of resetting and prefilling `<|image_pad|>`
    // as plain text.
    let seq = driver.state.owner_sequences["img-owner"];
    driver.state.inner.activate_paged_seq(seq).unwrap();
    let saved_len = driver.state.inner.decoder.history.len();
    let saved_digests = driver.state.inner.decoder.media_digests.clone();
    assert!(!saved_digests.is_empty());
    let mut expanded_delta = driver.state.inner.decoder.history.clone();
    expanded_delta.extend_from_slice(&[6, 15, 16]);
    assert!(expanded_delta.contains(&(IMAGE_TOKEN_ID as u32)));
    assert!(driver.state.inner.media_prefill.is_none());
    let err = driver
        .state
        .inner
        .prime_prefix_state(&expanded_delta, true, 32, &[], 0xDEAD_BEEF_CAFE_0001)
        .err()
        .expect("prime_prefix_state must refuse cold-prefilling expanded image placeholders without media_prefill");
    assert!(
        err.reason
            .contains("image placeholders without image payloads"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(
        driver.state.inner.decoder.history.len(),
        saved_len,
        "refused prime_prefix_state must not silently reset the live image row"
    );
    assert_eq!(driver.state.inner.decoder.media_digests, saved_digests);
}

/// Round 2 Finding 2 regression: at full owner capacity (`LANES == 4`), a 5th
/// owner whose image passes fast header validation + grid planning in
/// `run_media` but fails during lazy vision weight loading / pixel decoding in
/// `prepare_media_suffix_embeddings` must fail cleanly WITHOUT evicting the
/// LRU idle victim's row, KV block table, or scheduler owner records.
#[test]
fn deferred_vision_load_failure_at_full_capacity_preserves_lru_victim() {
    let _host = memory::scoped_fixture_host();
    let (_dir, mmproj_path, _cfg, inner) =
        build_multimodal_inner("deferred-vision-fail-preserve", false);
    let mut driver = MultimodalDriver::new(inner);

    let text_cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let mut victim_turn1_text = String::new();
    for i in 1..=super::LANES {
        let res = driver
            .session_start(
                &format!("parked-{i}"),
                vec![text_message("user", format!("describe t{}", 10 + i))],
                text_cfg.clone(),
            )
            .unwrap();
        if i == 1 {
            victim_turn1_text = res.text;
        }
    }
    assert_eq!(driver.state.inner.rows.len(), super::LANES);
    assert!(driver.state.inner.vision.encoder().is_none());
    let victim_seq = driver.state.owner_sequences["parked-1"];
    let victim_saved_before = driver.state.owner_states["parked-1"].clone();
    let victim_tokens_before = driver
        .state
        .inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_table_for(victim_seq)
        .expect("victim KV block table must exist")
        .num_tokens();

    // Remove the lazy `mmproj` file before the 5th owner arrives with a valid
    // PNG: fast validation, header-only grid planning, and M-RoPE setup in
    // `run_media` all succeed, then lazy `Vision::load` fails inside
    // `prime_prefix_state -> prepare_media_suffix_embeddings` BEFORE eviction.
    // Truncate before unlinking so any cached file descriptor inside `Store`
    // also hits EOF when fallback lazy `Vision::load` tries to read weights.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);

    let err = driver
        .session_start(
            "bad-vision-5",
            vec![image_user_message(&red_png, "describe".into())],
            text_cfg.clone(),
        )
        .unwrap_err();
    assert!(
        !err.reason.is_empty(),
        "missing mmproj must fail during deferred Vision::load in prime_prefix_state"
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert!(!driver.state.owner_sequences.contains_key("bad-vision-5"));
    assert!(!driver.state.owner_states.contains_key("bad-vision-5"));
    assert_eq!(driver.state.owner_sequences.len(), super::LANES);
    assert_eq!(
        driver.state.owner_sequences.get("parked-1"),
        Some(&victim_seq)
    );
    assert_eq!(
        driver.state.owner_states.get("parked-1"),
        Some(&victim_saved_before)
    );
    assert!(
        driver.state.inner.rows.contains_key(&victim_seq),
        "deferred vision failure must preserve LRU victim's recurrent row"
    );
    assert_eq!(
        driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(victim_seq)
            .map(|t| t.num_tokens()),
        Some(victim_tokens_before),
        "deferred vision failure must preserve LRU victim's KV block table"
    );

    // LRU victim `parked-1` continues normally with full live KV reuse.
    let victim_turn2 = driver
        .session_continue(
            "parked-1",
            vec![
                text_message("user", "describe t11".into()),
                text_message("assistant", victim_turn1_text),
                text_message("user", "followup".into()),
            ],
            text_cfg,
        )
        .expect("preserved LRU victim must continue normally after deferred vision failure");
    assert_eq!(victim_turn2.cached_tokens, victim_saved_before.len() as u32);
    assert!(victim_turn2.num_tokens > 0);
}

/// Round 2 Finding 3 regression: when 4 idle owners occupy all `LANES` slots
/// (including draft lanes), an incoming 5th-owner image turn with DFlash2
/// enabled evicts the LRU idle owner cleanly WITHOUT turning off the incoming
/// turn's armed draft taps, executes DFlash2 speculative decoding
/// (`mtp_cycles > 0`), and matches greedy AR output bit-for-bit.
#[test]
fn exclusive_dflash2_image_turn_evicting_lru_victim_keeps_draft_taps_active() {
    let _host = memory::scoped_fixture_host();
    let (_spec_dir, _, cfg, mut spec_inner) =
        build_multimodal_inner("image-dflash2-evict-spec", true);
    spec_inner.set_draft(Some(multimodal_draft(&cfg))).unwrap();
    let mut spec_driver = MultimodalDriver::new(spec_inner);

    let (_ar_dir, _, _, ar_inner) = build_multimodal_inner("image-dflash2-evict-ar", true);
    let mut ar_driver = MultimodalDriver::new(ar_inner);

    let parked_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        ..Default::default()
    };
    for i in 1..=super::LANES {
        let _ = spec_driver
            .session_start(
                &format!("parked-{i}"),
                vec![text_message("user", format!("describe t{}", 10 + i))],
                parked_cfg.clone(),
            )
            .unwrap();
    }
    assert_eq!(spec_driver.state.inner.rows.len(), super::LANES);
    assert_eq!(spec_driver.state.owner_sequences.len(), super::LANES);
    let parked1_seq = spec_driver.state.owner_sequences["parked-1"];

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let spec_cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        report_performance: Some(true),
        ..Default::default()
    };
    let ar_cfg = ChatConfig {
        enable_mtp: Some(false),
        ..spec_cfg.clone()
    };
    let make_img_msgs = || vec![image_user_message(&red_png, "describe t20 t21".into())];

    let spec_res = spec_driver
        .session_start("image-5", make_img_msgs(), spec_cfg)
        .expect("5th-owner DFlash2 image turn must evict LRU idle owner without disabling its own draft taps");
    let ar_res = ar_driver
        .session_start("ar-image", make_img_msgs(), ar_cfg)
        .unwrap();

    assert!(
        !spec_driver.state.inner.rows.contains_key(&parked1_seq),
        "LRU idle victim parked-1 must have its recurrent row evicted"
    );
    assert!(
        spec_driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(parked1_seq)
            .is_none(),
        "LRU idle victim parked-1 must have its live KV block table evicted"
    );
    assert!(
        spec_driver.state.owner_sequences.contains_key("parked-1")
            && spec_driver.state.owner_states.contains_key("parked-1"),
        "evicted victim parked-1 must remain a history-only owner so SessionContinue survives"
    );
    assert!(
        spec_driver.state.owner_sequences.contains_key("image-5"),
        "new image-5 owner must be registered"
    );
    assert!(
        spec_driver.state.inner.rows.len()
            + usize::from(spec_driver.state.inner.active_seq.is_some())
            <= super::LANES
    );
    let perf = spec_res
        .performance
        .as_ref()
        .expect("report_performance must populate metrics");
    assert!(
        perf.mtp_cycles.unwrap_or(0) > 0,
        "5th-owner image turn after LRU eviction must still run DFlash2 speculative cycles (got {:?})",
        perf.mtp_cycles
    );
    assert_eq!(spec_res.text, ar_res.text);
    assert_eq!(spec_res.raw_text, ar_res.raw_text);
}

/// Bug A regression: image prefix states persist to `prefix_disk` (`FORMAT = 4`)
/// with their full `(rope_delta, media_digests, media_prompt_len)` metadata and
/// KV chains, surviving both same-process RAM eviction and cross-process
/// restart adoption. On restore, ViT is skipped completely (even with `mmproj`
/// removed) and prefill + decode logits match a cold run bit-for-bit on an
/// Int8 paged KV pool.
#[test]
fn image_prefix_state_persists_to_prefix_disk_and_restores_matching_cold_logits() {
    use super::prefix_disk_tests::{Root, on_disk, settle};
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let make_turn1_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", "t13 t14 t15 t16 t17".into()),
            text_message(
                "user",
                "followup t20 t21 t22 t23 t24 t25 t26 t27 t28 t29 t30 t31 t32".into(),
            ),
        ]
    };

    // Cold Turn 2 reference on Int8 KV pool.
    let (_cold_dir, _, mut cold) = build_int8_multimodal_inner("int8-img-disk-cold", 64);
    let (cold_cached2, cold_logits2) =
        prefill_multimodal_logits(&mut cold, 1, make_turn2_msgs(), true);
    assert_eq!(cold_cached2, 0);
    let step_tok = cold_logits2
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let cold_decode_logits = super::f32s(&cold.decoder.step(step_tok).unwrap());

    // 1. Same-process RAM eviction -> SSD restore skips ViT and matches cold bit-for-bit.
    {
        let root = Root::new();
        let (_warm_dir, mmproj_path, warm_raw) =
            build_int8_multimodal_inner("int8-img-disk-evict", 64);
        let mut warm = on_disk(warm_raw, &root);
        let (cached1, _) = prefill_multimodal_logits(&mut warm, 1, make_turn1_msgs(), true);
        assert_eq!(cached1, 0);
        assert_eq!(warm.vision.encoder_forward_calls(), 1);
        warm.finalize_paged_turn(true, 0);
        settle(&mut warm);

        assert_eq!(warm.telemetry.durable.load(Ordering::Relaxed), 1);
        let (entry_id, want_delta, want_digests, want_media_len) = {
            let entry = warm
                .prefix_states
                .store
                .entries()
                .find(|entry| entry.depth() == 96)
                .expect("image replay entry at row 96 must exist");
            assert!(prefix_state::durable(entry));
            let cell = entry.ram().expect("RAM copy before eviction");
            assert!(cell.is_media());
            assert_ne!(cell.rope_delta, 0);
            assert!(!cell.media_digests.is_empty());
            assert!(cell.media_prompt_len > 0);
            (
                entry.id(),
                cell.rope_delta,
                cell.media_digests.clone(),
                cell.media_prompt_len,
            )
        };

        // Release seq 1, drop the image state's RAM copy (keeping its SSD copy),
        // remove `mmproj`, and drop the vision encoder + feature cache.
        warm.decoder
            .paged
            .as_mut()
            .unwrap()
            .release_request_for(1)
            .unwrap();
        warm.release_scheduled_recurrent_for(1);
        warm.prefix_states.release(entry_id);
        assert!(
            warm.prefix_states
                .store
                .get(entry_id)
                .unwrap()
                .ram()
                .is_none()
        );
        assert_eq!(warm.prefix_states.counters.dropped_memory, 0);
        // Truncate before unlinking so any cached file descriptor inside `Store`
        // also hits EOF when fallback lazy `Vision::load` tries to read weights.
        fs::write(&mmproj_path, b"").unwrap();
        fs::remove_file(&mmproj_path).unwrap();
        warm.vision.drop_encoder_and_cache_for_test();
        assert!(warm.vision.encoder().is_none());

        let (cached2, warm_logits2) =
            prefill_multimodal_logits(&mut warm, 2, make_turn2_msgs(), true);
        assert_eq!(
            cached2, 96,
            "Turn 2 must restore image state from prefix_disk"
        );
        assert_eq!(warm.telemetry.disk_restored.load(Ordering::Relaxed), 1);
        assert!(
            warm.vision.encoder().is_none(),
            "SSD-restored image Turn 2 must skip Vision::load"
        );
        assert_eq!(warm.vision.encoder_forward_calls(), 1);
        assert_eq!(warm.decoder.rope_delta, want_delta);
        assert_eq!(warm.decoder.media_digests, want_digests);
        assert_eq!(warm.decoder.media_prompt_len, want_media_len);
        let warm_decode_logits = super::f32s(&warm.decoder.step(step_tok).unwrap());
        assert_eq!(warm_logits2, cold_logits2);
        assert_eq!(warm_decode_logits, cold_decode_logits);
    }

    // 2. Cross-process restart adoption (reopening the same model + mmproj
    //    directory) -> SSD restore skips ViT and matches cold bit-for-bit.
    {
        let root = Root::new();
        let (first_dir, first_mmproj, first_raw) =
            build_int8_multimodal_inner("int8-img-disk-restart", 64);
        let (want_delta, want_digests, want_media_len, first_vis_id, first_vis_fp) = {
            let mut first = on_disk(first_raw, &root);
            let (cached1, _) = prefill_multimodal_logits(&mut first, 1, make_turn1_msgs(), true);
            assert_eq!(cached1, 0);
            first.finalize_paged_turn(true, 0);
            settle(&mut first);
            assert_eq!(first.telemetry.durable.load(Ordering::Relaxed), 1);
            let entry = first
                .prefix_states
                .store
                .entries()
                .find(|entry| entry.depth() == 96)
                .unwrap();
            let cell = entry.ram().unwrap();
            (
                cell.rope_delta,
                cell.media_digests.clone(),
                cell.media_prompt_len,
                first.vision.identity().map(str::to_owned),
                first.vision.fingerprint(),
            )
        };

        let restart_raw = open_int8_multimodal_inner_at(&first_dir.0, 64);
        assert_eq!(restart_raw.vision.identity(), first_vis_id.as_deref());
        assert_eq!(restart_raw.vision.fingerprint(), first_vis_fp);
        let mut restarted = on_disk(restart_raw, &root);
        assert_eq!(restarted.telemetry.adopted.load(Ordering::Relaxed), 1);
        let adopted_entry = restarted
            .prefix_states
            .store
            .entries()
            .find(|entry| entry.depth() == 96)
            .expect("restarted model must adopt durable image state at row 96");
        assert!(adopted_entry.ram().is_none());
        assert!(prefix_state::durable(adopted_entry));

        fs::remove_file(&first_mmproj).unwrap();
        let (restart_cached, restart_logits2) =
            prefill_multimodal_logits(&mut restarted, 1, make_turn2_msgs(), true);
        assert_eq!(restart_cached, 96);
        assert_eq!(restarted.telemetry.disk_restored.load(Ordering::Relaxed), 1);
        assert!(
            restarted.vision.encoder().is_none(),
            "restarted model restoring image state from SSD must never load ViT"
        );
        assert_eq!(restarted.vision.encoder_forward_calls(), 0);
        assert_eq!(restarted.decoder.rope_delta, want_delta);
        assert_eq!(restarted.decoder.media_digests, want_digests);
        assert_eq!(restarted.decoder.media_prompt_len, want_media_len);
        let restart_decode_logits = super::f32s(&restarted.decoder.step(step_tok).unwrap());
        assert_eq!(restart_logits2, cold_logits2);
        assert_eq!(restart_decode_logits, cold_decode_logits);
    }
}

/// Finding 1 regression: replacing the companion `mmproj-*.gguf` with another
/// projector of identical geometry and file size (different weights) changes
/// both `vision.identity()` (binding `prefix_disk::fingerprint`) and
/// `vision.fingerprint()` (binding `image_block_keys`), so a restarted model
/// does NOT adopt/reuse the old projector's SSD image state or skip ViT.
#[test]
fn replacing_mmproj_with_same_geometry_invalidates_ssd_image_prefix_state() {
    use super::prefix_disk_tests::{Root, on_disk, settle};
    use crate::engine::backend::PagedBackend;

    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let make_turn1_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", "t13 t14 t15 t16 t17".into()),
            text_message(
                "user",
                "followup t20 t21 t22 t23 t24 t25 t26 t27 t28 t29 t30 t31 t32".into(),
            ),
        ]
    };

    let (dir, mmproj_path, first_raw) = build_int8_multimodal_inner("int8-img-mmproj-swap", 64);
    let mmproj_a_bytes = fs::read(&mmproj_path).unwrap();
    let mmproj_b_bytes = mmproj_with_perturbed_merger(&mmproj_a_bytes);
    assert_eq!(
        mmproj_a_bytes.len(),
        mmproj_b_bytes.len(),
        "test must hold geometry and byte length identical across projector swap"
    );

    let (vis_id_a, vis_fp_a) = {
        let mut first = on_disk(first_raw, &root);
        let (cached1, _) = prefill_multimodal_logits(&mut first, 1, make_turn1_msgs(), true);
        assert_eq!(cached1, 0);
        assert_eq!(first.vision.encoder_forward_calls(), 1);
        first.finalize_paged_turn(true, 0);
        settle(&mut first);
        assert_eq!(first.telemetry.durable.load(Ordering::Relaxed), 1);
        (
            first.vision.identity().unwrap().to_owned(),
            first.vision.fingerprint(),
        )
    };

    // Cold reference under projector A.
    let (_cold_a_dir, _, mut cold_a) = build_int8_multimodal_inner("int8-img-swap-cold-a", 64);
    let (_, cold_a_logits) = prefill_multimodal_logits(&mut cold_a, 1, make_turn2_msgs(), true);

    // Replace `mmproj-BF16.gguf` in-place with same-geometry projector B and
    // reopen the same model directory against the same SSD cache root.
    fs::write(&mmproj_path, &mmproj_b_bytes).unwrap();
    let second_raw = open_int8_multimodal_inner_at(&dir.0, 64);
    assert_ne!(
        second_raw.vision.identity(),
        Some(vis_id_a.as_str()),
        "swapped same-geometry mmproj must produce a distinct vision identity"
    );
    assert_ne!(
        second_raw.vision.fingerprint(),
        vis_fp_a,
        "swapped same-geometry mmproj must produce a distinct image_block_keys fingerprint"
    );
    let mut second = on_disk(second_raw, &root);
    assert_eq!(
        second.telemetry.adopted.load(Ordering::Relaxed),
        0,
        "swapped mmproj must not adopt old projector's SSD prefix states"
    );

    let (cached2, second_logits2) =
        prefill_multimodal_logits(&mut second, 1, make_turn2_msgs(), true);
    assert_eq!(
        cached2, 0,
        "swapped mmproj must cold-prefill instead of reusing stale projector-A state"
    );
    assert_eq!(second.telemetry.disk_restored.load(Ordering::Relaxed), 0);
    assert_eq!(
        second.vision.encoder_forward_calls(),
        1,
        "swapped mmproj must run ViT with the new projector weights"
    );

    // Verify cold parity against projector B and divergence from projector A.
    let mut cold_b = open_int8_multimodal_inner_at(&dir.0, 64);
    let (_, cold_b_logits) = prefill_multimodal_logits(&mut cold_b, 1, make_turn2_msgs(), true);
    assert_eq!(second_logits2, cold_b_logits);
    assert_ne!(second_logits2, cold_a_logits);
}

/// Finding 2 regression: at full owner capacity (`LANES == 4`), when an
/// incoming 5th-owner image turn sees a disk-only image state whose KV chain
/// is intact but `disk.read_state` fails (corrupted SSD state file) AND
/// fallback lazy `Vision::load` fails (`mmproj` deleted), the turn errors out
/// cleanly BEFORE `evict_excess_idle_rows`, preserving every parked peer's
/// recurrent row, KV block table, and scheduler owner records.
#[test]
fn failed_ssd_image_restore_and_missing_mmproj_preserves_lru_victim_at_full_capacity() {
    use super::prefix_disk_tests::{Root, files, on_disk, settle};

    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let (_dir, mmproj_path, _cfg, inner_raw) =
        build_multimodal_inner("failed-ssd-restore-preserve", false);
    let inner = on_disk(inner_raw, &root);
    let mut driver = MultimodalDriver::new(inner);

    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let turn_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // 1. Seed a durable SSD-only image prefix state at row 96 >= last_image_end,
    //    then release its owner and drop its RAM copy + vision encoder/cache.
    let seed_turn = driver
        .session_start(
            "img-seed",
            vec![image_user_message(&red_png, long_user_prompt_text())],
            turn_cfg.clone(),
        )
        .unwrap();
    assert!(seed_turn.num_tokens > 0);
    settle(&mut driver.state.inner);
    assert_eq!(
        driver.state.inner.telemetry.durable.load(Ordering::Relaxed),
        1
    );
    let img_entry_id = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .find(|entry| entry.depth() == 96)
        .expect("image replay entry at row 96 must exist")
        .id();
    driver.release_owner("img-seed");
    driver.state.inner.prefix_states.release(img_entry_id);
    assert!(
        driver
            .state
            .inner
            .prefix_states
            .store
            .get(img_entry_id)
            .unwrap()
            .ram()
            .is_none()
    );
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    // 2. Fill all `LANES == 4` slots with distinct parked text peers.
    let text_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let mut victim_turn1_text = String::new();
    for i in 1..=super::LANES {
        let res = driver
            .session_start(
                &format!("parked-{i}"),
                vec![text_message("user", format!("describe t{}", 10 + i))],
                text_cfg.clone(),
            )
            .unwrap();
        if i == 1 {
            victim_turn1_text = res.text;
        }
    }
    assert_eq!(driver.state.inner.rows.len(), super::LANES);
    assert_eq!(driver.state.owner_sequences.len(), super::LANES);
    let victim_seq = driver.state.owner_sequences["parked-1"];
    let victim_saved_before = driver.state.owner_states["parked-1"].clone();
    let victim_tokens_before = driver
        .state
        .inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_table_for(victim_seq)
        .expect("victim KV block table must exist")
        .num_tokens();

    // 3. Corrupt the SSD state file (leaving KV chain indexed intact so
    //    `chain_whole` succeeds while `disk.read_state` fails) AND delete
    //    `mmproj` so fallback lazy ViT load fails too.
    let state_files = files(&root, "dflash2_state");
    assert!(!state_files.is_empty());
    for path in state_files {
        fs::write(&path, b"corrupted-state-payload").unwrap();
    }
    // Truncate before unlinking so any cached file descriptor inside `Store`
    // also hits EOF when fallback lazy `Vision::load` tries to read weights.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();

    // 4. Incoming 5th-owner image turn fails BEFORE evicting `parked-1`.
    let err = driver
        .session_start(
            "img-5",
            vec![
                image_user_message(&red_png, long_user_prompt_text()),
                text_message("assistant", seed_turn.text),
                text_message("user", "followup t15 t16".into()),
            ],
            turn_cfg,
        )
        .unwrap_err();
    assert!(!err.reason.is_empty());
    assert_eq!(
        driver
            .state
            .inner
            .telemetry
            .disk_restored
            .load(Ordering::Relaxed),
        0
    );
    assert!(!driver.state.owner_sequences.contains_key("img-5"));
    assert!(!driver.state.owner_states.contains_key("img-5"));
    assert_eq!(driver.state.owner_sequences.len(), super::LANES);
    assert_eq!(
        driver.state.owner_sequences.get("parked-1"),
        Some(&victim_seq)
    );
    assert_eq!(
        driver.state.owner_states.get("parked-1"),
        Some(&victim_saved_before)
    );
    assert!(
        driver.state.inner.rows.contains_key(&victim_seq),
        "failed SSD restore + missing mmproj must preserve LRU victim's recurrent row"
    );
    assert_eq!(
        driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(victim_seq)
            .map(|t| t.num_tokens()),
        Some(victim_tokens_before),
        "failed SSD restore + missing mmproj must preserve LRU victim's KV block table"
    );

    // LRU victim `parked-1` continues with full live KV reuse.
    let victim_turn2 = driver
        .session_continue(
            "parked-1",
            vec![
                text_message("user", "describe t11".into()),
                text_message("assistant", victim_turn1_text),
                text_message("user", "followup".into()),
            ],
            text_cfg,
        )
        .expect("preserved LRU victim must continue normally after failed SSD image restore");
    assert_eq!(victim_turn2.cached_tokens, victim_saved_before.len() as u32);
    assert!(victim_turn2.num_tokens > 0);
}

/// Bug B regression: when 3 idle parked text subagents (< `LANES == 4`) hold
/// 6 of 8 total KV blocks so `evict_excess_idle_rows` does not trigger, an
/// incoming exclusive image barrier turn (and a subsequent live image
/// `SessionContinue`) reclaims LRU idle parked rows cleanly on KV reservation
/// pressure instead of failing with `context_length_exceeded`, syncs `owners`,
/// and still preserves parked sessions on rejected barrier commands.
#[test]
fn exclusive_image_barrier_reclaims_idle_parked_rows_under_kv_pool_pressure() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, cfg, mut inner) = build_multimodal_inner("barrier-kv-pressure", false);
    // Tight fixed 8-block (256-token) KV pool matching cfg.context_length.
    inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 8, 8).unwrap());
    let mut driver = MultimodalDriver::new(inner);

    let cfg_turn = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // Park 3 distinct text subagents (< LANES == 4): 36 prompt tokens + 5
    // template tokens + 2 decode = 43 tokens = 2 distinct blocks each (6 live
    // non-evictable blocks total, leaving only 2 free blocks).
    for i in 0..3usize {
        let content = (0..36usize)
            .map(|k| format!("t{}", 8 + (k + i * 7) % 56))
            .collect::<Vec<_>>()
            .join(" ");
        let res = driver
            .session_start(
                &format!("sub-{}", i + 1),
                vec![text_message("user", content)],
                cfg_turn.clone(),
            )
            .unwrap();
        assert!(res.num_tokens > 0);
    }
    assert_eq!(driver.state.inner.rows.len(), 3);
    assert_eq!(driver.state.owner_sequences.len(), 3);
    let sub1_seq = driver.state.owner_sequences["sub-1"];
    let sub2_seq = driver.state.owner_sequences["sub-2"];
    let sub3_seq = driver.state.owner_sequences["sub-3"];
    {
        let telemetry = driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap();
        assert_eq!(
            telemetry.free_blocks + telemetry.evictable_blocks,
            2,
            "3 parked subagents must hold 6 of 8 blocks, leaving only 2 available"
        );
    }

    // Exclusive image turn needs 3 blocks (64 image + 3 text + 5 template = 72
    // tokens) while only 2 blocks are free and `rows.len() == 3 < LANES`: must
    // reclaim LRU idle victim `sub-1` instead of returning `context_length_exceeded`.
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let img_turn1 = driver
        .session_start(
            "img-1",
            vec![image_user_message(&red_png, "describe t20 t21".into())],
            cfg_turn.clone(),
        )
        .expect("exclusive image barrier must reclaim LRU idle row under KV pool pressure");
    assert!(img_turn1.num_tokens > 0);
    assert!(
        !driver.state.inner.rows.contains_key(&sub1_seq)
            && driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(sub1_seq)
                .is_none(),
        "reclaimed LRU victim sub-1 must have its row and live KV table evicted"
    );
    assert!(
        driver.state.owner_sequences.contains_key("sub-1")
            && driver.state.owner_states.contains_key("sub-1"),
        "evicted victim sub-1 must remain a history-only owner so SessionContinue survives"
    );
    assert!(driver.state.inner.rows.contains_key(&sub2_seq));
    assert!(driver.state.inner.rows.contains_key(&sub3_seq));
    assert!(driver.state.owner_sequences.contains_key("img-1"));

    // Live image SessionContinue (`warm == true`) extends `img-1` from 3 blocks
    // to 5 blocks (+2 blocks needed with only 1 available): must reclaim LRU
    // `sub-2` BEFORE `continue_turn` runs so `img-1` retains its full live KV
    // prefix (`cached_tokens == img1_saved_len`).
    let img1_saved_len = driver.state.owner_states["img-1"].len();
    let followup_text = (8..60u32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let img_turn2 = driver
        .session_continue(
            "img-1",
            vec![
                image_user_message(&red_png, "describe t20 t21".into()),
                text_message("assistant", img_turn1.text),
                text_message("user", followup_text),
            ],
            cfg_turn.clone(),
        )
        .expect("live image SessionContinue must reclaim idle row before continue_turn drops live prefix");
    assert_eq!(
        img_turn2.cached_tokens, img1_saved_len as u32,
        "live image SessionContinue must retain its full live KV prefix after reclaiming sub-2"
    );
    assert!(img_turn2.num_tokens > 0);
    assert!(
        !driver.state.inner.rows.contains_key(&sub2_seq)
            && driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(sub2_seq)
                .is_none()
    );
    assert!(driver.state.inner.rows.contains_key(&sub3_seq));

    // A rejected invalid-image barrier command under KV pressure must STILL
    // preserve the remaining idle owner `sub-3`.
    let bad_err = driver
        .session_start(
            "bad-img",
            vec![image_user_message(&[0, 1, 2, 3], "describe".into())],
            cfg_turn.clone(),
        )
        .unwrap_err();
    assert!(!bad_err.reason.is_empty());
    assert!(
        driver.state.owner_sequences.contains_key("sub-3"),
        "rejected barrier command under KV pressure must not evict remaining idle owner sub-3"
    );
    assert!(driver.state.inner.rows.contains_key(&sub3_seq));

    // Finding 4 regression: an oversized image prompt meeting/exceeding the
    // effective 256-token context window must be rejected with
    // `context_length_exceeded` BEFORE evicting `sub-3` or `img-1`.
    let oversized_text = (0..200usize)
        .map(|k| format!("t{}", 8 + k % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let ctx_err = driver
        .session_start(
            "oversized-img",
            vec![image_user_message(&red_png, oversized_text)],
            cfg_turn,
        )
        .unwrap_err();
    assert!(
        ctx_err.reason.starts_with("context_length_exceeded:"),
        "expected context_length_exceeded rejection, got: {}",
        ctx_err.reason
    );
    assert!(driver.state.owner_sequences.contains_key("sub-3"));
    assert!(driver.state.inner.rows.contains_key(&sub3_seq));
    assert!(driver.state.owner_sequences.contains_key("img-1"));
}

/// Live `e2e-qwen38-flash-next-v3` regression: when an exclusive multimodal
/// barrier turn primes at an EXACT KV block boundary (`96 == 3 * 32` tokens)
/// while parked idle subagents saturate the pool (`0` free blocks), the very
/// first AR decode token crossing into block 4 (`97` tokens) must reclaim the
/// oldest LRU idle subagent cleanly instead of failing with
/// `paged decode could not reserve 1 more block(s)`. The newer idle subagent
/// stays live, and the evicted subagent survives a subsequent `SessionContinue`
/// by restoring its published prefix checkpoint.
#[test]
fn exclusive_image_decode_crossing_block_boundary_reclaims_idle_peer_and_preserves_continue() {
    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, cfg, mut inner) =
        build_multimodal_inner("barrier-decode-boundary-reclaim", false);
    // Fixed 8-block (256-token) KV pool; 32-token prefill window so `sub-1`
    // publishes a replay prefix checkpoint at row 64.
    inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 8, 8).unwrap());
    inner.decoder.prefill_window_pin = Some(32);
    inner.decoder.refresh_prefill_window();
    let mut driver = MultimodalDriver::new(inner);

    let sub_cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // `sub-1`: 2 template + 62 text + 3 template = 67 prompt tokens + 2 decode
    // = 69 tokens = 3 live blocks, publishing replay prefix checkpoint at row 64.
    let sub1_text = (0..62usize)
        .map(|k| format!("t{}", 8 + k % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let sub1_t1 = driver
        .session_start(
            "sub-1",
            vec![text_message("user", sub1_text.clone())],
            sub_cfg.clone(),
        )
        .unwrap();
    assert!(sub1_t1.num_tokens > 0);
    let sub1_seq = driver.state.owner_sequences["sub-1"];
    assert!(
        driver
            .state
            .inner
            .prefix_states
            .store
            .entries()
            .any(|entry| entry.depth() == 64),
        "sub-1 must publish a prefix checkpoint at row 64 before eviction"
    );

    // `sub-2`: distinct prompt, 36 text + 5 template + 2 decode = 43 tokens = 2 live blocks.
    let sub2_text = (0..36usize)
        .map(|k| format!("t{}", 8 + (k + 19) % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let sub2_t1 = driver
        .session_start(
            "sub-2",
            vec![text_message("user", sub2_text)],
            sub_cfg.clone(),
        )
        .unwrap();
    assert!(sub2_t1.num_tokens > 0);
    let sub2_seq = driver.state.owner_sequences["sub-2"];

    {
        let telem = driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap();
        assert_eq!(
            telem.free_blocks + telem.evictable_blocks,
            3,
            "sub-1 (3 blocks) + sub-2 (2 blocks) must hold 5 of 8 blocks, leaving exactly 3"
        );
    }

    // Exclusive multimodal turn with EXACTLY 96 prompt tokens (3 full blocks):
    // 2 template + 64 image + 27 text + 3 template = 96 tokens.
    // Prefill saturates 8/8 blocks (0 free!), then AR decode token 1 (pos 96 ->
    // token 97) crosses into block 4 and MUST reclaim LRU `sub-1`.
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let img_text = (0..27usize)
        .map(|k| format!("t{}", 8 + (k + 33) % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let img_res = driver
        .session_start(
            "img-1",
            vec![image_user_message(&red_png, img_text)],
            ChatConfig {
                max_new_tokens: Some(4),
                temperature: Some(0.0),
                reuse_cache: Some(true),
                ..Default::default()
            },
        )
        .expect(
            "AR decode crossing block boundary inside chat barrier must reclaim LRU idle sub-1",
        );
    assert_eq!(img_res.prompt_tokens, 96);
    assert!(img_res.num_tokens > 0);
    assert!(
        !driver.state.inner.rows.contains_key(&sub1_seq)
            && driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(sub1_seq)
                .is_none(),
        "oldest LRU idle peer sub-1 must be evicted when decode crosses into block 4"
    );
    assert!(
        driver.state.inner.rows.contains_key(&sub2_seq)
            && driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(sub2_seq)
                .is_some(),
        "newer idle peer sub-2 must remain live and untouched"
    );

    // Evicted `sub-1` MUST remain a history-only owner and succeed on a later
    // `SessionContinue` by restoring its published row-64 prefix checkpoint!
    assert!(driver.state.owner_sequences.contains_key("sub-1"));
    assert!(driver.state.owner_states.contains_key("sub-1"));
    let sub1_t2 = driver
        .session_continue(
            "sub-1",
            vec![
                text_message("user", sub1_text),
                text_message("assistant", sub1_t1.text),
                text_message("user", "followup t10 t11".into()),
            ],
            sub_cfg,
        )
        .expect("evicted history-only sub-1 must survive SessionContinue via its published prefix checkpoint");
    assert_eq!(
        sub1_t2.cached_tokens, 64,
        "sub-1 SessionContinue must restore its published row-64 prefix checkpoint"
    );
    assert!(sub1_t2.num_tokens > 0);
}

/// Exclusive-barrier DFlash2 speculative verify crossing a KV block boundary
/// mid-turn while parked idle subagents saturate the pool (`0` free blocks):
/// `admit_paged_speculative_decode` fits inside block 3 (prompt = 91 tokens,
/// `91 + 4 = 95 <= 96`), then a mid-turn `DraftStepper::reserve_cycle_lookahead`
/// crossing `96 -> 97+` reclaims LRU `sub-1` via `BarrierKvReclaimer`, runs
/// DFlash2 speculative cycles (`mtp_cycles > 0`), cleans up `sub-1`'s draft
/// lane, preserves newer `sub-2`, and matches greedy AR output bit-for-bit.
#[test]
fn exclusive_dflash2_image_verify_crossing_block_boundary_reclaims_idle_peer() {
    let _host = memory::scoped_fixture_host();
    let (_spec_dir, _, cfg, mut spec_inner) =
        build_multimodal_inner("barrier-dflash2-verify-boundary-spec", true);
    spec_inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 8, 8).unwrap());
    spec_inner.set_draft(Some(multimodal_draft(&cfg))).unwrap();
    let mut spec_driver = MultimodalDriver::new(spec_inner);

    let (_ar_dir, _, _, ar_inner) =
        build_multimodal_inner("barrier-dflash2-verify-boundary-ar", true);
    let mut ar_driver = MultimodalDriver::new(ar_inner);

    let sub_cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        ..Default::default()
    };

    // Park `sub-1` (3 blocks) + `sub-2` (2 blocks) = 5/8 blocks, leaving 3 free.
    let sub1_text = (0..62usize)
        .map(|k| format!("t{}", 8 + k % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let _ = spec_driver
        .session_start(
            "sub-1",
            vec![text_message("user", sub1_text)],
            sub_cfg.clone(),
        )
        .unwrap();
    let sub1_seq = spec_driver.state.owner_sequences["sub-1"];

    let sub2_text = (0..36usize)
        .map(|k| format!("t{}", 8 + (k + 19) % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let _ = spec_driver
        .session_start("sub-2", vec![text_message("user", sub2_text)], sub_cfg)
        .unwrap();
    let sub2_seq = spec_driver.state.owner_sequences["sub-2"];

    {
        let telem = spec_driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap();
        assert_eq!(telem.free_blocks + telem.evictable_blocks, 3);
    }

    // 91-token multimodal prompt (2 + 64 + 22 + 3 = 91): fills blocks 1..3
    // (`0` free blocks left!), `91 + 4 = 95 <= 96` passes initial admission
    // without eviction, then cycle 2+ crosses block 3 -> 4 inside
    // `DraftStepper::reserve_cycle_lookahead` and reclaims LRU `sub-1`.
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let img_text = (0..22usize)
        .map(|k| format!("t{}", 8 + (k + 33) % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let make_img_msgs = || vec![image_user_message(&red_png, img_text.clone())];
    let spec_cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        report_performance: Some(true),
        ..Default::default()
    };
    let ar_cfg = ChatConfig {
        enable_mtp: Some(false),
        ..spec_cfg.clone()
    };

    let spec_res = spec_driver
        .session_start("img-spec", make_img_msgs(), spec_cfg)
        .expect(
            "DFlash2 verify crossing block boundary inside chat barrier must reclaim LRU sub-1",
        );
    let ar_res = ar_driver
        .session_start("img-ar", make_img_msgs(), ar_cfg)
        .unwrap();

    assert_eq!(spec_res.prompt_tokens, 91);
    let perf = spec_res
        .performance
        .as_ref()
        .expect("report_performance must populate metrics");
    assert!(
        perf.mtp_cycles.unwrap_or(0) > 0,
        "exclusive DFlash2 image turn must run speculative verify cycles across block boundary (got {:?})",
        perf.mtp_cycles
    );
    assert_eq!(spec_res.text, ar_res.text);
    assert_eq!(spec_res.raw_text, ar_res.raw_text);
    assert!(
        !spec_driver.state.inner.rows.contains_key(&sub1_seq)
            && spec_driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(sub1_seq)
                .is_none(),
        "oldest LRU sub-1 must be evicted during DFlash2 verify block crossing"
    );
    assert!(
        spec_driver.state.inner.rows.contains_key(&sub2_seq)
            && spec_driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(sub2_seq)
                .is_some(),
        "newer idle sub-2 must remain live and intact"
    );
    assert!(
        spec_driver
            .state
            .inner
            .draft_slot()
            .is_some_and(|slot| !slot.is_drafting(sub1_seq)),
        "evicted sub-1 draft lane must be cleaned up after run_paged_speculative_decode"
    );
}

/// Host-headroom-capped dynamic pool (`6 -> 10` blocks):
/// (a) Unfulfillable prefill (7 blocks needed, headroom cap = 6) fails cleanly
///     WITHOUT wiping either healthy idle peer (`sub-1`, `sub-2`).
/// (b) Unfulfillable decode crossing a block boundary (needs block 7 while
///     headroom cap = 6 and the only idle peer shares its blocks with the active
///     request so `releasable == 0`) fails cleanly WITHOUT wiping the healthy
///     idle peer.
/// (c) Raising headroom cap to 7 lets a 3-block barrier turn evict ONLY oldest
///     `sub-1` (+2 blocks), then grow `6 -> 7` (+1 block) and succeed keeping
///     newer `sub-2` and `sub-3` intact.
#[test]
fn exclusive_barrier_headroom_capped_unfulfillable_decode_and_prefill_preserve_idle_peers() {
    use std::sync::atomic::AtomicU32;

    let _host = memory::scoped_fixture_host();
    let (_dir, _mmproj, cfg, mut inner) =
        build_multimodal_inner("barrier-headroom-unfulfillable", false);
    let headroom_cap = Arc::new(AtomicU32::new(6));
    {
        let mut dyn_adapter = paged::create_with_blocks(&cfg, 6, 10).unwrap();
        dyn_adapter.set_extent_growth(1);
        let cap = Arc::clone(&headroom_cap);
        dyn_adapter.set_grow_headroom_probe_override(Some(Arc::new(move |req| {
            Ok(req.min(cap.load(Ordering::Relaxed)))
        })));
        inner.decoder.paged = Some(dyn_adapter);
    }
    let mut driver = MultimodalDriver::new(inner);

    let turn_cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // Park 3 distinct idle subagents filling 6/6 blocks (2 + 2 + 2 = 6).
    let mut seqs = Vec::new();
    for i in 0..3usize {
        let text = (0..36usize)
            .map(|k| format!("t{}", 8 + (k + i * 11) % 56))
            .collect::<Vec<_>>()
            .join(" ");
        let res = driver
            .session_start(
                &format!("sub-{}", i + 1),
                vec![text_message("user", text)],
                turn_cfg.clone(),
            )
            .unwrap();
        assert!(res.num_tokens > 0);
        seqs.push(driver.state.owner_sequences[&format!("sub-{}", i + 1)]);
    }
    let (sub1_seq, sub2_seq, sub3_seq) = (seqs[0], seqs[1], seqs[2]);
    {
        let telem = driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap();
        assert_eq!(telem.total_blocks, 6);
        assert_eq!(telem.max_total_blocks, 10);
        assert_eq!(telem.free_blocks + telem.evictable_blocks, 0);
    }

    // (a) Unfulfillable prefill needing 7 blocks (209 tokens <= ctx=256) under
    //     headroom cap = 6 MUST fail WITHOUT evicting any healthy idle peer.
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let big_text = (0..140usize)
        .map(|k| format!("t{}", 8 + k % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let err = driver
        .session_start(
            "too-big-prefill",
            vec![image_user_message(&red_png, big_text)],
            turn_cfg.clone(),
        )
        .expect_err("7-block prompt on a headroom-capped 6-block pool must fail");
    assert!(
        err.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded, got: {}",
        err.reason
    );
    for (idx, seq) in [sub1_seq, sub2_seq, sub3_seq].into_iter().enumerate() {
        assert!(
            driver.state.inner.rows.contains_key(&seq)
                && driver
                    .state
                    .inner
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table_for(seq)
                    .is_some(),
            "unfulfillable prefill under host headroom cap must not evict sub-{}",
            idx + 1
        );
    }

    // (b) Raise headroom cap to 7 (can grow +1, NOT +3!): a 3-block image turn
    //     (72 tokens) tries grow +3 (declined: 6+3=9 > 7), evicts ONLY oldest
    //     `sub-1` (+2 blocks, shrinking shortfall 3 -> 1), grows 6 -> 7, and
    //     succeeds keeping BOTH `sub-2` and `sub-3` intact!
    headroom_cap.store(7, Ordering::Relaxed);
    let partial_res = driver
        .session_start(
            "partial-grow-img",
            vec![image_user_message(&red_png, "describe t20 t21".into())],
            turn_cfg.clone(),
        )
        .expect(
            "3-block turn must evict only sub-1, grow 6->7 for remaining shortfall 1, and succeed",
        );
    assert!(partial_res.num_tokens > 0);
    {
        let telem = driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap();
        assert_eq!(
            telem.total_blocks, 7,
            "pool must grow 6 -> 7 after partial eviction shrinks shortfall to 1"
        );
        assert!(
            !driver.state.inner.rows.contains_key(&sub1_seq)
                && driver
                    .state
                    .inner
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table_for(sub1_seq)
                    .is_none(),
            "oldest LRU sub-1 should be evicted"
        );
        assert!(
            driver.state.inner.rows.contains_key(&sub2_seq)
                && driver
                    .state
                    .inner
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table_for(sub2_seq)
                    .is_some(),
            "newer idle sub-2 must remain intact thanks to partial grow after partial eviction"
        );
        assert!(
            driver.state.inner.rows.contains_key(&sub3_seq)
                && driver
                    .state
                    .inner
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table_for(sub3_seq)
                    .is_some(),
            "newest idle sub-3 must remain intact"
        );
    }

    // (c) Unfulfillable `SessionContinue` (`warm == true`) under `headroom_cap = 7`:
    //     `partial-grow-img` holds 3 blocks, `sub-2` holds 2 blocks, `sub-3`
    //     holds 2 blocks (`7/7` blocks). Extending `partial-grow-img` to 8
    //     blocks (`250 <= ctx=256`, needing `+5` blocks while `reclaimable == 4`
    //     and `headroom_cap = 7`) MUST fail with `context_length_exceeded`
    //     WITHOUT evicting either `sub-2` or `sub-3`!
    let huge_followup = (0..170usize)
        .map(|k| format!("t{}", 8 + (k + 3) % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let cont_err = driver
        .session_continue(
            "partial-grow-img",
            vec![
                image_user_message(&red_png, "describe t20 t21".into()),
                text_message("assistant", partial_res.text),
                text_message("user", huge_followup),
            ],
            turn_cfg,
        )
        .expect_err("unfulfillable 8-block SessionContinue at headroom cap=7 must fail");
    assert!(
        cont_err.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded on unfulfillable SessionContinue, got: {}",
        cont_err.reason
    );
    for (label, seq) in [("sub-2", sub2_seq), ("sub-3", sub3_seq)] {
        assert!(
            driver.state.inner.rows.contains_key(&seq)
                && driver
                    .state
                    .inner
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table_for(seq)
                    .is_some(),
            "unfulfillable SessionContinue under host headroom cap MUST NOT wipe {label}"
        );
    }

    // (d) Unfulfillable decode crossing a block boundary under headroom cap = 7:
    //     Park an idle image owner `shared-img-peer` whose entire 3-block live
    //     table (`[0..96)`) is committed and shared with a row-96 prefix
    //     checkpoint (`releasable_blocks_of(&[img_peer_seq]) == 0` once
    //     `full-img-unfulfillable-decode` resumes at row 96!). Extending
    //     `full-img-unfulfillable-decode` to EXACTLY 224 tokens (7/7 blocks
    //     saturated!) makes decode token 1 (`225 -> block 8`) hit `headroom_cap = 7`
    //     with `available == 0` and `reclaimable == 0` -> MUST fail cleanly with
    //     `context_length_exceeded` WITHOUT wiping `shared-img-peer`!
    driver.release_owner("partial-grow-img");
    driver.release_owner("sub-2");
    driver.release_owner("sub-3");
    driver.state.inner.decoder.prefill_window_pin = Some(32);
    driver.state.inner.decoder.refresh_prefill_window();

    // 2 template + 64 image + 30 text + 3 template = 99 prompt tokens ->
    // publishes row-96 replay checkpoint (`[0..96)` = 3 committed blocks) plus
    // 3 tokens in block 4; rolling back those 3 uncommitted tail tokens leaves
    // `shared-img-peer` holding ONLY the 3 committed blocks (`[0..96)`).
    let img_prefix_text = (0..30usize)
        .map(|k| format!("t{}", 8 + k % 56))
        .collect::<Vec<_>>()
        .join(" ");
    let img_peer_res = driver
        .session_start(
            "shared-img-peer",
            vec![image_user_message(&red_png, img_prefix_text.clone())],
            ChatConfig {
                max_new_tokens: Some(1),
                temperature: Some(0.0),
                reuse_cache: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(img_peer_res.prompt_tokens, 99);
    let img_peer_seq = driver.state.owner_sequences["shared-img-peer"];
    {
        let (mut toks97, keys96) = {
            let entry = driver
                .state
                .inner
                .prefix_states
                .store
                .entries()
                .find(|entry| entry.depth() == 96)
                .expect("shared-img-peer must publish a row-96 replay checkpoint");
            (entry.tokens().to_vec(), entry.extra_keys().to_vec())
        };
        toks97.push(0);
        let adapter = driver.state.inner.decoder.paged.as_mut().unwrap();
        adapter.release_request_for(img_peer_seq).unwrap();
        adapter.begin_request(img_peer_seq).unwrap();
        let plan = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                img_peer_seq,
                &toks97,
                96,
                false,
                &keys96,
                0,
                false,
                96,
            )
            .unwrap();
        assert_eq!(plan.cached_prefix_len, 96);
        assert_eq!(
            adapter.block_table_for(img_peer_seq).unwrap().num_blocks(),
            3,
            "shared-img-peer must hold only its 3 committed replay blocks [0..96)"
        );
    }

    // `full-img-unfulfillable-decode` resumes at row 96 (sharing ALL 3 of
    // `shared-img-peer`'s blocks!) and fills blocks 4..7 to EXACTLY 224 tokens
    // (`7/7` saturated, `releasable_blocks_of(&[img_peer_seq]) == 0`). Decode
    // token 1 (`225 -> block 8`) must fail cleanly WITHOUT wiping `shared-img-peer`.
    let peer_reply_tokens = driver
        .state
        .inner
        .tokenizer
        .encode_sync(&img_peer_res.text, Some(false))
        .unwrap()
        .len();
    let pad_len = 224usize - (99 + peer_reply_tokens + 6);
    let pad_text = (0..pad_len)
        .map(|k| format!("t{}", 8 + (k + 5) % 56))
        .collect::<Vec<_>>()
        .join(" ");
    // Ensure greedy prefill sample does not short-circuit on `<eos>` before
    // `Step::paged_step` executes token 1 (position 224 -> block 8).
    Arc::make_mut(&mut driver.state.inner.decoder.config).eos_token_id = 63;
    driver.state.inner.defaults.eos_token_ids.clear();
    let decode_err = driver
        .session_start(
            "full-img-unfulfillable-decode",
            vec![
                image_user_message(&red_png, img_prefix_text),
                text_message("assistant", img_peer_res.text),
                text_message("user", pad_text),
            ],
            ChatConfig {
                max_new_tokens: Some(3),
                temperature: Some(0.0),
                reuse_cache: Some(true),
                ..Default::default()
            },
        )
        .expect_err(
            "unfulfillable decode at headroom cap=7 with 0 releasable peer blocks must fail",
        );
    assert!(
        decode_err.reason.contains("context_length_exceeded")
            && decode_err.reason.contains("paged decode could not reserve"),
        "expected paged decode context_length_exceeded on unfulfillable decode, got: {}",
        decode_err.reason
    );
    assert!(
        driver.state.inner.rows.contains_key(&img_peer_seq)
            && driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(img_peer_seq)
                .is_some(),
        "unfulfillable decode under host headroom cap MUST NOT wipe shared-img-peer"
    );
}
