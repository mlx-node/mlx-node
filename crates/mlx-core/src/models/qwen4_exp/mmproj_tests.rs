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
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        _pool_guard: None,
        memory_plan: crate::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(Vec::new()),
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
    let est = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(estimate_qwen4_exp_context_window(
            model_path.to_string_lossy().into_owned(),
            None,
        ))
        .expect("estimate_qwen4_exp_context_window must not fail on a truncated optional mmproj");
    if let Some(estimate) = est {
        assert!(estimate.window_tokens > 0);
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
