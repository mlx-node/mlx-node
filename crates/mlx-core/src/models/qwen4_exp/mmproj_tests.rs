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
    write_multimodal_qwen4_gguf_with_context(dst, 256);
}

fn write_multimodal_qwen4_gguf_with_context(dst: &Path, context_length: u32) {
    let src = fixture().join("bf16/paged/model.gguf");
    write_multimodal_qwen4_gguf_from_with_context(&src, dst, context_length);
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
    let _host = memory::scoped_fixture_host();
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
        saved_history: SavedHistory::default(),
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
        media_specs: std::collections::HashMap::new(),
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
        inner.decoder.rope_delta != 0 && inner.decoder.media_prompt_len > 0,
        "image turn must populate 3-axis M-RoPE delta and media_prompt_len"
    );
    assert!(
        inner.decoder.positions.is_empty(),
        "decoder.positions must be freed once prefill passes index_clear_row"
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
    let turn1_history = inner.cached_token_history().to_vec();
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
    assert!(inner.cached_token_history().starts_with(&turn1_history));
    assert!(inner.cached_token_history().len() > turn1_history.len());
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
/// Clone `src` with expanded `vocab_size` (> `IMAGE_TOKEN_ID = 248056`),
/// `context_length`, and M-RoPE `dimension_sections = [1, 1, 0, 0]`.
fn write_multimodal_qwen4_gguf_from_with_context(src: &Path, dst: &Path, context_length: u32) {
    let parsed = parse_gguf(src).unwrap();
    let raw_file = fs::read(src).unwrap();
    let target_vocab = 248_064usize;

    let mut metadata: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| {
            if k == "qwen4exp.context_length" {
                (k.clone(), GgufMetaValue::Uint32(context_length))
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

/// Tokenizer matching the expanded multimodal fixture with real Qwen VL
/// `<|vision_start|> <|image_pad|> <|vision_end|>` per-image wrappers so
/// multi-image prompts across one or more turns emit one distinct image run
/// per image (matching released Qwen3.8-Flash-Next templates).
fn multimodal_multi_image_test_tokenizer(dir: &Path) -> Arc<Qwen3Tokenizer> {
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
            62 => "<|vision_start|>".to_string(),
            63 => "<|vision_end|>".to_string(),
            _ => format!("t{i}"),
        };
        vocab.insert(tok, serde_json::json!(i));
    }
    vocab.insert("<|image_pad|>".to_string(), serde_json::json!(248056u32));
    let added = serde_json::json!([
        {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 62, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 63, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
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
    let template = "{% for message in messages %}<|im_start|> {{ message.role }} {% if message.content is string %}{{ message.content }}{% else %}{% for item in message.content %}{% if item.type == 'image' %}<|vision_start|> <|image_pad|> <|vision_end|> {% else %}{{ item.text }} {% endif %}{% endfor %}{% endif %} <|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}";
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

fn open_multimodal_inner_at_with_tokenizer(
    dir: &Path,
    direct: bool,
    vision_wrappers: bool,
) -> (config::Config, Inner) {
    let model_path = dir.join("model.gguf");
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
    let tokenizer = if vision_wrappers {
        multimodal_multi_image_test_tokenizer(dir)
    } else {
        multimodal_test_tokenizer(dir)
    };
    // Assistant opening `<|im_start|> assistant` matches both test tokenizers.
    let open = vec![0u32, 4u32];
    let inner = Inner {
        decoder,
        tokenizer,
        defaults: Default::default(),
        saved_history: SavedHistory::default(),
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
        media_specs: std::collections::HashMap::new(),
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
    (cfg, inner)
}

fn build_multimodal_inner_with_context(
    name: &str,
    direct: bool,
    context_length: u32,
) -> (TestDir, PathBuf, config::Config, Inner) {
    build_multimodal_inner_with_options(name, direct, context_length, true)
}

fn build_multimodal_inner_with_options(
    name: &str,
    direct: bool,
    context_length: u32,
    vision_wrappers: bool,
) -> (TestDir, PathBuf, config::Config, Inner) {
    let dir = TestDir::new(name);
    let model_path = dir.0.join("model.gguf");
    if direct {
        let base = dir.0.join("base-direct.gguf");
        let _ = super::write_direct_gguf_fixture(&base);
        write_multimodal_qwen4_gguf_from_with_context(&base, &model_path, context_length);
    } else {
        write_multimodal_qwen4_gguf_with_context(&model_path, context_length);
    }
    let mmproj_path = dir.0.join("mmproj-BF16.gguf");
    fs::write(
        &mmproj_path,
        build_qwen4_mmproj_gguf(32, Some(vec![false]), false, None, true, false),
    )
    .unwrap();
    let (cfg, inner) = open_multimodal_inner_at_with_tokenizer(&dir.0, direct, vision_wrappers);
    (dir, mmproj_path, cfg, inner)
}

fn build_multimodal_inner(name: &str, direct: bool) -> (TestDir, PathBuf, config::Config, Inner) {
    build_multimodal_inner_with_options(name, direct, 256, false)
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

    /// Disable wall-clock `decode_share` pacing (same pattern as
    /// `inkling2_dflash2_auto_sampled_staggered_arrival_no_mid_turn_hol_blocking`
    /// in `hybrid_scheduler.rs`) for tests that assert concurrent decode
    /// occupancy (`max_batch_occupancy >= 2`) rather than decode-debt pacing.
    /// Under CI jitter or cold Metal shader compile, prefill wall-clock spikes
    /// can inflate `decode_debt_ms` enough to starve a concurrent turn's
    /// prefill past a short `max_new_tokens` text peer.
    fn disable_decode_share(&mut self) {
        self.state.set_decode_share_for_test(0.0);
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

fn images_user_message(pngs: &[Vec<u8>], text: String) -> ChatMessage {
    ChatMessage {
        role: "user".into(),
        content: text,
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: Some(pngs.iter().map(|p| p.clone().into()).collect()),
        audio: None,
    }
}

fn distinct_32x32_png(id: u32) -> Vec<u8> {
    encode_solid_png(
        32,
        32,
        [
            (id & 0xFF) as u8,
            ((id >> 8) & 0xFF) as u8,
            ((id >> 16) & 0xFF) as u8,
        ],
    )
}

fn distinct_32x32_pngs(count: usize, start_id: u32) -> Vec<Vec<u8>> {
    (0..count)
        .map(|i| distinct_32x32_png(start_id + i as u32))
        .collect()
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
        saved_history: SavedHistory::default(),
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
        media_specs: std::collections::HashMap::new(),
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
    for (bytes, digest) in admitted.images.iter().zip(&digests) {
        if !inner.vision.touch_validated_digest(digest) {
            crate::vision::validate::validate_image_bytes_slice(bytes).unwrap();
            inner.vision.record_validated_digest(*digest);
        }
    }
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
        encoded_features: None,
        positions,
        delta,
        digests,
        image_runs,
        image_token_positions,
        last_image_end,
        cache_salt: 0,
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
    let make_unfulfillable_msgs = || {
        vec![
            image_user_message(&red_png, img_prefix_text.clone()),
            text_message("assistant", img_peer_res.text.clone()),
            text_message("user", pad_text.clone()),
        ]
    };
    let unfulfillable_cfg = ChatConfig {
        max_new_tokens: Some(3),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    // On the shared scheduler, the cached-image follow-up is rejected up front
    // at admission (booking 8 blocks > pool 7) without wiping `shared-img-peer`.
    let sched_err = driver
        .session_start(
            "full-img-unfulfillable-decode-sched",
            make_unfulfillable_msgs(),
            unfulfillable_cfg.clone(),
        )
        .expect_err("unfulfillable 8-block scheduled cached-image turn must fail at admission");
    assert!(
        sched_err.reason.contains("context_length_exceeded"),
        "expected scheduled context_length_exceeded, got: {}",
        sched_err.reason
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
        "unfulfillable scheduled cached-image turn MUST NOT wipe shared-img-peer"
    );

    // On the exclusive barrier (`enabled = false`), the same 224-token prompt
    // prefills 7/7 blocks and fails on decode token 1 (`225 -> block 8`) with
    // `"paged decode could not reserve"` without wiping `shared-img-peer`.
    driver.state.set_enabled_for_test(false);
    let decode_err = driver
        .session_start(
            "full-img-unfulfillable-decode",
            make_unfulfillable_msgs(),
            unfulfillable_cfg,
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

struct StreamCapture {
    progress: Arc<crate::engine::progress::TurnProgress>,
    rx: tokio::sync::mpsc::Receiver<Result<crate::engine::types::ChatStreamChunk>>,
    done: Option<crate::engine::types::ChatStreamChunk>,
    snaps: Vec<crate::engine::types::ChatStreamProgress>,
}

impl StreamCapture {
    fn poll(&mut self) -> bool {
        while let Ok(chunk) = self.rx.try_recv() {
            let chunk = chunk.unwrap_or_else(|err| panic!("stream turn failed: {}", err.reason));
            if chunk.done {
                self.done = Some(chunk);
            }
        }
        self.done.is_some()
    }

    fn poll_err(&mut self) -> Option<napi::Error> {
        while let Ok(chunk) = self.rx.try_recv() {
            match chunk {
                Ok(chunk) if chunk.done => {
                    self.done = Some(chunk);
                }
                Ok(_) => {}
                Err(err) => return Some(err),
            }
        }
        None
    }

    fn done(&self) -> &crate::engine::types::ChatStreamChunk {
        self.done.as_ref().expect("stream finished")
    }
}

impl MultimodalDriver {
    fn enqueue_stream_start(
        &self,
        owner: &str,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> StreamCapture {
        let (plumbing, rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let cmd = crate::engine::cmd::ChatCmd::StreamSessionStart {
            messages,
            config: ChatConfig {
                cache_owner_id: Some(owner.to_string()),
                ..config
            },
            stream_tx: plumbing.stream_tx,
            cancelled: plumbing.cancelled,
        };
        self.sender.send(ModelCommand::from_chat(cmd)).unwrap();
        StreamCapture {
            progress: Arc::clone(&plumbing.handle.progress),
            rx,
            done: None,
            snaps: Vec::new(),
        }
    }

    fn enqueue_stream_continue(
        &self,
        owner: &str,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> StreamCapture {
        let (plumbing, rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let cmd = crate::engine::cmd::ChatCmd::StreamSessionContinue {
            messages,
            config: ChatConfig {
                cache_owner_id: Some(owner.to_string()),
                ..config
            },
            stream_tx: plumbing.stream_tx,
            cancelled: plumbing.cancelled,
        };
        self.sender.send(ModelCommand::from_chat(cmd)).unwrap();
        StreamCapture {
            progress: Arc::clone(&plumbing.handle.progress),
            rx,
            done: None,
            snaps: Vec::new(),
        }
    }

    fn drive_streams(&mut self, streams: &mut [&mut StreamCapture]) -> usize {
        let mut peak_running = 0usize;
        for _ in 0..4096 {
            if streams.iter_mut().all(|s| s.poll()) {
                return peak_running;
            }
            assert!(matches!(
                self.state.drive(&mut self.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            peak_running = peak_running.max(self.state.running_len_for_test());
            for s in streams.iter_mut() {
                if !s.poll() {
                    s.snaps.push(s.progress.snapshot());
                }
            }
        }
        panic!("streams did not finish within drive budget");
    }
}

/// Multi-turn cached-image concurrency (Shape 2 `StreamSessionStart`):
/// Turn 1 (cold image, exclusive) publishes row-96 media prefix -> Turn 2
/// (`StreamSessionStart`, same image + new text) runs CONCURRENTLY alongside a
/// text-only lane in the shared 4-lane scheduler with zero ViT work, zero
/// exclusive drain wait, bit-exact parity vs exclusive reference, accurate
/// `prompt_parts.images` & `cached_tokens`, and publishes a deeper media cell
/// so Turn 3 reuses Turn 2's deeper prefix.
#[test]
fn cached_image_followup_runs_concurrently_with_text_lane_and_publishes_deeper_prefix() {
    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    // Primary 4-lane scheduler: Turn 1 (cold image, exclusive barrier).
    let (_dir, _, _, inner) = build_multimodal_inner("sched-cached-img-conc", true);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();
    let mut t1 = driver.enqueue_stream_start("img-1", make_turn1(), cfg.clone());
    driver.drive_streams(&mut [&mut t1]);
    let t1_done = t1.done().clone();
    assert_eq!(t1_done.cached_tokens, Some(0));
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);

    // Release Turn 1 owner and drop vision encoder + cache so Turn 2 MUST hit
    // the stored media prefix cell without reloading ViT.
    driver.release_owner("img-1");
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    // Build Turn 2 with enough new tokens after row 96 to publish a deeper
    // media replay checkpoint past row 96 (e.g., row 128).
    let extra_turn2_text: String = (8..40u32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let make_turn2 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1_done.text.clone()),
            text_message("user", extra_turn2_text.clone()),
        ]
    };

    // Exclusive reference for Turn 2 (bit-exact oracle).
    let (_ref_dir, _, _, ref_inner) = build_multimodal_inner("sched-cached-img-ref", true);
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let mut ref_t2 = ref_driver.enqueue_stream_start("ref-2", make_turn2(), cfg.clone());
    ref_driver.drive_streams(&mut [&mut ref_t2]);
    let ref_done = ref_t2.done().clone();

    // Enqueue Turn 2 (`StreamSessionStart`, cached image) CONCURRENTLY with a
    // plain text lane on the shared 4-lane scheduler.
    let mut t2 = driver.enqueue_stream_start("img-2", make_turn2(), cfg.clone());
    let mut peer = driver.enqueue_stream_start(
        "text-peer",
        vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
        cfg.clone(),
    );
    let peak_running = driver.drive_streams(&mut [&mut t2, &mut peer]);
    let t2_done = t2.done().clone();

    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 || peak_running >= 2,
        "cached-image Turn 2 must run concurrently with text peer (max_batch_occupancy={}, peak_running={})",
        driver.state.max_batch_occupancy_for_test(),
        peak_running
    );
    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2,
        "cached-image Turn 2 and text peer must share batched decode waves (got {})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        t2.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "cached-image Turn 2 must never enter exclusive drain: {:?}",
        t2.snaps
    );
    assert!(
        driver.state.inner.vision.encoder().is_none(),
        "scheduled cached-image Turn 2 must skip Vision::load"
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    assert_eq!(t2_done.text, ref_done.text);
    assert_eq!(t2_done.raw_text, ref_done.raw_text);
    assert_eq!(t2_done.cached_tokens, Some(96));
    assert_eq!(t2_done.prompt_tokens, ref_done.prompt_tokens);
    assert!(
        t2_done.prompt_tokens.unwrap_or(0) > 96,
        "Turn 2 prompt_tokens must include expanded image tokens + follow-up text: {:?}",
        t2_done.prompt_tokens
    );
    assert_eq!(t2_done.prompt_parts, ref_done.prompt_parts);
    assert!(
        driver.state.inner.media_specs.is_empty(),
        "media_specs must be cleared after Turn 2 completes"
    );

    // Verify Turn 2 published a deeper media prefix cell (> 96) that Turn 3 reuses.
    let max_media_depth = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .filter(|e| e.ram().is_some_and(|c| c.is_media()))
        .map(|e| e.depth())
        .max()
        .unwrap_or(0);
    assert!(
        max_media_depth > 96,
        "scheduled cached-image Turn 2 must publish a deeper media cell past row 96 (got {max_media_depth})"
    );

    driver.release_owner("img-2");
    let mut turn3_msgs = make_turn2();
    turn3_msgs.push(text_message("assistant", t2_done.text));
    turn3_msgs.push(text_message("user", "followup t22 t23 t24".into()));
    let mut t3 = driver.enqueue_stream_start("img-3", turn3_msgs, cfg);
    driver.drive_streams(&mut [&mut t3]);
    let t3_done = t3.done();
    assert!(
        t3_done.cached_tokens.unwrap_or(0) > 96,
        "Turn 3 must reuse Turn 2's deeper media cell (got {:?})",
        t3_done.cached_tokens
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
}

/// Shape 1 (`StreamSessionContinue`) with a live cached image runs concurrently
/// alongside a text-only lane in the shared 4-lane scheduler without reloading
/// ViT and matches the exclusive reference bit-for-bit.
#[test]
fn shape1_cached_image_continue_runs_concurrently_with_text_lane() {
    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1_msgs = || vec![image_user_message(&red_png, "describe".into())];

    // Primary 4-lane scheduler: Turn 1 cold image (keep owner live!).
    let (_dir, _, _, inner) = build_multimodal_inner("sched-shape1-conc", true);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();
    let t1 = driver
        .session_start(
            "img-live",
            make_turn1_msgs(),
            ChatConfig {
                max_new_tokens: Some(4),
                ..cfg.clone()
            },
        )
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", t1.text.clone()),
            text_message("user", "followup t15 t16 t17".into()),
        ]
    };

    // Exclusive reference for Shape 1 continue.
    let (_ref_dir, _, _, ref_inner) = build_multimodal_inner("sched-shape1-ref", true);
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let ref_t1 = ref_driver
        .session_start(
            "ref-live",
            make_turn1_msgs(),
            ChatConfig {
                max_new_tokens: Some(4),
                ..cfg.clone()
            },
        )
        .unwrap();
    assert_eq!(ref_t1.text, t1.text);
    let mut ref_t2 = ref_driver.enqueue_stream_continue("ref-live", make_turn2_msgs(), cfg.clone());
    ref_driver.drive_streams(&mut [&mut ref_t2]);
    let ref_done = ref_t2.done().clone();

    // Enqueue Shape 1 `StreamSessionContinue` concurrently with a text lane.
    let mut cont = driver.enqueue_stream_continue("img-live", make_turn2_msgs(), cfg.clone());
    let mut peer = driver.enqueue_stream_start(
        "text-peer",
        vec![text_message("user", "t20 t21 t22 t23 t24".into())],
        cfg,
    );
    driver.drive_streams(&mut [&mut cont, &mut peer]);
    let cont_done = cont.done();

    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2,
        "Shape 1 cached-image continue must decode concurrently with text lane (got {})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        cont.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "Shape 1 continue must never drain exclusively: {:?}",
        cont.snaps
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    assert!(cont_done.cached_tokens.unwrap_or(0) > 0);
    assert_eq!(cont_done.text, ref_done.text);
    assert_eq!(cont_done.raw_text, ref_done.raw_text);
}

/// Fallback on miss without erroring:
/// (a) brand-new image, (b) 1-pixel mutated image (same geometry, different digest),
/// (c) media prefix evicted while parked in `self.held` before `admit_prepared`.
#[test]
fn cached_image_fallback_on_new_image_mutated_byte_and_parked_eviction() {
    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let mutated_red_png = encode_solid_png(64, 64, [221, 30, 30]);
    assert_ne!(red_png, mutated_red_png);

    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_msgs = |png: &[u8]| {
        vec![
            image_user_message(png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("sched-img-fallback", true);
    let mut driver = MultimodalDriver::new(inner);

    // Seed Turn 1 with `red_png` so `may_admit_cached_media` returns true.
    let t1 = driver
        .session_start("seed-red", make_msgs(&red_png), cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("seed-red");

    // (a) Brand-new different image (`blue_png`) probes, misses, and falls back
    //     cleanly to exclusive barrier without erroring.
    let blue_res = driver
        .session_start("new-blue", make_msgs(&blue_png), cfg.clone())
        .expect("brand-new image must fall back to exclusive without error");
    assert_eq!(blue_res.cached_tokens, 0);
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);
    assert!(driver.state.inner.media_specs.is_empty());

    let (_cold_b_dir, _, _, cold_b_inner) =
        build_multimodal_inner("sched-img-fallback-blue-ref", true);
    let mut cold_b = MultimodalDriver::new(cold_b_inner);
    cold_b.state.set_enabled_for_test(false);
    let blue_ref = cold_b
        .session_start("ref-blue", make_msgs(&blue_png), cfg.clone())
        .unwrap();
    assert_eq!(blue_res.text, blue_ref.text);
    assert_eq!(blue_res.raw_text, blue_ref.raw_text);

    // (b) Mutated 1 pixel byte in `red_png` (same geometry, different digest)
    //     misses and falls back cleanly to exclusive without erroring.
    let mut_res = driver
        .session_start("mutated-red", make_msgs(&mutated_red_png), cfg.clone())
        .expect("mutated image must fall back to exclusive without error");
    assert_eq!(mut_res.cached_tokens, 0);
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 3);
    assert!(driver.state.inner.media_specs.is_empty());

    // (c) Media prefix evicted WHILE parked in `self.held` before `admit_prepared`.
    driver.release_owner("new-blue");
    driver.release_owner("mutated-red");
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    let make_parked_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1.text.clone()),
            text_message("user", "followup t20 t21".into()),
        ]
    };
    let (plumbing, rx) = crate::engine::napi_glue::chat_stream_plumbing();
    let parked_cmd = crate::engine::cmd::ChatCmd::StreamSessionStart {
        messages: make_parked_msgs(),
        config: ChatConfig {
            cache_owner_id: Some("parked-red".to_string()),
            ..cfg.clone()
        },
        stream_tx: plumbing.stream_tx,
        cancelled: plumbing.cancelled,
    };
    assert!(
        driver.state.park_prepared_in_held_for_test(parked_cmd),
        "Turn 2 must initially prepare as a cached-media turn and park in `self.held`"
    );
    assert!(
        !driver.state.inner.media_specs.is_empty(),
        "prepared cached-media turn must hold its media_specs while parked"
    );

    // Evict ALL prefix states and purge KV prefix cache while the turn is parked!
    driver.state.inner.prefix_states.reset(false);
    driver
        .state
        .inner
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .release_request_and_purge_prefix_cache()
        .unwrap();

    let mut parked_cap = StreamCapture {
        progress: Arc::clone(&plumbing.handle.progress),
        rx,
        done: None,
        snaps: Vec::new(),
    };
    driver.drive_streams(&mut [&mut parked_cap]);
    let parked_done = parked_cap.done();
    assert_eq!(
        parked_done.cached_tokens,
        Some(0),
        "evicted parked cached-media turn must fall back to exclusive cold ViT replay"
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 4);
    assert!(
        driver.state.inner.media_specs.is_empty(),
        "media_specs must be cleaned up after parked-eviction fallback"
    );

    let (_cold_p_dir, _, _, cold_p_inner) =
        build_multimodal_inner("sched-img-fallback-parked-ref", true);
    let mut cold_p = MultimodalDriver::new(cold_p_inner);
    cold_p.state.set_enabled_for_test(false);
    let parked_ref = cold_p
        .session_start("ref-parked", make_parked_msgs(), cfg)
        .unwrap();
    assert_eq!(parked_done.text, parked_ref.text);
    assert_eq!(
        parked_done.raw_text.as_deref(),
        Some(parked_ref.raw_text.as_str())
    );
}

/// DFlash2 stays speculative on a scheduled cached-image lane mixed with a
/// text lane, while Native MTP downgrades cleanly to AR on Shape 2.
#[test]
fn scheduled_cached_image_dflash2_speculative_and_native_mtp_ar_downgrade() {
    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    // (a) DFlash2 mixed scheduled batch: cached-image lane + text lane.
    {
        let (_spec_dir, _, cfg, mut spec_inner) =
            build_multimodal_inner("sched-img-dflash2-mix", true);
        spec_inner.set_draft(Some(multimodal_draft(&cfg))).unwrap();
        let mut spec_driver = MultimodalDriver::new(spec_inner);

        let (_ar_dir, _, _, ar_inner) = build_multimodal_inner("sched-img-dflash2-ar-ref", true);
        let mut ar_driver = MultimodalDriver::new(ar_inner);
        ar_driver.state.set_enabled_for_test(false);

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

        let t1 = spec_driver
            .session_start("df-1", make_turn1(), spec_cfg.clone())
            .unwrap();
        spec_driver.release_owner("df-1");
        spec_driver
            .state
            .inner
            .vision
            .drop_encoder_and_cache_for_test();

        let make_turn2 = || {
            vec![
                image_user_message(&red_png, "describe".into()),
                text_message("assistant", long_user_prompt_text()),
                text_message("user", "t10 t11 t12".into()),
                text_message("assistant", t1.text.clone()),
                text_message("user", "followup t15 t16".into()),
            ]
        };
        let ar_t2 = ar_driver
            .session_start("ar-2", make_turn2(), ar_cfg)
            .unwrap();

        let mut img_lane = spec_driver.enqueue_stream_start("df-2", make_turn2(), spec_cfg.clone());
        let mut txt_lane = spec_driver.enqueue_stream_start(
            "df-text",
            vec![text_message("user", "t18 t19 t20 t21 t22".into())],
            spec_cfg,
        );
        let peak_running = spec_driver.drive_streams(&mut [&mut img_lane, &mut txt_lane]);
        let img_done = img_lane.done();
        let txt_done = txt_lane.done();

        assert!(
            peak_running >= 2,
            "DFlash2 cached-image lane and text lane must run concurrently (peak_running={peak_running})"
        );
        assert!(spec_driver.state.inner.vision.encoder().is_none());
        assert_eq!(spec_driver.state.inner.vision.encoder_forward_calls(), 1);
        assert!(img_done.cached_tokens.unwrap_or(0) >= 96);
        assert!(
            img_done
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0)
                > 0,
            "scheduled cached-image lane with DFlash2 must stay speculative: {:?}",
            img_done.performance
        );
        assert!(
            txt_done
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0)
                > 0,
            "concurrent text lane with DFlash2 must also stay speculative: {:?}",
            txt_done.performance
        );
        assert_eq!(img_done.text, ar_t2.text);
        assert_eq!(img_done.raw_text.as_deref(), Some(ar_t2.raw_text.as_str()));
    }

    // (b) Native MTP downgrades cleanly to AR on Shape 2 scheduled cached-image turn.
    {
        use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
        use crate::engine::plan::{DecoderPlan, MediaCapabilities, SpeculativeKind};

        let (_mtp_dir, _, _, mut mtp_inner) =
            build_multimodal_inner("sched-img-native-mtp-downgrade", true);
        mtp_inner.has_mtp = true;
        let exec = mtp_inner.execution_plan();
        assert_eq!(
            exec.speculative.map(|s| s.kind),
            Some(SpeculativeKind::NativeMtp)
        );
        let mut mtp_driver = MultimodalDriver::new(mtp_inner);

        let mtp_cfg = ChatConfig {
            max_new_tokens: Some(6),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            report_performance: Some(true),
            ..Default::default()
        };
        let t1 = mtp_driver
            .session_start("mtp-1", make_turn1(), mtp_cfg.clone())
            .unwrap();
        mtp_driver.release_owner("mtp-1");
        mtp_driver
            .state
            .inner
            .vision
            .drop_encoder_and_cache_for_test();

        let make_turn2 = || {
            vec![
                image_user_message(&red_png, "describe".into()),
                text_message("assistant", long_user_prompt_text()),
                text_message("user", "t10 t11 t12".into()),
                text_message("assistant", t1.text.clone()),
                text_message("user", "followup t15 t16".into()),
            ]
        };

        // Direct `try_prepare_cached_media_turn` check: re-resolved plan has
        // `context_media = IMAGES` and `decoder = Autoregressive` (Native MTP downgraded).
        {
            let mut admitted = admit_paged_turn(
                &mut mtp_driver.state.inner,
                make_turn2(),
                mtp_cfg.clone(),
                TurnKind::Start,
                true,
            )
            .unwrap();
            let hit = mtp_driver
                .state
                .inner
                .try_prepare_cached_media_turn(99, &mut admitted, true)
                .unwrap();
            assert!(hit, "Shape 2 must hit cached row-96 media prefix");
            assert_eq!(admitted.plan.context_media, MediaCapabilities::IMAGES);
            assert_eq!(admitted.plan.decoder, DecoderPlan::Autoregressive);
            mtp_driver.state.inner.clear_scheduled_media_spec(99);
        }

        // End-to-end Turn 2 on Native MTP inner succeeds cleanly on scheduled AR.
        let mut t2 = mtp_driver.enqueue_stream_start("mtp-2", make_turn2(), mtp_cfg);
        mtp_driver.drive_streams(&mut [&mut t2]);
        let t2_done = t2.done();
        assert!(t2_done.cached_tokens.unwrap_or(0) >= 96);
        assert!(mtp_driver.state.inner.vision.encoder().is_none());
        assert_eq!(mtp_driver.state.inner.vision.encoder_forward_calls(), 1);
        assert_eq!(
            t2_done
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0),
            0,
            "Native MTP must run AR (0 speculative cycles) on cached-image Shape 2"
        );

        let (_ar_dir, _, _, ar_inner) = build_multimodal_inner("sched-img-native-mtp-ar-ref", true);
        let mut ar_driver = MultimodalDriver::new(ar_inner);
        ar_driver.state.set_enabled_for_test(false);
        let ar_ref = ar_driver
            .session_start(
                "ar-ref",
                make_turn2(),
                ChatConfig {
                    max_new_tokens: Some(6),
                    temperature: Some(0.0),
                    reuse_cache: Some(true),
                    enable_mtp: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(t2_done.text, ar_ref.text);
        assert_eq!(t2_done.raw_text.as_deref(), Some(ar_ref.raw_text.as_str()));
    }
}

/// Covers:
/// 1. Unconditional cold-placeholder safety guard even when `decoder.media_digests` is empty.
/// 2. `prepare_cached_media_prefix` returns `FallbackExclusive` without mutation on miss.
/// 3. Cached-image lanes are non-preemptible (`seq_preemptible == false`) so Legacy
///    victim selection skips a newer media lane and preempts the older text lane.
/// 4. A real cold-image exclusive barrier turn draining an active text lane on the
///    4-lane `qwen4_exp` scheduler reports `phase == "slot"`,
///    `slot_reason == Some("exclusive")`, `slot_ms > 0`, and clears `slot_reason`
///    once it begins/finishes.
#[test]
fn cold_placeholder_safety_guard_non_preemptible_media_lane_and_exclusive_drain_progress() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, HybridSchedulerBackend};

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);

    // 1 & 2. Unconditional cold-placeholder safety guard & `FallbackExclusive`.
    {
        let (_dir, _, _, mut inner) = build_multimodal_inner("cold-placeholder-guard", true);
        assert!(inner.decoder.media_digests.is_empty());
        assert!(inner.media_prefill.is_none());
        assert!(inner.media_specs.is_empty());

        let bad_tokens = vec![1, 2, IMAGE_TOKEN_ID as u32, 3, 4];
        inner.activate_paged_seq(1).unwrap();
        let err = inner
            .prime_prefix_state(&bad_tokens, true, 32, &[], 0)
            .err()
            .expect("prime_prefix_state must unconditionally refuse cold-prefilling IMAGE_TOKEN_ID even with empty media_digests");
        assert!(
            err.reason
                .contains("image placeholders without image payloads"),
            "unexpected error: {}",
            err.reason
        );
        assert!(inner.decoder.history.is_empty());

        // With a `media_spec` present but no covering cell, `prepare_cached_media_prefix`
        // returns `FallbackExclusive` cleanly without mutating decoder state.
        let (expanded, spec) =
            media::plan_cached_media_prefix(&bad_tokens, std::slice::from_ref(&red_png))
                .expect("header-only plan succeeds");
        inner.media_specs.insert(2, spec);
        let outcome = inner
            .prepare_cached_media_prefix(2, &expanded, &[], true, 0, 32, false)
            .expect("prepare_cached_media_prefix returns Ok(FallbackExclusive) on miss");
        assert!(matches!(
            outcome,
            CachedMediaPrefixOutcome::FallbackExclusive
        ));
        assert!(inner.decoder.history.is_empty());
        inner.clear_scheduled_media_spec(2);
    }

    // 3. Non-preemptibility: media lane (seq 2, newer) is skipped; text lane (seq 1, older) is preempted.
    {
        use crate::engine::scheduler::{
            RowStepResult, Scheduler, SchedulerAction, StepExecutor, StepPlan, StepResult,
            TurnState,
        };
        struct BlockAllExecutor;
        impl StepExecutor<()> for BlockAllExecutor {
            type Error = Error;
            fn execute(
                &mut self,
                plan: &StepPlan,
                _turns: &mut [TurnState<()>],
            ) -> Result<StepResult> {
                Ok(StepResult {
                    rows: plan
                        .rows
                        .iter()
                        .map(|r| RowStepResult {
                            seq_id: r.seq_id,
                            num_computed_tokens: 0,
                            generated_token: None,
                            speculative: None,
                            finished: false,
                            allocation_blocked: true,
                            prefill_micros: 0,
                            prefill_in_flight: false,
                        })
                        .collect(),
                    executed_decode_batch: 0,
                    executed_greedy_epilogue_batch: 0,
                    rows_alloc_evicted: 0,
                    prefill_wall_micros: 0,
                    decode_wall_micros: 0,
                })
            }
        }

        let (_dir, _, _, mut inner) = build_multimodal_inner("non-preemptible-check", true);
        assert!(inner.seq_preemptible(1));
        let (_, spec) = media::plan_cached_media_prefix(
            &[1, IMAGE_TOKEN_ID as u32, 2],
            std::slice::from_ref(&red_png),
        )
        .unwrap();
        inner.media_specs.insert(2, spec);
        assert!(inner.seq_preemptible(1));
        assert!(!inner.seq_preemptible(2));

        let mut sched = Scheduler::<(), (), ()>::new(4, 32).unwrap();
        let mut t_text = TurnState::new(1, vec![1, 2, 3, 4], 0, vec![4], None, ()).unwrap();
        t_text.preemptible = inner.seq_preemptible(1);
        let mut t_media = TurnState::new(2, vec![1, 2, 3, 4], 0, vec![4], None, ()).unwrap();
        t_media.preemptible = inner.seq_preemptible(2);
        sched.try_enqueue_turn(t_text).map_err(|b| b.0).unwrap();
        sched.try_enqueue_turn(t_media).map_err(|b| b.0).unwrap();

        let mut exec = BlockAllExecutor;
        let action = sched
            .drive_once(&mut exec)
            .unwrap_or_else(|_| panic!("drive_once should succeed"));
        match action {
            SchedulerAction::Stepped {
                preempted: Some(victim),
                ..
            } => {
                assert_eq!(
                    victim.turn.seq_id, 1,
                    "Legacy preemption must skip newer non-preemptible media lane 2 and preempt text lane 1"
                );
            }
            _ => panic!("expected text lane 1 to be preempted"),
        }
        assert!(
            sched.running().iter().any(|t| t.seq_id == 2),
            "non-preemptible media lane 2 must remain running"
        );

        // When only non-preemptible media lanes remain and all block, neither is
        // preempted; Legacy routes to `blocked_alone` cleanly instead of looping or preempting media.
        let mut t_media2 = TurnState::new(3, vec![1, 2, 3, 4], 0, vec![4], None, ()).unwrap();
        t_media2.preemptible = false;
        sched.try_enqueue_turn(t_media2).map_err(|b| b.0).unwrap();
        let action2 = sched.drive_once(&mut exec).unwrap_or_else(|_| {
            panic!("drive_once with only non-preemptible lanes should succeed")
        });
        match action2 {
            SchedulerAction::Stepped {
                preempted: None,
                blocked_alone: Some(seq),
                ..
            } => {
                assert!(seq == 2 || seq == 3, "unexpected blocked_alone seq {seq}");
            }
            _ => panic!("expected blocked_alone with no media preemption"),
        }
    }

    // 4. Real cold-image exclusive barrier turn draining an active text lane on qwen4_exp.
    {
        let (_dir, _, _, inner) = build_multimodal_inner("qwen4-cold-img-drain-progress", true);
        let mut driver = MultimodalDriver::new(inner);
        let cfg = ChatConfig {
            max_new_tokens: Some(8),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut text_lane = driver.enqueue_stream_start(
            "text-active",
            vec![text_message("user", "t10 t11 t12 t13 t14".into())],
            cfg.clone(),
        );
        // Drive 1 pass so `text_lane` is actively running in 1 of 4 lanes.
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert!(!text_lane.poll(), "text lane must still be active");

        let mut cold_img = driver.enqueue_stream_start(
            "cold-img",
            vec![image_user_message(&red_png, "describe".into())],
            ChatConfig {
                max_new_tokens: Some(3),
                ..cfg
            },
        );
        let mut drain_snaps = Vec::new();
        for _ in 0..4096 {
            let text_done = text_lane.poll();
            let img_done = cold_img.poll();
            if text_done && img_done {
                break;
            }
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            if !text_lane.poll() {
                drain_snaps.push(cold_img.progress.snapshot());
            }
        }
        assert!(text_lane.done.is_some() && cold_img.done.is_some());
        assert!(
            !drain_snaps.is_empty(),
            "cold image turn must observe drain passes while text lane finishes"
        );
        assert!(
            drain_snaps
                .iter()
                .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("exclusive")),
            "cold image exclusive barrier must report slot_reason=exclusive while draining: {drain_snaps:?}"
        );
        let final_snap = cold_img.progress.snapshot();
        assert_eq!(final_snap.phase, "done");
        assert_eq!(final_snap.slot_reason, None);
        assert!(
            final_snap.slot_ms.is_some_and(|ms| ms > 0.0),
            "drain wait must accumulate in slot_ms: {final_snap:?}"
        );
    }
}

/// Real-model E2E bug fix (Fix 1): single-turn Turn 1 `[user(text + image)]`
/// with `TextThenMedia` ends with `p1 - c2 >= 8` and `c2 = 64 < last_image_end = 76`
/// (partial-image RAM cell). Fresh-owner Turn 2 bridges `[64..76)` via
/// `vision.cache` on the shared 4-lane scheduler concurrently with a text peer
/// (`max_batch_occupancy >= 2`, zero `slot_reason == Some("exclusive")`, zero
/// `Vision::load`, zero extra `encoder_forward_calls`, bit-exact tokens/logits
/// vs exclusive reference), and publishes a full covering media cell (`>= 96`)
/// so Turn 3 succeeds even after `vision.drop_encoder_and_cache_for_test()`.
/// Also verifies that clearing `vision.cache` when only a partial-image cell
/// exists cleanly falls back to the exclusive barrier without erroring.
#[test]
fn partial_image_prefix_bridge_runs_concurrently_without_vit_and_publishes_full_cell() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, HybridSchedulerBackend};

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    // Single-turn Turn 1 with TextThenMedia:
    // `<|im_start|> user describe t8..t16 [64 <|image_pad|>] <|im_end|> <|im_start|> assistant`
    // -> image run [12..76), last_image_end = 76, p1 = 79, c2 = floor_32(77) = 64.
    // p1 - c2 = 15 >= 8 and c2 = 64 < 76 = last_image_end!
    let turn1_text = "describe t8 t9 t10 t11 t12 t13 t14 t15 t16".to_string();
    let make_turn1 = || vec![image_user_message(&red_png, turn1_text.clone())];

    // 1. Primary 4-lane scheduler: single-turn Turn 1 publishes partial cell at row 64.
    let (_dir, _, _, inner) = build_multimodal_inner("sched-partial-img-bridge", true);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();
    let mut t1 = driver.enqueue_stream_start("pimg-1", make_turn1(), cfg.clone());
    driver.drive_streams(&mut [&mut t1]);
    let t1_done = t1.done().clone();
    assert_eq!(t1_done.cached_tokens, Some(0));
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    let p1 = t1_done.prompt_tokens.expect("Turn 1 prompt tokens") as usize;
    assert!(
        p1 >= 72 && p1 - 64 >= 8,
        "Turn 1 must satisfy p1 - c2 >= 8 (got p1={p1})"
    );
    let t1_cells: Vec<(usize, usize)> = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .filter_map(|e| {
            let cell = e.ram()?;
            cell.is_media()
                .then_some((e.depth(), cell.media_prompt_len))
        })
        .collect();
    assert_eq!(
        t1_cells,
        vec![(64, 64)],
        "single-turn Turn 1 must publish only a partial-image cell at row 64"
    );

    // Release Turn 1 owner and drop ViT encoder (keeping `vision.cache`!).
    driver.release_owner("pimg-1");
    driver.state.inner.vision.drop_encoder_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    let make_turn2 = || {
        vec![
            image_user_message(&red_png, turn1_text.clone()),
            text_message("assistant", t1_done.text.clone()),
            text_message(
                "user",
                "followup t20 t21 t22 t23 t24 t25 t26 t27 t28 t29 t30 t31 t32".into(),
            ),
        ]
    };

    // Exclusive cold reference for Turn 2 (bit-exact token oracle).
    let (_ref_dir, _, _, ref_inner) = build_multimodal_inner("sched-partial-img-ref", true);
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let mut ref_t2 = ref_driver.enqueue_stream_start("ref-2", make_turn2(), cfg.clone());
    ref_driver.drive_streams(&mut [&mut ref_t2]);
    let ref_done = ref_t2.done().clone();

    // Direct bit-exact prefill logits check on a separate inner (partial-image
    // RAM cell + vision.cache vs cold exclusive prefill).
    {
        let (_c_dir, _, _, mut cold_inner) =
            build_multimodal_inner("partial-img-logits-cold", true);
        let (cold_cached, cold_logits) =
            prefill_multimodal_logits(&mut cold_inner, 1, make_turn2(), true);
        assert_eq!(cold_cached, 0);

        let (_w_dir, _, _, mut warm_inner) =
            build_multimodal_inner("partial-img-logits-warm", true);
        let (w_cached1, _) = prefill_multimodal_logits(&mut warm_inner, 1, make_turn1(), true);
        assert_eq!(w_cached1, 0);
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.release_scheduled_cache(1).unwrap();
        warm_inner.release_scheduled_recurrent_for(1);
        warm_inner.vision.drop_encoder_for_test();

        let mut admitted = admit_paged_turn(
            &mut warm_inner,
            make_turn2(),
            cfg.clone(),
            TurnKind::Start,
            true,
        )
        .unwrap();
        assert!(
            warm_inner
                .try_prepare_cached_media_turn(2, &mut admitted, true)
                .unwrap(),
            "Turn 2 must prepare via partial-image RAM cell + vision.cache"
        );
        let outcome = warm_inner
            .prepare_cached_media_prefix(2, &admitted.tokens, &[], true, 0, 32, true)
            .unwrap();
        let prefix = match outcome {
            CachedMediaPrefixOutcome::Admission(
                crate::engine::hybrid_scheduler::ScheduledPrefixAdmission::Ready(p),
            ) => p,
            _ => panic!("expected Ready prefix for partial-image bridge"),
        };
        assert_eq!(prefix.cached, 64);
        assert!(warm_inner.vision.encoder().is_none());
        assert_eq!(warm_inner.vision.encoder_forward_calls(), 1);
        let warm_logits = super::f32s(
            &warm_inner
                .paged_prefill(
                    &admitted.tokens[prefix.cached..],
                    &prefix,
                    Stream::generation(),
                )
                .unwrap(),
        );
        assert_eq!(
            warm_logits, cold_logits,
            "partial-image bridge prefill logits must be bit-exact vs cold exclusive prefill"
        );
        assert!(
            warm_inner.decoder.positions.is_empty(),
            "decoder.positions must be cleared once prefill passes last_image_end"
        );
        assert!(
            warm_inner
                .media_specs
                .get(&2)
                .is_some_and(|spec| spec.cached_features.is_empty()),
            "cached_features must be freed once prefill passes last_image_end"
        );
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.scheduled_turn_closed(2);
    }

    // Enqueue fresh-owner Turn 2 concurrently with a text peer on the shared
    // 4-lane scheduler.
    let mut t2 = driver.enqueue_stream_start("pimg-2", make_turn2(), cfg.clone());
    let mut peer = driver.enqueue_stream_start(
        "text-peer",
        vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
        cfg.clone(),
    );
    let peak_running = driver.drive_streams(&mut [&mut t2, &mut peer]);
    let t2_done = t2.done().clone();

    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
        "partial-image Turn 2 must decode concurrently with text peer (max_batch_occupancy={}, peak_running={})",
        driver.state.max_batch_occupancy_for_test(),
        peak_running
    );
    assert!(
        t2.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "partial-image Turn 2 must never enter exclusive drain: {:?}",
        t2.snaps
    );
    assert!(
        driver.state.inner.vision.encoder().is_none(),
        "partial-image Turn 2 must skip Vision::load"
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    assert_eq!(t2_done.cached_tokens, Some(64));
    assert_eq!(t2_done.text, ref_done.text);
    assert_eq!(t2_done.raw_text, ref_done.raw_text);
    assert_eq!(t2_done.prompt_tokens, ref_done.prompt_tokens);
    assert_eq!(t2_done.prompt_parts, ref_done.prompt_parts);
    assert!(driver.state.inner.media_specs.is_empty());

    // Turn 2 must publish a full covering media cell past `last_image_end` (76).
    let max_media_depth = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .filter(|e| e.ram().is_some_and(|c| c.is_media()))
        .map(|e| e.depth())
        .max()
        .unwrap_or(0);
    assert!(
        max_media_depth >= 96,
        "Turn 2 must publish a full covering media cell past last_image_end=76 (got {max_media_depth})"
    );

    // Release Turn 2 owner and drop BOTH ViT encoder AND `vision.cache`: Turn 3
    // must STILL run concurrently on the shared scheduler using Turn 2's full cell!
    driver.release_owner("pimg-2");
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    let mut turn3_msgs = make_turn2();
    turn3_msgs.push(text_message("assistant", t2_done.text.clone()));
    turn3_msgs.push(text_message("user", "followup t22 t23 t24".into()));
    let mut t3 = driver.enqueue_stream_start("pimg-3", turn3_msgs, cfg.clone());
    let mut peer3 = driver.enqueue_stream_start(
        "text-peer-3",
        vec![text_message("user", "t25 t26 t27 t28 t29".into())],
        cfg.clone(),
    );
    driver.drive_streams(&mut [&mut t3, &mut peer3]);
    let t3_done = t3.done();
    assert!(
        t3_done.cached_tokens.unwrap_or(0) >= 96,
        "Turn 3 must hit Turn 2's full covering media cell after vision.cache is cleared (got {:?})",
        t3_done.cached_tokens
    );
    assert!(
        t3.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "Turn 3 must not enter exclusive drain: {:?}",
        t3.snaps
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);

    // 2. Fallback case: if `vision.cache` is cleared while ONLY the partial-image
    //    RAM cell (`c2 = 64 < last_image_end = 76`) exists, Turn 2 cleanly falls
    //    back to the exclusive barrier and matches `ref_done` bit-for-bit.
    {
        let (_fb_dir, _, _, fb_inner) =
            build_multimodal_inner("sched-partial-img-cache-miss", true);
        let mut fb_driver = MultimodalDriver::new(fb_inner);
        let fb_t1 = fb_driver
            .session_start("fb-1", make_turn1(), cfg.clone())
            .unwrap();
        assert_eq!(fb_t1.text, t1_done.text);
        assert_eq!(fb_driver.state.inner.vision.encoder_forward_calls(), 1);
        fb_driver.release_owner("fb-1");
        fb_driver.state.inner.vision.clear_cache();

        let mut fb_t2 = fb_driver.enqueue_stream_start("fb-2", make_turn2(), cfg);
        fb_driver.drive_streams(&mut [&mut fb_t2]);
        let fb_done = fb_t2.done();
        assert_eq!(
            fb_driver.state.inner.vision.encoder_forward_calls(),
            2,
            "missing vision.cache on partial cell must fall back to exclusive ViT replay"
        );
        assert_eq!(fb_done.cached_tokens, Some(64));
        assert_eq!(fb_done.text, ref_done.text);
        assert_eq!(fb_done.raw_text, ref_done.raw_text);
        assert!(fb_driver.state.inner.media_specs.is_empty());
    }
}

/// Codex F1 regression (SSD contention):
/// (a) A disk-only covering media cell while a text peer is actively running
///     MUST NOT block the active lane on synchronous SSD reads — direct
///     `prepare_cached_media_prefix(..., contended = true)` returns
///     `FallbackExclusive` with 0 SSD reads, and end-to-end the image turn
///     waits in exclusive drain with 0 SSD reads until the text peer finishes,
///     then restores cleanly from SSD without reloading ViT.
/// (b) When BOTH a RAM covering media cell (row 96) AND a deeper disk-only
///     media cell (row 128) exist, a contended cached-image turn admits
///     immediately from the RAM cell concurrently with the active text peer
///     with 0 SSD reads.
#[test]
fn contended_ssd_only_media_prefix_falls_back_without_blocking_active_lane_and_prefers_ram_hit() {
    use super::prefix_disk_tests::{Root, on_disk, settle};
    use crate::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, HybridSchedulerBackend};

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let extra_turn2_text: String = (8..40u32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ");

    // (a) Disk-only covering media cell under contention: zero SSD reads while
    //     active text peer runs; restores from SSD cleanly once uncontended.
    {
        let root = Root::new();
        let (_dir, _, inner_raw) = build_int8_multimodal_inner("contended-ssd-only", 64);
        let mut driver = MultimodalDriver::new(on_disk(inner_raw, &root));
        let t1 = driver
            .session_start("disk-1", make_turn1(), cfg.clone())
            .unwrap();
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
        driver.release_owner("disk-1");
        settle(&mut driver.state.inner);
        assert_eq!(
            driver.state.inner.telemetry.durable.load(Ordering::Relaxed),
            1
        );

        let entry_id = driver
            .state
            .inner
            .prefix_states
            .store
            .entries()
            .find(|e| e.depth() == 96)
            .expect("row-96 durable media cell")
            .id();
        driver.state.inner.prefix_states.release(entry_id);
        assert!(
            driver
                .state
                .inner
                .prefix_states
                .store
                .get(entry_id)
                .unwrap()
                .ram()
                .is_none(),
            "row-96 media cell must now be disk-only"
        );
        driver.state.inner.vision.drop_encoder_and_cache_for_test();

        let make_turn2 = || {
            vec![
                image_user_message(&red_png, "describe".into()),
                text_message("assistant", long_user_prompt_text()),
                text_message("user", "t10 t11 t12".into()),
                text_message("assistant", t1.text.clone()),
                text_message("user", extra_turn2_text.clone()),
            ]
        };

        // Direct scheduled cached-media check: disk-only media prefixes MUST NOT
        // be admitted onto the scheduled path (even when uncontended), and a
        // forced `prepare_cached_media_prefix` returns `FallbackExclusive` with
        // 0 SSD reads so disk restores always run through the exclusive barrier.
        {
            let mut admitted = admit_paged_turn(
                &mut driver.state.inner,
                make_turn2(),
                cfg.clone(),
                TurnKind::Start,
                true,
            )
            .unwrap();
            assert!(
                !driver
                    .state
                    .inner
                    .try_prepare_cached_media_turn(99, &mut admitted, true)
                    .unwrap(),
                "scheduled cached-media probe must reject disk-only covering cell"
            );
            let (expanded, spec) =
                super::media::plan_cached_media_prefix(&admitted.tokens, &admitted.images).unwrap();
            driver.state.inner.media_specs.insert(99, spec);
            let outcome = driver
                .state
                .inner
                .prepare_cached_media_prefix(99, &expanded, &[], true, 0, 32, false)
                .unwrap();
            assert!(
                matches!(outcome, CachedMediaPrefixOutcome::FallbackExclusive),
                "prepare_cached_media_prefix must never perform SSD reads and return FallbackExclusive"
            );
            assert_eq!(
                driver
                    .state
                    .inner
                    .telemetry
                    .disk_restored
                    .load(Ordering::Relaxed),
                0,
                "scheduled prepare must trigger 0 SSD reads"
            );
            driver.state.inner.clear_scheduled_media_spec(99);
            driver.state.inner.release_scheduled_recurrent_for(99);
        }

        // End-to-end: active text peer running + disk-only media Turn 2 arrives.
        let mut text_peer = driver.enqueue_stream_start(
            "text-active",
            vec![text_message("user", "t15 t16 t17 t18 t19".into())],
            cfg.clone(),
        );
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert!(!text_peer.poll(), "text peer must be actively running");

        let mut t2 = driver.enqueue_stream_start("disk-2", make_turn2(), cfg.clone());
        let mut drain_snaps = Vec::new();
        for _ in 0..4096 {
            let p_done = text_peer.poll();
            let t2_done = t2.poll();
            if p_done && t2_done {
                break;
            }
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            if !text_peer.poll() {
                assert_eq!(
                    driver
                        .state
                        .inner
                        .telemetry
                        .disk_restored
                        .load(Ordering::Relaxed),
                    0,
                    "active text peer must never be stalled by an SSD restore"
                );
                drain_snaps.push(t2.progress.snapshot());
            }
        }
        assert!(text_peer.done.is_some() && t2.done.is_some());
        assert!(
            !drain_snaps.is_empty()
                && drain_snaps
                    .iter()
                    .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("exclusive")),
            "contended disk-only media turn must drain cleanly without stalling active peer: {drain_snaps:?}"
        );
        assert_eq!(
            driver
                .state
                .inner
                .telemetry
                .disk_restored
                .load(Ordering::Relaxed),
            1,
            "once uncontended, exclusive lane must restore the disk-only media cell from SSD"
        );
        assert_eq!(t2.done().cached_tokens, Some(96));
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    }

    // (b) RAM covering hit (row 96) + deeper disk-only cell (> 96) under
    //     contention -> admits from RAM concurrently with 0 SSD reads.
    {
        let root = Root::new();
        let (_dir, _, _, inner_raw) = build_multimodal_inner("contended-ram-over-ssd", true);
        let mut driver = MultimodalDriver::new(on_disk(inner_raw, &root));
        driver.disable_decode_share();
        let t1 = driver
            .session_start("ram-1", make_turn1(), cfg.clone())
            .unwrap();
        driver.release_owner("ram-1");
        let make_turn2 = || {
            vec![
                image_user_message(&red_png, "describe".into()),
                text_message("assistant", long_user_prompt_text()),
                text_message("user", "t10 t11 t12".into()),
                text_message("assistant", t1.text.clone()),
                text_message("user", extra_turn2_text.clone()),
            ]
        };
        let t2 = driver
            .session_start("ram-2", make_turn2(), cfg.clone())
            .unwrap();
        driver.release_owner("ram-2");
        settle(&mut driver.state.inner);

        // Drop ONLY the deeper cell (> 96) from RAM so row 96 stays hot in RAM
        // while the deeper row stays disk-only on SSD!
        let deeper_ids: Vec<_> = driver
            .state
            .inner
            .prefix_states
            .store
            .entries()
            .filter(|e| e.depth() > 96 && e.ram().is_some())
            .map(|e| e.id())
            .collect();
        assert!(
            !deeper_ids.is_empty(),
            "Turn 2 must have published a cell > 96"
        );
        for id in deeper_ids {
            driver.state.inner.prefix_states.release(id);
            assert!(
                driver
                    .state
                    .inner
                    .prefix_states
                    .store
                    .get(id)
                    .unwrap()
                    .ram()
                    .is_none()
            );
        }
        assert!(
            driver
                .state
                .inner
                .prefix_states
                .store
                .entries()
                .any(|e| e.depth() == 96 && e.ram().is_some()),
            "row-96 RAM media cell must remain hot"
        );
        driver.state.inner.vision.drop_encoder_and_cache_for_test();

        let mut turn3_msgs = make_turn2();
        turn3_msgs.push(text_message("assistant", t2.text));
        turn3_msgs.push(text_message("user", "followup t22 t23 t24".into()));

        let mut peer = driver.enqueue_stream_start(
            "text-peer-ram",
            vec![text_message("user", "t15 t16 t17 t18 t19".into())],
            ChatConfig {
                max_new_tokens: Some(24),
                ..cfg.clone()
            },
        );
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert!(
            !peer.poll(),
            "text peer must be active so Turn 3 is contended"
        );

        let mut t3 = driver.enqueue_stream_start("ram-3", turn3_msgs, cfg);
        let peak_running = driver.drive_streams(&mut [&mut peer, &mut t3]);
        assert!(
            driver.state.max_batch_occupancy_for_test() >= 2,
            "contended Turn 3 must admit from row-96 RAM cell concurrently with active text peer (max_batch={}, peak_running={}, peer_finish={:?}, peer_tokens={:?}, t3_cached={:?}, disk_restored={}, t3_snaps={:?})",
            driver.state.max_batch_occupancy_for_test(),
            peak_running,
            peer.done().finish_reason,
            peer.done().num_tokens,
            t3.done().cached_tokens,
            driver
                .state
                .inner
                .telemetry
                .disk_restored
                .load(Ordering::Relaxed),
            t3.snaps
        );
        assert!(
            t3.snaps
                .iter()
                .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
            "RAM-covered contended Turn 3 must never enter exclusive drain: {:?}",
            t3.snaps
        );
        assert_eq!(t3.done().cached_tokens, Some(96));
        assert_eq!(
            driver
                .state
                .inner
                .telemetry
                .disk_restored
                .load(Ordering::Relaxed),
            0,
            "contended Turn 3 with row-96 RAM hit must NEVER touch SSD for deeper disk cell"
        );
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    }
}

/// Codex F2 regression (e2e): a cached-media turn parked in `self.held` behind
/// 3 unrelated idle peers + 1 active peer (4/4 recurrent slots occupied) whose
/// covering prefix vanishes MUST fall back to exclusive via the read-only
/// `cached_media_prefix_ready` guard BEFORE `ensure_recurrent_slot` or
/// `try_reserve_reclaiming_idle_for_admission` evicts any unrelated idle peer.
#[test]
fn tight_pool_cached_media_fallback_preserves_unrelated_idle_peers() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("tight-pool-fallback-preserve-peers", true);
    let mut driver = MultimodalDriver::new(inner);

    // Seed Turn 1 (publishes row 96), then release so all 4 recurrent slots are free.
    let t1 = driver
        .session_start("seed-img", make_turn1(), cfg.clone())
        .unwrap();
    driver.release_owner("seed-img");

    // Fill 3 recurrent slots with unrelated idle text peers (`idle-1..3`).
    let mut idle_seqs = Vec::new();
    for (idx, owner) in ["idle-1", "idle-2", "idle-3"].iter().enumerate() {
        let content = format!("t{} t{} t{} t{}", 10 + idx, 11 + idx, 12 + idx, 13 + idx);
        driver
            .session_start(owner, vec![text_message("user", content)], cfg.clone())
            .unwrap();
        let seq = *driver
            .state
            .owner_sequences
            .get(*owner)
            .expect("idle peer seq");
        idle_seqs.push((*owner, seq));
    }

    // Fill the 4th recurrent slot with an actively running text peer (`active-4`).
    let mut active = driver.enqueue_stream_start(
        "active-4",
        vec![text_message("user", "t20 t21 t22 t23 t24".into())],
        ChatConfig {
            max_new_tokens: Some(10),
            ..cfg.clone()
        },
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!active.poll(), "active-4 must be actively running");
    for (owner, seq) in &idle_seqs {
        assert!(
            driver.state.inner.has_scheduled_recurrent(*seq),
            "{owner} must hold a live recurrent row"
        );
        assert!(
            driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(*seq)
                .is_some(),
            "{owner} must hold a live KV table"
        );
    }

    // Park a cached-media Turn 2 in `self.held` while row-96 media cell exists.
    let make_turn2 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1.text.clone()),
            text_message("user", "followup t25 t26".into()),
        ]
    };
    let (plumbing, rx) = crate::engine::napi_glue::chat_stream_plumbing();
    let parked_cmd = crate::engine::cmd::ChatCmd::StreamSessionStart {
        messages: make_turn2(),
        config: ChatConfig {
            cache_owner_id: Some("parked-media".to_string()),
            ..cfg
        },
        stream_tx: plumbing.stream_tx,
        cancelled: plumbing.cancelled,
    };
    assert!(
        driver.state.park_prepared_in_held_for_test(parked_cmd),
        "Turn 2 must initially park in self.held as a cached-media turn"
    );

    // Evict the covering media prefix AND clear vision cache while parked in `self.held`!
    driver.state.inner.prefix_states.reset(false);
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    // Drive ONE pass: `retry_held` attempts to admit `parked-media`, hits the
    // read-only `cached_media_prefix_ready` check BEFORE `ensure_recurrent_slot`,
    // and falls back into exclusive drain while `active-4` is STILL running.
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!active.poll(), "active-4 must still be running");
    assert!(
        driver.state.inner.media_specs.is_empty(),
        "fallback must clear parked media_specs"
    );
    assert_eq!(
        plumbing.handle.progress.snapshot().slot_reason.as_deref(),
        Some("exclusive"),
        "fallen-back cached-media turn must immediately wait in exclusive drain"
    );
    // CRITICAL ASSERTION (Codex F2): ALL 3 unrelated idle peers MUST remain
    // completely intact (neither recurrent rows nor KV tables evicted!).
    for (owner, seq) in &idle_seqs {
        assert!(
            driver.state.inner.has_scheduled_recurrent(*seq),
            "fallback MUST NOT evict unrelated idle peer {owner}'s recurrent row"
        );
        assert!(
            driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(*seq)
                .is_some(),
            "fallback MUST NOT evict unrelated idle peer {owner}'s KV table"
        );
    }

    // Finish driving both `active-4` and the fallen-back `parked-media` turn.
    let mut parked_cap = StreamCapture {
        progress: Arc::clone(&plumbing.handle.progress),
        rx,
        done: None,
        snaps: Vec::new(),
    };
    driver.drive_streams(&mut [&mut active, &mut parked_cap]);
    assert_eq!(parked_cap.done().cached_tokens, Some(0));
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);
}

/// Codex F3 regression: when an unrelated media prefix exists in the store
/// (so `may_admit_cached_media` returns `true`) and Owner X already has an
/// in-flight scheduled turn, a second image request for Owner X (cold OR
/// cached) MUST queue behind Owner X's active turn without erroring with
/// `"chat session already has an in-flight scheduled turn"` and without
/// head-of-line blocking unrelated peers. Plain-text same-owner in-flight
/// requests keep their existing error contract.
#[test]
fn same_owner_in_flight_image_turn_queues_cleanly_without_error_when_unrelated_media_exists() {
    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_img_msgs = |png: &[u8]| {
        vec![
            image_user_message(png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("same-owner-inflight-img", true);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();

    // Seed an unrelated media prefix (`blue_png`) so `has_stored_media_prefix()` is true.
    let blue_seed = driver
        .session_start("seed-blue", make_img_msgs(&blue_png), cfg.clone())
        .unwrap();
    driver.release_owner("seed-blue");

    // Cold exclusive reference for `red_png`.
    let (_ref_dir, _, _, ref_inner) = build_multimodal_inner("same-owner-inflight-img-ref", true);
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let red_ref = ref_driver
        .session_start("ref-red", make_img_msgs(&red_png), cfg.clone())
        .unwrap();

    // (a) Owner X is actively running Turn 1 (text); Owner X sends a COLD image
    //     request (`red_png`) while unrelated `blue_png` is cached in RAM.
    //     Digest-aware `may_admit_cached_media` recognizes `red_png` is cold,
    //     routes it cleanly to exclusive drain (zero same-owner error!), and
    //     runs it once `owner-x` Turn 1 finishes.
    let mut owner_t1 = driver.enqueue_stream_start(
        "owner-x",
        vec![text_message("user", "t15 t16 t17 t18 t19".into())],
        ChatConfig {
            max_new_tokens: Some(16),
            ..cfg.clone()
        },
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!owner_t1.poll(), "owner-x Turn 1 must be in-flight");

    let mut owner_t2_cold =
        driver.enqueue_stream_start("owner-x", make_img_msgs(&red_png), cfg.clone());
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert_eq!(
        owner_t2_cold.progress.snapshot().slot_reason.as_deref(),
        Some("exclusive"),
        "cold red_png must immediately wait in exclusive drain even when unrelated blue_png is in RAM"
    );
    driver.drive_streams(&mut [&mut owner_t1, &mut owner_t2_cold]);
    assert_eq!(owner_t2_cold.done().text, red_ref.text);
    assert_eq!(
        owner_t2_cold.done().raw_text.as_deref(),
        Some(red_ref.raw_text.as_str())
    );

    // (b) Owner C is actively running Turn 1 (text); Owner C sends a CACHED
    //     image request matching `seed-blue`'s stored prefix, and unrelated
    //     `peer-y` arrives behind it -> `owner_c2_cached` queues behind
    //     `owner_c1` without erroring AND without HoL-blocking `peer-y`!
    let mut owner_c1 = driver.enqueue_stream_start(
        "owner-c",
        vec![text_message("user", "t10 t11 t12 t13 t14".into())],
        ChatConfig {
            max_new_tokens: Some(16),
            ..cfg.clone()
        },
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!owner_c1.poll(), "owner-c Turn 1 must be in-flight");

    let mut cached_blue_msgs = make_img_msgs(&blue_png);
    cached_blue_msgs.push(text_message("assistant", blue_seed.text));
    cached_blue_msgs.push(text_message("user", "followup t22 t23".into()));
    let mut owner_c2_cached = driver.enqueue_stream_start("owner-c", cached_blue_msgs, cfg.clone());
    let mut peer_y = driver.enqueue_stream_start(
        "peer-y",
        vec![text_message("user", "t20 t21 t22 t23 t24".into())],
        cfg.clone(),
    );
    let peak_running =
        driver.drive_streams(&mut [&mut owner_c1, &mut owner_c2_cached, &mut peer_y]);
    assert!(
        peak_running >= 2 && driver.state.max_batch_occupancy_for_test() >= 2,
        "unrelated peer-y must not be HoL-blocked by owner-c's queued cached-image turn (peak_running={peak_running}, max_batch={})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        owner_c2_cached.done().cached_tokens.unwrap_or(0) >= 96,
        "queued same-owner cached image turn must succeed and reuse cached prefix: {:?}",
        owner_c2_cached.done().cached_tokens
    );

    // (c) Plain-text same-owner in-flight error contract remains untouched!
    let mut txt_t1 = driver.enqueue_stream_start(
        "owner-txt",
        vec![text_message("user", "t15 t16 t17 t18 t19".into())],
        cfg.clone(),
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!txt_t1.poll(), "owner-txt Turn 1 must be in-flight");

    let (reply, mut rx) = tokio::sync::oneshot::channel();
    let dup_txt_cmd = crate::engine::cmd::ChatCmd::SessionStart {
        messages: vec![text_message("user", "t20 t21 t22".into())],
        config: ChatConfig {
            cache_owner_id: Some("owner-txt".to_string()),
            ..cfg
        },
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    driver
        .sender
        .send(ModelCommand::from_chat(dup_txt_cmd))
        .unwrap();
    let mut dup_err = None;
    for _ in 0..4096 {
        if let Ok(res) = rx.try_recv() {
            dup_err = Some(res);
            break;
        }
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
    }
    let err = dup_err
        .expect("plain-text duplicate same-owner turn must reply immediately")
        .expect_err("plain-text same-owner in-flight turn must still error");
    assert!(
        err.reason
            .contains("chat session already has an in-flight scheduled turn"),
        "unexpected error: {}",
        err.reason
    );
    driver.drive_streams(&mut [&mut txt_t1]);
}

/// Codex R2 F1 / R4 F1 regression: two concurrent non-preemptible cached-image
/// turns on a capped KV pool where each fits individually (`prompt + max_new <=
/// cap`) but together would exhaust the pool during decode growth MUST serialize
/// cleanly (at most one live non-preemptible lane at a time) instead of both
/// admitting and deadlocking on `blocked_alone` -> `capacity_exhausted`, while
/// STILL allowing an unrelated text peer behind the 2nd image turn to run
/// concurrently (`max_batch_occupancy >= 2`) alongside the 1st image turn.
#[test]
fn capped_kv_pool_two_concurrent_cached_image_turns_do_not_deadlock_on_decode_growth() {
    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let seed_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    // Cap the KV pool to 8 blocks (256 tokens, matching `cfg.context_length`).
    // Each follow-up prompt is ~120 tokens (4 blocks, sharing 3 blocks from row
    // 96) with `max_new_tokens = 100` (~219 materialized tokens -> 7 worst-case
    // blocks each <= 8 cap). Together they would deadlock at decode block 6/7
    // if both admitted at once.
    let (_dir, _, cfg, mut inner) = build_multimodal_inner("capped-kv-non-preemptible", true);
    inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 8, 8).unwrap());
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();

    let t1 = driver
        .session_start("seed-red", make_turn1(), seed_cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("seed-red");
    driver.state.inner.vision.drop_encoder_for_test();

    let decode_cfg = ChatConfig {
        max_new_tokens: Some(100),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let text_cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_followup = |suffix: &str| {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1.text.clone()),
            text_message("user", suffix.into()),
        ]
    };

    // Enqueue BOTH cached-image turns plus an unrelated text peer behind the
    // 2nd image turn! `img-b` must wait behind `img-a` without HoL-blocking
    // `txt-peer` from running concurrently with `img-a`.
    let mut img_a = driver.enqueue_stream_start(
        "img-a",
        make_followup("followup t20 t21 t22"),
        decode_cfg.clone(),
    );
    let mut img_b =
        driver.enqueue_stream_start("img-b", make_followup("followup t23 t24 t25"), decode_cfg);
    let mut txt_peer = driver.enqueue_stream_start(
        "txt-peer",
        vec![text_message("user", "t10 t11 t12".into())],
        text_cfg,
    );

    let mut img_b_waited_until_a_finished = true;
    for _ in 0..512 {
        let _ = driver.state.drive(&mut driver.receiver);
        let a_done = img_a.poll();
        let b_done = img_b.poll();
        let t_done = txt_peer.poll();
        if !a_done {
            let b_phase = img_b.progress.snapshot().phase;
            if matches!(b_phase.as_str(), "prefill" | "decode" | "done") {
                img_b_waited_until_a_finished = false;
            }
        }
        if a_done && b_done && t_done {
            break;
        }
    }
    assert!(
        img_a.poll() && img_b.poll() && txt_peer.poll(),
        "both cached-image turns and the concurrent text peer must finish"
    );
    assert!(
        img_b_waited_until_a_finished,
        "2nd non-preemptible cached-image turn must serialize behind the 1st instead of admitting into a decode deadlock"
    );
    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2,
        "unrelated text peer behind parked 2nd cached-image turn must run concurrently with 1st cached-image turn (max_batch_occupancy={})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        img_b
            .snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "parked 2nd warm cached-image turn must stay on plain slot wait, never exclusive: {:?}",
        img_b.snaps
    );
    let done_a = img_a.done();
    let done_b = img_b.done();
    assert!(done_a.num_tokens.unwrap_or(0) > 0 && done_b.num_tokens.unwrap_or(0) > 0);
    assert!(txt_peer.done().num_tokens.unwrap_or(0) > 0);
    assert_eq!(done_a.cached_tokens, Some(96));
    assert_eq!(done_b.cached_tokens, Some(96));
    assert!(
        driver.state.inner.vision.encoder().is_none(),
        "both turns must stay on the cached-image scheduled path without reloading ViT"
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    assert!(driver.state.inner.media_specs.is_empty());
}

/// Codex R2 F2 regression: two images separated by a text gap larger than
/// `prefill_chunk_size` (`prefill_window_pin = Some(32)`), where Turn 2 resumes
/// from a RAM prefix after Image 1 while Image 2's features are in
/// `vision.cache`. Verifies:
/// - Zero eager full-span embedding buffer (`cached_features` pins only Image 2
///   via shallow `Arc` clone; text-only gap slices return `Ok(None)`).
/// - Bit-exact prefill logits and end-to-end tokens vs exclusive cold reference
///   across multiple bounded slices on the shared 4-lane scheduler.
/// - Zero new `encoder_forward_calls`, and `cached_features` + `decoder.positions`
///   cleared upon crossing `last_image_end`.
#[test]
fn partial_image_bridge_two_images_with_long_text_gap_splices_bounded_slices_bit_exact() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, HybridSchedulerBackend};
    use crate::engine::session::{TurnKind, admit_paged_turn};

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let gap_part2: String = (8..44u32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let make_turn2 = |t1_text: &str| {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1_text.to_string()),
            text_message("user", gap_part2.clone()),
            image_user_message(&blue_png, "t20 t21".into()),
        ]
    };

    let build_pinned = |name: &str| {
        let (dir, mmproj, model_cfg, mut inner) = build_multimodal_inner(name, true);
        inner.decoder.prefill_window_pin = Some(32);
        inner.decoder.refresh_prefill_window();
        assert_eq!(inner.decoder.prefill_slice_size(), 32);
        (dir, mmproj, model_cfg, inner)
    };

    // 1. Seed `blue_png` into `vision.cache` and Turn 1 (`red_png`) into row-96 RAM prefix.
    let (_dir, _, _, inner) = build_pinned("r2-f2-two-img-gap");
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();
    let _ = driver
        .session_start(
            "seed-blue",
            vec![image_user_message(&blue_png, "t10 t11".into())],
            cfg.clone(),
        )
        .unwrap();
    driver.release_owner("seed-blue");
    let t1_done = driver
        .session_start("seed-red", make_turn1(), cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);
    driver.release_owner("seed-red");
    driver.state.inner.vision.drop_encoder_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    let make_turn2_msgs = || make_turn2(&t1_done.text);

    // 2. Exclusive cold reference for Turn 2 (bit-exact token oracle).
    let (_ref_dir, _, _, ref_inner) = build_pinned("r2-f2-two-img-gap-ref");
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let mut ref_t2 = ref_driver.enqueue_stream_start("ref-2", make_turn2_msgs(), cfg.clone());
    ref_driver.drive_streams(&mut [&mut ref_t2]);
    let ref_done = ref_t2.done().clone();

    // 3. Direct bit-exact prefill logits + bounded-slice splicing invariant check.
    {
        let (_c_dir, _, _, mut cold_inner) = build_pinned("r2-f2-logits-cold");
        let (cold_cached, cold_logits) =
            prefill_multimodal_logits(&mut cold_inner, 1, make_turn2_msgs(), true);
        assert_eq!(cold_cached, 0);

        let (_w_dir, _, _, mut warm_inner) = build_pinned("r2-f2-logits-warm");
        let _ = prefill_multimodal_logits(
            &mut warm_inner,
            10,
            vec![image_user_message(&blue_png, "t10 t11".into())],
            true,
        );
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.release_scheduled_cache(10).unwrap();
        warm_inner.release_scheduled_recurrent_for(10);

        let (w_cached1, _) = prefill_multimodal_logits(&mut warm_inner, 1, make_turn1(), true);
        assert_eq!(w_cached1, 0);
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.release_scheduled_cache(1).unwrap();
        warm_inner.release_scheduled_recurrent_for(1);
        warm_inner.vision.drop_encoder_for_test();
        assert_eq!(warm_inner.vision.encoder_forward_calls(), 2);

        let mut admitted = admit_paged_turn(
            &mut warm_inner,
            make_turn2_msgs(),
            cfg.clone(),
            TurnKind::Start,
            true,
        )
        .unwrap();
        assert!(
            warm_inner
                .try_prepare_cached_media_turn(2, &mut admitted, true)
                .unwrap(),
            "Turn 2 must prepare via partial-image RAM cell + cached Image 2 features"
        );
        let outcome = warm_inner
            .prepare_cached_media_prefix(2, &admitted.tokens, &[], true, 0, 32, true)
            .unwrap();
        let prefix = match outcome {
            CachedMediaPrefixOutcome::Admission(
                crate::engine::hybrid_scheduler::ScheduledPrefixAdmission::Ready(p),
            ) => p,
            _ => panic!("expected Ready prefix for two-image gap bridge"),
        };
        assert_eq!(prefix.cached, 96);
        let spec = warm_inner
            .media_specs
            .get(&2)
            .expect("media spec installed")
            .clone();
        assert_eq!(spec.image_runs.len(), 2);
        assert!(
            spec.image_runs[0].1 <= prefix.cached,
            "Image 1 end ({}) must lie at or before cached base ({})",
            spec.image_runs[0].1,
            prefix.cached
        );
        assert!(
            spec.image_runs[1].0 >= prefix.cached + 32,
            "text gap between cached base ({}) and Image 2 start ({}) must exceed prefill_chunk_size (32)",
            prefix.cached,
            spec.image_runs[1].0
        );
        assert_eq!(spec.cached_features.len(), 2);
        assert!(
            spec.cached_features[0].is_none(),
            "Image 1 behind base=96 must not pin cached_features[0]"
        );
        assert!(
            spec.cached_features[1].is_some(),
            "Image 2 past base=96 must shallow-pin cached_features[1]"
        );
        // Text-only gap slice `[96..128)` must splice ZERO embedding buffer (`Ok(None)`).
        let gap_emb = super::media::splice_cached_media_slice_embeddings(
            &mut warm_inner.decoder,
            &admitted.tokens[prefix.cached..prefix.cached + 32],
            &spec,
            prefix.cached,
        )
        .unwrap();
        assert!(
            gap_emb.is_none(),
            "text-only gap slice between Image 1 and Image 2 must return Ok(None) with zero embedding allocation"
        );

        let warm_logits = super::f32s(
            &warm_inner
                .paged_prefill(
                    &admitted.tokens[prefix.cached..],
                    &prefix,
                    Stream::generation(),
                )
                .unwrap(),
        );
        assert_eq!(
            warm_logits, cold_logits,
            "multi-slice two-image gap bridge prefill logits must be bit-exact vs cold exclusive"
        );
        assert!(
            warm_inner.decoder.positions.is_empty(),
            "decoder.positions must be cleared after crossing last_image_end"
        );
        assert!(
            warm_inner
                .media_specs
                .get(&2)
                .is_some_and(|s| s.cached_features.is_empty()),
            "cached_features must be cleared after crossing last_image_end"
        );
        assert!(warm_inner.vision.encoder().is_none());
        assert_eq!(warm_inner.vision.encoder_forward_calls(), 2);
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.scheduled_turn_closed(2);
    }

    // 4. End-to-end on the shared 4-lane scheduler concurrently with a text peer.
    let mut t2 = driver.enqueue_stream_start("gap-img-2", make_turn2_msgs(), cfg.clone());
    let mut peer = driver.enqueue_stream_start(
        "gap-text-peer",
        vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
        ChatConfig {
            max_new_tokens: Some(12),
            ..cfg
        },
    );
    let peak_running = driver.drive_streams(&mut [&mut t2, &mut peer]);
    let t2_done = t2.done();
    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
        "two-image gap bridge must run concurrently on shared scheduler (max_batch={}, peak_running={peak_running})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        t2.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "two-image gap bridge must never enter exclusive drain: {:?}",
        t2.snaps
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);
    assert_eq!(t2_done.cached_tokens, Some(96));
    assert_eq!(t2_done.text, ref_done.text);
    assert_eq!(t2_done.raw_text, ref_done.raw_text);
    assert_eq!(t2_done.prompt_tokens, ref_done.prompt_tokens);
    assert!(driver.state.inner.media_specs.is_empty());
}

/// Codex R2 F3 regression: an indexed disk-only media prefix whose SSD state
/// file is missing/corrupt under tight reservation pressure with an unrelated
/// idle peer MUST NEVER be admitted onto the scheduled path (where
/// `try_reserve_reclaiming_idle_for_admission` would evict the idle peer before
/// SSD read fails). Instead it routes directly to exclusive `run_media`, which
/// stages SSD + ViT BEFORE evicting any unrelated idle peer, keeping the idle
/// peer's live recurrent row and KV block table intact.
#[test]
fn corrupt_disk_only_media_prefix_under_tight_pressure_preserves_idle_peer() {
    use super::prefix_disk_tests::{Root, files, on_disk, settle};
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
    use crate::engine::session::{TurnKind, admit_paged_turn};

    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, mmproj_path, inner_raw) = build_int8_multimodal_inner("r2-f3-disk-corrupt", 64);
    let mut driver = MultimodalDriver::new(on_disk(inner_raw, &root));

    // 1. Seed a durable row-96 media cell on SSD, release its owner, and drop
    //    its RAM copy so the prefix is strictly disk-only.
    let t1 = driver
        .session_start("seed-disk", make_turn1(), cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("seed-disk");
    settle(&mut driver.state.inner);
    assert_eq!(
        driver.state.inner.telemetry.durable.load(Ordering::Relaxed),
        1
    );
    let entry_id = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 96)
        .expect("row-96 durable media cell")
        .id();
    driver.state.inner.prefix_states.release(entry_id);
    assert!(
        driver
            .state
            .inner
            .prefix_states
            .store
            .get(entry_id)
            .unwrap()
            .ram()
            .is_none()
    );
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    // 2. Fill all `LANES == 4` recurrent slots with unrelated idle text peers
    //    (tight slot & KV reservation pressure).
    let mut idle_peers = Vec::new();
    for i in 1..=super::LANES {
        let owner = format!("idle-peer-{i}");
        driver
            .session_start(
                &owner,
                vec![text_message(
                    "user",
                    format!("t{} t{} t{}", 10 + i, 15 + i, 20 + i),
                )],
                cfg.clone(),
            )
            .unwrap();
        let seq = driver.state.owner_sequences[&owner];
        idle_peers.push((owner, seq));
    }
    assert_eq!(driver.state.inner.rows.len(), super::LANES);

    // 3. Corrupt the SSD state file on disk (leaving the in-memory index intact)
    //    and remove `mmproj` so fallback lazy ViT load fails too.
    let state_files = files(&root, "dflash2_state");
    assert!(!state_files.is_empty());
    for path in state_files {
        fs::write(&path, b"corrupted-ssd-state").unwrap();
    }
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();

    let make_turn2_msgs = || {
        vec![
            image_user_message(&red_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1.text.clone()),
            text_message("user", "followup t22 t23 t24".into()),
        ]
    };

    // Direct scheduled gate check: disk-only media prefix is NEVER admitted onto
    // the scheduled path even when uncontended!
    let (_, red_digests) = crate::engine::cache::compute_image_cache_keys(&[red_png.as_slice()]);
    assert!(
        driver
            .state
            .inner
            .cached_media_digest_limit(None, false, false, 0)
            .is_none(),
        "cached_media_digest_limit must return None for disk-only media prefix"
    );
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(None, false, 0, &red_digests),
        "may_admit_cached_media must return false for disk-only media prefix"
    );
    {
        let mut admitted = admit_paged_turn(
            &mut driver.state.inner,
            make_turn2_msgs(),
            cfg.clone(),
            TurnKind::Start,
            true,
        )
        .unwrap();
        assert!(
            !driver
                .state
                .inner
                .try_prepare_cached_media_turn(99, &mut admitted, true)
                .unwrap(),
            "try_prepare_cached_media_turn must refuse disk-only media prefix"
        );
    }

    // 4. End-to-end: uncontended Turn 2 routes directly to exclusive `run_media`,
    //    fails on corrupt SSD + missing mmproj BEFORE evicting any idle peer.
    let err = driver
        .session_start("disk-fail-5", make_turn2_msgs(), cfg)
        .expect_err("corrupt SSD + missing mmproj must return error");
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
    for (owner, seq) in &idle_peers {
        assert_eq!(
            driver.state.owner_sequences.get(owner),
            Some(seq),
            "unrelated idle peer {owner} must remain registered"
        );
        assert!(
            driver.state.inner.has_scheduled_recurrent(*seq),
            "unrelated idle peer {owner}'s live recurrent row must NOT be evicted"
        );
        assert!(
            driver
                .state
                .inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(*seq)
                .is_some(),
            "unrelated idle peer {owner}'s live KV table must NOT be evicted"
        );
    }
}

/// Codex R2 F4 regression: at 4/4 full active text lanes with an unrelated warm
/// media prefix (`blue_png`) in RAM:
/// - A brand-new COLD image (`red_png`) MUST IMMEDIATELY report `phase == "slot"`
///   and `slot_reason == Some("exclusive")` (never masked as plain `"no free lane"`).
/// - A 2-image turn `[blue_png, cold_green_png]` where `cold_green_png` is not
///   in `vision.cache` MUST ALSO immediately report `slot_reason == Some("exclusive")`.
/// - A matching WARM cached image (`blue_png`) MUST report `phase == "slot"`
///   and `slot_reason == None` (plain slot wait), then run concurrently as soon
///   as one of the 4 text lanes frees!
#[test]
fn cold_image_at_full_lanes_reports_exclusive_while_matching_warm_image_reports_plain_slot() {
    let _host = memory::scoped_fixture_host();
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let green_png = encode_solid_png(64, 64, [30, 210, 40]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_img_msgs = |png: &[u8]| {
        vec![
            image_user_message(png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("r2-f4-full-lanes-slot-reason", true);
    let mut driver = MultimodalDriver::new(inner);

    // Seed an unrelated warm media prefix (`blue_png`) in RAM (row 96).
    let blue_seed = driver
        .session_start("seed-blue", make_img_msgs(&blue_png), cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("seed-blue");

    let text_cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // (a) Cold brand-new image (`red_png`) behind 4/4 full text lanes ->
    //     IMMEDIATELY reports `phase == "slot"` and `slot_reason == Some("exclusive")`.
    {
        let mut t1 = driver.enqueue_stream_start(
            "lane-a1",
            vec![text_message("user", "t10 t11 t12 t13".into())],
            text_cfg.clone(),
        );
        let mut t2 = driver.enqueue_stream_start(
            "lane-a2",
            vec![text_message("user", "t14 t15 t16 t17".into())],
            text_cfg.clone(),
        );
        let mut t3 = driver.enqueue_stream_start(
            "lane-a3",
            vec![text_message("user", "t18 t19 t20 t21".into())],
            text_cfg.clone(),
        );
        let mut t4 = driver.enqueue_stream_start(
            "lane-a4",
            vec![text_message("user", "t22 t23 t24 t25".into())],
            text_cfg.clone(),
        );
        for _ in 0..8 {
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(
            driver.state.running_len_for_test(),
            super::LANES,
            "all 4 scheduled lanes must be occupied"
        );

        let mut cold_red =
            driver.enqueue_stream_start("cold-red", make_img_msgs(&red_png), cfg.clone());
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(
            driver.state.running_len_for_test(),
            super::LANES,
            "all 4 text lanes must still be running when checking initial cold wait reason"
        );
        let snap = cold_red.progress.snapshot();
        assert_eq!(
            snap.phase, "slot",
            "cold image at 4/4 full lanes must report phase == slot: {snap:?}"
        );
        assert_eq!(
            snap.slot_reason.as_deref(),
            Some("exclusive"),
            "cold image at 4/4 full lanes with unrelated blue_png in RAM must immediately report slot_reason == Some(\"exclusive\"): {snap:?}"
        );

        driver.drive_streams(&mut [&mut t1, &mut t2, &mut t3, &mut t4, &mut cold_red]);
        assert_eq!(cold_red.done().cached_tokens, Some(0));
        for owner in ["lane-a1", "lane-a2", "lane-a3", "lane-a4", "cold-red"] {
            driver.release_owner(owner);
        }
    }

    // (b) 2-image turn `[blue_png, cold_green_png]` (prefix matches `blue_png`,
    //     but `green_png` is cold and absent from `vision.cache`) behind 4/4 full
    //     lanes -> IMMEDIATELY reports `phase == "slot"`, `slot_reason == Some("exclusive")`.
    {
        let mut t1 = driver.enqueue_stream_start(
            "lane-b1",
            vec![text_message("user", "t10 t11 t12".into())],
            text_cfg.clone(),
        );
        let mut t2 = driver.enqueue_stream_start(
            "lane-b2",
            vec![text_message("user", "t13 t14 t15".into())],
            text_cfg.clone(),
        );
        let mut t3 = driver.enqueue_stream_start(
            "lane-b3",
            vec![text_message("user", "t16 t17 t18".into())],
            text_cfg.clone(),
        );
        let mut t4 = driver.enqueue_stream_start(
            "lane-b4",
            vec![text_message("user", "t19 t20 t21".into())],
            text_cfg.clone(),
        );
        for _ in 0..8 {
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), super::LANES);

        let mut two_img_msgs = make_img_msgs(&blue_png);
        two_img_msgs.push(text_message("assistant", blue_seed.text.clone()));
        two_img_msgs.push(image_user_message(&green_png, "t22 t23".into()));
        let mut cold_second = driver.enqueue_stream_start("cold-second", two_img_msgs, cfg.clone());
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        let snap = cold_second.progress.snapshot();
        assert_eq!(snap.phase, "slot");
        assert_eq!(
            snap.slot_reason.as_deref(),
            Some("exclusive"),
            "second cold image absent from vision.cache must report slot_reason == Some(\"exclusive\"): {snap:?}"
        );

        driver.drive_streams(&mut [&mut t1, &mut t2, &mut t3, &mut t4, &mut cold_second]);
        for owner in ["lane-b1", "lane-b2", "lane-b3", "lane-b4", "cold-second"] {
            driver.release_owner(owner);
        }
    }

    // (c) Matching warm cached image (`blue_png`) behind 4/4 full text lanes ->
    //     IMMEDIATELY reports `phase == "slot"` and `slot_reason == None` (plain
    //     slot wait), never `"exclusive"`, and admits concurrently as soon as
    //     1 of the 4 text lanes finishes!
    {
        driver.state.inner.vision.drop_encoder_for_test();
        let calls_before = driver.state.inner.vision.encoder_forward_calls();

        // Give `lane-c1` fewer output tokens so it finishes first while
        // `lane-c2..4` keep decoding, allowing `warm-blue` to join concurrently!
        let mut t1 = driver.enqueue_stream_start(
            "lane-c1",
            vec![text_message("user", "t10 t11 t12".into())],
            ChatConfig {
                max_new_tokens: Some(4),
                ..text_cfg.clone()
            },
        );
        let mut t2 = driver.enqueue_stream_start(
            "lane-c2",
            vec![text_message("user", "t13 t14 t15".into())],
            ChatConfig {
                max_new_tokens: Some(20),
                ..text_cfg.clone()
            },
        );
        let mut t3 = driver.enqueue_stream_start(
            "lane-c3",
            vec![text_message("user", "t16 t17 t18".into())],
            ChatConfig {
                max_new_tokens: Some(20),
                ..text_cfg.clone()
            },
        );
        let mut t4 = driver.enqueue_stream_start(
            "lane-c4",
            vec![text_message("user", "t19 t20 t21".into())],
            ChatConfig {
                max_new_tokens: Some(20),
                ..text_cfg
            },
        );
        for _ in 0..8 {
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), super::LANES);

        let mut warm_blue_msgs = make_img_msgs(&blue_png);
        warm_blue_msgs.push(text_message("assistant", blue_seed.text));
        warm_blue_msgs.push(text_message("user", "followup t24 t25".into()));
        let mut warm_blue = driver.enqueue_stream_start("warm-blue", warm_blue_msgs, cfg);
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(driver.state.running_len_for_test(), super::LANES);
        let snap = warm_blue.progress.snapshot();
        assert_eq!(
            snap.phase, "slot",
            "warm matching cached image at 4/4 full lanes must report phase == slot: {snap:?}"
        );
        assert_eq!(
            snap.slot_reason, None,
            "warm matching cached image at 4/4 full lanes must report plain slot wait (slot_reason == None): {snap:?}"
        );

        driver.drive_streams(&mut [&mut t1, &mut t2, &mut t3, &mut t4, &mut warm_blue]);
        assert!(
            warm_blue
                .snaps
                .iter()
                .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
            "warm matching cached image must never enter exclusive drain: {:?}",
            warm_blue.snaps
        );
        assert_eq!(warm_blue.done().cached_tokens, Some(96));
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(
            driver.state.inner.vision.encoder_forward_calls(),
            calls_before
        );
    }
}

/// Codex R3 F1 + R4 F1/F2 regression: at most one live non-preemptible lane may
/// run at a time, while up to 3 preemptible text lanes run concurrently beside
/// it. When a 2nd cached-image turn arrives (either in `pending` OR already
/// prepared in `self.held`) while a 1st cached-image turn is live on an
/// on-demand pool whose headroom caps growth at 8 blocks:
/// - The 2nd cached-image turn waits cleanly until the 1st finishes with ZERO
///   spurious `try_grow_pool` / GPU-sync growth retries across decode passes.
/// - An unrelated text peer queued behind the 2nd cached-image turn STILL runs
///   concurrently (`max_batch_occupancy >= 2`) alongside the 1st cached-image
///   turn (zero HoL blocking).
/// - Both cached-image turns complete `Ok` with zero `capacity_exhausted` and
///   zero ViT reloads.
#[test]
fn concurrent_cached_image_turns_defer_when_headroom_caps_pool_growth() {
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    let _host = memory::scoped_fixture_host();
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let seed_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_seed_msgs = || {
        vec![
            image_user_message(&blue_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, cfg, mut inner) =
        build_multimodal_inner("r3-f1-headroom-capped-nonpreemptible", true);
    let headroom_cap = Arc::new(AtomicU32::new(8));
    let grow_probe_calls = Arc::new(AtomicUsize::new(0));
    {
        // Physical pool starts at 8 blocks (usable = 7), configured ceiling is
        // 16 blocks (usable = 15), and host headroom refuses any grow past 8.
        let mut dyn_adapter = paged::create_with_blocks(&cfg, 8, 16).unwrap();
        dyn_adapter.set_extent_growth(1);
        let cap = Arc::clone(&headroom_cap);
        let probe_calls = Arc::clone(&grow_probe_calls);
        dyn_adapter.set_grow_headroom_probe_override(Some(Arc::new(move |req| {
            probe_calls.fetch_add(1, Ordering::Relaxed);
            Ok(req.min(cap.load(Ordering::Relaxed)))
        })));
        inner.decoder.paged = Some(dyn_adapter);
    }
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();

    // Seed `blue_png` prefix at row 96 (3 blocks), then drop encoder + release seed.
    let seed_res = driver
        .session_start("r3f1-seed", make_seed_msgs(), seed_cfg)
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    driver.release_owner("r3f1-seed");
    driver.state.inner.vision.drop_encoder_for_test();
    grow_probe_calls.store(0, Ordering::Relaxed);

    let make_followup = |suffix: &str| {
        let mut msgs = make_seed_msgs();
        msgs.push(text_message("assistant", seed_res.text.clone()));
        msgs.push(text_message("user", suffix.to_string()));
        msgs
    };
    let decode_cfg = ChatConfig {
        max_new_tokens: Some(40),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let text_cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // Wave 1 (`admit_pending` path): enqueue `turn_a`, `turn_b`, and `text_peer`
    // (behind `turn_b`). `turn_b` stays queued in `pending` until `turn_a`
    // finishes while `text_peer` runs concurrently with `turn_a`, with ZERO
    // `try_grow_pool` calls.
    let mut turn_a = driver.enqueue_stream_start(
        "r3f1-a",
        make_followup("followup t20 t21"),
        decode_cfg.clone(),
    );
    let mut turn_b = driver.enqueue_stream_start(
        "r3f1-b",
        make_followup("followup t22 t23"),
        decode_cfg.clone(),
    );
    let mut text_peer = driver.enqueue_stream_start(
        "r3f1-text",
        vec![text_message("user", "t10 t11 t12".into())],
        text_cfg.clone(),
    );

    let mut b_waited_until_a_finished = true;
    for _ in 0..512 {
        let _ = driver.state.drive(&mut driver.receiver);
        let a_done = turn_a.poll();
        let b_done = turn_b.poll();
        let t_done = text_peer.poll();
        if !a_done {
            let b_phase = turn_b.progress.snapshot().phase;
            if matches!(b_phase.as_str(), "prefill" | "decode" | "done") {
                b_waited_until_a_finished = false;
            }
        }
        if a_done && b_done && t_done {
            break;
        }
    }
    assert!(
        turn_a.poll() && turn_b.poll() && text_peer.poll(),
        "both cached-image turns and concurrent text peer must finish"
    );
    assert!(
        b_waited_until_a_finished,
        "2nd non-preemptible cached-image turn must wait until 1st finishes"
    );
    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2,
        "unrelated text peer must run concurrently alongside 1st cached-image turn while 2nd waits (max_batch_occupancy={})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert_eq!(
        grow_probe_calls.load(Ordering::Relaxed),
        0,
        "parked 2nd cached-image turn must trigger ZERO try_grow_pool / GPU-sync growth retries"
    );
    assert_eq!(turn_a.done().cached_tokens, Some(96));
    assert_eq!(turn_b.done().cached_tokens, Some(96));
    assert!(text_peer.done().num_tokens.unwrap_or(0) > 0);
    assert!(
        turn_b
            .snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "parked 2nd warm cached-image turn must not report exclusive: {:?}",
        turn_b.snaps
    );
    for owner in ["r3f1-a", "r3f1-b", "r3f1-text"] {
        driver.release_owner(owner);
    }

    // Wave 2 (`admit_prepared_inner` / `retry_held` path): admit `turn_c`, park
    // a prepared 2nd cached-image turn `turn_d` directly in `self.held`, and
    // enqueue `text_peer_2`. `retry_held` must keep `turn_d` in `self.held`
    // without HoL-blocking `text_peer_2` or calling `try_grow_pool`.
    let mut turn_c = driver.enqueue_stream_start(
        "r3f1-c",
        make_followup("followup t24 t25"),
        decode_cfg.clone(),
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!turn_c.poll(), "turn_c must be actively running");

    let (plumbing, rx) = crate::engine::napi_glue::chat_stream_plumbing();
    let held_cmd = crate::engine::cmd::ChatCmd::StreamSessionStart {
        messages: make_followup("followup t26 t27"),
        config: ChatConfig {
            cache_owner_id: Some("r3f1-d".to_string()),
            ..decode_cfg
        },
        stream_tx: plumbing.stream_tx,
        cancelled: plumbing.cancelled,
    };
    assert!(
        driver.state.park_prepared_in_held_for_test(held_cmd),
        "turn_d must park in self.held as a prepared cached-media turn"
    );
    let mut turn_d = StreamCapture {
        progress: Arc::clone(&plumbing.handle.progress),
        rx,
        done: None,
        snaps: Vec::new(),
    };
    let mut text_peer_2 = driver.enqueue_stream_start(
        "r3f1-text-2",
        vec![text_message("user", "t13 t14 t15".into())],
        text_cfg,
    );

    let mut wave2_peak_running = 0usize;
    let mut d_waited_until_c_finished = true;
    for _ in 0..512 {
        let _ = driver.state.drive(&mut driver.receiver);
        wave2_peak_running = wave2_peak_running.max(driver.state.running_len_for_test());
        let c_done = turn_c.poll();
        let d_done = turn_d.poll();
        let t_done = text_peer_2.poll();
        if !c_done {
            let d_phase = turn_d.progress.snapshot().phase;
            if matches!(d_phase.as_str(), "prefill" | "decode" | "done") {
                d_waited_until_c_finished = false;
            }
        }
        if c_done && d_done && t_done {
            break;
        }
    }
    assert!(
        turn_c.poll() && turn_d.poll() && text_peer_2.poll(),
        "Wave 2 turns (turn_c, held turn_d, text_peer_2) must all finish"
    );
    assert!(
        d_waited_until_c_finished,
        "held 2nd non-preemptible turn_d must wait in self.held until turn_c finishes"
    );
    assert!(
        wave2_peak_running >= 2,
        "text_peer_2 must run concurrently alongside turn_c while turn_d is held in self.held (wave2_peak_running={wave2_peak_running})"
    );
    assert_eq!(
        grow_probe_calls.load(Ordering::Relaxed),
        0,
        "held 2nd cached-image turn must ALSO trigger ZERO try_grow_pool calls across decode passes"
    );
    assert_eq!(turn_c.done().cached_tokens, Some(96));
    assert_eq!(turn_d.done().cached_tokens, Some(96));
    assert_eq!(
        driver
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_telemetry()
            .unwrap()
            .total_blocks,
        8,
        "pool must stay at headroom cap 8 blocks"
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
}

/// Codex R3 F2 regression: when `indexer_compress_ratio > 1` (here 8),
/// `last_image_end` is not a multiple of `compress_ratio` (76), and `prompt_len`
/// lands inside the unfinished boundary compression block (`76 <= 79 < 80`),
/// scheduled cached-media prefill must free `cached_features` immediately once
/// `reached >= last_image_end` while retaining explicit 3-axis M-RoPE
/// `decoder.positions` until `reached >= last_image_end.next_multiple_of(ratio)`.
/// Completing block `[72..80)` during decode must produce bit-identical compressed
/// index keys and decode logits/tokens vs exclusive `run_media` in both solo and
/// batched multi-lane scheduled decode.
#[test]
fn partial_image_unfinished_qsa_compression_block_matches_exclusive_decode() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, HybridSchedulerBackend};

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);

    let build_ratio8 = |name: &str| {
        let (dir, mmproj, mut cfg, mut inner) = build_multimodal_inner(name, true);
        cfg.indexer_compress_ratio = 8;
        cfg.indexer_budget = cfg.indexer_budget.max(8).next_multiple_of(8);
        cfg.validate().unwrap();
        inner.decoder.config = Arc::new(cfg.clone());
        inner.decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
        (dir, mmproj, cfg, inner)
    };

    // `<|im_start|> user describe t8..t16 [64 <|image_pad|>] <|im_end|> <|im_start|> assistant`
    // -> image run [12..76), last_image_end = 76, prompt_len = 79, c2 = 64 < 76.
    // With indexer_compress_ratio = 8:
    // - block 9 covers [72..80), starting INSIDE the image at pos 72 < 76!
    // - index_clear_row = 76.next_multiple_of(8) = 80 > prompt_len = 79!
    // - prefill leaves index_tail.len() = 7 ([72..79)), so decode step 0 completes block 9!
    let turn_text = "describe t8 t9 t10 t11 t12 t13 t14 t15 t16".to_string();
    let make_msgs = || vec![image_user_message(&red_png, turn_text.clone())];
    let decode_cfg = ChatConfig {
        max_new_tokens: Some(10),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // (a) Direct solo decode: compare boundary compressed index block 9 AND
    //     decode logits bit-for-bit against exclusive cold `run_media`.
    {
        let (_c_dir, _, cfg, mut cold_inner) = build_ratio8("r3-f2-ratio8-cold");
        let qsa_layer = (0..cfg.num_hidden_layers)
            .find(|&i| !cfg.linear(i))
            .expect("fixture has QSA layer");

        let (cold_cached, cold_prefill_logits) =
            prefill_multimodal_logits(&mut cold_inner, 1, make_msgs(), true);
        assert_eq!(cold_cached, 0);
        assert_eq!(cold_inner.decoder.history.len(), 79);
        let pos72 = cold_inner.decoder.positions[72];
        assert!(
            pos72[0] != pos72[1] || pos72[1] != pos72[2],
            "block 9 start pos 72 must carry non-1D 3-axis M-RoPE position (got {pos72:?})"
        );

        let (_w_dir, _, _, mut warm_inner) = build_ratio8("r3-f2-ratio8-warm");
        let (w_cached1, _) = prefill_multimodal_logits(&mut warm_inner, 1, make_msgs(), true);
        assert_eq!(w_cached1, 0);
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.release_scheduled_cache(1).unwrap();
        warm_inner.release_scheduled_recurrent_for(1);
        warm_inner.vision.drop_encoder_for_test();

        let mut admitted = admit_paged_turn(
            &mut warm_inner,
            make_msgs(),
            decode_cfg.clone(),
            TurnKind::Start,
            true,
        )
        .unwrap();
        assert!(
            warm_inner
                .try_prepare_cached_media_turn(2, &mut admitted, true)
                .unwrap(),
            "Turn 2 must prepare via partial-image RAM cell + vision.cache"
        );
        let outcome = warm_inner
            .prepare_cached_media_prefix(2, &admitted.tokens, &[], true, 0, 32, true)
            .unwrap();
        let prefix = match outcome {
            CachedMediaPrefixOutcome::Admission(
                crate::engine::hybrid_scheduler::ScheduledPrefixAdmission::Ready(p),
            ) => p,
            _ => panic!("expected Ready prefix for partial-image ratio=8 bridge"),
        };
        assert_eq!(prefix.cached, 64);
        assert_eq!(admitted.tokens.len(), 79);

        let warm_prefill_logits = super::f32s(
            &warm_inner
                .paged_prefill(
                    &admitted.tokens[prefix.cached..],
                    &prefix,
                    Stream::generation(),
                )
                .unwrap(),
        );
        assert_eq!(warm_prefill_logits, cold_prefill_logits);
        assert!(
            warm_inner
                .media_specs
                .get(&2)
                .is_some_and(|spec| spec.cached_features.is_empty()),
            "cached_features must still be freed immediately once reached >= last_image_end"
        );
        assert!(
            !warm_inner.decoder.positions.is_empty(),
            "decoder.positions must be retained while unfinished QSA block [72..80) spans last_image_end"
        );
        let warm_shape = warm_inner.decoder.caches[qsa_layer].history_shape();
        let cold_shape = cold_inner.decoder.caches[qsa_layer].history_shape();
        assert_eq!((warm_shape.1, warm_shape.2), (9, 7));
        assert_eq!((cold_shape.1, cold_shape.2), (9, 7));
        assert_eq!(warm_inner.decoder.history.len(), 79);
        assert_eq!(cold_inner.decoder.history.len(), 79);

        // Decode 6 tokens: step 0 writes pos 79 and completes block 9 [72..80)
        // (index_blocks: 9 -> 10, index_tail: 7 -> 0), then steps 1..5 run in
        // sparse mode (`nb = 10 > topk = 1`) scoring against block 9!
        let mut next_tok = warm_prefill_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        for step in 0..6usize {
            let cold_step_logits = super::f32s(
                &cold_inner
                    .run_paged_decode_step_batched(&[(1, next_tok)])
                    .unwrap(),
            );
            let warm_step_logits = super::f32s(
                &warm_inner
                    .run_paged_decode_step_batched(&[(2, next_tok)])
                    .unwrap(),
            );
            assert_eq!(
                warm_step_logits, cold_step_logits,
                "solo decode step {step} logits must be bit-identical vs exclusive run_media"
            );
            cold_inner.activate_paged_seq(1).unwrap();
            warm_inner.activate_paged_seq(2).unwrap();
            if step == 0 {
                let warm_shape = warm_inner.decoder.caches[qsa_layer].history_shape();
                let cold_shape = cold_inner.decoder.caches[qsa_layer].history_shape();
                assert_eq!((warm_shape.1, warm_shape.2), (10, 0));
                assert_eq!((cold_shape.1, cold_shape.2), (10, 0));
                assert_eq!(warm_inner.decoder.history.len(), 80);
                assert_eq!(cold_inner.decoder.history.len(), 80);
                let warm_idx = warm_inner
                    .decoder
                    .index_keys(qsa_layer)
                    .expect("warm compressed index keys");
                let cold_idx = cold_inner
                    .decoder
                    .index_keys(qsa_layer)
                    .expect("cold compressed index keys");
                assert_eq!(
                    super::f32s(&warm_idx),
                    super::f32s(&cold_idx),
                    "boundary compressed index block 9 [72..80) must be bit-identical vs exclusive run_media"
                );
            }
            next_tok = warm_step_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
        }
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.scheduled_turn_closed(2);
    }

    // (b) End-to-end multi-lane batched scheduled decode (Turn 2 concurrent with
    //     a text peer on the shared 4-lane scheduler) vs exclusive `run_media`.
    {
        let (_ref_dir, _, _, ref_inner) = build_ratio8("r3-f2-ratio8-sched-ref");
        let mut ref_driver = MultimodalDriver::new(ref_inner);
        ref_driver.state.set_enabled_for_test(false);
        let mut ref_t = ref_driver.enqueue_stream_start("ref-r8", make_msgs(), decode_cfg.clone());
        ref_driver.drive_streams(&mut [&mut ref_t]);
        let ref_done = ref_t.done().clone();

        let (_dir, _, _, inner) = build_ratio8("r3-f2-ratio8-sched");
        let mut driver = MultimodalDriver::new(inner);
        let mut t1 = driver.enqueue_stream_start("r8-seed", make_msgs(), decode_cfg.clone());
        driver.drive_streams(&mut [&mut t1]);
        assert_eq!(t1.done().cached_tokens, Some(0));
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
        driver.release_owner("r8-seed");
        driver.state.inner.vision.drop_encoder_for_test();

        let mut t2 = driver.enqueue_stream_start("r8-turn2", make_msgs(), decode_cfg.clone());
        let mut peer = driver.enqueue_stream_start(
            "r8-peer",
            vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
            decode_cfg,
        );
        driver.drive_streams(&mut [&mut t2, &mut peer]);
        assert_eq!(t2.done().cached_tokens, Some(64));
        assert_eq!(t2.done().text, ref_done.text);
        assert_eq!(t2.done().raw_text, ref_done.raw_text);
        assert_eq!(t2.done().num_tokens, ref_done.num_tokens);
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    }
}

/// Codex R3 F3 regression: a queued image command waiting in `self.pending`
/// across many decode passes at 4/4 full scheduled lanes must compute its
/// per-image SHA-256 digests at most ONCE (zero re-hashing on subsequent
/// passes), while text commands and image commands queued with no cached media
/// compute zero digests.
#[test]
fn queued_image_digests_computed_once_across_waiting_passes_at_full_lanes() {
    let _host = memory::scoped_fixture_host();
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let text_cfg = ChatConfig {
        max_new_tokens: Some(24),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_img_msgs = || {
        vec![
            image_user_message(&blue_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let lane_prompts = ["t10 t11 t12", "t13 t14 t15", "t16 t17 t18", "t10 t11 t12"];

    // (a) Fresh scheduler with zero cached media: waiting image turn computes 0 digests.
    {
        let (_dir, _, _, mut inner) = build_multimodal_inner("r3-f3-no-cached-media", true);
        Arc::make_mut(&mut inner.decoder.config).eos_token_id = 63;
        inner.defaults.eos_token_ids.clear();
        let mut driver = MultimodalDriver::new(inner);
        let mut lanes: Vec<StreamCapture> = lane_prompts
            .iter()
            .enumerate()
            .map(|(i, prompt)| {
                driver.enqueue_stream_start(
                    &format!("cold-lane-{i}"),
                    vec![text_message("user", (*prompt).to_string())],
                    ChatConfig {
                        cache_salt: Some(format!("cold-salt-{i}")),
                        ..text_cfg.clone()
                    },
                )
            })
            .collect();
        for _ in 0..8 {
            if lanes.iter_mut().all(|l| l.poll()) {
                break;
            }
            let _ = driver.state.drive(&mut driver.receiver);
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(
            driver.state.running_len_for_test(),
            super::LANES,
            "cold setup lanes={:?}",
            lanes
                .iter_mut()
                .map(|l| l
                    .poll()
                    .then(|| (l.done().num_tokens, l.done().finish_reason.clone())))
                .collect::<Vec<_>>()
        );

        // Put a blocked `ReleaseCacheOwner` for active `"cold-lane-0"` at idx 0
        // (skipped via `idx += 1; continue`) so `cold_img` stays at idx 1 in
        // `self.pending` and is re-evaluated by `admit_pending` on every pass.
        let (rel_tx, mut rel_rx) = tokio::sync::oneshot::channel();
        driver
            .sender
            .send(ModelCommand::from_chat(
                crate::engine::cmd::ChatCmd::ReleaseCacheOwner {
                    owner_id: "cold-lane-0".to_string(),
                    reply: rel_tx,
                },
            ))
            .unwrap();
        let mut cold_img = driver.enqueue_stream_start("cold-wait", make_img_msgs(), cfg.clone());
        for pass in 0..5 {
            let _ = driver.state.drive(&mut driver.receiver);
            assert_eq!(
                driver.state.running_len_for_test(),
                super::LANES,
                "pass {pass}: all 4 lanes must stay full while checking zero-hash cold image wait (done={:?})",
                lanes
                    .iter_mut()
                    .map(|l| l
                        .poll()
                        .then(|| (l.done().num_tokens, l.done().finish_reason.clone())))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                driver.state.pending_image_digest_computes_for_test(),
                vec![0, 0],
                "image turn waiting when no media is cached anywhere must hash 0 times"
            );
        }
        let mut all: Vec<&mut StreamCapture> = lanes.iter_mut().collect();
        all.push(&mut cold_img);
        driver.drive_streams(&mut all);
        assert!(rel_rx.try_recv().is_ok());
    }

    // (b) Warm media cached in RAM + 4/4 lanes full: waiting matching image turn
    //     hashes ONCE across 10+ decode passes, and a queued text turn hashes 0 times.
    {
        let (_dir, _, _, mut inner) = build_multimodal_inner("r3-f3-cached-once", true);
        Arc::make_mut(&mut inner.decoder.config).eos_token_id = 63;
        inner.defaults.eos_token_ids.clear();
        let mut driver = MultimodalDriver::new(inner);
        let seed = driver
            .session_start("r3f3-seed", make_img_msgs(), cfg.clone())
            .unwrap();
        driver.release_owner("r3f3-seed");
        driver.state.inner.vision.drop_encoder_for_test();

        let mut lanes: Vec<StreamCapture> = lane_prompts
            .iter()
            .enumerate()
            .map(|(i, prompt)| {
                driver.enqueue_stream_start(
                    &format!("warm-lane-{i}"),
                    vec![text_message("user", (*prompt).to_string())],
                    ChatConfig {
                        cache_salt: Some(format!("warm-salt-{i}")),
                        ..text_cfg.clone()
                    },
                )
            })
            .collect();
        for _ in 0..8 {
            if lanes.iter_mut().all(|l| l.poll()) {
                break;
            }
            let _ = driver.state.drive(&mut driver.receiver);
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), super::LANES);

        let mut warm_msgs = make_img_msgs();
        warm_msgs.push(text_message("assistant", seed.text));
        warm_msgs.push(text_message("user", "followup t24 t25".into()));
        let mut warm_img = driver.enqueue_stream_start("warm-wait", warm_msgs, cfg.clone());
        let mut queued_text = driver.enqueue_stream_start(
            "text-wait",
            vec![text_message("user", "t26 t27 t28".into())],
            cfg,
        );

        for pass in 0..10 {
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            assert_eq!(
                driver.state.running_len_for_test(),
                super::LANES,
                "pass {pass}: all 4 lanes must stay full across the 10 checked decode passes (done={:?})",
                lanes
                    .iter_mut()
                    .map(|l| l
                        .poll()
                        .then(|| (l.done().num_tokens, l.done().finish_reason.clone())))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                driver.state.pending_image_digest_computes_for_test(),
                vec![1, 0],
                "waiting image command must compute digests exactly ONCE and text command 0 times"
            );
        }

        let mut all: Vec<&mut StreamCapture> = lanes.iter_mut().collect();
        all.push(&mut warm_img);
        all.push(&mut queued_text);
        driver.drive_streams(&mut all);
        assert_eq!(warm_img.done().cached_tokens, Some(96));
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    }
}

/// Codex R3 F4 regression: when Turn 1 published only a partial-image RAM
/// checkpoint splitting Image 0 (`cell.media_prompt_len == entry.depth()`) and
/// `vision.cache` is later evicted, an exact-digest Turn 2 queued behind 4/4
/// full scheduled lanes must immediately report `phase == "slot"` and
/// `slot_reason == Some("exclusive")` (never masked as plain `None`) because
/// resuming past the split image already requires exclusive ViT replay.
#[test]
fn partial_image_split_checkpoint_without_vision_cache_reports_exclusive_at_full_lanes() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let text_cfg = ChatConfig {
        max_new_tokens: Some(20),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    // Image run [12..76), prompt_len = 79 -> only partial checkpoint (64, 64).
    let turn1_text = "describe t8 t9 t10 t11 t12 t13 t14 t15 t16".to_string();
    let make_turn1 = || vec![image_user_message(&red_png, turn1_text.clone())];

    let (_dir, _, _, inner) = build_multimodal_inner("r3-f4-split-no-vcache", true);
    let mut driver = MultimodalDriver::new(inner);
    let t1_done = driver
        .session_start("r3f4-seed", make_turn1(), cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    let t1_cells: Vec<(usize, usize)> = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .filter_map(|e| {
            let cell = e.ram()?;
            cell.is_media()
                .then_some((e.depth(), cell.media_prompt_len))
        })
        .collect();
    assert_eq!(
        t1_cells,
        vec![(64, 64)],
        "Turn 1 must publish only a partial-image cell splitting Image 0 at row 64"
    );

    // Release Turn 1 owner and evict `vision.cache` (encoder can reload on exclusive replay).
    driver.release_owner("r3f4-seed");
    driver.state.inner.vision.drop_encoder_and_cache_for_test();

    // Direct check: exact-digest match on a split checkpoint without vision.cache
    // must NOT pass `may_admit_cached_media`.
    let (_, red_digests) = crate::engine::cache::compute_image_cache_keys(&[red_png.as_slice()]);
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(None, false, 0, &red_digests),
        "split partial-image checkpoint without vision.cache must fail may_admit_cached_media"
    );

    // Occupy all 4/4 scheduled lanes with active text turns.
    let lane_prompts = [
        "t10 t11 t12 t13",
        "t14 t15 t16 t17",
        "t18 t19 t20 t21",
        "t22 t23 t24 t25",
    ];
    let mut lanes: Vec<StreamCapture> = lane_prompts
        .iter()
        .enumerate()
        .map(|(i, prompt)| {
            driver.enqueue_stream_start(
                &format!("r3f4-lane-{i}"),
                vec![text_message("user", (*prompt).to_string())],
                text_cfg.clone(),
            )
        })
        .collect();
    for _ in 0..8 {
        let _ = driver.state.drive(&mut driver.receiver);
        if driver.state.running_len_for_test() == super::LANES {
            break;
        }
    }
    assert_eq!(driver.state.running_len_for_test(), super::LANES);

    // Enqueue Turn 2 with the same `red_png`.
    let turn2_msgs = vec![
        image_user_message(&red_png, turn1_text),
        text_message("assistant", t1_done.text),
        text_message("user", "followup t20 t21 t22".into()),
    ];
    let mut turn2 = driver.enqueue_stream_start("r3f4-turn2", turn2_msgs, cfg);
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert_eq!(driver.state.running_len_for_test(), super::LANES);
    let snap = turn2.progress.snapshot();
    assert_eq!(
        snap.phase, "slot",
        "split partial-image turn without vision.cache at 4/4 lanes must report phase == slot: {snap:?}"
    );
    assert_eq!(
        snap.slot_reason.as_deref(),
        Some("exclusive"),
        "split partial-image turn without vision.cache at 4/4 lanes must IMMEDIATELY report slot_reason == Some(\"exclusive\"): {snap:?}"
    );

    let mut all: Vec<&mut StreamCapture> = lanes.iter_mut().collect();
    all.push(&mut turn2);
    driver.drive_streams(&mut all);
    assert_eq!(turn2.done().cached_tokens, Some(64));
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        2,
        "exclusive replay after vision.cache eviction must re-run ViT once"
    );
}

/// Codex R4 F3 regression: when an image ends EXACTLY at a 32-token block
/// boundary (`last_image_end == entry.depth() == 96`, `media_splits_image ==
/// false`) and Turn 1 publishes ONLY that block-aligned RAM checkpoint,
/// clearing `vision.cache` MUST NOT falsely treat the checkpoint as split.
/// `may_admit_cached_media` stays `true`, and a fresh-owner Turn 2 runs
/// concurrently with a text peer on the shared scheduler (`max_batch_occupancy
/// >= 2`, zero `slot_reason == Some("exclusive")`, zero ViT forward calls).
#[test]
fn block_aligned_image_end_checkpoint_without_vision_cache_runs_concurrently() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    // `<|im_start|> user` (2) + `"describe"` (1) + `t8..=t36` (29) = 32 tokens
    // before the 64-token image -> image run `[32..96)`, `last_image_end = 96`!
    // Following assistant + user text brings `p1` to 114 (`96 < p1 < 128`,
    // `p1 - 96 >= 8`), publishing ONLY the block-aligned media cell at row 96.
    let prefix_30: String = std::iter::once("describe".to_string())
        .chain((8..=36).map(|i| format!("t{i}")))
        .collect::<Vec<_>>()
        .join(" ");
    let make_turn1 = || {
        vec![
            image_user_message(&red_png, prefix_30.clone()),
            text_message("assistant", "t40 t41 t42 t43 t44 t45".into()),
            text_message("user", "t46 t47 t48".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("r4-f3-block-aligned-image-end", true);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();

    let t1_done = driver
        .session_start("r4f3-seed", make_turn1(), cfg.clone())
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);

    let t1_cells: Vec<(usize, usize, bool)> = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .filter_map(|e| {
            let cell = e.ram()?;
            cell.is_media()
                .then_some((e.depth(), cell.media_prompt_len, cell.media_splits_image))
        })
        .collect();
    assert_eq!(
        t1_cells,
        vec![(96, 96, false)],
        "Turn 1 must publish ONLY the exact block-aligned media checkpoint (depth=96, media_prompt_len=96, media_splits_image=false)"
    );

    // Release Turn 1 owner and drop BOTH ViT encoder AND `vision.cache`!
    driver.release_owner("r4f3-seed");
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    // Direct checks: exact match AND 2-image prefix match must recognize that
    // row 96 ends cleanly (`media_splits_image == false`) without needing
    // `red_png` in `vision.cache`.
    let (_, red_digests) = crate::engine::cache::compute_image_cache_keys(&[red_png.as_slice()]);
    assert!(
        driver
            .state
            .inner
            .may_admit_cached_media(None, false, 0, &red_digests),
        "block-aligned non-split media checkpoint must pass may_admit_cached_media even after vision.cache eviction"
    );
    let red_words = super::media::digest_words(&red_digests).unwrap();
    let two_digests = vec![red_words[0], [9, 8, 7, 6]];
    assert!(
        driver
            .state
            .inner
            .prefix_states
            .has_matching_media_ram(&two_digests, 0, |idx| idx == 1),
        "2-image prefix match after block-aligned non-split Image 0 must only require Image 1 in vision.cache"
    );

    // Launch fresh-owner Turn 2 concurrently with an unrelated text peer.
    let mut turn2_msgs = make_turn1();
    turn2_msgs.push(text_message("assistant", t1_done.text));
    turn2_msgs.push(text_message("user", "followup t50 t51 t52".into()));
    let mut turn2 = driver.enqueue_stream_start("r4f3-turn2", turn2_msgs, cfg.clone());
    let mut text_peer = driver.enqueue_stream_start(
        "r4f3-text",
        vec![text_message("user", "t10 t11 t12 t13".into())],
        cfg,
    );
    let peak_running = driver.drive_streams(&mut [&mut turn2, &mut text_peer]);

    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
        "block-aligned cached-image Turn 2 must run concurrently with text peer after vision.cache eviction (max_batch_occupancy={}, peak_running={})",
        driver.state.max_batch_occupancy_for_test(),
        peak_running
    );
    assert!(
        turn2
            .snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "block-aligned cached-image Turn 2 must never wait on exclusive drain: {:?}",
        turn2.snaps
    );
    assert_eq!(turn2.done().cached_tokens, Some(96));
    assert!(text_peer.done().num_tokens.unwrap_or(0) > 0);
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        1,
        "block-aligned Turn 2 must execute with ZERO new ViT forward calls"
    );
}

/// Codex R5 F1 regression: `may_admit_cached_media`, `cached_media_digest_limit`,
/// and `has_matching_media_ram` must be strictly scoped by `cache_salt`.
/// Caching an image under salt 1 must never match a live owner or RAM check for
/// salt 2, and a fresh-owner request with the same image under salt 2 at 4/4
/// full scheduled lanes must immediately report `phase == "slot"` and
/// `slot_reason == Some("exclusive")` (zero cross-tenant cache-presence leak).
#[test]
fn cached_media_admission_and_slot_reason_are_scoped_by_cache_salt() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let salt1_str = "r5-f1-salt-1";
    let salt2_str = "r5-f1-salt-2";
    let salt3_str = "r5-f1-salt-3";
    let salt1 = crate::engine::params::cache_salt(Some(salt1_str));
    let salt2 = crate::engine::params::cache_salt(Some(salt2_str));
    let salt3 = crate::engine::params::cache_salt(Some(salt3_str));
    assert_ne!(salt1, salt2);
    assert_ne!(salt1, salt3);

    let make_cfg = |salt: &str, max_new_tokens: i32| ChatConfig {
        max_new_tokens: Some(max_new_tokens),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        cache_salt: Some(salt.to_string()),
        ..Default::default()
    };
    let make_img_msgs = |png: &[u8]| {
        vec![
            image_user_message(png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("r5-f1-cache-salt-scope", true);
    let mut driver = MultimodalDriver::new(inner);

    // 1. Cache `red_png` under `salt1` (RAM hit + live owner row).
    driver
        .session_start(
            "salt1-owner",
            make_img_msgs(&red_png),
            make_cfg(salt1_str, 4),
        )
        .unwrap();
    let owner_seq = driver.state.owner_sequences["salt1-owner"];
    let (_, red_digests) = crate::engine::cache::compute_image_cache_keys(&[red_png.as_slice()]);
    let red_words = super::media::digest_words(&red_digests).unwrap();

    // Direct live-owner & RAM salt-scoping checks BEFORE releasing `salt1-owner`.
    assert!(
        driver
            .state
            .inner
            .may_admit_cached_media(Some(owner_seq), true, salt1, &red_digests),
        "live owner with matching cache_salt must pass may_admit_cached_media"
    );
    assert!(
        driver
            .state
            .inner
            .may_admit_cached_media(Some(owner_seq), false, salt1, &red_digests),
        "live owner Start with matching cache_salt must pass may_admit_cached_media"
    );
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(Some(owner_seq), true, salt2, &red_digests),
        "live owner Continue with mismatched cache_salt must fail may_admit_cached_media"
    );
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(Some(owner_seq), false, salt2, &red_digests),
        "live owner Start with mismatched cache_salt must fail may_admit_cached_media"
    );
    assert!(
        driver
            .state
            .inner
            .cached_media_digest_limit(Some(owner_seq), true, false, salt2)
            .is_none(),
        "cached_media_digest_limit must reject mismatched live owner salt without hashing"
    );
    assert!(
        driver
            .state
            .inner
            .cached_media_digest_limit(None, false, false, salt2)
            .is_none(),
        "cached_media_digest_limit must reject mismatched RAM salt without hashing"
    );
    assert!(
        driver
            .state
            .inner
            .prefix_states
            .has_matching_media_ram(&red_words, salt1, |_| false),
        "has_matching_media_ram must match salt1 RAM media entry"
    );
    assert!(
        !driver
            .state
            .inner
            .prefix_states
            .has_matching_media_ram(&red_words, salt2, |_| true),
        "has_matching_media_ram must reject salt1 RAM media entry when probed with salt2"
    );
    driver.release_owner("salt1-owner");

    // 2. Also verify `has_matching_media_ram` filters by salt even when the
    //    probed salt (`salt3`) has an unrelated RAM media entry (`blue_png`).
    driver
        .session_start(
            "salt3-owner",
            make_img_msgs(&blue_png),
            make_cfg(salt3_str, 4),
        )
        .unwrap();
    driver.release_owner("salt3-owner");
    assert!(
        driver
            .state
            .inner
            .cached_media_digest_limit(None, false, false, salt3)
            .is_some(),
        "salt3 has its own blue_png RAM entry so digest pre-check passes"
    );
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(None, false, salt3, &red_digests),
        "salt3 must still fail may_admit_cached_media for salt1's red_png"
    );
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(None, false, salt2, &red_digests),
        "fresh owner under salt2 must fail may_admit_cached_media for salt1's red_png"
    );

    // 3. Occupy all 4/4 scheduled lanes with active text turns, then enqueue a
    //    fresh-owner request with `red_png` under `salt2`.
    let text_cfg = ChatConfig {
        max_new_tokens: Some(20),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let lane_prompts = [
        "t10 t11 t12 t13",
        "t14 t15 t16 t17",
        "t18 t19 t20 t21",
        "t22 t23 t24 t25",
    ];
    let mut lanes: Vec<StreamCapture> = lane_prompts
        .iter()
        .enumerate()
        .map(|(i, prompt)| {
            driver.enqueue_stream_start(
                &format!("r5f1-lane-{i}"),
                vec![text_message("user", (*prompt).to_string())],
                text_cfg.clone(),
            )
        })
        .collect();
    for _ in 0..8 {
        let _ = driver.state.drive(&mut driver.receiver);
        if driver.state.running_len_for_test() == super::LANES {
            break;
        }
    }
    assert_eq!(driver.state.running_len_for_test(), super::LANES);

    let mut salt2_req = driver.enqueue_stream_start(
        "salt2-fresh",
        make_img_msgs(&red_png),
        make_cfg(salt2_str, 4),
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert_eq!(driver.state.running_len_for_test(), super::LANES);
    let snap = salt2_req.progress.snapshot();
    assert_eq!(
        snap.phase, "slot",
        "cross-salt image turn at 4/4 lanes must report phase == slot: {snap:?}"
    );
    assert_eq!(
        snap.slot_reason.as_deref(),
        Some("exclusive"),
        "cross-salt image turn at 4/4 lanes must IMMEDIATELY report slot_reason == Some(\"exclusive\"): {snap:?}"
    );

    let mut all: Vec<&mut StreamCapture> = lanes.iter_mut().collect();
    all.push(&mut salt2_req);
    driver.drive_streams(&mut all);
    assert_eq!(
        salt2_req.done().cached_tokens,
        Some(0),
        "salt2 turn must not reuse salt1's cached image prefix"
    );
}

/// Codex R5 F2 regression: incoming turn preemptibility must be classified from
/// its admitted plan rather than the owner's previous idle row. When Owner A
/// leaves an idle media row on its `seq_id` and Owner B runs a scheduled
/// cached-image turn concurrently, a plain-text `StreamSessionStart` from
/// Owner A replacing its idle image row must NOT be held behind Owner B and
/// must run concurrently (`max_batch_occupancy >= 2`).
#[test]
fn plain_text_start_replacing_idle_image_owner_runs_concurrently_with_cached_image_lane() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let seed_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_img_msgs = || {
        vec![
            image_user_message(&blue_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("r5-f2-text-replaces-idle-img", true);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();

    // 1. Owner A runs an image Turn 1 and goes idle, leaving an idle media row
    //    on Owner A's `seq_id` AND a row-96 RAM media prefix for `blue_png`.
    let seed_done = driver
        .session_start("owner-a", make_img_msgs(), seed_cfg)
        .unwrap();
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    let seq_a = driver.state.owner_sequences["owner-a"];
    assert!(
        !driver.state.inner.seq_preemptible(seq_a),
        "Owner A's idle row must be classified as media before Turn 2 replaces it"
    );
    driver.state.inner.vision.drop_encoder_for_test();

    // 2. Owner B starts a scheduled cached-image turn (the sole live
    //    non-preemptible lane).
    let mut b_msgs = make_img_msgs();
    b_msgs.push(text_message("assistant", seed_done.text));
    b_msgs.push(text_message("user", "followup t20 t21".into()));
    let mut owner_b = driver.enqueue_stream_start(
        "owner-b",
        b_msgs,
        ChatConfig {
            max_new_tokens: Some(24),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        },
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert!(!owner_b.poll(), "Owner B cached-image turn must be active");
    assert_eq!(driver.state.running_len_for_test(), 1);

    // 3. While Owner B is live, Owner A sends a text-only `StreamSessionStart`
    //    replacing its idle image row.
    let mut owner_a_text = driver.enqueue_stream_start(
        "owner-a",
        vec![text_message("user", "t15 t16 t17 t18 t19".into())],
        ChatConfig {
            max_new_tokens: Some(12),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        },
    );

    let mut peak_running = 0usize;
    let mut a_progressed_while_b_live = false;
    for _ in 0..512 {
        let _ = driver.state.drive(&mut driver.receiver);
        peak_running = peak_running.max(driver.state.running_len_for_test());
        let b_done = owner_b.poll();
        let a_done = owner_a_text.poll();
        if !b_done {
            let a_phase = owner_a_text.progress.snapshot().phase;
            if matches!(a_phase.as_str(), "prefill" | "decode" | "done") {
                a_progressed_while_b_live = true;
            }
        }
        if a_done && b_done {
            break;
        }
    }

    assert!(
        owner_a_text.poll() && owner_b.poll(),
        "both Owner A text replacement and Owner B cached-image turn must finish"
    );
    assert!(
        a_progressed_while_b_live,
        "Owner A plain-text Start replacing an idle image row must NOT be held behind Owner B"
    );
    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
        "Owner A plain-text Start must run concurrently alongside Owner B (max_batch_occupancy={}, peak_running={})",
        driver.state.max_batch_occupancy_for_test(),
        peak_running
    );
    assert_eq!(owner_b.done().cached_tokens, Some(96));
    assert!(owner_a_text.done().num_tokens.unwrap_or(0) > 0);
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
    assert!(
        driver.state.inner.seq_preemptible(seq_a),
        "Owner A's replaced row must now be preemptible"
    );
}

/// Codex R5 F3 regression: SSD restore (`commit_staged_disk_resume`) must
/// preserve exact `media_splits_image` from `media_prefill.media_metadata_at`
/// without bumping `FORMAT = 5`:
/// - An exact block-aligned image-end checkpoint (`depth == last_image_end == 96`)
///   promoted back from SSD must have `media_splits_image == false`, so even
///   after dropping `vision.cache` again a fresh-owner follow-up runs
///   concurrently with a text peer (`max_batch_occupancy >= 2`, zero
///   `exclusive`, zero ViT forward calls).
/// - A split-image checkpoint (`depth == 64 < last_image_end == 76`) promoted
///   back from SSD must have `media_splits_image == true`, so after dropping
///   `vision.cache` again at 4/4 full lanes a fresh-owner follow-up immediately
///   reports `slot_reason == Some("exclusive")`.
#[test]
fn ssd_restore_preserves_exact_media_splits_image_for_block_aligned_and_split_checkpoints() {
    use super::prefix_disk_tests::{Root, on_disk, settle};
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let (_, red_digests) = crate::engine::cache::compute_image_cache_keys(&[red_png.as_slice()]);
    let cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // (a) Exact block-aligned image-end checkpoint (`depth == last_image_end == 96`).
    {
        let root = Root::new();
        let (_dir, _, _, inner_raw) = build_multimodal_inner("r5-f3-ssd-exact-end", true);
        let mut driver = MultimodalDriver::new(on_disk(inner_raw, &root));
        driver.disable_decode_share();

        let prefix_30: String = std::iter::once("describe".to_string())
            .chain((8..=36).map(|i| format!("t{i}")))
            .collect::<Vec<_>>()
            .join(" ");
        let make_exact_turn = || {
            vec![
                image_user_message(&red_png, prefix_30.clone()),
                text_message("assistant", "t40 t41 t42 t43 t44 t45".into()),
                text_message("user", "t46 t47 t48".into()),
            ]
        };

        // Persist exact-end row-96 checkpoint to `prefix_disk`.
        let t1 = driver
            .session_start("exact-seed", make_exact_turn(), cfg.clone())
            .unwrap();
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
        driver.release_owner("exact-seed");
        settle(&mut driver.state.inner);
        assert_eq!(
            driver.state.inner.telemetry.durable.load(Ordering::Relaxed),
            1
        );
        let entry_id = {
            let entry = driver
                .state
                .inner
                .prefix_states
                .store
                .entries()
                .find(|e| e.depth() == 96)
                .expect("row-96 durable media entry");
            let cell = entry.ram().expect("row-96 RAM cell before eviction");
            assert_eq!(
                (cell.media_prompt_len, cell.media_splits_image),
                (96, false)
            );
            entry.id()
        };

        // Drop RAM copy and `vision.cache` + encoder.
        driver.state.inner.prefix_states.release(entry_id);
        assert!(
            driver
                .state
                .inner
                .prefix_states
                .store
                .get(entry_id)
                .unwrap()
                .ram()
                .is_none()
        );
        driver.state.inner.vision.drop_encoder_and_cache_for_test();

        // Restore via exclusive turn (same 114-token prompt < 128 so no deeper
        // checkpoint is published — only row 96 is promoted back to RAM).
        let t2 = driver
            .session_start("exact-restore", make_exact_turn(), cfg.clone())
            .unwrap();
        assert_eq!(t2.cached_tokens, 96);
        assert_eq!(
            driver
                .state
                .inner
                .telemetry
                .disk_restored
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
        let promoted_cells: Vec<(usize, usize, bool)> = driver
            .state
            .inner
            .prefix_states
            .store
            .entries()
            .filter_map(|e| {
                let cell = e.ram()?;
                cell.is_media().then_some((
                    e.depth(),
                    cell.media_prompt_len,
                    cell.media_splits_image,
                ))
            })
            .collect();
        assert_eq!(
            promoted_cells,
            vec![(96, 96, false)],
            "SSD-promoted exact-end checkpoint must preserve media_splits_image == false"
        );

        // Release restore owner and drop `vision.cache` + encoder again.
        driver.release_owner("exact-restore");
        driver.state.inner.vision.drop_encoder_and_cache_for_test();
        assert!(
            driver
                .state
                .inner
                .may_admit_cached_media(None, false, 0, &red_digests),
            "promoted exact-end checkpoint without vision.cache must pass may_admit_cached_media"
        );

        // Fresh-owner follow-up runs concurrently with a text peer.
        let mut followup_msgs = make_exact_turn();
        followup_msgs.push(text_message("assistant", t1.text));
        followup_msgs.push(text_message("user", "followup t50 t51 t52".into()));
        let mut turn3 = driver.enqueue_stream_start("exact-followup", followup_msgs, cfg.clone());
        let mut text_peer = driver.enqueue_stream_start(
            "exact-peer",
            vec![text_message("user", "t10 t11 t12 t13".into())],
            cfg.clone(),
        );
        let peak_running = driver.drive_streams(&mut [&mut turn3, &mut text_peer]);
        assert!(
            driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
            "promoted exact-end follow-up must run concurrently with text peer (max_batch_occupancy={}, peak_running={})",
            driver.state.max_batch_occupancy_for_test(),
            peak_running
        );
        assert!(
            turn3
                .snaps
                .iter()
                .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
            "promoted exact-end follow-up must never wait on exclusive drain: {:?}",
            turn3.snaps
        );
        assert_eq!(turn3.done().cached_tokens, Some(96));
        assert!(text_peer.done().num_tokens.unwrap_or(0) > 0);
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(
            driver.state.inner.vision.encoder_forward_calls(),
            1,
            "promoted exact-end follow-up must execute with ZERO new ViT forward calls"
        );
    }

    // (b) Split-image checkpoint (`depth == 64 < last_image_end == 76`).
    {
        let root = Root::new();
        let (_dir, _, _, inner_raw) = build_multimodal_inner("r5-f3-ssd-split", true);
        let mut driver = MultimodalDriver::new(on_disk(inner_raw, &root));

        let split_text = "describe t8 t9 t10 t11 t12 t13 t14 t15 t16".to_string();
        let make_split_turn = || vec![image_user_message(&red_png, split_text.clone())];

        // Persist split-image row-64 checkpoint to `prefix_disk`.
        let t1 = driver
            .session_start("split-seed", make_split_turn(), cfg.clone())
            .unwrap();
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 1);
        driver.release_owner("split-seed");
        settle(&mut driver.state.inner);
        assert_eq!(
            driver.state.inner.telemetry.durable.load(Ordering::Relaxed),
            1
        );
        let entry_id = {
            let entry = driver
                .state
                .inner
                .prefix_states
                .store
                .entries()
                .find(|e| e.depth() == 64)
                .expect("row-64 durable split-image entry");
            let cell = entry.ram().expect("row-64 RAM cell before eviction");
            assert_eq!((cell.media_prompt_len, cell.media_splits_image), (64, true));
            entry.id()
        };

        // Drop RAM copy and `vision.cache` + encoder.
        driver.state.inner.prefix_states.release(entry_id);
        assert!(
            driver
                .state
                .inner
                .prefix_states
                .store
                .get(entry_id)
                .unwrap()
                .ram()
                .is_none()
        );
        driver.state.inner.vision.drop_encoder_and_cache_for_test();

        // Restore via exclusive turn (same 79-token prompt < 96 so only row 64
        // is promoted back to RAM).
        let t2 = driver
            .session_start("split-restore", make_split_turn(), cfg.clone())
            .unwrap();
        assert_eq!(t2.cached_tokens, 64);
        assert_eq!(
            driver
                .state
                .inner
                .telemetry
                .disk_restored
                .load(Ordering::Relaxed),
            1
        );
        let promoted_cells: Vec<(usize, usize, bool)> = driver
            .state
            .inner
            .prefix_states
            .store
            .entries()
            .filter_map(|e| {
                let cell = e.ram()?;
                cell.is_media().then_some((
                    e.depth(),
                    cell.media_prompt_len,
                    cell.media_splits_image,
                ))
            })
            .collect();
        assert_eq!(
            promoted_cells,
            vec![(64, 64, true)],
            "SSD-promoted split-image checkpoint must preserve media_splits_image == true"
        );

        // Release restore owner and drop `vision.cache` + encoder again.
        driver.release_owner("split-restore");
        driver.state.inner.vision.drop_encoder_and_cache_for_test();
        assert!(
            !driver
                .state
                .inner
                .may_admit_cached_media(None, false, 0, &red_digests),
            "promoted split-image checkpoint without vision.cache must fail may_admit_cached_media"
        );

        // Occupy all 4/4 scheduled lanes and enqueue a fresh-owner follow-up.
        let text_cfg = ChatConfig {
            max_new_tokens: Some(20),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let lane_prompts = [
            "t10 t11 t12 t13",
            "t14 t15 t16 t17",
            "t18 t19 t20 t21",
            "t22 t23 t24 t25",
        ];
        let mut lanes: Vec<StreamCapture> = lane_prompts
            .iter()
            .enumerate()
            .map(|(i, prompt)| {
                driver.enqueue_stream_start(
                    &format!("r5f3-lane-{i}"),
                    vec![text_message("user", (*prompt).to_string())],
                    text_cfg.clone(),
                )
            })
            .collect();
        for _ in 0..8 {
            let _ = driver.state.drive(&mut driver.receiver);
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), super::LANES);

        let followup_msgs = vec![
            image_user_message(&red_png, split_text),
            text_message("assistant", t1.text),
            text_message("user", "followup t20 t21 t22".into()),
        ];
        let mut turn3 = driver.enqueue_stream_start("split-followup", followup_msgs, cfg);
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(driver.state.running_len_for_test(), super::LANES);
        let snap = turn3.progress.snapshot();
        assert_eq!(
            snap.phase, "slot",
            "promoted split-image follow-up without vision.cache at 4/4 lanes must report phase == slot: {snap:?}"
        );
        assert_eq!(
            snap.slot_reason.as_deref(),
            Some("exclusive"),
            "promoted split-image follow-up without vision.cache at 4/4 lanes must IMMEDIATELY report slot_reason == Some(\"exclusive\"): {snap:?}"
        );

        let mut all: Vec<&mut StreamCapture> = lanes.iter_mut().collect();
        all.push(&mut turn3);
        driver.drive_streams(&mut all);
        assert_eq!(turn3.done().cached_tokens, Some(64));
    }
}

/// Codex R6 F1 regression: `Vision::cache` must be keyed by `cache_salt` so a
/// partial-image prefix under `salt1` cannot bridge a second image cached in
/// `vision.cache` ONLY under `salt2`. Enqueuing `[img1, img2]` under `salt1`
/// behind 4/4 occupied text lanes must fail `may_admit_cached_media`,
/// immediately report `phase == "slot"` and `slot_reason == Some("exclusive")`,
/// and re-encode `img2` under `salt1` when the exclusive turn runs.
#[test]
fn vision_cache_is_scoped_by_cache_salt_no_cross_salt_partial_bridge_or_slot_leak() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let img1 = encode_solid_png(64, 64, [220, 30, 30]);
    let img2 = encode_solid_png(64, 64, [20, 40, 230]);
    let salt1_str = "r6-f1-salt-1";
    let salt2_str = "r6-f1-salt-2";
    let salt1 = crate::engine::params::cache_salt(Some(salt1_str));
    let salt2 = crate::engine::params::cache_salt(Some(salt2_str));
    assert_ne!(salt1, salt2);

    let make_cfg = |salt: &str, max_new_tokens: i32| ChatConfig {
        max_new_tokens: Some(max_new_tokens),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        cache_salt: Some(salt.to_string()),
        ..Default::default()
    };
    let make_img1_prefix = || {
        vec![
            image_user_message(&img1, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("r6-f1-vision-cache-salt", true);
    let mut driver = MultimodalDriver::new(inner);

    // 1. Seed a RAM prefix containing `img1` under `salt1`, and seed `img2` in
    //    `vision.cache` ONLY under `salt2`.
    let t1 = driver
        .session_start("salt1-img1", make_img1_prefix(), make_cfg(salt1_str, 4))
        .unwrap();
    driver.release_owner("salt1-img1");
    let _ = driver
        .session_start(
            "salt2-img2",
            vec![image_user_message(&img2, "t10 t11".into())],
            make_cfg(salt2_str, 4),
        )
        .unwrap();
    driver.release_owner("salt2-img2");
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);

    let (_, two_digests) =
        crate::engine::cache::compute_image_cache_keys(&[img1.as_slice(), img2.as_slice()]);
    assert!(
        driver
            .state
            .inner
            .vision
            .has_cached_digest(salt2, &two_digests[1]),
        "img2 must be present in vision.cache under salt2"
    );
    assert!(
        !driver
            .state
            .inner
            .vision
            .has_cached_digest(salt1, &two_digests[1]),
        "img2 cached under salt2 must NOT match vision.cache lookup for salt1"
    );
    assert!(
        !driver
            .state
            .inner
            .may_admit_cached_media(None, false, salt1, &two_digests),
        "[img1, img2] under salt1 must fail may_admit_cached_media when img2 is only cached under salt2"
    );

    // 2. Occupy all 4/4 scheduled lanes with text turns.
    let text_cfg = ChatConfig {
        max_new_tokens: Some(20),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let lane_prompts = [
        "t10 t11 t12 t13",
        "t14 t15 t16 t17",
        "t18 t19 t20 t21",
        "t22 t23 t24 t25",
    ];
    let mut lanes: Vec<StreamCapture> = lane_prompts
        .iter()
        .enumerate()
        .map(|(i, prompt)| {
            driver.enqueue_stream_start(
                &format!("r6f1-lane-{i}"),
                vec![text_message("user", (*prompt).to_string())],
                text_cfg.clone(),
            )
        })
        .collect();
    for _ in 0..8 {
        let _ = driver.state.drive(&mut driver.receiver);
        if driver.state.running_len_for_test() == super::LANES {
            break;
        }
    }
    assert_eq!(driver.state.running_len_for_test(), super::LANES);

    // 3. Enqueue `[img1, img2]` under `salt1` behind 4/4 full lanes: must
    //    immediately report `phase == "slot"`, `slot_reason == Some("exclusive")`.
    let mut two_img_msgs = make_img1_prefix();
    two_img_msgs.push(text_message("assistant", t1.text));
    two_img_msgs.push(image_user_message(&img2, "t20 t21".into()));
    let mut salt1_two_img =
        driver.enqueue_stream_start("salt1-two-img", two_img_msgs, make_cfg(salt1_str, 4));
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert_eq!(driver.state.running_len_for_test(), super::LANES);
    let snap = salt1_two_img.progress.snapshot();
    assert_eq!(
        snap.phase, "slot",
        "cross-salt vision.cache miss at 4/4 lanes must report phase == slot: {snap:?}"
    );
    assert_eq!(
        snap.slot_reason.as_deref(),
        Some("exclusive"),
        "cross-salt vision.cache miss at 4/4 lanes must IMMEDIATELY report slot_reason == Some(\"exclusive\"): {snap:?}"
    );

    let mut all: Vec<&mut StreamCapture> = lanes.iter_mut().collect();
    all.push(&mut salt1_two_img);
    driver.drive_streams(&mut all);
    assert_eq!(
        salt1_two_img.done().cached_tokens,
        Some(96),
        "exclusive run_media under salt1 still reuses salt1's row-96 img1 prefix"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        3,
        "img2 must be re-encoded for salt1 rather than reusing salt2's vision.cache entry"
    );
}

/// Codex R6 F3 regression: on a native-MTP-enabled Qwen4 load (`has_mtp = true`,
/// `draft = None`), `scheduled_state_candidate_bytes_with_media` must derive
/// native MTP draft-state reservation from the incoming turn's media plan
/// (`!turn_has_media`), NOT the owner's previous idle row (`seq_has_media`).
/// When a plain-text AR `Start` replaces an idle image owner under a
/// constrained state budget, admission must reserve the native MTP draft bytes
/// and respect the budget, whereas an image `Continue` (`is_delta == true`,
/// `turn_has_media == true`) on that same idle image row still omits native MTP
/// draft bytes and succeeds under the tight budget.
#[test]
fn native_mtp_state_candidate_bytes_uses_incoming_turn_media_plan() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let blue_png = encode_solid_png(64, 64, [20, 40, 230]);
    let (_dir, _, _, mut inner) = build_multimodal_inner("r6-f3-native-mtp-media-plan", true);
    inner.has_mtp = true;
    assert!(inner.draft.is_none());
    let cfg_ref = inner.decoder.config.clone();
    let slice_size = inner.decoder.prefill_slice_size() as u64;
    let mut driver = MultimodalDriver::new(inner);

    // 1. Owner A runs an image Turn 1 and goes idle, leaving an idle media row
    //    with no MTP draft history (`seq_has_media == true`).
    let make_img_msgs = || {
        vec![
            image_user_message(&blue_png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let ar_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(false),
        ..Default::default()
    };
    let t1 = driver
        .session_start("owner-a", make_img_msgs(), ar_cfg.clone())
        .unwrap();
    let seq_a = driver.state.owner_sequences["owner-a"];
    assert!(
        driver.state.inner.seq_has_media(seq_a),
        "Owner A's idle row must carry media state"
    );

    // Direct candidate-bytes check: old `seq_has_media` returns 0, while
    // `turn_has_media = false` reserves the exact AR native-MTP draft bytes.
    let probe_tokens = 128u32;
    let rows = u64::from(probe_tokens);
    let waiting = rows.min(slice_size + 1);
    let expected_mtp_draft = memory::draft_owner_bytes(&cfg_ref, rows - waiting, waiting, false)
        .max(memory::draft_owner_bytes(&cfg_ref, rows, 0, false));
    assert!(expected_mtp_draft > 0);
    assert_eq!(
        driver
            .state
            .inner
            .scheduled_state_candidate_bytes(seq_a, probe_tokens, false),
        0,
        "legacy row-based helper sees idle media row"
    );
    assert_eq!(
        driver
            .state
            .inner
            .scheduled_state_candidate_bytes_with_media(seq_a, probe_tokens, false, true),
        0,
        "incoming media turn must still omit native MTP draft bytes"
    );
    assert_eq!(
        driver
            .state
            .inner
            .scheduled_state_candidate_bytes_with_media(seq_a, probe_tokens, false, false),
        expected_mtp_draft,
        "incoming plain-text AR Start replacing idle image row must reserve native MTP draft bytes"
    );

    // 2. Constrain the state budget so `budget == held` (zero free state
    //    headroom above Owner A's already-held recurrent row, even after
    //    clearing RAM prefix states / any free extents).
    let ids: Vec<_> = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .map(|entry| entry.id())
        .collect();
    for id in ids {
        driver.state.inner.prefix_states.release(id);
    }
    let cap_before = driver
        .state
        .inner
        .scheduled_state_capacity()
        .expect("scheduled state capacity");
    let orig_dynamic_budget = driver.state.inner.memory_plan.dynamic_budget_bytes;
    assert!(cap_before.budget > cap_before.held);
    let tight_dynamic_budget = orig_dynamic_budget - (cap_before.budget - cap_before.held);
    driver.state.inner.memory_plan.dynamic_budget_bytes = tight_dynamic_budget;
    let cap_tight = driver
        .state
        .inner
        .scheduled_state_capacity()
        .expect("tight state capacity");
    assert_eq!(cap_tight.budget, cap_tight.held);

    // With tight budget (`budget == held`), a plain-text AR `Start` replacing
    // Owner A's idle image row requires `expected_mtp_draft > 0` additional
    // state bytes and MUST be rejected by the state budget (instead of falsely
    // admitting with 0 bytes).
    let make_text_replacement_msgs = || vec![text_message("user", long_user_prompt_text())];
    let tight_err = driver
        .session_start("owner-a", make_text_replacement_msgs(), ar_cfg.clone())
        .expect_err("plain-text AR replacement must reserve native MTP draft bytes and respect tight state budget");
    assert!(
        tight_err.reason.contains("working memory"),
        "expected working-memory budget rejection, got: {}",
        tight_err.reason
    );

    // Meanwhile, a Shape 1 text-only `Continue` (`is_delta == true`,
    // `turn_has_media == true`) on Owner A's intact idle image row still
    // requires 0 additional state bytes and succeeds under the exact same tight
    // budget!
    let mut cont_msgs = make_img_msgs();
    cont_msgs.push(text_message("assistant", t1.text));
    cont_msgs.push(text_message("user", "followup t15 t16".into()));
    let cont_res = driver
        .session_continue("owner-a", cont_msgs, ar_cfg.clone())
        .expect("Shape 1 image-session Continue must still omit native MTP draft bytes under tight budget");
    assert!(cont_res.cached_tokens > 0);
    assert!(driver.state.inner.seq_has_media(seq_a));

    // Restoring budget headroom lets the plain-text AR replacement admit and
    // succeed cleanly.
    driver.state.inner.memory_plan.dynamic_budget_bytes = orig_dynamic_budget;
    let text_ok = driver
        .session_start("owner-a", make_text_replacement_msgs(), ar_cfg)
        .expect("plain-text AR replacement must succeed once state budget covers native MTP draft bytes");
    assert!(!text_ok.text.is_empty());
    assert!(
        !driver.state.inner.seq_has_media(seq_a),
        "Owner A's replaced row must now be plain text"
    );
}

/// Codex R7 F2 regression: same-owner `StreamSessionStart` replacing an idle
/// Image A row with a **same-geometry Image B** (identical `<|image_pad|>`
/// token IDs and strict token-prefix extension!) whose RAM checkpoint exists
/// under another owner, while an idle peer pins Image A's old blocks.
/// `live_media_prefix_compatible` must validate salt + ordered digests +
/// strict extension so `keep_live == 0`, stale-owner projection treats Image A's
/// table as stale (`can_release_own_stale = true`), and scheduled execution
/// reuses Image B's RAM checkpoint cleanly without crediting Image A's table.
#[test]
fn same_geometry_image_b_replacing_idle_image_a_does_not_credit_keep_live() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let img_a = encode_solid_png(64, 64, [220, 30, 30]);
    let img_b = encode_solid_png(64, 64, [20, 40, 230]);
    let (_, a_digests) = crate::engine::cache::compute_image_cache_keys(&[img_a.as_slice()]);
    let (_, b_digests) = crate::engine::cache::compute_image_cache_keys(&[img_b.as_slice()]);
    let a_words = super::media::digest_words(&a_digests).unwrap();
    let b_words = super::media::digest_words(&b_digests).unwrap();
    assert_ne!(a_words, b_words);

    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_img_msgs = |png: &[u8]| {
        vec![
            image_user_message(png, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, inner) = build_multimodal_inner("r7-f2-same-geom-keep-live", true);
    let mut driver = MultimodalDriver::new(inner);

    // 1. Seed Owner A on Image A (stays idle holding Image A's live table),
    //    Peer A on Image A (stays idle pinning Image A's shared prefix blocks),
    //    and Owner B on Image B (publishes Image B's row-96 RAM checkpoint, then
    //    releases Owner B).
    let t1_a = driver
        .session_start("owner-a", make_img_msgs(&img_a), cfg.clone())
        .unwrap();
    let _peer_a = driver
        .session_start("peer-a", make_img_msgs(&img_a), cfg.clone())
        .unwrap();
    let _seed_b = driver
        .session_start("owner-b", make_img_msgs(&img_b), cfg.clone())
        .unwrap();
    driver.release_owner("owner-b");
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 2);
    driver.state.inner.vision.drop_encoder_for_test();

    // Baseline: fresh owner running the exact Image B follow-up prompt so we
    // can prove Owner A produces identical Image B tokens (never Image A KV).
    let make_b_followup_msgs = || {
        let mut msgs = make_img_msgs(&img_b);
        msgs.push(text_message("assistant", t1_a.text.clone()));
        msgs.push(text_message("user", "followup t20 t21 t22".into()));
        msgs
    };
    let baseline_b = driver
        .session_start("baseline-b", make_b_followup_msgs(), cfg.clone())
        .unwrap();
    driver.release_owner("baseline-b");

    let seq_a = driver.state.owner_sequences["owner-a"];
    let seq_peer = driver.state.owner_sequences["peer-a"];
    let held_a = driver
        .state
        .inner
        .paged_adapter()
        .unwrap()
        .request_tokens_for(seq_a)
        .unwrap()
        .to_vec();
    assert!(
        held_a.len() > 96,
        "Owner A's live Image A row must exceed row-96 RAM checkpoint (got {})",
        held_a.len()
    );

    // 2. Verify that `b_followup_msgs` expands to tokens that STRICTLY EXTEND
    //    Owner A's Image A live token history (identical `<|image_pad|>` IDs!).
    let mut b_admitted = admit_paged_turn(
        &mut driver.state.inner,
        make_b_followup_msgs(),
        cfg.clone(),
        TurnKind::Start,
        true,
    )
    .unwrap();
    assert!(
        driver
            .state
            .inner
            .try_prepare_cached_media_turn(seq_a, &mut b_admitted, true)
            .unwrap(),
        "same-geometry Image B follow-up must prepare on scheduled cached-media path"
    );
    assert!(
        b_admitted.tokens.len() > held_a.len() && b_admitted.tokens.starts_with(&held_a),
        "Image B expanded prompt must strictly extend Image A's live token history"
    );

    // Naive token-only `reusable_keep_live_blocks` WOULD falsely credit Image A's
    // live blocks, whereas `live_media_prefix_compatible` rejects it so
    // `keep_live == 0`.
    let raw_keep_live = driver
        .state
        .raw_keep_live_blocks_for_test(seq_a, &b_admitted.tokens, true);
    assert!(
        raw_keep_live > 0,
        "token-only keep_live check would falsely match same-geometry Image A"
    );
    assert!(
        !driver
            .state
            .inner
            .live_media_prefix_compatible(seq_a, &b_admitted.tokens, 0),
        "live_media_prefix_compatible must reject same-geometry Image B against Image A row"
    );
    assert_eq!(
        driver
            .state
            .media_keep_live_blocks_for_test(seq_a, &b_admitted.tokens, 0, true),
        0,
        "keep_live for same-geometry Image B replacing Image A MUST be 0"
    );

    // Verify stale-owner projection with `can_release_own_stale = (keep_live == 0) = true`:
    // Owner A's own unshared suffix blocks are projected as releasable even while
    // `peer-a` pins Image A's shared prefix blocks.
    let snap = driver
        .state
        .inner
        .scheduler_cache_snapshot()
        .unwrap()
        .unwrap();
    let (projected, _, used_own_stale, _) = driver
        .state
        .project_own_stale_for_test(seq_a, snap, 10, 6, 0, true);
    assert!(
        used_own_stale
            && projected.blocks.free_blocks + projected.blocks.reclaimable_blocks
                > snap.blocks.free_blocks + snap.blocks.reclaimable_blocks,
        "can_release_own_stale=true must project releasing Owner A's unshared Image A blocks"
    );

    // Control checks on `live_media_prefix_compatible` for salt and strict extension:
    driver.state.inner.clear_scheduled_media_spec(seq_a);
    // Shape 1 (`media_spec = None`): matching salt + strict extension -> true;
    // mismatched salt -> false; exact-length repeat -> false.
    assert!(
        driver
            .state
            .inner
            .live_media_prefix_compatible(seq_a, &b_admitted.tokens, 0),
        "Shape 1 Continue with matching salt and strict extension must be compatible"
    );
    assert!(
        !driver
            .state
            .inner
            .live_media_prefix_compatible(seq_a, &b_admitted.tokens, 1),
        "mismatched cache_salt must NOT be live-compatible"
    );
    assert!(
        !driver
            .state
            .inner
            .live_media_prefix_compatible(seq_a, &held_a, 0),
        "exact-length repeat (non-strict extension) must NOT be live-compatible"
    );

    // 3. Execute same-owner `StreamSessionStart` replacing Owner A's idle Image A
    //    row with same-geometry Image B while `peer-a` remains idle pinning Image A's
    //    old blocks.
    let mut replace_b = driver.enqueue_stream_start("owner-a", make_b_followup_msgs(), cfg);
    driver.drive_streams(&mut [&mut replace_b]);
    assert!(
        replace_b
            .snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "same-geometry Image B replacement must stay on scheduled path: {:?}",
        replace_b.snaps
    );
    assert_eq!(
        replace_b.done().cached_tokens,
        Some(96),
        "must resume Image B's row-96 RAM checkpoint rather than Image A's live history ({})",
        held_a.len()
    );
    assert_eq!(
        replace_b.done().text,
        baseline_b.text,
        "Owner A replacement output must match Image B baseline"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        2,
        "zero new ViT calls"
    );
    assert!(
        driver
            .state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(seq_peer)
            .is_some(),
        "idle peer pinning Image A must remain intact"
    );
    let owner_a_digests = if driver.state.inner.active_seq == Some(seq_a) {
        driver.state.inner.decoder.media_digests.as_slice()
    } else {
        driver.state.inner.rows[&seq_a].media_digests()
    };
    assert_eq!(
        owner_a_digests,
        b_words.as_slice(),
        "Owner A's live row must now carry Image B's digest"
    );
}

/// Codex R7 F3 regression: `Queued::cached_image_digests` must enforce
/// `IMAGE_LIMITS` per-image and total encoded-byte bounds BEFORE hashing any
/// queued image payload. With a warm same-salt RAM media prefix present and
/// 4/4 active text lanes occupied, an image exceeding `IMAGE_LIMITS.max_encoded_bytes`
/// must perform ZERO SHA-256 hashing (`image_digest_computes_for_test() == 0`),
/// immediately report `phase == "slot"` and `slot_reason == Some("exclusive")`,
/// and fail with the canonical encoded-byte validation error once the active
/// lanes drain.
#[test]
fn oversized_image_skips_sha256_hashing_and_routes_immediately_to_exclusive() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let text_cfg = ChatConfig {
        max_new_tokens: Some(20),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_img_msgs = |img: &[u8]| {
        vec![
            image_user_message(img, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, mut inner) = build_multimodal_inner("r7-f3-oversized-no-hash", true);
    Arc::make_mut(&mut inner.decoder.config).eos_token_id = 63;
    inner.defaults.eos_token_ids.clear();
    let mut driver = MultimodalDriver::new(inner);

    // 1. Seed a warm same-salt RAM media prefix so `cached_media_digest_limit`
    //    returns `Some(limits)` for cache_salt == 0.
    let _ = driver
        .session_start("r7f3-seed", make_img_msgs(&red_png), cfg.clone())
        .unwrap();
    driver.release_owner("r7f3-seed");
    let limits = driver
        .state
        .inner
        .cached_media_digest_limit(None, false, false, 0)
        .expect("warm same-salt media prefix must advertise CachedMediaDigestLimits");
    assert_eq!(limits.max_images, super::media::IMAGE_LIMITS.max_images);
    assert_eq!(
        limits.max_bytes_per_image,
        super::media::IMAGE_LIMITS.max_encoded_bytes
    );

    // 2. Occupy all 4/4 active scheduled text lanes.
    let lane_prompts = [
        "t10 t11 t12 t13",
        "t14 t15 t16 t17",
        "t18 t19 t20 t21",
        "t22 t23 t24 t25",
    ];
    let mut lanes: Vec<StreamCapture> = lane_prompts
        .iter()
        .enumerate()
        .map(|(i, prompt)| {
            driver.enqueue_stream_start(
                &format!("r7f3-lane-{i}"),
                vec![text_message("user", (*prompt).to_string())],
                ChatConfig {
                    cache_salt: Some(format!("r7f3-lane-salt-{i}")),
                    ..text_cfg.clone()
                },
            )
        })
        .collect();
    for _ in 0..8 {
        let _ = driver.state.drive(&mut driver.receiver);
        if driver.state.running_len_for_test() == super::LANES {
            break;
        }
    }
    assert_eq!(driver.state.running_len_for_test(), super::LANES);
    assert_eq!(driver.state.image_digest_computes_for_test(), 0);

    // 3. Enqueue an oversized image (`max_encoded_bytes + 1` bytes) under the
    //    same salt (0) while 4/4 active text lanes are running.
    let oversized_bytes = vec![0u8; super::media::IMAGE_LIMITS.max_encoded_bytes + 1];
    let mut oversized_req = driver.enqueue_stream_start(
        "r7f3-oversized",
        vec![image_user_message(&oversized_bytes, "describe".into())],
        cfg,
    );
    assert!(matches!(
        driver.state.drive(&mut driver.receiver),
        crate::model_thread::LoopControl::Continue
    ));
    assert_eq!(driver.state.running_len_for_test(), super::LANES);
    assert_eq!(
        driver.state.image_digest_computes_for_test(),
        0,
        "oversized image must skip SHA-256 hashing completely"
    );
    assert!(
        driver
            .state
            .pending_image_digest_computes_for_test()
            .iter()
            .all(|&n| n == 0),
        "no pending command may have hashed oversized image bytes"
    );
    let snap = oversized_req.progress.snapshot();
    assert_eq!(
        snap.phase, "slot",
        "oversized image at 4/4 lanes must report phase == slot: {snap:?}"
    );
    assert_eq!(
        snap.slot_reason.as_deref(),
        Some("exclusive"),
        "oversized image at 4/4 lanes must IMMEDIATELY report slot_reason == Some(\"exclusive\"): {snap:?}"
    );

    // 4. Drain the 4 active lanes and verify the oversized turn fails cleanly
    //    with the canonical encoded-byte validation error and still ZERO hashing.
    let mut oversized_err = None;
    for _ in 0..512 {
        let _ = driver.state.drive(&mut driver.receiver);
        let lanes_done = lanes.iter_mut().all(StreamCapture::poll);
        if oversized_err.is_none() {
            oversized_err = oversized_req.poll_err();
        }
        if lanes_done && oversized_err.is_some() {
            break;
        }
    }
    let err = oversized_err.expect("oversized image turn must fail with validation error");
    assert!(
        err.reason.contains("image exceeds the encoded byte budget"),
        "expected canonical encoded-byte budget error, got: {}",
        err.reason
    );
    assert_eq!(
        driver.state.image_digest_computes_for_test(),
        0,
        "oversized image must NEVER be SHA-256 hashed at any point"
    );
}

/// Codex R8 F2 regression:
/// 1. `forced_exclusive == true` commands must skip `queued_requires_barrier_with_concurrency`
///    completely (`image_digest_computes == 0`), even when a matching warm same-salt
///    RAM media prefix exists.
/// 2. Computing uncached queued image digests in `admit_pending` alongside a running
///    lane charges the pass's `PREFIX_PASS_MS` budget and stops hashing remaining
///    uncomputed image commands once `!prefix_unit_allowed()` so active lanes step
///    decode immediately on every pass, while already-hashed commands remain O(1)
///    with zero extra hashing and zero prefix charge.
#[test]
fn forced_exclusive_skips_image_digest_and_prefix_budget_bounds_queued_image_hashing() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let red_png = encode_solid_png(64, 64, [220, 30, 30]);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let active_cfg = ChatConfig {
        max_new_tokens: Some(24),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(false),
        ..Default::default()
    };
    let make_img_msgs = |img: &[u8]| {
        vec![
            image_user_message(img, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, _, _, mut inner) = build_multimodal_inner("r8-f2-forced-and-budget", true);
    Arc::make_mut(&mut inner.decoder.config).eos_token_id = 63;
    inner.defaults.eos_token_ids.clear();
    let mut driver = MultimodalDriver::new(inner);

    // Seed a warm same-salt RAM media prefix so `cached_media_digest_limit`
    // returns `Some(limits)` for cache_salt == 0.
    let seed = driver
        .session_start("r8f2-seed", make_img_msgs(&red_png), cfg.clone())
        .unwrap();
    driver.release_owner("r8f2-seed");
    assert!(
        driver
            .state
            .inner
            .cached_media_digest_limit(None, false, false, 0)
            .is_some(),
        "warm same-salt media prefix must be cached"
    );

    let seed_text = seed.text;
    let make_warm_msgs = || {
        let mut msgs = make_img_msgs(&red_png);
        msgs.push(text_message("assistant", seed_text.clone()));
        msgs.push(text_message("user", "followup t24 t25".into()));
        msgs
    };

    // Part 1: `forced_exclusive == true` skips image digest computation completely
    // both while queued behind another pending command across multiple passes AND
    // when promoted to the exclusive lane.
    {
        let mut blocker = driver.enqueue_stream_start(
            "r8f2-blocker",
            vec![text_message("user", "t10 t11 t12".into())],
            ChatConfig {
                cache_salt: Some("r8f2-blocker-salt".into()),
                ..active_cfg.clone()
            },
        );
        for _ in 0..4 {
            let _ = driver.state.drive(&mut driver.receiver);
            if driver.state.running_len_for_test() == 1 {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), 1);
        assert_eq!(driver.state.image_digest_computes_for_test(), 0);

        let (rel_tx, mut rel_rx) = tokio::sync::oneshot::channel();
        driver
            .sender
            .send(ModelCommand::from_chat(
                crate::engine::cmd::ChatCmd::ReleaseCacheOwner {
                    owner_id: "r8f2-blocker".to_string(),
                    reply: rel_tx,
                },
            ))
            .unwrap();
        // Drive once so `ReleaseCacheOwner` lands in `pending[0]` before pushing
        // the `forced_exclusive` image turn behind it at `pending[1]`.
        let _ = driver.state.drive(&mut driver.receiver);

        let (plumbing, rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let forced_cmd = crate::engine::cmd::ChatCmd::StreamSessionStart {
            messages: make_warm_msgs(),
            config: ChatConfig {
                cache_owner_id: Some("r8f2-forced-excl".to_string()),
                ..cfg.clone()
            },
            stream_tx: plumbing.stream_tx,
            cancelled: plumbing.cancelled,
        };
        driver.state.enqueue_forced_exclusive_for_test(forced_cmd);
        let mut forced_req = StreamCapture {
            progress: Arc::clone(&plumbing.handle.progress),
            rx,
            done: None,
            snaps: Vec::new(),
        };

        for pass in 0..3 {
            assert!(matches!(
                driver.state.drive(&mut driver.receiver),
                crate::model_thread::LoopControl::Continue
            ));
            assert_eq!(
                driver.state.running_len_for_test(),
                1,
                "pass {pass}: blocker must still be running (done={:?})",
                blocker.poll().then(|| (
                    blocker.done().num_tokens,
                    blocker.done().finish_reason.clone()
                ))
            );
            assert_eq!(
                driver.state.image_digest_computes_for_test(),
                0,
                "pass {pass}: forced_exclusive turn must skip image digest hashing"
            );
            assert_eq!(
                driver.state.pending_image_digest_computes_for_test(),
                vec![0, 0],
                "pass {pass}: no pending command may hash images for forced_exclusive"
            );
        }

        let mut streams: Vec<&mut StreamCapture> = vec![&mut blocker, &mut forced_req];
        driver.drive_streams(&mut streams);
        assert!(rel_rx.try_recv().is_ok());
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            0,
            "forced_exclusive turn must never compute queued image digests even when promoted"
        );
        driver.release_owner("r8f2-forced-excl");
    }

    // Part 2: Burst of queued image turns behind an active media lane is strictly
    // bounded by `PREFIX_PASS_MS` per pass so the active lane decodes immediately.
    {
        driver.state.inner.vision.drop_encoder_for_test();
        let encoder_calls_before = driver.state.inner.vision.encoder_forward_calls();

        let mut active_media =
            driver.enqueue_stream_start("r8f2-active-media", make_warm_msgs(), active_cfg);
        let drain_chunks = |capture: &mut StreamCapture| -> usize {
            let mut count = 0usize;
            while let Ok(chunk) = capture.rx.try_recv() {
                let chunk = chunk.unwrap_or_else(|e| panic!("stream failed: {}", e.reason));
                if chunk.done {
                    capture.done = Some(chunk);
                } else {
                    count += 1;
                }
            }
            count
        };
        for _ in 0..6 {
            let _ = driver.state.drive(&mut driver.receiver);
            let _ = drain_chunks(&mut active_media);
            if driver.state.running_len_for_test() == 1 {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), 1);
        let base_hashes = driver.state.image_digest_computes_for_test();
        assert_eq!(
            base_hashes, 1,
            "active media lane itself hashed once on admit"
        );

        // Each newly computed queued image digest charges 60 ms (> PREFIX_PASS_MS = 50 ms).
        driver
            .state
            .set_prefix_digest_charge_override_ms_for_test(Some(60.0));
        let mut burst: Vec<StreamCapture> = (0..3)
            .map(|i| {
                driver.enqueue_stream_start(
                    &format!("r8f2-burst-{i}"),
                    make_warm_msgs(),
                    cfg.clone(),
                )
            })
            .collect();

        // Pass 1: hashes only burst-0, stops before burst-1/burst-2, active lane decodes.
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(driver.state.running_len_for_test(), 1);
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            base_hashes + 1,
            "pass 1 must stop hashing after prefix budget is exhausted"
        );
        assert_eq!(
            driver.state.pending_image_digest_computes_for_test(),
            vec![1, 0, 0]
        );
        assert!(
            driver.state.prefix_spent_ms_for_test() >= 50.0,
            "hashing burst-0 must charge the pass prefix budget"
        );
        assert!(
            drain_chunks(&mut active_media) >= 1,
            "active media lane must decode immediately on pass 1"
        );

        // Pass 2: burst-0 is already cached (0 charge), hashes only burst-1, active lane decodes.
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(driver.state.running_len_for_test(), 1);
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            base_hashes + 2,
            "pass 2 must reuse burst-0's cached digest and hash only burst-1"
        );
        assert_eq!(
            driver.state.pending_image_digest_computes_for_test(),
            vec![1, 1, 0]
        );
        assert!(driver.state.prefix_spent_ms_for_test() >= 50.0);
        assert!(
            drain_chunks(&mut active_media) >= 1,
            "active media lane must decode immediately on pass 2"
        );

        // Pass 3: burst-0/1 already cached, hashes burst-2, active lane decodes.
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(driver.state.running_len_for_test(), 1);
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            base_hashes + 3
        );
        assert_eq!(
            driver.state.pending_image_digest_computes_for_test(),
            vec![1, 1, 1]
        );
        assert!(
            drain_chunks(&mut active_media) >= 1,
            "active media lane must decode immediately on pass 3"
        );

        // Pass 4: all 3 burst turns are already hashed -> O(1) check, 0 new hashes,
        // no digest prefix charge, and active media lane keeps decoding.
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(driver.state.running_len_for_test(), 1);
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            base_hashes + 3
        );
        assert!(
            driver.state.prefix_spent_ms_for_test() < 50.0,
            "already-hashed queued turns must not charge the digest prefix budget"
        );
        assert!(
            drain_chunks(&mut active_media) >= 1,
            "active media lane must decode immediately on pass 4"
        );

        driver
            .state
            .set_prefix_digest_charge_override_ms_for_test(None);
        let mut all: Vec<&mut StreamCapture> = Vec::with_capacity(4);
        all.push(&mut active_media);
        all.extend(burst.iter_mut());
        driver.drive_streams(&mut all);
        assert_eq!(active_media.done().cached_tokens, Some(96));
        for req in &burst {
            assert_eq!(req.done().cached_tokens, Some(96));
        }
        assert_eq!(
            driver.state.inner.vision.encoder_forward_calls(),
            encoder_calls_before,
            "all cached-media turns must complete without running ViT"
        );
    }
}

/// L1 ViT cache at 64 images:
/// - `IMAGE_LIMITS.validate`, `expanded_prompt_token_count`, and `run_media`
///   accept 64 images and reject 65 images with `image_processing_error:`
///   (`image count exceeds the 64 image conversation budget`).
/// - A 64-image turn with duplicate image at index 0 and index 63 runs
///   `encoder_forward_calls == 63` (zero mid-turn eviction).
/// - Cached vision features are stored in `text_dtype` (BF16 on the BF16
///   fixture, not FP32).
/// - True LRU across two full 64-image conversations (128 unique images): all
///   128 stay cached; hitting Conv A refreshes Conv A to MRU so encoding a
///   129th image evicts Conv B's oldest image while retaining all of Conv A.
#[test]
fn l1_vision_cache_64_image_limit_dedup_bf16_dtype_and_true_lru() {
    let _host = memory::scoped_fixture_host();
    assert_eq!(media::IMAGE_LIMITS.max_images, 64);
    assert_eq!(media::VISION_CACHE_MAX_ENTRIES, 128);

    let imgs_65 = distinct_32x32_pngs(65, 1);
    let imgs_64 = &imgs_65[..64];

    // 1. `IMAGE_LIMITS.validate`: 64 accepted, 65 rejected with canonical budget error.
    media::IMAGE_LIMITS
        .validate(imgs_64)
        .expect("64 images must pass IMAGE_LIMITS.validate");
    let val_err = media::IMAGE_LIMITS
        .validate(&imgs_65)
        .expect_err("65 images must fail IMAGE_LIMITS.validate");
    assert!(
        val_err.reason.contains("image_processing_error:")
            && val_err
                .reason
                .contains("image count exceeds the 64 image conversation budget"),
        "unexpected IMAGE_LIMITS error: {}",
        val_err.reason
    );

    // 2. `expanded_prompt_token_count`: 64 accepted, 65 rejected with canonical budget error.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut tokens_64 = vec![0u32, 3u32, 5u32];
    tokens_64.extend(std::iter::repeat_n(IMAGE_TOKEN_ID as u32, 64));
    tokens_64.extend_from_slice(&[1u32, 0u32, 4u32]);
    let expanded_64 = rt
        .block_on(crate::vision::qwen::prompt::expanded_prompt_token_count(
            Some(Arc::new(media::image_processor())),
            2,
            napi::bindgen_prelude::Uint32Array::new(tokens_64),
            vec![images_user_message(imgs_64, "describe".into())],
            Some(media::IMAGE_LIMITS),
        ))
        .expect("expanded_prompt_token_count must accept 64 images");
    assert_eq!(expanded_64, 6 + 64 * 64);

    let mut tokens_65 = vec![0u32, 3u32, 5u32];
    tokens_65.extend(std::iter::repeat_n(IMAGE_TOKEN_ID as u32, 65));
    tokens_65.extend_from_slice(&[1u32, 0u32, 4u32]);
    let exp_err = rt
        .block_on(crate::vision::qwen::prompt::expanded_prompt_token_count(
            Some(Arc::new(media::image_processor())),
            2,
            napi::bindgen_prelude::Uint32Array::new(tokens_65),
            vec![images_user_message(&imgs_65, "describe".into())],
            Some(media::IMAGE_LIMITS),
        ))
        .expect_err("expanded_prompt_token_count must reject 65 images");
    assert!(
        exp_err.reason.contains("image_processing_error:")
            && exp_err
                .reason
                .contains("image count exceeds the 64 image conversation budget"),
        "unexpected expanded_prompt_token_count error: {}",
        exp_err.reason
    );

    // 3. `run_media` rejects 65 images, accepts 64 with index-0/63 dedup, and caches in BF16.
    let (_dir, _, _, inner) = build_multimodal_inner_with_context("l1-64-dedup", true, 8192);
    let mut driver = MultimodalDriver::new(inner);
    let cfg = ChatConfig {
        max_new_tokens: Some(1),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    let run_err = driver
        .session_start(
            "too-many-65",
            vec![images_user_message(&imgs_65, "describe".into())],
            cfg.clone(),
        )
        .expect_err("run_media must reject 65 images");
    assert!(
        run_err.reason.contains("image_processing_error:")
            && run_err
                .reason
                .contains("image count exceeds the 64 image conversation budget"),
        "unexpected run_media 65-image error: {}",
        run_err.reason
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 0);

    let mut dup_64: Vec<Vec<u8>> = imgs_65[..63].to_vec();
    dup_64.push(imgs_65[0].clone());
    assert_eq!(dup_64.len(), 64);
    let dup_res = driver
        .session_start(
            "dup-64",
            vec![images_user_message(&dup_64, "describe".into())],
            cfg.clone(),
        )
        .expect("run_media must accept 64 images with duplicate at index 0 and 63");
    assert!(dup_res.num_tokens > 0);
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        63,
        "duplicate image at index 0 and 63 must reuse L1 vision cache with zero mid-turn eviction"
    );
    assert_eq!(driver.state.inner.vision.cache_len(), 63);

    // Cached features must match `text_dtype` (BF16 on the BF16 fixture, not FP32).
    let text_dtype = driver
        .state
        .inner
        .decoder
        .embed_token(5)
        .unwrap()
        .dtype()
        .unwrap();
    assert_eq!(text_dtype, DType::BFloat16);
    let processor = media::image_processor();
    let unique_63_refs: Vec<&[u8]> = imgs_65[..63].iter().map(Vec::as_slice).collect();
    let (_, unique_63_digests) = crate::engine::cache::compute_image_cache_keys(&imgs_65[..63]);
    let (unique_63_grids, _) = processor
        .plan_grids_and_token_counts(&unique_63_refs, 2)
        .unwrap();
    for (digest, grid) in unique_63_digests.iter().zip(&unique_63_grids) {
        let feat = driver
            .state
            .inner
            .vision
            .peek_cached(&(0, *digest, *grid))
            .expect("each of the 63 unique images must be in vision.cache");
        assert_eq!(
            feat.dtype().unwrap(),
            text_dtype,
            "cached vision feature must be cast to text_dtype (BF16) before caching"
        );
    }

    // 4. True LRU across 2 full 64-image conversations (128 entries) + 129th image.
    driver.release_owner("dup-64");
    driver.state.inner.vision.clear_cache();
    let calls_base = driver.state.inner.vision.encoder_forward_calls();
    let conv_a = distinct_32x32_pngs(64, 1_000);
    let conv_b = distinct_32x32_pngs(64, 2_000);
    let img_129 = distinct_32x32_png(3_000);

    let (_, digests_a) = crate::engine::cache::compute_image_cache_keys(&conv_a);
    let (_, digests_b) = crate::engine::cache::compute_image_cache_keys(&conv_b);
    let (_, digest_129) =
        crate::engine::cache::compute_image_cache_keys(std::slice::from_ref(&img_129));
    let grid = unique_63_grids[0];

    driver
        .session_start(
            "conv-a-1",
            vec![images_user_message(&conv_a, "describe".into())],
            cfg.clone(),
        )
        .unwrap();
    driver.release_owner("conv-a-1");
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls() - calls_base,
        64
    );
    assert_eq!(driver.state.inner.vision.cache_len(), 64);

    driver
        .session_start(
            "conv-b-1",
            vec![images_user_message(&conv_b, "describe".into())],
            cfg.clone(),
        )
        .unwrap();
    driver.release_owner("conv-b-1");
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls() - calls_base,
        128
    );
    assert_eq!(driver.state.inner.vision.cache_len(), 128);
    for d in digests_a.iter().chain(&digests_b) {
        assert!(
            driver.state.inner.vision.has_cached(&(0, *d, grid)),
            "all 128 unique images across Conv A + Conv B must remain cached concurrently"
        );
    }

    // Refresh/hit all 64 images of Conv A with a distinct text prefix (`followup`
    // vs `describe`) so L3 prefix cache misses at token 2 and every image runs
    // through `vision.get_cached`, refreshing Conv A to MRU in LRU order.
    let hit_res = driver
        .session_start(
            "conv-a-hit",
            vec![images_user_message(&conv_a, "followup".into())],
            cfg.clone(),
        )
        .unwrap();
    driver.release_owner("conv-a-hit");
    assert_eq!(
        hit_res.cached_tokens, 0,
        "distinct prompt prefix must miss L3 prefix cache so all 64 Conv A images hit L1 vision LRU"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls() - calls_base,
        128,
        "Conv A re-run must hit L1 vision cache with zero new ViT forward calls"
    );
    assert_eq!(driver.state.inner.vision.cache_len(), 128);

    // Encode 129th unique image -> must evict Conv B's oldest (`conv_b[0]`), NOT Conv A's!
    driver
        .session_start(
            "img-129",
            vec![image_user_message(&img_129, "describe".into())],
            cfg,
        )
        .unwrap();
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls() - calls_base,
        129
    );
    assert_eq!(driver.state.inner.vision.cache_len(), 128);
    assert!(
        !driver
            .state
            .inner
            .vision
            .has_cached(&(0, digests_b[0], grid)),
        "true LRU must evict Conv B's oldest untouched image on 129th insert"
    );
    for (idx, d) in digests_a.iter().enumerate() {
        assert!(
            driver.state.inner.vision.has_cached(&(0, *d, grid)),
            "refreshed Conv A image {idx} must remain hot in LRU after 129th insert"
        );
    }
    for (idx, d) in digests_b.iter().enumerate().skip(1) {
        assert!(
            driver.state.inner.vision.has_cached(&(0, *d, grid)),
            "Conv B image {idx} must remain cached after only 1 eviction"
        );
    }
    assert!(
        driver
            .state
            .inner
            .vision
            .has_cached(&(0, digest_129[0], grid)),
        "129th image must be cached"
    );
}

/// L2 Live continuation at 64 images:
/// Turn 1 (`session_start`, 64 distinct images) populates 64 `media_digests`
/// and reports `cached_media_digest_limit().max_images == 64`; after deleting
/// `mmproj` and dropping ViT, Turn 2 (`session_continue`, text follow-up)
/// routes to `TurnPath::Paged` with `is_delta == true`, runs 0 new ViT calls,
/// and matches a cold 64-image run bit-for-bit in output and next-step logits.
#[test]
fn l2_live_continuation_64_images_skips_vit_and_matches_cold_parity() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let imgs = distinct_32x32_pngs(64, 10_000);
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let cancelled = Arc::new(AtomicBool::new(false));

    let (_dir, mmproj_path, _, mut inner) =
        build_multimodal_inner_with_context("l2-64-live", true, 8192);
    let turn1 = session_start(
        &mut inner,
        vec![images_user_message(&imgs, "describe".into())],
        cfg.clone(),
        &cancelled,
    )
    .expect("64-image Turn 1 session_start must succeed");
    assert_eq!(inner.vision.encoder_forward_calls(), 64);
    assert_eq!(
        inner.decoder.media_digests.len(),
        64,
        "Turn 1 must record all 64 media_digests on the live decoder"
    );
    let live_seq = inner.active_seq.unwrap_or(0);
    let limits = inner
        .cached_media_digest_limit(Some(live_seq), true, false, 0)
        .expect("live 64-image owner must expose cached_media_digest_limit");
    assert_eq!(limits.max_images, 64);
    let turn1_history = inner.cached_token_history().to_vec();
    let turn1_digests = inner.decoder.media_digests.clone();

    let make_turn2_msgs = || {
        vec![
            images_user_message(&imgs, "describe".into()),
            text_message("assistant", turn1.text.clone()),
            text_message("user", "followup t15 t16 t17".into()),
        ]
    };

    // Verify Turn 2 admission resolves to live delta `TurnPath::Paged` without images.
    let admitted = admit_paged_turn(
        &mut inner,
        make_turn2_msgs(),
        cfg.clone(),
        TurnKind::Continue,
        false,
    )
    .unwrap();
    assert!(
        admitted.plan.is_delta,
        "64-image Turn 2 follow-up must admit as a live delta continuation"
    );
    assert_eq!(
        admitted.plan.path(),
        TurnPath::Paged,
        "64-image Turn 2 follow-up must route to TurnPath::Paged"
    );
    assert!(admitted.images.is_empty());
    assert!(admitted.tokens.starts_with(&turn1_history));

    // Delete `mmproj` and drop ViT encoder + cache before Turn 2.
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    inner.vision.drop_encoder_and_cache_for_test();
    assert!(inner.vision.encoder().is_none());

    let turn2 = session_continue(&mut inner, make_turn2_msgs(), cfg.clone(), &cancelled)
        .expect("64-image live session_continue must succeed without mmproj or ViT");
    assert!(
        inner.vision.encoder().is_none(),
        "live 64-image continuation must never load ViT"
    );
    assert_eq!(
        inner.vision.encoder_forward_calls(),
        64,
        "live 64-image continuation must perform 0 new ViT calls"
    );
    assert_eq!(inner.decoder.media_digests, turn1_digests);
    assert!(turn2.cached_tokens as usize >= turn1_history.len());
    let warm_next_logits = super::f32s(&inner.decoder.step(6).unwrap());

    // Cold reference for Turn 2 on a fresh model.
    let (_cold_dir, _, _, mut cold) = build_multimodal_inner_with_context("l2-64-cold", true, 8192);
    let cold_turn2 = session_start(&mut cold, make_turn2_msgs(), cfg, &cancelled).unwrap();
    let cold_next_logits = super::f32s(&cold.decoder.step(6).unwrap());
    assert_eq!(turn2.text, cold_turn2.text);
    assert_eq!(turn2.raw_text, cold_turn2.raw_text);
    assert_eq!(
        warm_next_logits, cold_next_logits,
        "live 64-image continuation next-step logits must match cold bit-for-bit"
    );
}

/// L3 Full RAM prefix hit + concurrent scheduled admission at 64 images:
/// Turn 1 publishes a covering media replay cell past `last_image_end`; after
/// releasing the owner, deleting `mmproj`, and dropping ViT + `vision.cache`,
/// a fresh-owner 64-image Turn 2 runs concurrently with an active text lane
/// (`may_admit_cached_media == true`, `cached_tokens >= last_image_end`,
/// `max_batch_occupancy >= 2`, `vision.encoder().is_none()`, 0 new ViT calls)
/// and matches the exclusive cold oracle bit-for-bit.
#[test]
fn l3_ram_prefix_64_images_concurrent_scheduled_admission_zero_vit() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let imgs = distinct_32x32_pngs(64, 20_000);
    let (_, raw_digests) = crate::engine::cache::compute_image_cache_keys(&imgs);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            images_user_message(&imgs, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };

    let (_dir, mmproj_path, _, inner) =
        build_multimodal_inner_with_context("l3-64-ram-conc", true, 8192);
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();

    let mut t1 = driver.enqueue_stream_start("img64-1", make_turn1(), cfg.clone());
    driver.drive_streams(&mut [&mut t1]);
    let t1_done = t1.done().clone();
    assert_eq!(t1_done.cached_tokens, Some(0));
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 64);

    // Compute exact `last_image_end` for Turn 1's 64 images.
    let admitted1 = admit_paged_turn(
        &mut driver.state.inner,
        make_turn1(),
        cfg.clone(),
        TurnKind::Start,
        true,
    )
    .unwrap();
    let (_, spec1) = media::plan_cached_media_prefix(&admitted1.tokens, &admitted1.images).unwrap();
    assert_eq!(spec1.digests.len(), 64);
    let last_image_end = spec1.last_image_end;
    assert!(last_image_end >= 4096);

    // Release Turn 1 owner, delete `mmproj`, drop encoder and clear `vision.cache`.
    driver.release_owner("img64-1");
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    driver.state.inner.vision.drop_encoder_and_cache_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());
    assert!(
        driver
            .state
            .inner
            .may_admit_cached_media(None, false, 0, &raw_digests),
        "64-image RAM prefix must pass may_admit_cached_media with vision.cache cleared"
    );
    let limits = driver
        .state
        .inner
        .cached_media_digest_limit(None, false, false, 0)
        .expect("RAM 64-image prefix must report cached_media_digest_limit");
    assert_eq!(limits.max_images, 64);
    assert_eq!(
        limits.max_total_bytes,
        super::media::IMAGE_LIMITS.max_total_encoded_bytes
    );

    let make_turn2 = || {
        vec![
            images_user_message(&imgs, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", t1_done.text.clone()),
            text_message("user", "followup t20 t21 t22 t23 t24".into()),
        ]
    };

    // Exclusive cold oracle for Turn 2.
    let (_ref_dir, _, _, ref_inner) =
        build_multimodal_inner_with_context("l3-64-ram-ref", true, 8192);
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let mut ref_t2 = ref_driver.enqueue_stream_start("ref-64", make_turn2(), cfg.clone());
    ref_driver.drive_streams(&mut [&mut ref_t2]);
    let ref_done = ref_t2.done().clone();

    // Reset validation counter before Turn 2: warm 64-image scheduled cache hit
    // must run ZERO full pixel decodes on the model thread alongside active text lanes.
    driver
        .state
        .inner
        .vision
        .reset_full_image_validations_for_test();

    // Run fresh-owner 64-image Turn 2 concurrently with an active text lane.
    let mut t2 = driver.enqueue_stream_start("img64-2", make_turn2(), cfg.clone());
    let mut peer = driver.enqueue_stream_start(
        "text-peer-64",
        vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
        ChatConfig {
            max_new_tokens: Some(32),
            ..cfg
        },
    );
    let peak_running = driver.drive_streams(&mut [&mut t2, &mut peer]);
    let t2_done = t2.done().clone();

    assert_eq!(
        driver.state.inner.vision.full_image_validations(),
        0,
        "warm 64-image scheduled cache hit must perform ZERO synchronous pixel decodes"
    );

    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
        "cached 64-image Turn 2 must decode concurrently with active text lane (max_batch_occupancy={}, peak_running={peak_running})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        t2.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "cached 64-image Turn 2 must never enter exclusive drain: {:?}",
        t2.snaps
    );
    assert!(
        t2_done.cached_tokens.unwrap_or(0) as usize >= last_image_end,
        "Turn 2 cached_tokens ({:?}) must cover last_image_end ({last_image_end})",
        t2_done.cached_tokens
    );
    assert!(
        driver.state.inner.vision.encoder().is_none(),
        "cached 64-image Turn 2 must skip Vision::load"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        64,
        "cached 64-image Turn 2 must perform 0 new ViT forward calls"
    );
    assert_eq!(t2_done.text, ref_done.text);
    assert_eq!(t2_done.raw_text, ref_done.raw_text);
    assert_eq!(t2_done.prompt_tokens, ref_done.prompt_tokens);
    assert_eq!(t2_done.prompt_parts, ref_done.prompt_parts);
    assert!(peer.done().num_tokens.unwrap_or(0) > 0);
}

/// L3+L1 Partial-image RAM prefix bridge at 64 images with 32 tail images (> 16):
/// Seeds a 64-image Turn 1 that publishes a rolling RAM checkpoint covering the
/// first 32 images while keeping all 32 tail images (`> 16`) in `vision.cache`.
/// After releasing the owner, deleting `mmproj`, and dropping the ViT encoder
/// (keeping `vision.cache`), a branched 64-image Turn 2 resumes from the
/// ~32-image partial RAM checkpoint and bridges all 32 tail images concurrently
/// with an active text lane (`vision_cache_covers_from == true`,
/// `max_batch_occupancy >= 2`, `vision.encoder().is_none()`, 0 new ViT calls,
/// bit-exact prefill logits and output parity vs cold).
#[test]
fn l3_l1_partial_image_ram_prefix_bridge_64_images_32_tail_concurrent() {
    use crate::engine::backend::PagedBackend;
    use crate::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, HybridSchedulerBackend};

    let _host = memory::scoped_fixture_host();
    let imgs = distinct_32x32_pngs(64, 30_000);
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let make_turn1 = || {
        vec![
            images_user_message(&imgs[..32], "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            images_user_message(&imgs[32..], "t10 t11 t12".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t14 t15 t16".into()),
        ]
    };
    // Diverges right after the first assistant reply (strictly past the ~2080
    // rolling checkpoint covering `imgs[..32]`), while reusing all 32 tail
    // images `imgs[32..]` from `vision.cache`.
    let make_turn2 = || {
        vec![
            images_user_message(&imgs[..32], "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            images_user_message(&imgs[32..], "t20 t21 t22".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t24 t25 t26".into()),
        ]
    };

    let build_bridge_inner = |name: &str| {
        let (dir, mmproj, model_cfg, mut inner) =
            build_multimodal_inner_with_context(name, true, 8192);
        inner.decoder.prefill_window_pin = Some(512);
        inner.decoder.refresh_prefill_window();
        inner.prefix_states.interval = 2048;
        (dir, mmproj, model_cfg, inner)
    };

    // 1. Primary 4-lane scheduler: Turn 1 (64 images) publishes rolling checkpoint
    //    covering the first ~31 images + full replay covering all 64.
    let (_dir, mmproj_path, _, inner) = build_bridge_inner("l3-l1-64-partial");
    let mut driver = MultimodalDriver::new(inner);
    driver.disable_decode_share();
    let mut t1 = driver.enqueue_stream_start("p64-seed", make_turn1(), cfg.clone());
    driver.drive_streams(&mut [&mut t1]);
    assert_eq!(t1.done().cached_tokens, Some(0));
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 64);
    assert_eq!(driver.state.inner.vision.cache_len(), 64);

    let (partial_depth, partial_covered_images) = driver
        .state
        .inner
        .prefix_states
        .store
        .entries()
        .find_map(|entry| {
            let cell = entry.ram()?;
            (cell.is_media() && cell.media_digests.len() >= 30 && cell.media_digests.len() < 48)
                .then_some((entry.depth(), cell.media_digests.len()))
        })
        .expect("Turn 1 must publish a RAM checkpoint covering the first ~32 images");
    assert!(
        (30..=32).contains(&partial_covered_images),
        "expected ~32 covered images at partial_depth={partial_depth}, got {partial_covered_images}"
    );

    // Release owner, delete `mmproj`, and drop ViT encoder (keeping `vision.cache`).
    driver.release_owner("p64-seed");
    fs::write(&mmproj_path, b"").unwrap();
    fs::remove_file(&mmproj_path).unwrap();
    driver.state.inner.vision.drop_encoder_for_test();
    assert!(driver.state.inner.vision.encoder().is_none());

    // Confirm Turn 2 has >16 tail images (~32-33) after `partial_depth` and `vision_cache_covers_from == true`.
    let admitted2_probe = admit_paged_turn(
        &mut driver.state.inner,
        make_turn2(),
        cfg.clone(),
        TurnKind::Start,
        true,
    )
    .unwrap();
    let (_, spec2) =
        media::plan_cached_media_prefix(&admitted2_probe.tokens, &admitted2_probe.images).unwrap();
    let tail_images = spec2
        .image_runs
        .iter()
        .filter(|&&(_, run_end)| run_end > partial_depth)
        .count();
    assert!(
        tail_images >= 32,
        "branched 64-image Turn 2 must leave >= 32 tail images (> 16) past partial_depth={partial_depth}, got {tail_images}"
    );
    assert!(
        driver
            .state
            .inner
            .vision_cache_covers_from(&spec2, partial_depth, 0),
        "vision_cache_covers_from must return true for all 32 tail images"
    );

    // 2. Direct bit-exact prefill logits check vs cold 64-image Turn 2.
    {
        let (_c_dir, _, _, mut cold_inner) = build_bridge_inner("l3-l1-64-logits-cold");
        let (cold_cached, cold_logits) =
            prefill_multimodal_logits(&mut cold_inner, 1, make_turn2(), true);
        assert_eq!(cold_cached, 0);

        let (_w_dir, w_mmproj, _, mut warm_inner) = build_bridge_inner("l3-l1-64-logits-warm");
        let (w_cached1, _) = prefill_multimodal_logits(&mut warm_inner, 1, make_turn1(), true);
        assert_eq!(w_cached1, 0);
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.release_scheduled_cache(1).unwrap();
        warm_inner.release_scheduled_recurrent_for(1);
        fs::write(&w_mmproj, b"").unwrap();
        fs::remove_file(&w_mmproj).unwrap();
        warm_inner.vision.drop_encoder_for_test();
        assert_eq!(warm_inner.vision.encoder_forward_calls(), 64);

        let mut admitted = admit_paged_turn(
            &mut warm_inner,
            make_turn2(),
            cfg.clone(),
            TurnKind::Start,
            true,
        )
        .unwrap();
        assert!(
            warm_inner
                .try_prepare_cached_media_turn(2, &mut admitted, true)
                .unwrap(),
            "branched 64-image Turn 2 must prepare via partial RAM checkpoint + vision.cache"
        );
        let outcome = warm_inner
            .prepare_cached_media_prefix(2, &admitted.tokens, &[], true, 0, 32, true)
            .unwrap();
        let prefix = match outcome {
            CachedMediaPrefixOutcome::Admission(
                crate::engine::hybrid_scheduler::ScheduledPrefixAdmission::Ready(p),
            ) => p,
            _ => panic!("expected Ready prefix for 64-image partial bridge"),
        };
        assert_eq!(prefix.cached, partial_depth);
        assert!(warm_inner.vision.encoder().is_none());
        assert_eq!(warm_inner.vision.encoder_forward_calls(), 64);

        let warm_logits = super::f32s(
            &warm_inner
                .paged_prefill(
                    &admitted.tokens[prefix.cached..],
                    &prefix,
                    Stream::generation(),
                )
                .unwrap(),
        );
        assert_eq!(
            warm_logits, cold_logits,
            "64-image partial-bridge prefill logits must be bit-exact vs cold"
        );
        assert!(warm_inner.decoder.positions.is_empty());
        assert!(
            warm_inner
                .media_specs
                .get(&2)
                .is_some_and(|s| s.cached_features.is_empty())
        );
        warm_inner.finalize_paged_turn(true, 0);
        warm_inner.scheduled_turn_closed(2);
    }

    // 3. Exclusive cold oracle for Turn 2 end-to-end text.
    let (_ref_dir, _, _, ref_inner) = build_bridge_inner("l3-l1-64-ref");
    let mut ref_driver = MultimodalDriver::new(ref_inner);
    ref_driver.state.set_enabled_for_test(false);
    let mut ref_t2 = ref_driver.enqueue_stream_start("ref-p64", make_turn2(), cfg.clone());
    ref_driver.drive_streams(&mut [&mut ref_t2]);
    let ref_done = ref_t2.done().clone();

    // 4. End-to-end concurrent scheduled run alongside active text peers:
    //    `peer_prefill` runs concurrently while Turn 2 prefills its ~33-image
    //    (~2,200-token) tail, and once Turn 2 enters `"decode"` (if `peer_prefill`
    //    finished during the multi-pass prefill), `peer_decode` joins so both
    //    lanes share batched decode waves (`max_batch_occupancy >= 2`).
    driver
        .state
        .inner
        .vision
        .reset_full_image_validations_for_test();
    let mut t2 = driver.enqueue_stream_start("p64-branch", make_turn2(), cfg.clone());
    let mut peer_prefill = driver.enqueue_stream_start(
        "p64-text-peer-1",
        vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
        ChatConfig {
            max_new_tokens: Some(12),
            ..cfg.clone()
        },
    );
    let mut peer_decode: Option<StreamCapture> = None;
    let mut peak_running = 0usize;
    for _ in 0..4096 {
        let t2_done_now = t2.poll();
        let p1_done_now = peer_prefill.poll();
        let p2_done_now = peer_decode.as_mut().is_none_or(StreamCapture::poll);
        if t2_done_now && p1_done_now && p2_done_now {
            break;
        }
        if !t2_done_now {
            let snap = t2.progress.snapshot();
            if snap.phase == "decode" && peer_decode.is_none() && p1_done_now {
                peer_decode = Some(driver.enqueue_stream_start(
                    "p64-text-peer-2",
                    vec![text_message("user", "t15 t16 t17 t18 t19 t20".into())],
                    ChatConfig {
                        max_new_tokens: Some(12),
                        ..cfg.clone()
                    },
                ));
            }
            t2.snaps.push(snap);
        }
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        peak_running = peak_running.max(driver.state.running_len_for_test());
    }
    assert!(
        t2.done.is_some()
            && peer_prefill.done.is_some()
            && peer_decode.as_ref().is_none_or(|p| p.done.is_some()),
        "64-image partial-bridge streams must finish within drive budget"
    );
    let t2_done = t2.done().clone();

    assert!(
        driver.state.max_batch_occupancy_for_test() >= 2 && peak_running >= 2,
        "64-image partial-bridge Turn 2 must decode concurrently with active text lane (max_batch_occupancy={}, peak_running={peak_running})",
        driver.state.max_batch_occupancy_for_test()
    );
    assert!(
        t2.snaps
            .iter()
            .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
        "64-image partial-bridge Turn 2 must never enter exclusive drain: {:?}",
        t2.snaps
    );
    assert!(driver.state.inner.vision.encoder().is_none());
    assert_eq!(
        driver.state.inner.vision.full_image_validations(),
        0,
        "warm 64-image partial-bridge scheduled hit must perform ZERO synchronous pixel decodes"
    );
    assert_eq!(
        driver.state.inner.vision.encoder_forward_calls(),
        64,
        "64-image partial-bridge Turn 2 must perform 0 new ViT calls"
    );
    assert_eq!(t2_done.cached_tokens, Some(partial_depth as u32));
    assert_eq!(t2_done.text, ref_done.text);
    assert_eq!(t2_done.raw_text, ref_done.raw_text);
    assert_eq!(t2_done.prompt_tokens, ref_done.prompt_tokens);
    assert_eq!(t2_done.prompt_parts, ref_done.prompt_parts);
    assert!(peer_prefill.done().num_tokens.unwrap_or(0) > 0);
    if let Some(p2) = &peer_decode {
        assert!(p2.done().num_tokens.unwrap_or(0) > 0);
    }
}

/// L4 Prefix disk save + fresh-process adoption + disk restore at 64 images:
/// Turn 1 (64 distinct images) persists to `prefix_disk` (`durable >= 1`), a
/// fresh process reopens the same `Root` (`adopted >= 1`), `mmproj` is deleted,
/// and Turn 2 restores all 64 `media_digests` + KV/recurrent state from SSD
/// with `disk_restored >= 1`, `vision.encoder().is_none()`,
/// `encoder_forward_calls == 0`, and bit-exact prefill + decode logits vs cold.
#[test]
fn l4_prefix_disk_64_images_save_adopt_and_restore_zero_vit_cold_parity() {
    use super::prefix_disk_tests::{Root, on_disk, settle};
    use crate::engine::backend::PagedBackend;

    let _host = memory::scoped_fixture_host();
    let imgs = distinct_32x32_pngs(64, 40_000);
    let make_turn1 = || {
        vec![
            images_user_message(&imgs, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
        ]
    };
    let make_turn2 = || {
        vec![
            images_user_message(&imgs, "describe".into()),
            text_message("assistant", long_user_prompt_text()),
            text_message("user", "t10 t11 t12".into()),
            text_message("assistant", "t13 t14 t15 t16 t17".into()),
            text_message(
                "user",
                "followup t20 t21 t22 t23 t24 t25 t26 t27 t28 t29 t30 t31 t32".into(),
            ),
        ]
    };

    // Cold Turn 2 oracle.
    let (_cold_dir, _, _, mut cold) =
        build_multimodal_inner_with_context("l4-64-disk-cold", true, 8192);
    let (cold_cached2, cold_logits2) = prefill_multimodal_logits(&mut cold, 1, make_turn2(), true);
    assert_eq!(cold_cached2, 0);
    let step_tok = cold_logits2
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let cold_decode_logits = super::f32s(&cold.decoder.step(step_tok).unwrap());

    // Process 1: save 64-image replay state to `prefix_disk`.
    let root = Root::new();
    let (first_dir, first_mmproj, _, first_raw) =
        build_multimodal_inner_with_context("l4-64-disk-restart", true, 8192);
    let (want_depth, want_delta, want_digests, want_media_len, first_vis_id, first_vis_fp) = {
        let mut first = on_disk(first_raw, &root);
        let (cached1, _) = prefill_multimodal_logits(&mut first, 1, make_turn1(), true);
        assert_eq!(cached1, 0);
        assert_eq!(first.vision.encoder_forward_calls(), 64);
        first.finalize_paged_turn(true, 0);
        settle(&mut first);
        assert!(
            first.telemetry.durable.load(Ordering::Relaxed) >= 1,
            "64-image replay cell must land durably on prefix_disk"
        );
        let entry = first
            .prefix_states
            .store
            .entries()
            .filter(|e| prefix_state::durable(e))
            .max_by_key(|e| e.depth())
            .expect("durable 64-image replay entry must exist");
        let cell = entry.ram().expect("RAM copy before restart");
        assert!(cell.is_media());
        assert_eq!(
            cell.media_digests.len(),
            64,
            "durable prefix_disk cell must carry all 64 media_digests"
        );
        (
            entry.depth(),
            cell.rope_delta,
            cell.media_digests.clone(),
            cell.media_prompt_len,
            first.vision.identity().map(str::to_owned),
            first.vision.fingerprint(),
        )
    };

    // Process 2: reopen fresh model on the exact same directory + `Root`, adopt,
    // delete `mmproj`, and restore 64-image Turn 2 with zero ViT loads.
    let (_, restart_raw) = open_multimodal_inner_at_with_tokenizer(&first_dir.0, true, true);
    assert_eq!(restart_raw.vision.identity(), first_vis_id.as_deref());
    assert_eq!(restart_raw.vision.fingerprint(), first_vis_fp);
    let mut restarted = on_disk(restart_raw, &root);
    assert!(
        restarted.telemetry.adopted.load(Ordering::Relaxed) >= 1,
        "fresh process must adopt durable 64-image state from prefix_disk"
    );
    let adopted_entry = restarted
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == want_depth)
        .expect("restarted model must adopt durable 64-image state at replay depth");
    assert!(adopted_entry.ram().is_none());
    assert!(prefix_state::durable(adopted_entry));

    fs::write(&first_mmproj, b"").unwrap();
    fs::remove_file(&first_mmproj).unwrap();

    let (restart_cached, restart_logits2) =
        prefill_multimodal_logits(&mut restarted, 1, make_turn2(), true);
    assert_eq!(restart_cached, want_depth);
    assert!(
        restarted.telemetry.disk_restored.load(Ordering::Relaxed) >= 1,
        "Turn 2 must restore 64-image state from prefix_disk"
    );
    assert!(
        restarted.vision.encoder().is_none(),
        "SSD-restored 64-image Turn 2 must never load ViT"
    );
    assert_eq!(
        restarted.vision.encoder_forward_calls(),
        0,
        "fresh-process SSD restore must execute 0 ViT forward calls"
    );
    assert_eq!(restarted.decoder.media_digests.len(), 64);
    assert_eq!(restarted.decoder.media_digests, want_digests);
    assert_eq!(restarted.decoder.rope_delta, want_delta);
    assert_eq!(restarted.decoder.media_prompt_len, want_media_len);

    let restart_decode_logits = super::f32s(&restarted.decoder.step(step_tok).unwrap());
    assert_eq!(
        restart_logits2, cold_logits2,
        "SSD-restored 64-image Turn 2 prefill logits must match cold bit-for-bit"
    );
    assert_eq!(
        restart_decode_logits, cold_decode_logits,
        "SSD-restored 64-image Turn 2 decode logits must match cold bit-for-bit"
    );
}

/// Codex R1 regression covering:
/// 1. `Vision` validated-digest LRU skips redundant pixel decodes on `run_media_owned`
///    (63 already-validated + 1 new => `full_image_validations == 1`), still rejects
///    corrupt/truncated payloads on fresh digests with `image_processing_error:`,
///    and aborts promptly mid-validation when cancelled.
/// 2. Aggregate encoded-byte budget (`128 MiB`) rejects over-aggregate turns
///    (`5 × 26 MiB = 130 MiB`) BEFORE copying in `admit_paged_turn` and
///    `expanded_prompt_token_count`, and skips SHA-256 hashing on the scheduler
///    (`cached_media_digest_limit().max_total_bytes == 128 MiB`,
///    `image_digest_computes_for_test() == 0`).
#[test]
fn codex_r1_validated_digest_cache_cancellation_and_aggregate_byte_budget() {
    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    assert_eq!(media::IMAGE_LIMITS.max_total_encoded_bytes, 128 << 20);

    let cfg = ChatConfig {
        max_new_tokens: Some(1),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // 1. Validated-digest LRU skip (63 old + 1 new => 1 full validation) and
    //    corrupt/truncated payload rejection on a fresh digest.
    {
        let imgs_65 = distinct_32x32_pngs(65, 50_000);
        let (_dir, _, _, inner) = build_multimodal_inner_with_context("r1-val-cache", true, 8192);
        let mut driver = MultimodalDriver::new(inner);

        driver
            .session_start(
                "r1-seed-64",
                vec![images_user_message(&imgs_65[..64], "describe".into())],
                cfg.clone(),
            )
            .unwrap();
        assert_eq!(driver.state.inner.vision.full_image_validations(), 64);
        driver.release_owner("r1-seed-64");

        // 63 already-validated images + 1 new image (65th) on a distinct prompt
        // prefix (forcing `run_media_owned`): must validate ONLY the 1 new image.
        driver
            .state
            .inner
            .vision
            .reset_full_image_validations_for_test();
        let mut mixed_64: Vec<Vec<u8>> = imgs_65[..63].to_vec();
        mixed_64.push(imgs_65[64].clone());
        driver
            .session_start(
                "r1-mixed-64",
                vec![images_user_message(&mixed_64, "followup".into())],
                cfg.clone(),
            )
            .unwrap();
        assert_eq!(
            driver.state.inner.vision.full_image_validations(),
            1,
            "run_media_owned must skip re-validating the 63 already-validated digests and validate only the 1 new image"
        );
        driver.release_owner("r1-mixed-64");

        // Truncated PNG (valid IHDR header passes `IMAGE_LIMITS.validate`, but
        // truncated IDAT fails full `validate_image_bytes_slice` pixel decode)
        // on a fresh digest must still be rejected with `image_processing_error:`.
        driver
            .state
            .inner
            .vision
            .reset_full_image_validations_for_test();
        let fresh_png = distinct_32x32_png(59_999);
        let truncated_png = fresh_png[..fresh_png.len() / 2].to_vec();
        let corrupt_err = driver
            .session_start(
                "r1-corrupt",
                vec![image_user_message(&truncated_png, "describe".into())],
                cfg.clone(),
            )
            .expect_err("truncated PNG on a fresh digest must fail full image validation");
        assert!(
            corrupt_err.reason.contains("image_processing_error:"),
            "expected image_processing_error for truncated PNG, got: {}",
            corrupt_err.reason
        );
        assert_eq!(
            driver.state.inner.vision.full_image_validations(),
            0,
            "failing validation must not record or count as validated"
        );
    }

    // 2. Mid-validation cancellation in `run_media_owned` aborts promptly on
    //    64 fresh unvalidated images instead of decoding all 64.
    {
        let fresh_64 = distinct_32x32_pngs(64, 60_000);
        let (_dir, _, _, mut inner) =
            build_multimodal_inner_with_context("r1-cancel-val", true, 8192);
        let cancelled = Arc::new(AtomicBool::new(false));
        // Check #1 at entry, #2..#4 before images 0..2 -> trips cancel flag on
        // check #4, then check #5 before image 3 aborts after only 3 validations.
        let _trip = decoder::trip_cancel_after_checks(4);
        let cancel_err = session_start(
            &mut inner,
            vec![images_user_message(&fresh_64, "describe".into())],
            cfg.clone(),
            &cancelled,
        )
        .expect_err("mid-validation cancel must abort 64-image run_media_owned promptly");
        assert!(
            cancel_err.reason.contains("cancelled"),
            "expected cancelled error, got: {}",
            cancel_err.reason
        );
        assert_eq!(
            inner.vision.full_image_validations(),
            3,
            "mid-validation cancel must abort after 3 images instead of validating all 64"
        );
        assert_eq!(inner.vision.encoder_forward_calls(), 0);
    }

    // 3. Aggregate encoded-byte cap (`128 MiB`): `5 × 26 MiB = 130 MiB` (each
    //    individually `<= 32 MiB`) is rejected BEFORE copying in `admit_paged_turn`
    //    and `expanded_prompt_token_count`, and skips SHA-256 hashing on the
    //    scheduler (`max_total_bytes == 128 MiB`, `image_digest_computes == 0`).
    {
        let per_img_len = 26 << 20; // 26 MiB <= 32 MiB per-image limit
        assert!(per_img_len <= media::IMAGE_LIMITS.max_encoded_bytes);
        assert!(5 * per_img_len > media::IMAGE_LIMITS.max_total_encoded_bytes);
        let make_over_agg_msgs = || -> Vec<ChatMessage> {
            vec![ChatMessage {
                role: "user".into(),
                content: "describe".into(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: Some((0..5).map(|_| vec![0u8; per_img_len].into()).collect()),
                audio: None,
            }]
        };

        let (_dir, _, _, mut inner) = build_multimodal_inner_with_context("r1-agg-cap", true, 8192);
        Arc::make_mut(&mut inner.decoder.config).eos_token_id = 63;
        inner.defaults.eos_token_ids.clear();

        // 3a. `admit_paged_turn` rejects over-aggregate payload before copying.
        let admit_err = admit_paged_turn(
            &mut inner,
            make_over_agg_msgs(),
            cfg.clone(),
            TurnKind::Start,
            false,
        )
        .err()
        .expect("admit_paged_turn must reject 130 MiB aggregate payload before copying");
        assert!(
            admit_err.reason.contains("image_processing_error:")
                && admit_err
                    .reason
                    .contains("total image payload exceeds the encoded byte budget"),
            "unexpected admit_paged_turn aggregate error: {}",
            admit_err.reason
        );

        // 3b. `expanded_prompt_token_count` rejects over-aggregate payload before copying.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut tokens_5 = vec![0u32, 3u32, 5u32];
        for _ in 0..5 {
            tokens_5.extend_from_slice(&[62u32, IMAGE_TOKEN_ID as u32, 63u32]);
        }
        tokens_5.extend_from_slice(&[1u32, 0u32, 4u32]);
        let exp_err = rt
            .block_on(crate::vision::qwen::prompt::expanded_prompt_token_count(
                Some(Arc::new(media::image_processor())),
                2,
                napi::bindgen_prelude::Uint32Array::new(tokens_5),
                make_over_agg_msgs(),
                Some(media::IMAGE_LIMITS),
            ))
            .expect_err(
                "expanded_prompt_token_count must reject 130 MiB aggregate payload before copying",
            );
        assert!(
            exp_err.reason.contains("image_processing_error:")
                && exp_err
                    .reason
                    .contains("total image payload exceeds the encoded byte budget"),
            "unexpected expanded_prompt_token_count aggregate error: {}",
            exp_err.reason
        );

        // 3c. Scheduler advertises `max_total_bytes == 128 MiB` and skips SHA-256
        //     hashing (`image_digest_computes_for_test() == 0`) for a 130 MiB turn.
        let mut driver = MultimodalDriver::new(inner);
        let red_png = distinct_32x32_png(70_000);
        driver
            .session_start(
                "r1-agg-seed",
                vec![
                    image_user_message(&red_png, "describe".into()),
                    text_message("assistant", long_user_prompt_text()),
                    text_message("user", "t10 t11 t12".into()),
                ],
                cfg.clone(),
            )
            .unwrap();
        driver.release_owner("r1-agg-seed");

        let limits = driver
            .state
            .inner
            .cached_media_digest_limit(None, false, false, 0)
            .expect("warm RAM media prefix must advertise CachedMediaDigestLimits");
        assert_eq!(
            limits.max_total_bytes,
            media::IMAGE_LIMITS.max_total_encoded_bytes
        );

        let text_cfg = ChatConfig {
            max_new_tokens: Some(20),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut lanes: Vec<StreamCapture> = (0..super::LANES)
            .map(|i| {
                driver.enqueue_stream_start(
                    &format!("r1-agg-lane-{i}"),
                    vec![text_message(
                        "user",
                        format!("t{} t{} t{}", 10 + i, 11 + i, 12 + i),
                    )],
                    ChatConfig {
                        cache_salt: Some(format!("r1-agg-lane-salt-{i}")),
                        ..text_cfg.clone()
                    },
                )
            })
            .collect();
        for _ in 0..8 {
            let _ = driver.state.drive(&mut driver.receiver);
            if driver.state.running_len_for_test() == super::LANES {
                break;
            }
        }
        assert_eq!(driver.state.running_len_for_test(), super::LANES);
        assert_eq!(driver.state.image_digest_computes_for_test(), 0);

        let mut agg_req = driver.enqueue_stream_start("r1-over-agg", make_over_agg_msgs(), cfg);
        assert!(matches!(
            driver.state.drive(&mut driver.receiver),
            crate::model_thread::LoopControl::Continue
        ));
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            0,
            "aggregate-oversized turn (> 128 MiB) must skip SHA-256 hashing completely"
        );
        let snap = agg_req.progress.snapshot();
        assert_eq!(snap.phase, "slot");
        assert_eq!(snap.slot_reason.as_deref(), Some("exclusive"));

        let mut agg_err = None;
        for _ in 0..512 {
            let _ = driver.state.drive(&mut driver.receiver);
            let lanes_done = lanes.iter_mut().all(StreamCapture::poll);
            if agg_err.is_none() {
                agg_err = agg_req.poll_err();
            }
            if lanes_done && agg_err.is_some() {
                break;
            }
        }
        let err = agg_err.expect("aggregate-oversized turn must fail with budget error");
        assert!(
            err.reason.contains("image_processing_error:")
                && err
                    .reason
                    .contains("total image payload exceeds the encoded byte budget"),
            "expected canonical aggregate encoded-byte error, got: {}",
            err.reason
        );
        assert_eq!(
            driver.state.image_digest_computes_for_test(),
            0,
            "aggregate-oversized turn must NEVER be SHA-256 hashed"
        );
    }
}

/// Codex R2 regression covering all 3 findings:
/// 1. Over-context 64-image requests (and unsupported formats like BMP) fail
///    fast on header checks BEFORE SHA-256 hashing or full pixel decoding
///    (`full_image_validations() == 0`, `encoder_forward_calls() == 0`).
/// 2. Live 64-image follow-ups AND fresh-owner RAM prefix hits still admit
///    concurrently alongside active text lanes even after global
///    `validated_digests` LRU eviction (`clear_validated_digests_for_test`),
///    performing 0 full validations and 0 ViT calls.
/// 3. `Vision::cache` enforces `max_cache_bytes` via `MxArray::nbytes()`,
///    never exceeds `max_cache_bytes` under tight caps or oversized entries,
///    and resets `cache_bytes() == 0` on `clear_cache()`.
#[test]
fn codex_r2_over_context_zero_decode_live_followup_after_val_eviction_and_cache_byte_cap() {
    let _host = memory::scoped_fixture_host();
    let cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // 1. Over-context 64-image request fails fast with 0 full pixel decodes & 0 ViT calls;
    //    unsupported BMP format also fails on header check with 0 full pixel decodes.
    {
        let imgs_64 = distinct_32x32_pngs(64, 80_000);
        let (_dir, _, _, inner) = build_multimodal_inner_with_context("r2-over-ctx", true, 256);
        let mut driver = MultimodalDriver::new(inner);

        let err = driver
            .session_start(
                "r2-over-ctx-64",
                vec![images_user_message(&imgs_64, "describe".into())],
                cfg.clone(),
            )
            .expect_err("64-image turn on 256-token context must fail context_output_budget");
        assert!(
            err.reason.contains("context") || err.reason.contains("exceeds"),
            "expected context-window rejection, got: {}",
            err.reason
        );
        assert_eq!(
            driver.state.inner.vision.full_image_validations(),
            0,
            "over-context 64-image turn must fail BEFORE any full pixel decode"
        );
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 0);

        // Valid 1x1 24-bit BMP rejected by header format allowlist before pixel decode.
        let bmp_bytes: Vec<u8> = vec![
            0x42, 0x4d, 0x3a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00,
            0x28, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
            0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00,
            0x00, 0x00,
        ];
        let bmp_err = driver
            .session_start(
                "r2-bmp",
                vec![image_user_message(&bmp_bytes, "describe".into())],
                cfg.clone(),
            )
            .expect_err("BMP payload must be rejected by header format allowlist");
        assert!(
            bmp_err.reason.contains("image_processing_error:"),
            "expected image_processing_error for BMP, got: {}",
            bmp_err.reason
        );
        assert_eq!(driver.state.inner.vision.full_image_validations(), 0);
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 0);
    }

    // 2. Live 64-image follow-up AND fresh-owner RAM prefix hit run concurrently
    //    alongside active text lanes even after `validated_digests` LRU eviction.
    {
        let imgs = distinct_32x32_pngs(64, 81_000);
        let (_, digests) = crate::engine::cache::compute_image_cache_keys(&imgs);
        let (_dir, mmproj_path, _, inner) =
            build_multimodal_inner_with_context("r2-val-evict-conc", true, 8192);
        let mut driver = MultimodalDriver::new(inner);
        driver.disable_decode_share();

        // 2a. Live 64-image owner (`SessionStart`), then flush `validated_digests` + drop ViT.
        let make_turn1 = || {
            vec![
                images_user_message(&imgs, "describe".into()),
                text_message("assistant", long_user_prompt_text()),
                text_message("user", "t10 t11 t12".into()),
            ]
        };
        let t1 = driver
            .session_start(
                "r2-live-64",
                make_turn1(),
                ChatConfig {
                    max_new_tokens: Some(4),
                    ..cfg.clone()
                },
            )
            .unwrap();
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 64);
        assert_eq!(driver.state.inner.vision.full_image_validations(), 64);

        // Simulate 512+ unrelated images evicting all entries from `validated_digests`,
        // delete `mmproj`, and drop ViT encoder + cache.
        driver.state.inner.vision.clear_validated_digests_for_test();
        driver
            .state
            .inner
            .vision
            .reset_full_image_validations_for_test();
        fs::write(&mmproj_path, b"").unwrap();
        fs::remove_file(&mmproj_path).unwrap();
        driver.state.inner.vision.drop_encoder_and_cache_for_test();
        assert!(
            digests
                .iter()
                .all(|d| !driver.state.inner.vision.is_digest_validated(d)),
            "validated_digests must be empty before testing post-eviction follow-up"
        );

        let make_cont_msgs = || {
            let mut msgs = make_turn1();
            msgs.push(text_message("assistant", t1.text.clone()));
            msgs.push(text_message("user", "followup t15 t16 t17".into()));
            msgs
        };
        let mut cont = driver.enqueue_stream_continue("r2-live-64", make_cont_msgs(), cfg.clone());
        let mut peer1 = driver.enqueue_stream_start(
            "r2-peer-live",
            vec![text_message("user", "t20 t21 t22 t23 t24".into())],
            ChatConfig {
                max_new_tokens: Some(24),
                ..cfg.clone()
            },
        );
        let peak_live = driver.drive_streams(&mut [&mut cont, &mut peer1]);
        assert!(
            driver.state.max_batch_occupancy_for_test() >= 2 && peak_live >= 2,
            "live 64-image follow-up after validated_digests eviction must run concurrently (max_batch={}, peak={peak_live})",
            driver.state.max_batch_occupancy_for_test()
        );
        assert!(
            cont.snaps
                .iter()
                .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
            "live 64-image follow-up must never wait on exclusive drain after validated_digests eviction: {:?}",
            cont.snaps
        );
        assert_eq!(driver.state.inner.vision.full_image_validations(), 0);
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 64);

        // 2b. Fresh-owner RAM prefix hit after `validated_digests` eviction ALSO runs
        //     concurrently with zero full validations and re-records the digests.
        driver.release_owner("r2-live-64");
        driver.state.inner.vision.clear_validated_digests_for_test();
        driver
            .state
            .inner
            .vision
            .reset_full_image_validations_for_test();
        let mut ram_turn = driver.enqueue_stream_start("r2-ram-64", make_cont_msgs(), cfg.clone());
        let mut peer2 = driver.enqueue_stream_start(
            "r2-peer-ram",
            vec![text_message("user", "t14 t15 t16 t17 t18".into())],
            ChatConfig {
                max_new_tokens: Some(24),
                ..cfg.clone()
            },
        );
        let peak_ram = driver.drive_streams(&mut [&mut ram_turn, &mut peer2]);
        assert!(
            driver.state.max_batch_occupancy_for_test() >= 2 && peak_ram >= 2,
            "fresh-owner 64-image RAM prefix hit after validated_digests eviction must run concurrently (max_batch={}, peak={peak_ram})",
            driver.state.max_batch_occupancy_for_test()
        );
        assert!(
            ram_turn
                .snaps
                .iter()
                .all(|s| s.slot_reason.as_deref() != Some("exclusive")),
            "fresh-owner 64-image RAM hit must never enter exclusive drain: {:?}",
            ram_turn.snaps
        );
        assert_eq!(driver.state.inner.vision.full_image_validations(), 0);
        assert!(driver.state.inner.vision.encoder().is_none());
        assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 64);
        assert!(
            digests
                .iter()
                .all(|d| driver.state.inner.vision.is_digest_validated(d)),
            "confirmed scheduled cached-media hit must re-record digests in validated_digests"
        );
    }

    // 3. `Vision::cache` byte-cap enforcement and `clear_cache()` reset.
    {
        let imgs_12 = distinct_32x32_pngs(12, 82_000);
        let (_, digests_12) = crate::engine::cache::compute_image_cache_keys(&imgs_12);
        let (grids_12, _) = media::image_processor()
            .plan_grids_and_token_counts(&imgs_12.iter().map(Vec::as_slice).collect::<Vec<_>>(), 2)
            .unwrap();
        let (_dir, _, model_cfg, inner) =
            build_multimodal_inner_with_context("r2-cache-bytes", true, 8192);
        assert_eq!(
            inner.vision.max_cache_bytes(),
            media::vision_feature_cache_budget_bytes(&model_cfg) as usize
        );
        assert_eq!(inner.vision.cache_bytes(), 0);

        let mut driver = MultimodalDriver::new(inner);
        let short_cfg = ChatConfig {
            max_new_tokens: Some(1),
            ..cfg
        };

        // Encode 1 image to measure exact BF16 feature byte size (`64 * 32 * 2 = 4096 B`).
        driver
            .session_start(
                "r2-cap-probe",
                vec![image_user_message(&imgs_12[0], "describe".into())],
                short_cfg.clone(),
            )
            .unwrap();
        let per_entry = driver.state.inner.vision.cache_bytes();
        assert_eq!(per_entry, 64 * model_cfg.hidden_size * 2);
        driver.release_owner("r2-cap-probe");
        driver.state.inner.vision.clear_cache();
        assert_eq!(driver.state.inner.vision.cache_bytes(), 0);
        assert_eq!(driver.state.inner.vision.cache_len(), 0);

        // Tight byte cap holding at most 3 entries: encoding 10 distinct images must
        // evict the oldest 7 by bytes while keeping the newest 3.
        let tight_cap = per_entry * 3;
        driver
            .state
            .inner
            .vision
            .set_max_cache_bytes_for_test(tight_cap);
        driver
            .session_start(
                "r2-cap-10",
                vec![images_user_message(&imgs_12[..10], "describe".into())],
                short_cfg.clone(),
            )
            .unwrap();
        driver.release_owner("r2-cap-10");
        assert!(
            driver.state.inner.vision.cache_bytes() <= tight_cap,
            "vision cache bytes ({}) must never exceed max_cache_bytes ({tight_cap})",
            driver.state.inner.vision.cache_bytes()
        );
        assert_eq!(driver.state.inner.vision.cache_bytes(), tight_cap);
        assert_eq!(driver.state.inner.vision.cache_len(), 3);
        for i in 0..7 {
            assert!(
                !driver
                    .state
                    .inner
                    .vision
                    .has_cached(&(0, digests_12[i], grids_12[i])),
                "image {i} must have been evicted under 3-entry byte cap"
            );
        }
        for i in 7..10 {
            assert!(
                driver
                    .state
                    .inner
                    .vision
                    .has_cached(&(0, digests_12[i], grids_12[i])),
                "recent image {i} must stay cached under 3-entry byte cap"
            );
        }

        // Byte cap smaller than a single entry evicts everything and refuses to cache
        // oversized entries (`cache_bytes == 0 <= max_cache_bytes`).
        driver
            .state
            .inner
            .vision
            .set_max_cache_bytes_for_test(per_entry - 1);
        assert_eq!(driver.state.inner.vision.cache_bytes(), 0);
        assert_eq!(driver.state.inner.vision.cache_len(), 0);
        driver
            .session_start(
                "r2-cap-too-small",
                vec![image_user_message(&imgs_12[10], "describe".into())],
                short_cfg.clone(),
            )
            .unwrap();
        driver.release_owner("r2-cap-too-small");
        assert_eq!(driver.state.inner.vision.cache_bytes(), 0);
        assert_eq!(driver.state.inner.vision.cache_len(), 0);

        // Restoring budget caches cleanly and `clear_cache()` resets `cache_bytes` to 0.
        driver
            .state
            .inner
            .vision
            .set_max_cache_bytes_for_test(per_entry * 4);
        driver
            .session_start(
                "r2-cap-clear",
                vec![images_user_message(&imgs_12[10..12], "followup".into())],
                short_cfg,
            )
            .unwrap();
        assert_eq!(driver.state.inner.vision.cache_bytes(), per_entry * 2);
        driver.state.inner.vision.clear_cache();
        assert_eq!(driver.state.inner.vision.cache_bytes(), 0);
        assert_eq!(driver.state.inner.vision.cache_len(), 0);
    }
}

/// Codex R3 regression covering:
/// 1. Aggregate decoded-pixel budget (`max_total_pixels = 256 Mi-pixels`):
///    17 highly-compressed 4096×4096 solid-color PNGs (each `== 16 MP`,
///    count `17 <= 64`, total encoded bytes `<< 128 MiB`, total pixels
///    `17 × 16 MP > 256 Mi-pixels`) are rejected from headers alone in
///    `IMAGE_LIMITS.validate`, `expanded_prompt_token_count`, and
///    `run_media_owned` with `image_processing_error:` (`total image pixel area
///    exceeds the pixel budget`), `full_image_validations() == 0`, and
///    `encoder_forward_calls() == 0` (while 16 copies `== 256 Mi-pixels` pass
///    header planning).
/// 2. Cold media prefill uses bounded chunk-by-chunk splicing
///    (`splice_media_slice_embeddings`) returning `Ok(None)` on pure-text chunks
///    and clearing `encoded_features` + `decoder.positions` once prefill passes
///    `last_image_end` / `index_clear_row`.
#[test]
fn codex_r3_aggregate_pixel_budget_header_rejection_and_bounded_cold_splicer() {
    let _host = memory::scoped_fixture_host();
    assert_eq!(media::IMAGE_LIMITS.max_total_pixels, 256 << 20);

    // 1. 17 × 4096×4096 solid-color PNGs: individually <= 16 MP, tiny encoded bytes,
    //    count <= 64, but aggregate pixels = 17 × 16 MP > 256 Mi-pixels.
    let big_png = encode_solid_png(4096, 4096, [12, 34, 56]);
    assert!(big_png.len() * 17 < media::IMAGE_LIMITS.max_total_encoded_bytes);
    let imgs_16 = vec![big_png.clone(); 16];
    let imgs_17 = vec![big_png; 17];

    media::IMAGE_LIMITS
        .validate(&imgs_16)
        .expect("16 × 16 MP == 256 Mi-pixels must pass IMAGE_LIMITS.validate");
    let val_err = media::IMAGE_LIMITS
        .validate(&imgs_17)
        .expect_err("17 × 16 MP > 256 Mi-pixels must fail IMAGE_LIMITS.validate");
    assert!(
        val_err.reason.contains("image_processing_error:")
            && val_err
                .reason
                .contains("total image pixel area exceeds the pixel budget"),
        "unexpected IMAGE_LIMITS total-pixel error: {}",
        val_err.reason
    );

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let make_tokens = |n: usize| {
        let mut t = vec![0u32, 3u32, 5u32];
        for _ in 0..n {
            t.extend_from_slice(&[62u32, IMAGE_TOKEN_ID as u32, 63u32]);
        }
        t.extend_from_slice(&[1u32, 0u32, 4u32]);
        t
    };
    let expanded_16 = rt
        .block_on(crate::vision::qwen::prompt::expanded_prompt_token_count(
            Some(Arc::new(media::image_processor())),
            2,
            napi::bindgen_prelude::Uint32Array::new(make_tokens(16)),
            vec![images_user_message(&imgs_16, "describe".into())],
            Some(media::IMAGE_LIMITS),
        ))
        .expect("expanded_prompt_token_count must accept 16 × 16 MP == 256 Mi-pixels");
    assert!(expanded_16 > 16 * 64);

    let exp_err = rt
        .block_on(crate::vision::qwen::prompt::expanded_prompt_token_count(
            Some(Arc::new(media::image_processor())),
            2,
            napi::bindgen_prelude::Uint32Array::new(make_tokens(17)),
            vec![images_user_message(&imgs_17, "describe".into())],
            Some(media::IMAGE_LIMITS),
        ))
        .expect_err("expanded_prompt_token_count must reject 17 × 16 MP > 256 Mi-pixels");
    assert!(
        exp_err.reason.contains("image_processing_error:")
            && exp_err
                .reason
                .contains("total image pixel area exceeds the pixel budget"),
        "unexpected expanded_prompt_token_count total-pixel error: {}",
        exp_err.reason
    );

    let (_dir, _, _, inner) = build_multimodal_inner_with_context("r3-total-pixels", true, 8192);
    let mut driver = MultimodalDriver::new(inner);
    let cfg = ChatConfig {
        max_new_tokens: Some(1),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let run_err = driver
        .session_start(
            "r3-17x16mp",
            vec![images_user_message(&imgs_17, "describe".into())],
            cfg,
        )
        .expect_err("run_media_owned must reject 17 × 16 MP from headers alone");
    assert!(
        run_err.reason.contains("image_processing_error:")
            && run_err
                .reason
                .contains("total image pixel area exceeds the pixel budget"),
        "unexpected run_media_owned total-pixel error: {}",
        run_err.reason
    );
    assert_eq!(
        driver.state.inner.vision.full_image_validations(),
        0,
        "aggregate-pixel bomb must fail from headers with ZERO full pixel decodes"
    );
    assert_eq!(driver.state.inner.vision.encoder_forward_calls(), 0);

    // 2. Shared chunk splicer returns Ok(None) on pure-text chunks with zero extra buffer.
    let (_dir2, _, _, mut inner2) = build_multimodal_inner_with_context("r3-splicer", true, 8192);
    let text_chunk = [5u32, 8u32, 9u32, 10u32];
    let runs = [(10usize, 74usize)];
    let empty_feats: Vec<Option<MxArray>> = vec![None];
    assert!(
        media::splice_media_slice_embeddings(
            &mut inner2.decoder,
            &text_chunk,
            &runs,
            &empty_feats,
            0
        )
        .unwrap()
        .is_none(),
        "pure-text chunk strictly before image run must return Ok(None) with zero embedding allocation"
    );
    assert!(
        media::splice_media_slice_embeddings(
            &mut inner2.decoder,
            &text_chunk,
            &runs,
            &empty_feats,
            74
        )
        .unwrap()
        .is_none(),
        "pure-text chunk strictly after image run must return Ok(None) with zero embedding allocation"
    );
}
