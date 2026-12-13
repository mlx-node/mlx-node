use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use half::{bf16, f16};
use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use mlx_core::array::DType;
use mlx_core::models::clef::tokenizer as clef_tokenizer;
use mlx_core::models::qwen4_exp::clef as clef2;
use mlx_core::models::qwen4_exp::weights::decode_kquant_cpu_for_test;
use mlx_core::tokenizer::encode_literal_text;
use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, embedded_gpt2_tokenizer_json};
use mlx_core::utils::gguf_kquant::{get_scale_min_k4, q4k_code, q5k_code, q6k_code};
use serde_json::json;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-clef2-{tag}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as u8
        })
        .collect()
}

/// Independent scalar reference matching `ggml-quants.c` for Q4K/Q5K/Q6K.
fn reference_kquant_bf16(ty: GgufTensorType, bytes: &[u8], rows: usize, width: usize) -> Vec<f32> {
    let block = match ty {
        GgufTensorType::Q4K => 144,
        GgufTensorType::Q5K => 176,
        GgufTensorType::Q6K => 210,
        _ => unreachable!(),
    };
    let mut out = Vec::with_capacity(rows * width);
    for blk in bytes.chunks_exact(block) {
        match ty {
            GgufTensorType::Q6K => {
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                for j in 0..16 {
                    let step = d * f32::from(blk[192 + j] as i8);
                    for i in 0..16 {
                        let v = step * (q6k_code(blk, j * 16 + i) as f32 - 32.0);
                        out.push(bf16::from_f32(v).to_f32());
                    }
                }
            }
            GgufTensorType::Q4K | GgufTensorType::Q5K => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let min = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                for j in 0..8 {
                    let (a, b) = get_scale_min_k4(j, &blk[4..16]);
                    let step = d * f32::from(a);
                    let offset = min * f32::from(b);
                    for i in 0..32 {
                        let pos = j * 32 + i;
                        let code = if ty == GgufTensorType::Q4K {
                            q4k_code(blk, pos)
                        } else {
                            q5k_code(blk, pos)
                        };
                        let v = step * code as f32 - offset;
                        out.push(bf16::from_f32(v).to_f32());
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    out
}

#[test]
fn weights_cpu_kquant_decode_matches_reference_for_q4k_q5k_q6k() {
    let rows = 3usize;
    let width = 512usize; // 2 super-blocks per row, 6 total blocks
    for (idx, (ty, block_bytes, scale_offsets)) in [
        (GgufTensorType::Q4K, 144usize, &[0usize, 2][..]),
        (GgufTensorType::Q5K, 176usize, &[0usize, 2][..]),
        (GgufTensorType::Q6K, 210usize, &[208usize][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let mut payload = deterministic_bytes(rows * (width / 256) * block_bytes, 42 + idx as u64);
        // Set finite non-zero f16 scales so no NaN/Inf masks mismatches.
        for (b_idx, blk) in payload.chunks_exact_mut(block_bytes).enumerate() {
            for (s_idx, &off) in scale_offsets.iter().enumerate() {
                let val =
                    f16::from_f32(0.05 * (b_idx + 1) as f32 * (if s_idx == 0 { 1.0 } else { 0.5 }));
                let le = val.to_le_bytes();
                blk[off] = le[0];
                blk[off + 1] = le[1];
            }
        }
        let weight = decode_kquant_cpu_for_test(ty, &payload, rows, width)
            .unwrap()
            .expect("K-quant must return Some(Weight)");
        assert_eq!(weight.values.dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            weight.values.shape().unwrap().as_ref(),
            &[rows as i64, width as i64]
        );
        let got = weight
            .values
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let expected = reference_kquant_bf16(ty, &payload, rows, width);
        assert_eq!(got.len(), expected.len());
        for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ty:?} mismatch at element {i}: got {a}, expected {b}"
            );
        }
    }

    // Unsupported types return Ok(None); invalid shapes/payloads error cleanly.
    assert!(
        decode_kquant_cpu_for_test(GgufTensorType::F16, &[], 0, 256)
            .unwrap()
            .is_none()
    );
    assert!(decode_kquant_cpu_for_test(GgufTensorType::Q4K, &[0u8; 144], 1, 128).is_err());
    assert!(decode_kquant_cpu_for_test(GgufTensorType::Q6K, &[0u8; 100], 1, 256).is_err());
}

fn write_synthetic_tiktoken_dir(dir: &Path, vocab_size: usize) -> (Vec<Vec<u8>>, usize) {
    let mut entries: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    // Add multi-byte merges including overlapping subwords ("he", "ll", "lo",
    // "hel", "hello", " world", UTF-8 "你", "好", "你好", JSON fragments).
    for token in [
        b"he".as_slice(),
        b"ll",
        b"lo",
        b"hel",
        b"hell",
        b"hello",
        b" w",
        b"wo",
        b"or",
        b"rl",
        b"ld",
        b"wor",
        b"world",
        b" world",
        b"ab",
        b"ba",
        b"aba",
        b"bab",
        "你".as_bytes(),
        "好".as_bytes(),
        "你好".as_bytes(),
        "🚀".as_bytes(),
        b"{\"",
        b"\":",
    ] {
        entries.push(token.to_vec());
    }
    let mut lines = String::new();
    for (rank, bytes) in entries.iter().enumerate() {
        let b64 = base64_simd::STANDARD.encode_to_string(bytes);
        lines.push_str(&format!("{b64} {rank}\n"));
    }
    fs::write(dir.join("tiktoken.model"), lines).unwrap();

    let base = entries.len();
    let cfg = json!({
        "added_tokens_decoder": {
            (base).to_string(): { "content": "<|endoftext|>", "special": true },
            (base + 1).to_string(): { "content": "<|im_start|>", "special": true },
            (base + 2).to_string(): { "content": "<|im_end|>", "special": true },
            (base + 3).to_string(): { "content": "<|image_pad|>", "special": true },
            (base + 4).to_string(): { "content": "<think>", "special": true },
            (base + 5).to_string(): { "content": "</think>", "special": true },
            (base + 6).to_string(): { "content": "<tool_call>", "special": true }
        }
    });
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    assert!(vocab_size >= base + 7);
    (entries, base)
}

#[test]
fn clef2_tiktoken_direct_bpe_matches_embedded_gpt2_json_and_handles_specials() {
    let dir = TempDir::new("tok");
    let vocab_size = 296usize;
    let (entries, base) = write_synthetic_tiktoken_dir(dir.path(), vocab_size);

    let tok = clef_tokenizer::load(dir.path(), vocab_size).unwrap();
    let inner = tok.inner();
    assert_eq!(inner.get_vocab_size(true), vocab_size);

    // Build the legacy reference via `embedded_gpt2_tokenizer_json` and verify
    // exact token-ID parity across diverse inputs.
    let mut next = 256u32;
    let alphabet: [char; 256] = std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => b as u8 as char,
        _ => {
            let c = char::from_u32(next).unwrap();
            next += 1;
            c
        }
    });
    let ranks: HashMap<Vec<u8>, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, b)| (b.clone(), i))
        .collect();
    let mut tokens = vec![String::new(); vocab_size];
    let mut pairs = Vec::new();
    for (raw, &rank) in &ranks {
        tokens[rank] = raw.iter().map(|&b| alphabet[b as usize]).collect();
        for i in 1..raw.len() {
            if let (Some(&a), Some(&b)) = (ranks.get(&raw[..i]), ranks.get(&raw[i..]))
                && a < rank
                && b < rank
            {
                pairs.push((rank, a, b));
            }
        }
    }
    pairs.sort_unstable();
    let merges = pairs
        .into_iter()
        .map(|(_, a, b)| format!("{} {}", tokens[a], tokens[b]))
        .collect();
    let mut types = vec![1i32; vocab_size];
    let added_names = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|image_pad|>",
        "<think>",
        "</think>",
        "<tool_call>",
    ];
    for id in base..vocab_size {
        types[id] = 3;
        tokens[id] = added_names
            .get(id - base)
            .map(|s| (*s).to_owned())
            .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
    }
    let meta = HashMap::from([
        (
            "tokenizer.ggml.model".into(),
            GgufMetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            GgufMetaValue::String("qwen4".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            GgufMetaValue::ArrayString(tokens),
        ),
        (
            "tokenizer.ggml.merges".into(),
            GgufMetaValue::ArrayString(merges),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufMetaValue::ArrayI32(types),
        ),
    ]);
    let ref_json = embedded_gpt2_tokenizer_json(&meta).unwrap().unwrap();
    let ref_tok =
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&ref_json).unwrap()).unwrap();

    let samples = [
        "hello world!",
        "ababababa helloworld 12345",
        r#"{"a":"你好","emoji":"🚀","n":42}"#,
        "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n<tool_call>",
        "literal <|image_pad|> inside text",
    ];
    for sample in samples {
        let got = inner.encode(sample, false).unwrap().get_ids().to_vec();
        let expected = ref_tok.encode(sample, false).unwrap().get_ids().to_vec();
        assert_eq!(got, expected, "token ID mismatch for sample {sample:?}");
    }

    // Verify special vs non-special control tags match Qwen4 policy:
    // `<|im_start|>` & `<|image_pad|>` are special, `<think>`/`</think>`/`<tool_call>` are non-special.
    let added_vocab = inner.get_added_vocabulary();
    assert!(added_vocab.is_special_token("<|im_start|>"));
    assert!(added_vocab.is_special_token("<|image_pad|>"));
    assert!(!added_vocab.is_special_token("<think>"));
    assert!(!added_vocab.is_special_token("</think>"));
    assert!(!added_vocab.is_special_token("<tool_call>"));

    // Verify `encode_literal_text` neutralizes `<|image_pad|>` to ordinary BPE tokens.
    let image_pad_id = (base + 3) as u32;
    let raw_ids = inner
        .encode("say <|image_pad|> now", false)
        .unwrap()
        .get_ids()
        .to_vec();
    assert!(raw_ids.contains(&image_pad_id));
    let literal_ids = encode_literal_text(inner, "say <|image_pad|> now").unwrap();
    assert!(!literal_ids.contains(&image_pad_id));

    // Error cases: out-of-range added token ID, duplicate added token, incomplete vocab.
    let bad = TempDir::new("tok-bad");
    write_synthetic_tiktoken_dir(bad.path(), vocab_size);
    assert!(clef_tokenizer::load(bad.path(), base + 2).is_err());
    fs::write(bad.path().join("tiktoken.model"), "YQ== 0\n").unwrap();
    assert!(clef_tokenizer::load(bad.path(), vocab_size).is_err());
}

#[test]
fn clef2_path_discovery_split_gguf_and_is_checkpoint() {
    // Bare relative `.gguf` filename must resolve its directory to `"."`, not `""`.
    assert_eq!(
        clef2::directory_for_test(Path::new("model.gguf")),
        Path::new(".")
    );
    assert_eq!(
        clef2::directory_for_test(Path::new("/tmp/a/model.gguf")),
        Path::new("/tmp/a")
    );

    // Split filename parsing.
    assert_eq!(
        clef2::gguf_split_part_for_test(Path::new("Clef-2-UD-Q6_K-00001-of-00002.gguf")),
        Some((1, 2))
    );
    assert_eq!(
        clef2::gguf_split_part_for_test(Path::new("Clef-2-UD-Q6_K-00002-of-00002.gguf")),
        Some((2, 2))
    );
    assert_eq!(
        clef2::gguf_split_part_for_test(Path::new("Clef-2-Q8_0.gguf")),
        None
    );
    assert_eq!(
        clef2::gguf_split_part_for_test(Path::new("Clef-2-00003-of-00002.gguf")),
        None
    );

    // 1. Root split GGUF + companion mmproj-BF16.gguf.
    let root_split = TempDir::new("root-split");
    fs::write(
        root_split.path().join("Clef-2-Q6_K-00001-of-00002.gguf"),
        b"stub",
    )
    .unwrap();
    fs::write(
        root_split.path().join("Clef-2-Q6_K-00002-of-00002.gguf"),
        b"stub",
    )
    .unwrap();
    fs::write(root_split.path().join("mmproj-BF16.gguf"), b"stub").unwrap();
    let discovered = clef2::discover_target_for_test(root_split.path()).unwrap();
    assert_eq!(
        discovered.file_name().unwrap(),
        "Clef-2-Q6_K-00001-of-00002.gguf"
    );

    // 2. Quant subdirectory (`UD-Q6_K/`) + `engram/` + `MMPROJ-F16.gguf` + parent sidecars.
    let quant_sub = TempDir::new("quant-sub");
    fs::create_dir_all(quant_sub.path().join("UD-Q6_K")).unwrap();
    fs::create_dir_all(quant_sub.path().join("engram")).unwrap();
    let shard1 = quant_sub
        .path()
        .join("UD-Q6_K/Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let shard2 = quant_sub
        .path()
        .join("UD-Q6_K/Clef-2-UD-Q6_K-00002-of-00002.gguf");
    fs::write(&shard1, b"stub").unwrap();
    fs::write(&shard2, b"stub").unwrap();
    fs::write(
        quant_sub.path().join("engram/engram-Q8_0.gguf_file"),
        b"stub",
    )
    .unwrap();
    fs::write(quant_sub.path().join("MMPROJ-F16.gguf"), b"stub").unwrap();
    fs::write(
        quant_sub.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(quant_sub.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(quant_sub.path().join("joint_head.safetensors"), b"stub").unwrap();

    assert_eq!(
        clef2::discover_target_for_test(quant_sub.path()).unwrap(),
        shard1
    );
    assert_eq!(clef2::sidecar_dir_for_test(&shard1), quant_sub.path());
    assert!(clef2::is_checkpoint(quant_sub.path()).unwrap());
    assert!(clef2::is_checkpoint(&shard1).unwrap());

    // Ambiguous multiple quant subdirectories must require explicit file path.
    fs::create_dir_all(quant_sub.path().join("UD-Q4_K_XL")).unwrap();
    fs::write(
        quant_sub
            .path()
            .join("UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00001-of-00002.gguf"),
        b"stub",
    )
    .unwrap();
    let ambig = clef2::discover_target_for_test(quant_sub.path()).unwrap_err();
    assert!(
        ambig
            .reason
            .contains("Specify the Clef-2 GGUF file explicitly")
    );

    // Only shard 2 + mmproj (missing shard 1) -> missing/incomplete.
    let incomplete = TempDir::new("incomplete");
    fs::write(
        incomplete.path().join("Clef-2-00002-of-00002.gguf"),
        b"stub",
    )
    .unwrap();
    fs::write(incomplete.path().join("mmproj-BF16.gguf"), b"stub").unwrap();
    let miss = clef2::discover_target_for_test(incomplete.path()).unwrap_err();
    assert!(miss.reason.contains("missing or incomplete"));

    // `is_checkpoint` edge cases: malformed non-JSON config returns Ok(false),
    // missing joint head and ambiguous clairic keep their exact error messages.
    let malformed = TempDir::new("malformed");
    fs::write(malformed.path().join("config.json"), b"not json at all").unwrap();
    assert!(!clef2::is_checkpoint(malformed.path()).unwrap());

    let missing_head = TempDir::new("missing-head");
    fs::write(
        missing_head.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    let err = clef2::is_checkpoint(missing_head.path()).unwrap_err();
    assert_eq!(err.reason, "Clef-2 requires both joint head assets");

    let clairic = TempDir::new("clairic-conflict");
    fs::write(
        clairic.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(clairic.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(clairic.path().join("joint_head.safetensors"), b"stub").unwrap();
    fs::write(clairic.path().join("clair_head_config.json"), "{}").unwrap();
    let err = clef2::is_checkpoint(clairic.path()).unwrap_err();
    assert_eq!(err.reason, "Ambiguous CLEF and Clairic checkpoint");
}

#[cfg(unix)]
#[test]
fn clef2_sidecar_dir_resolves_logical_managed_and_canonical_symlink_targets() {
    use std::os::unix::fs::symlink;

    // 1. Cross-volume Locate layout: external volume holds only split GGUFs in
    //    `UD-Q6_K/`, managed bundle symlinks them into `<managed>/UD-Q6_K/` and
    //    stores Clef-2 sidecars in `<managed>/` (logical parent).
    let ext = TempDir::new("symlink-ext");
    let ext_q6 = ext.path().join("UD-Q6_K");
    fs::create_dir_all(&ext_q6).unwrap();
    let ext_shard1 = ext_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let ext_shard2 = ext_q6.join("Clef-2-UD-Q6_K-00002-of-00002.gguf");
    fs::write(&ext_shard1, b"stub").unwrap();
    fs::write(&ext_shard2, b"stub").unwrap();

    let managed = TempDir::new("symlink-managed");
    let managed_q6 = managed.path().join("UD-Q6_K");
    fs::create_dir_all(&managed_q6).unwrap();
    let link_shard1 = managed_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let link_shard2 = managed_q6.join("Clef-2-UD-Q6_K-00002-of-00002.gguf");
    symlink(&ext_shard1, &link_shard1).unwrap();
    symlink(&ext_shard2, &link_shard2).unwrap();
    fs::write(
        managed.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(managed.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(managed.path().join("joint_head.safetensors"), b"stub").unwrap();

    assert_eq!(clef2::sidecar_dir_for_test(&link_shard1), managed.path());
    assert!(clef2::is_checkpoint(&link_shard1).unwrap());
    // External path alone has no sidecars.
    assert!(!clef2::is_checkpoint(&ext_shard1).unwrap());

    // 2. Bare symlink pointing to a complete external Clef-2 folder (both
    //    quant-subfolder target with canonical parent sidecars and flat target
    //    with canonical sibling sidecars).
    let ext_complete = TempDir::new("symlink-ext-complete");
    let ext_sub = ext_complete.path().join("UD-Q6_K");
    fs::create_dir_all(&ext_sub).unwrap();
    let ext_sub_shard1 = ext_sub.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let ext_flat_gguf = ext_complete.path().join("Clef-2-UD-Q6_K.gguf");
    fs::write(&ext_sub_shard1, b"stub").unwrap();
    fs::write(&ext_flat_gguf, b"stub").unwrap();
    fs::write(
        ext_complete.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(ext_complete.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(ext_complete.path().join("joint_head.safetensors"), b"stub").unwrap();

    let bare_root = TempDir::new("symlink-bare-root");
    let bare_sub_link = bare_root.path().join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let bare_flat_link = bare_root.path().join("Clef-2-UD-Q6_K.gguf");
    symlink(&ext_sub_shard1, &bare_sub_link).unwrap();
    symlink(&ext_flat_gguf, &bare_flat_link).unwrap();

    let ext_complete_canon = ext_complete.path().canonicalize().unwrap();
    assert_eq!(
        clef2::sidecar_dir_for_test(&bare_sub_link),
        ext_complete_canon
    );
    assert!(clef2::is_checkpoint(&bare_sub_link).unwrap());
    assert_eq!(
        clef2::sidecar_dir_for_test(&bare_flat_link),
        ext_complete_canon
    );
    assert!(clef2::is_checkpoint(&bare_flat_link).unwrap());

    // 3. When BOTH logical managed parent AND canonical target parent have
    //    sidecars, logical managed parent takes precedence.
    let dual_managed = TempDir::new("symlink-dual-managed");
    let dual_q6 = dual_managed.path().join("UD-Q6_K");
    fs::create_dir_all(&dual_q6).unwrap();
    let dual_link = dual_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    symlink(&ext_sub_shard1, &dual_link).unwrap();
    fs::write(
        dual_managed.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(dual_managed.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(dual_managed.path().join("joint_head.safetensors"), b"stub").unwrap();

    assert_eq!(clef2::sidecar_dir_for_test(&dual_link), dual_managed.path());
    assert!(clef2::is_checkpoint(&dual_link).unwrap());
}

fn encode_png_rgba(img: &RgbaImage) -> Vec<u8> {
    let mut cur = Cursor::new(Vec::new());
    img.write_to(&mut cur, ImageFormat::Png).unwrap();
    cur.into_inner()
}

fn encode_jpeg_with_exif_orientation(img: &RgbImage, orientation: u16) -> Vec<u8> {
    let mut cur = Cursor::new(Vec::new());
    img.write_to(&mut cur, ImageFormat::Jpeg).unwrap();
    let raw = cur.into_inner();
    assert_eq!(&raw[0..2], &[0xFF, 0xD8]);
    // Construct minimal little-endian TIFF EXIF APP1 segment with Orientation tag (0x0112).
    let mut tiff: Vec<u8> = Vec::new();
    tiff.extend_from_slice(b"Exif\0\0");
    tiff.extend_from_slice(b"II"); // little-endian
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
    tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
    tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
    tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
    tiff.extend_from_slice(&1u32.to_le_bytes()); // count = 1
    tiff.extend_from_slice(&orientation.to_le_bytes());
    tiff.extend_from_slice(&0u16.to_le_bytes()); // pad value to 4 bytes
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    let seg_len = (tiff.len() + 2) as u16;
    let mut out = Vec::with_capacity(raw.len() + tiff.len() + 4);
    out.extend_from_slice(&raw[0..2]); // SOI
    out.extend_from_slice(&[0xFF, 0xE1]); // APP1
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(&tiff);
    out.extend_from_slice(&raw[2..]);
    out
}

#[test]
fn clef2_image_pipeline_case_insensitive_corrupt_rgba_white_and_exif() {
    // 1. RGBA PNG compositing over white (255, 255, 255) must match for BOTH
    //    `rotation == 0` AND `rotation == 90`, and case-insensitive data URIs work.
    let mut rgba = RgbaImage::new(4, 2);
    for y in 0..2 {
        for x in 0..4 {
            // Top-left transparent (becomes white), rest solid red (200, 10, 20).
            let px = if x == 0 && y == 0 {
                Rgba([0, 0, 0, 0])
            } else {
                Rgba([200, 10, 20, 255])
            };
            rgba.put_pixel(x, y, px);
        }
    }
    let png = encode_png_rgba(&rgba);
    let b64 = base64_simd::STANDARD.encode_to_string(&png);

    let uri_upper = json!(format!("DATA:IMAGE/PNG;BASE64,{b64}"));
    let img0 = clef2::parse_and_decode_image_for_test(&uri_upper).unwrap();
    assert_eq!(img0.dimensions(), (4, 2));
    assert_eq!(*img0.get_pixel(0, 0), Rgb([255, 255, 255]));
    assert_eq!(*img0.get_pixel(1, 0), Rgb([200, 10, 20]));

    let obj_rot90 = json!({
        "content_type": "IMAGE/PNG",
        "base64": b64,
        "rotation": 90
    });
    let img90 = clef2::parse_and_decode_image_for_test(&obj_rot90).unwrap();
    assert_eq!(img90.dimensions(), (2, 4));
    // Original (0, 0) rotates 90° CW into (h - 1 - 0, 0) = (1, 0), still white!
    assert_eq!(*img90.get_pixel(1, 0), Rgb([255, 255, 255]));
    assert_eq!(*img90.get_pixel(1, 1), Rgb([200, 10, 20]));

    // 2. EXIF orientation 6 (Rotate90) applies consistently for BOTH rotation 0 and 90.
    let mut rect = RgbImage::from_pixel(6, 2, Rgb([10, 20, 30]));
    rect.put_pixel(0, 0, Rgb([240, 240, 240]));
    let exif_jpg = encode_jpeg_with_exif_orientation(&rect, 6);
    let exif_b64 = base64_simd::STANDARD.encode_to_string(&exif_jpg);
    let exif0 = clef2::parse_and_decode_image_for_test(&json!({
        "content_type": "image/jpeg",
        "base64": exif_b64,
    }))
    .unwrap();
    assert_eq!(exif0.dimensions(), (2, 6));
    let exif90 = clef2::parse_and_decode_image_for_test(&json!({
        "content_type": "image/jpeg",
        "base64": exif_b64,
        "rotation": 90
    }))
    .unwrap();
    assert_eq!(exif90.dimensions(), (6, 2));

    // 3. Corrupt PNG (valid signature + IHDR, truncated/garbage IDAT) and
    //    corrupt JPEG must return `Invalid CLEF request:` (HTTP 400), not 500.
    let mut corrupt_png = png.clone();
    if let Some(idat_pos) = corrupt_png.windows(4).position(|w| w == b"IDAT") {
        corrupt_png.truncate(idat_pos + 8);
        corrupt_png.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    }
    let corrupt_png_b64 = base64_simd::STANDARD.encode_to_string(&corrupt_png);
    let err = clef2::parse_and_decode_image_for_test(&json!(format!(
        "data:image/png;base64,{corrupt_png_b64}"
    )))
    .unwrap_err();
    assert!(
        err.reason.contains("Invalid CLEF request:"),
        "expected HTTP 400 invalid error for corrupt PNG, got: {}",
        err.reason
    );

    let corrupt_jpg_b64 = base64_simd::STANDARD.encode_to_string(b"\xff\xd8\xff\xe0garbage");
    let err = clef2::parse_and_decode_image_for_test(&json!({
        "content_type": "image/jpeg",
        "base64": corrupt_jpg_b64
    }))
    .unwrap_err();
    assert!(
        err.reason.contains("Invalid CLEF request:"),
        "expected HTTP 400 invalid error for corrupt JPEG, got: {}",
        err.reason
    );

    // 4. Invalid rotation and MIME mismatch also fail with Invalid CLEF request.
    let err = clef2::parse_and_decode_image_for_test(&json!({
        "content_type": "image/png",
        "base64": b64,
        "rotation": 45
    }))
    .unwrap_err();
    assert!(err.reason.contains("Invalid CLEF request:"));

    let err = clef2::parse_and_decode_image_for_test(&json!({
        "content_type": "image/jpeg",
        "base64": b64
    }))
    .unwrap_err();
    assert!(err.reason.contains("Invalid CLEF request:"));
}
