use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use half::{bf16, f16};
use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use mlx_core::array::DType;
use mlx_core::models::clef::tokenizer as clef_tokenizer;
use mlx_core::models::qwen4_exp::clef as clef2;
use mlx_core::models::qwen4_exp::weights::decode_kquant_cpu_for_test;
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
fn clef2_tiktoken_native_bpe_matches_embedded_gpt2_json_and_handles_specials() {
    let dir = TempDir::new("tok");
    let vocab_size = 296usize;
    let (entries, base) = write_synthetic_tiktoken_dir(dir.path(), vocab_size);

    let tok = clef_tokenizer::load(dir.path(), vocab_size).unwrap();
    assert_eq!(tok.vocab_size(), vocab_size);

    // Build the legacy reference via `embedded_gpt2_tokenizer_json` and verify
    // exact token-ID parity across diverse inputs on a monotone vocabulary.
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

    let samples: Vec<String> = [
        "",
        "hello world!",
        "ababababa helloworld 12345",
        r#"{"a":"你好","emoji":"🚀","n":42}"#,
        "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n<tool_call>",
        "literal <|image_pad|> inside text",
        "don't I'VE We'll it'S   hello   1   !   \n   \r\n  's \t 's  \t's   ",
        "   \u{2003}hello  \u{00A0}\u{00A0}1  \n  \n  ",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let got_batch = tok.encode_batch_sync(&samples, None).unwrap();
    for (sample, got) in samples.iter().zip(&got_batch) {
        let expected = ref_tok
            .encode(sample.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        assert_eq!(got, &expected, "token ID mismatch for sample {sample:?}");
    }

    // Verify added tokens emit their exact configured IDs.
    let im_start_id = (base + 1) as u32;
    let im_end_id = (base + 2) as u32;
    let image_pad_id = (base + 3) as u32;
    let think_id = (base + 4) as u32;
    let think_end_id = (base + 5) as u32;
    let tool_call_id = (base + 6) as u32;
    let control_ids = tok
        .encode_batch_sync(
            &["<|im_start|><|im_end|><think></think><tool_call>".to_owned()],
            None,
        )
        .unwrap();
    assert_eq!(
        control_ids[0],
        vec![im_start_id, im_end_id, think_id, think_end_id, tool_call_id]
    );

    // Verify `encode_literal` neutralizes `<|image_pad|>` (and other added tokens)
    // to ordinary BPE tokens.
    let raw_ids = tok
        .encode_batch_sync(&["say <|image_pad|> now".to_owned()], None)
        .unwrap()
        .remove(0);
    assert!(raw_ids.contains(&image_pad_id));
    let literal_ids = tok.encode_literal("say <|image_pad|> now", None).unwrap();
    assert!(!literal_ids.contains(&image_pad_id));
    assert!(literal_ids.iter().all(|&id| (id as usize) < base));
    assert!(tok.encode_literal("", None).unwrap().is_empty());

    // Error cases: out-of-range added token ID, non-contiguous ranks,
    // duplicate added token content, incomplete vocab.
    let bad = TempDir::new("tok-bad");
    write_synthetic_tiktoken_dir(bad.path(), vocab_size);
    assert!(clef_tokenizer::load(bad.path(), base + 2).is_err());

    // Duplicate added token content must be rejected.
    let dup_cfg = json!({
        "added_tokens_decoder": {
            (base).to_string(): { "content": "<|dup|>", "special": true },
            (base + 1).to_string(): { "content": "<|dup|>", "special": true }
        }
    });
    fs::write(
        bad.path().join("tokenizer_config.json"),
        serde_json::to_vec(&dup_cfg).unwrap(),
    )
    .unwrap();
    assert!(clef_tokenizer::load(bad.path(), vocab_size).is_err());

    // Non-contiguous ranks (gap in base ranks) must be rejected.
    write_synthetic_tiktoken_dir(bad.path(), vocab_size);
    let mut non_contig = String::new();
    for b in 0..=255u8 {
        let rank = if b == 255 { 260usize } else { usize::from(b) };
        let b64 = base64_simd::STANDARD.encode_to_string([b]);
        non_contig.push_str(&format!("{b64} {rank}\n"));
    }
    fs::write(bad.path().join("tiktoken.model"), non_contig).unwrap();
    assert!(clef_tokenizer::load(bad.path(), vocab_size).is_err());

    // Incomplete single-byte vocabulary must be rejected.
    fs::write(bad.path().join("tiktoken.model"), "YQ== 0\n").unwrap();
    let err = clef_tokenizer::load(bad.path(), vocab_size).err().unwrap();
    assert_eq!(err.reason, "Incomplete Clef-2 vocabulary");

    // Truncated rank file (missing 1 rank, or truncated to only the 256 byte
    // ranks) must be rejected because `base_count != min_added_id`.
    write_synthetic_tiktoken_dir(bad.path(), vocab_size);
    let full_ranks = fs::read_to_string(bad.path().join("tiktoken.model")).unwrap();
    let all_lines: Vec<&str> = full_ranks.lines().collect();
    assert_eq!(all_lines.len(), base);

    let truncated_by_one = format!("{}\n", all_lines[..all_lines.len() - 1].join("\n"));
    fs::write(bad.path().join("tiktoken.model"), truncated_by_one).unwrap();
    let err = clef_tokenizer::load(bad.path(), vocab_size).err().unwrap();
    assert_eq!(err.reason, "Incomplete Clef-2 vocabulary");

    let truncated_256 = format!("{}\n", all_lines[..256].join("\n"));
    fs::write(bad.path().join("tiktoken.model"), truncated_256).unwrap();
    let err = clef_tokenizer::load(bad.path(), vocab_size).err().unwrap();
    assert_eq!(err.reason, "Incomplete Clef-2 vocabulary");
}

fn write_custom_tiktoken_dir(dir: &Path, extra_tokens: &[&[u8]], added: &[(&str, usize)]) -> usize {
    let mut lines = String::new();
    for b in 0..=255u8 {
        let b64 = base64_simd::STANDARD.encode_to_string([b]);
        lines.push_str(&format!("{b64} {b}\n"));
    }
    for (idx, bytes) in extra_tokens.iter().enumerate() {
        let rank = 256 + idx;
        let b64 = base64_simd::STANDARD.encode_to_string(bytes);
        lines.push_str(&format!("{b64} {rank}\n"));
    }
    fs::write(dir.join("tiktoken.model"), lines).unwrap();

    let mut decoder = serde_json::Map::new();
    for &(content, id) in added {
        decoder.insert(
            id.to_string(),
            json!({ "content": content, "special": true }),
        );
    }
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({ "added_tokens_decoder": decoder })).unwrap(),
    )
    .unwrap();
    256 + extra_tokens.len()
}

#[test]
fn clef2_tiktoken_merges_higher_rank_constituents_breaks_ties_leftmost_and_matches_longest_added() {
    // 1. Constituent rank > merged pair rank (reproduces the exact real-file
    //    `"anjutkanmanaged"` bug where `rank("utkan") > rank("anjutkan")`).
    let dir = TempDir::new("tok-higher-constituent");
    let extra: &[&[u8]] = &[
        b"an",       // 256
        b"anj",      // 257
        b"ut",       // 258
        b"ka",       // 259
        b"kan",      // 260
        b"anjutkan", // 261 = "anj" (257) + "utkan" (262), constituent 262 > 261!
        b"utkan",    // 262
        b"ma",       // 263
        b"man",      // 264
        b"ag",       // 265
        b"ed",       // 266
        b"aged",     // 267
        b"managed",  // 268
    ];
    let base = write_custom_tiktoken_dir(
        dir.path(),
        extra,
        &[("<|tok|>", 269), ("<|tok|>_extended", 270)],
    );
    let tok = clef_tokenizer::load(dir.path(), base + 8).unwrap();

    // Must merge "anj" + "utkan" -> "anjutkan" (261) instead of leaving [257, 262, 268].
    let got = tok
        .encode_batch_sync(&["anjutkanmanaged".to_owned()], None)
        .unwrap();
    assert_eq!(got[0], vec![261, 268]);

    // Added-token regex must prefer the longest match when one token is a prefix of another.
    let prefix_ids = tok
        .encode_batch_sync(&["<|tok|>_extended<|tok|>".to_owned()], None)
        .unwrap();
    assert_eq!(prefix_ids[0], vec![270, 269]);

    // 2. Leftmost tie-breaking on overlapping same-rank merges.
    let tie_dir = TempDir::new("tok-tiebreak");
    let tie_extra: &[&[u8]] = &[
        b"aa",  // 256
        b"ab",  // 257
        b"ba",  // 258
        b"aab", // 259
        b"baa", // 260
    ];
    let tie_base = write_custom_tiktoken_dir(tie_dir.path(), tie_extra, &[("<|eos|>", 261)]);
    let tie_tok = clef_tokenizer::load(tie_dir.path(), tie_base + 4).unwrap();

    // "aaa": overlapping "aa" at 0..2 and 1..3 share rank 256 -> leftmost 0..2 wins.
    let aaa = tie_tok
        .encode_batch_sync(&["aaa".to_owned()], None)
        .unwrap();
    assert_eq!(aaa[0], vec![256, u32::from(b'a')]);

    // "baaab": overlapping "aa" at 1..3 and 2..4 share rank 256 -> leftmost 1..3 wins,
    // producing ["baa", "ab"] = [260, 257] instead of rightmost ["ba", "aab"] = [258, 259].
    let baaab = tie_tok
        .encode_batch_sync(&["baaab".to_owned()], None)
        .unwrap();
    assert_eq!(baaab[0], vec![260, 257]);
}

#[test]
fn clef2_tiktoken_heap_bpe_matches_linear_bounded_time_and_cancels() {
    // Build a vocabulary exercising monotone merges, non-monotone merges
    // (`rank(constituent) > rank(merged)`), overlapping same-rank ties, and
    // power-of-two repeated-character cascades up to 64 bytes.
    let dir = TempDir::new("tok-heap-bpe");
    let a16 = vec![b'a'; 16];
    let a32 = vec![b'a'; 32];
    let a64 = vec![b'a'; 64];
    let extra: Vec<&[u8]> = vec![
        b"aa",       // 256
        b"aaaa",     // 257
        b"aaaaaaaa", // 258
        &a16,        // 259
        &a32,        // 260
        &a64,        // 261
        b"ab",       // 262
        b"ba",       // 263
        b"aab",      // 264
        b"baa",      // 265
        b"aba",      // 266
        b"bab",      // 267
        b"an",       // 268
        b"anj",      // 269
        b"ut",       // 270
        b"ka",       // 271
        b"kan",      // 272
        b"anjutkan", // 273 = "anj"(269) + "utkan"(274) -> non-monotone!
        b"utkan",    // 274
        b"ma",       // 275
        b"man",      // 276
        b"ag",       // 277
        b"ed",       // 278
        b"aged",     // 279
        b"managed",  // 280
        b"baaab",    // 281 = "baa"(265) + "ab"(262)
        b"abaa",     // 282 = "ab"(262) + "aa"(256), rank > 265
        b"baabaa",   // 283 = "baa"(265) + "baa"(265)
        b"utkanm",   // 284 (competes with non-monotone "anjutkan")
    ];
    let base = write_custom_tiktoken_dir(dir.path(), &extra, &[("<|eos|>", 256 + extra.len())]);
    let tok = clef_tokenizer::load(dir.path(), base + 4).unwrap();
    let ranks = tok.ranks_for_test().expect("tiktoken ranks");

    // 1. Exact bit-for-bit parity between linear and heap BPE across boundary
    //    lengths, non-monotone spans, overlapping ties, and random inputs.
    let mut cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"a".to_vec(),
        b"aa".to_vec(),
        b"aaa".to_vec(),
        b"baaab".to_vec(),
        "a".repeat(63).into_bytes(),
        "a".repeat(64).into_bytes(),
        "a".repeat(65).into_bytes(),
        "a".repeat(66).into_bytes(),
        "a".repeat(137).into_bytes(),
        "anjutkanmanaged".repeat(12).into_bytes(), // 180 bytes, non-monotone
        "baaab".repeat(25).into_bytes(),           // 125 bytes, overlapping ties
        "ababababa".repeat(20).into_bytes(),       // 180 bytes, alternating ties
        "aaabaaabanjutkanmanagedbaaab".repeat(6).into_bytes(),
    ];
    let alphabet = b"abnjutkmgde";
    for seed in 1u64..=32 {
        let len = 65 + ((seed as usize * 37) % 240);
        let raw = deterministic_bytes(len, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let span: Vec<u8> = raw
            .into_iter()
            .map(|b| alphabet[usize::from(b) % alphabet.len()])
            .collect();
        cases.push(span);
    }

    for (idx, piece) in cases.iter().enumerate() {
        let expected = clef_tokenizer::byte_pair_encode_linear_for_test(piece, ranks).unwrap();
        let actual = clef_tokenizer::byte_pair_encode_heap_for_test(piece, ranks, None).unwrap();
        assert_eq!(
            actual,
            expected,
            "heap vs linear BPE mismatch on case #{idx} (len={})",
            piece.len()
        );
        // Also verify full tokenizer dispatch (> 64 bytes routes through heap path).
        if let Ok(s) = std::str::from_utf8(piece)
            && !s.is_empty()
        {
            let via_tok = tok.encode_literal(s, None).unwrap();
            assert_eq!(
                via_tok, expected,
                "encode_literal dispatch mismatch on case #{idx}"
            );
        }
    }

    // 2. Bounded complexity guard: 200,000+ repeated-character single span
    //    must complete well under 1 second with exact leftmost-merged output.
    let huge = "a".repeat(200_003);
    let started = Instant::now();
    let encoded = tok
        .encode_batch_sync(std::slice::from_ref(&huge), None)
        .unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "O(N log N) BPE on 200,003-byte span took too long: {elapsed:?}"
    );
    let mut expected_huge = vec![261u32; 200_003 / 64]; // "a"*64 -> 261
    expected_huge.push(256); // trailing "aa" -> 256
    expected_huge.push(u32::from(b'a')); // final 'a'
    assert_eq!(encoded[0], expected_huge);

    // 3. Cancellation aborts immediately across encode_batch_sync, encode_literal,
    //    empty inputs, and the heap merge queue itself.
    let cancelled = AtomicBool::new(true);
    let err = tok
        .encode_batch_sync(std::slice::from_ref(&huge), Some(&cancelled))
        .unwrap_err();
    assert_eq!(err.reason, "CLEF inference cancelled");

    let err = tok.encode_batch_sync(&[], Some(&cancelled)).unwrap_err();
    assert_eq!(err.reason, "CLEF inference cancelled");

    let err = tok.encode_literal(&huge, Some(&cancelled)).unwrap_err();
    assert_eq!(err.reason, "CLEF inference cancelled");

    let err = tok.encode_literal("", Some(&cancelled)).unwrap_err();
    assert_eq!(err.reason, "CLEF inference cancelled");

    let err =
        clef_tokenizer::byte_pair_encode_heap_for_test(huge.as_bytes(), ranks, Some(&cancelled))
            .unwrap_err();
    assert_eq!(err.reason, "CLEF inference cancelled");
}

#[test]
fn clef2_tiktoken_bounded_streaming_handles_huge_states_and_cancels() {
    use mlx_core::models::clef::encoding::{Request, encode_with_images_budgeted};

    let dir = TempDir::new("tok-bounded-streaming");
    let a16 = vec![b'a'; 16];
    let a32 = vec![b'a'; 32];
    let a64 = vec![b'a'; 64];
    let sp16 = vec![b' '; 16];
    let extra: Vec<&[u8]> = vec![
        b"aa",       // 256
        b"aaaa",     // 257
        b"aaaaaaaa", // 258
        &a16,        // 259
        &a32,        // 260
        &a64,        // 261
        b"  ",       // 262
        b"    ",     // 263
        b"        ", // 264
        &sp16,       // 265
    ];
    let base = write_custom_tiktoken_dir(
        dir.path(),
        &extra,
        &[
            ("<|im_start|>", 256 + extra.len()),
            ("<|im_end|>", 256 + extra.len() + 1),
            ("<think>", 256 + extra.len() + 2),
            ("</think>", 256 + extra.len() + 3),
            ("<|image_pad|>", 256 + extra.len() + 4),
        ],
    );
    let tok = clef_tokenizer::load(dir.path(), base + 8).unwrap();

    // 1. Huge numeric state ("1" * 2_000_000 -> 2M `\p{N}` regex splits) with
    //    `max_length = 256`: must stream lazily without allocating millions of
    //    splits, finish well under 50 ms, and match exact truncated prefix tokens.
    let huge_digits = "1".repeat(2_000_000);
    let t0 = Instant::now();
    let digit_ids = tok
        .encode_text_bounded(&huge_digits, false, Some(256), None)
        .unwrap();
    let digit_elapsed = t0.elapsed();
    assert!(
        digit_elapsed < Duration::from_millis(50),
        "bounded numeric tokenization took too long: {digit_elapsed:?}"
    );
    assert_eq!(digit_ids, vec![u32::from(b'1'); 256]);

    // End-to-end through `encode_with_images_budgeted` with `state_budget = 256`.
    let req_empty: Request = serde_json::from_value(json!({
        "state": "",
        "questions": { "q": { "type": "noul" } }
    }))
    .unwrap();
    let fixed_len = mlx_core::models::clef::encoding::encode(
        &req_empty,
        |frags| tok.encode_batch_sync(frags, None),
        4096,
    )
    .unwrap()
    .input_ids
    .len();
    let max_len = fixed_len + 256;

    let req_digits: Request = serde_json::from_value(json!({
        "state": huge_digits,
        "questions": { "q": { "type": "noul" } }
    }))
    .unwrap();
    let req_digits_short: Request = serde_json::from_value(json!({
        "state": "1".repeat(512),
        "questions": { "q": { "type": "noul" } }
    }))
    .unwrap();
    let t_enc = Instant::now();
    let budgeted_digits = encode_with_images_budgeted(
        &req_digits,
        |frags| tok.encode_batch_sync(frags, None),
        |state, budget| tok.encode_text_bounded(state, false, Some(budget), None),
        max_len,
        &[],
    )
    .unwrap();
    let enc_elapsed = t_enc.elapsed();
    assert!(
        enc_elapsed < Duration::from_millis(50),
        "encode_with_images_budgeted on 2M digits took too long: {enc_elapsed:?}"
    );
    let ref_digits = mlx_core::models::clef::encoding::encode(
        &req_digits_short,
        |frags| tok.encode_batch_sync(frags, None),
        max_len,
    )
    .unwrap();
    assert_eq!(budgeted_digits.input_ids, ref_digits.input_ids);
    assert_eq!(budgeted_digits.input_ids.len(), max_len);

    // 2. Huge single-match run ("a" * 2_000_000) with `state_budget = 256`:
    //    must bound BPE scratch memory, finish well under 50 ms, and match
    //    exact prefix tokens.
    let huge_as = "a".repeat(2_000_000);
    let t1 = Instant::now();
    let a_ids = tok
        .encode_text_bounded(&huge_as, false, Some(256), None)
        .unwrap();
    let a_elapsed = t1.elapsed();
    assert!(
        a_elapsed < Duration::from_millis(50),
        "bounded single-match tokenization took too long: {a_elapsed:?}"
    );
    assert_eq!(a_ids, vec![261u32; 256]); // "a"*64 -> 261

    let req_as: Request = serde_json::from_value(json!({
        "state": huge_as,
        "questions": { "q": { "type": "noul" } }
    }))
    .unwrap();
    let req_as_ref: Request = serde_json::from_value(json!({
        "state": "a".repeat(256 * 64),
        "questions": { "q": { "type": "noul" } }
    }))
    .unwrap();
    let t_enc_a = Instant::now();
    let budgeted_as = encode_with_images_budgeted(
        &req_as,
        |frags| tok.encode_batch_sync(frags, None),
        |state, budget| tok.encode_text_bounded(state, false, Some(budget), None),
        max_len,
        &[],
    )
    .unwrap();
    let enc_a_elapsed = t_enc_a.elapsed();
    assert!(
        enc_a_elapsed < Duration::from_millis(50),
        "encode_with_images_budgeted on 2M 'a's took too long: {enc_a_elapsed:?}"
    );
    let ref_as = mlx_core::models::clef::encoding::encode(
        &req_as_ref,
        |frags| tok.encode_batch_sync(frags, None),
        max_len,
    )
    .unwrap();
    assert_eq!(budgeted_as.input_ids, ref_as.input_ids);
    assert_eq!(budgeted_as.input_ids.len(), max_len);

    // 3. Huge whitespace run (exercises `\s+(?!\S)` lookahead branch).
    let huge_spaces = format!("{}a", " ".repeat(2_000_000));
    let t2 = Instant::now();
    let sp_ids = tok
        .encode_text_bounded(&huge_spaces, false, Some(256), None)
        .unwrap();
    let sp_elapsed = t2.elapsed();
    assert!(
        sp_elapsed < Duration::from_millis(100),
        "bounded whitespace tokenization took too long: {sp_elapsed:?}"
    );
    assert_eq!(sp_ids, vec![265u32; 256]); // " "*16 -> 265

    // 4. Added tokens stop immediately at `max_tokens`, and `literal = true`
    //    neutralizes `<|image_pad|>` while staying bounded.
    let repeated_added = "<|im_start|>".repeat(100_000);
    let added_ids = tok
        .encode_text_bounded(&repeated_added, false, Some(8), None)
        .unwrap();
    assert_eq!(added_ids, vec![base as u32; 8]);
    let pad_literal = tok
        .encode_text_bounded(&"<|image_pad|>".repeat(100_000), true, Some(16), None)
        .unwrap();
    assert_eq!(pad_literal.len(), 16);
    assert!(pad_literal.iter().all(|&id| (id as usize) < base));

    // 5. Cancellation aborts immediately on bounded tokenization (including
    //    `max_tokens = Some(0)` and both literal/added paths).
    let cancelled = AtomicBool::new(true);
    for (literal, limit) in [(false, Some(256)), (true, Some(256)), (false, Some(0))] {
        let err = tok
            .encode_text_bounded(&huge_digits, literal, limit, Some(&cancelled))
            .unwrap_err();
        assert_eq!(err.reason, "CLEF inference cancelled");
    }

    // 6. Custom `pretokenize_regex` in `tokenizer_config.json` exercises the
    //    `fancy_regex` fallback path and respects `max_tokens`.
    let custom_dir = TempDir::new("tok-custom-regex");
    let custom_base = write_custom_tiktoken_dir(custom_dir.path(), &[b"aa"], &[("<|eos|>", 257)]);
    fs::write(
        custom_dir.path().join("tokenizer_config.json"),
        serde_json::to_vec(&json!({
            "added_tokens_decoder": {
                custom_base.to_string(): { "content": "<|eos|>", "special": true }
            },
            "pretokenize_regex": r"[a-z]+|\s+(?!\S)|\S"
        }))
        .unwrap(),
    )
    .unwrap();
    let custom_tok = clef_tokenizer::load(custom_dir.path(), custom_base + 4).unwrap();
    let custom_ids = custom_tok
        .encode_text_bounded(&"aa ".repeat(10_000), false, Some(6), None)
        .unwrap();
    assert_eq!(custom_ids, vec![256, 32, 256, 32, 256, 32]);
}

#[test]
#[ignore = "set MLX_CLEF2_PATH to a Clef-2 directory containing tiktoken.model"]
fn clef2_tiktoken_real_model_parity() {
    let dir = PathBuf::from(std::env::var("MLX_CLEF2_PATH").unwrap());
    let start = Instant::now();
    let tok = clef_tokenizer::load(&dir, 248_320).unwrap();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Clef-2 tiktoken load time: {elapsed_ms:.2} ms");

    let got = tok
        .encode_batch_sync(&["anjutkanmanaged".to_owned()], None)
        .unwrap();
    assert_eq!(got[0], vec![157094, 24468]);

    let ranks = tok.ranks_for_test().expect("real Clef-2 tiktoken ranks");
    for long_piece in [
        "anjutkanmanaged".repeat(12),
        "a".repeat(257),
        "supercalifragilisticexpialidocious".repeat(6),
    ] {
        let lin =
            clef_tokenizer::byte_pair_encode_linear_for_test(long_piece.as_bytes(), ranks).unwrap();
        let heap =
            clef_tokenizer::byte_pair_encode_heap_for_test(long_piece.as_bytes(), ranks, None)
                .unwrap();
        assert_eq!(heap, lin, "real-model heap vs linear mismatch");
    }

    let huge = "a".repeat(200_000);
    let t0 = Instant::now();
    let huge_ids = tok.encode_batch_sync(&[huge], None).unwrap();
    let huge_elapsed = t0.elapsed();
    eprintln!(
        "Real Clef-2 200,000-byte repeated-'a' encode: {:.2} ms ({} tokens)",
        huge_elapsed.as_secs_f64() * 1000.0,
        huge_ids[0].len()
    );
    assert!(huge_elapsed < Duration::from_secs(1));

    // Verify bounded streaming on 4M repeated digits and 4M repeated 'a's
    // matches truncated prefix tokenization and completes in < 50 ms.
    let digits_4m = "1".repeat(4_000_000);
    let t_d = Instant::now();
    let digits_bounded = tok
        .encode_text_bounded(&digits_4m, false, Some(256), None)
        .unwrap();
    let digits_ms = t_d.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Real Clef-2 4M digits bounded(256): {digits_ms:.2} ms");
    assert_eq!(digits_bounded.len(), 256);
    assert_eq!(
        digits_bounded,
        tok.encode_batch_sync(&["1".repeat(256)], None).unwrap()[0]
    );
    assert!(t_d.elapsed() < Duration::from_millis(50));

    let as_4m = "a".repeat(4_000_000);
    let t_a = Instant::now();
    let as_bounded = tok
        .encode_text_bounded(&as_4m, false, Some(256), None)
        .unwrap();
    let as_ms = t_a.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Real Clef-2 4M 'a's bounded(256): {as_ms:.2} ms");
    assert_eq!(as_bounded, huge_ids[0][..256]);
    assert!(t_a.elapsed() < Duration::from_millis(50));

    let spaces_4m = format!("{}x", " ".repeat(4_000_000));
    let t_s = Instant::now();
    let spaces_bounded = tok
        .encode_text_bounded(&spaces_4m, false, Some(256), None)
        .unwrap();
    let spaces_ms = t_s.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Real Clef-2 4M spaces+x bounded(256): {spaces_ms:.2} ms");
    assert_eq!(spaces_bounded.len(), 256);

    // Also test end-to-end `encode_with_images_budgeted` at `max_length = 256`
    // on the real Clef-2 tokenizer.
    let req_4m: mlx_core::models::clef::encoding::Request = serde_json::from_value(json!({
        "state": digits_4m,
        "questions": { "q": { "type": "noul" } }
    }))
    .unwrap();
    let t_req = Instant::now();
    let rec_4m = mlx_core::models::clef::encoding::encode_with_images_budgeted(
        &req_4m,
        |frags| tok.encode_batch_sync(frags, None),
        |state, budget| tok.encode_text_bounded(state, false, Some(budget), None),
        256,
        &[],
    )
    .unwrap();
    let req_ms = t_req.elapsed().as_secs_f64() * 1000.0;
    eprintln!("Real Clef-2 encode_with_images_budgeted(256) on 4M digits: {req_ms:.2} ms");
    assert_eq!(rec_4m.input_ids.len(), 256);
    assert!(t_req.elapsed() < Duration::from_millis(50));

    if let Ok(parity_path) = std::env::var("MLX_CLEF2_PARITY_JSON") {
        let raw = fs::read_to_string(&parity_path).unwrap();
        let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
        let texts: Vec<String> = cases
            .iter()
            .map(|c| c["text"].as_str().unwrap().to_owned())
            .collect();
        let batch = tok.encode_batch_sync(&texts, None).unwrap();
        for (idx, (case, got_added)) in cases.iter().zip(&batch).enumerate() {
            let text = case["text"].as_str().unwrap();
            let exp_added: Vec<u32> = case["with_added"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let exp_literal: Vec<u32> = case["literal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(
                got_added, &exp_added,
                "encode_batch_sync mismatch on case #{idx} ({text:?})"
            );
            let got_literal = tok.encode_literal(text, None).unwrap();
            assert_eq!(
                got_literal, exp_literal,
                "encode_literal mismatch on case #{idx} ({text:?})"
            );
        }
        eprintln!(
            "Verified 100% parity (encode_batch_sync + encode_literal) across {} strings!",
            cases.len()
        );
    }
}

fn write_minimal_gguf_with_arch(path: &Path, arch: &str) {
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes()); // version 3
    b.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV
    push_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes()); // STRING
    push_str(&mut b, arch);
    fs::write(path, b).unwrap();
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
    write_minimal_gguf_with_arch(&shard1, "qwen4exp");
    write_minimal_gguf_with_arch(&shard2, "qwen4exp");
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
    write_minimal_gguf_with_arch(&ext_shard1, "qwen4exp");
    write_minimal_gguf_with_arch(&ext_shard2, "qwen4exp");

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
    write_minimal_gguf_with_arch(&ext_sub_shard1, "qwen4exp");
    write_minimal_gguf_with_arch(&ext_flat_gguf, "qwen4exp");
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

#[cfg(unix)]
fn write_minimal_qwen4_split_gguf(path: &Path, split_no: u32, split_count: u32, tensor_name: &str) {
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes()); // version 3
    b.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    b.extend_from_slice(&4u64.to_le_bytes()); // 4 metadata KV entries
    push_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes()); // STRING
    push_str(&mut b, "qwen4exp");
    for (key, value) in [
        ("split.no", split_no),
        ("split.count", split_count),
        ("split.tensors.count", split_count),
    ] {
        push_str(&mut b, key);
        b.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        b.extend_from_slice(&value.to_le_bytes());
    }
    push_str(&mut b, tensor_name);
    b.extend_from_slice(&2u32.to_le_bytes()); // 2D
    b.extend_from_slice(&4u64.to_le_bytes()); // dim0
    b.extend_from_slice(&1u64.to_le_bytes()); // dim1
    b.extend_from_slice(&0u32.to_le_bytes()); // F32
    b.extend_from_slice(&0u64.to_le_bytes()); // offset 0
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    for _ in 0..4 {
        b.extend_from_slice(&(split_no as f32 + 1.0).to_le_bytes());
    }
    fs::write(path, b).unwrap();
}

#[cfg(unix)]
#[test]
fn clef2_bare_symlink_split_gguf_resolves_to_canonical_and_opens_both_shards() {
    use mlx_core::models::qwen4_exp::weights::Store;
    use std::os::unix::fs::symlink;

    // External complete Clef-2 checkpoint with a 2-shard split GGUF in `UD-Q6_K/`
    // and Clef-2 sidecars in the parent directory.
    let ext = TempDir::new("bare-split-ext");
    let ext_q6 = ext.path().join("UD-Q6_K");
    fs::create_dir_all(&ext_q6).unwrap();
    let ext_shard1 = ext_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let ext_shard2 = ext_q6.join("Clef-2-UD-Q6_K-00002-of-00002.gguf");
    write_minimal_qwen4_split_gguf(&ext_shard1, 0, 2, "part0.weight");
    write_minimal_qwen4_split_gguf(&ext_shard2, 1, 2, "part1.weight");
    fs::write(
        ext.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(ext.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(ext.path().join("joint_head.safetensors"), b"stub").unwrap();

    // 1. Bare symlink to ONLY shard 1 inside an otherwise empty directory.
    let link_dir = TempDir::new("bare-split-link");
    let bare_link = link_dir.path().join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    symlink(&ext_shard1, &bare_link).unwrap();

    assert!(clef2::is_checkpoint(&bare_link).unwrap());
    assert_eq!(
        clef2::sidecar_dir_for_test(&bare_link),
        ext.path().canonicalize().unwrap()
    );
    // Opening the raw bare symlink directly fails because shard 2 is not beside it.
    assert!(Store::open_descriptors(&bare_link).is_err());

    let resolved = clef2::resolve_weight_target_for_test(&bare_link);
    assert_eq!(resolved, ext_shard1.canonicalize().unwrap());
    let store = Store::open_descriptors(&resolved).unwrap();
    assert!(store.tensors.contains_key("part0.weight"));
    assert!(store.tensors.contains_key("part1.weight"));

    // 2. Managed cross-volume Locate layout with BOTH shards linked keeps the logical path.
    let managed = TempDir::new("managed-split");
    let managed_q6 = managed.path().join("UD-Q6_K");
    fs::create_dir_all(&managed_q6).unwrap();
    let managed_shard1 = managed_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let managed_shard2 = managed_q6.join("Clef-2-UD-Q6_K-00002-of-00002.gguf");
    symlink(&ext_shard1, &managed_shard1).unwrap();
    symlink(&ext_shard2, &managed_shard2).unwrap();

    assert_eq!(
        clef2::resolve_weight_target_for_test(&managed_shard1),
        managed_shard1
    );
    let managed_store = Store::open_descriptors(&managed_shard1).unwrap();
    assert!(managed_store.tensors.contains_key("part0.weight"));
    assert!(managed_store.tensors.contains_key("part1.weight"));

    // 3. Managed layout with an `engram/` sidecar dir in logical parent keeps the logical path
    //    even when shard 2 is absent locally.
    let managed_engram = TempDir::new("managed-engram");
    let managed_engram_q6 = managed_engram.path().join("UD-Q6_K");
    fs::create_dir_all(&managed_engram_q6).unwrap();
    fs::create_dir_all(managed_engram.path().join("engram")).unwrap();
    let engram_shard1 = managed_engram_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    symlink(&ext_shard1, &engram_shard1).unwrap();
    assert_eq!(
        clef2::resolve_weight_target_for_test(&engram_shard1),
        engram_shard1
    );

    // 4. Flat external directory with uppercase `.GGUF` sibling shard 2.
    let flat_ext = TempDir::new("bare-split-flat");
    let flat_shard1 = flat_ext.path().join("Clef-2-00001-of-00002.gguf");
    let flat_shard2 = flat_ext.path().join("Clef-2-00002-of-00002.GGUF");
    write_minimal_qwen4_split_gguf(&flat_shard1, 0, 2, "part0.weight");
    write_minimal_qwen4_split_gguf(&flat_shard2, 1, 2, "part1.weight");
    let flat_link_dir = TempDir::new("bare-split-flat-link");
    let flat_link = flat_link_dir.path().join("Clef-2-00001-of-00002.gguf");
    symlink(&flat_shard1, &flat_link).unwrap();

    let flat_resolved = clef2::resolve_weight_target_for_test(&flat_link);
    assert_eq!(flat_resolved, flat_shard1.canonicalize().unwrap());
    let flat_store = Store::open_descriptors(&flat_resolved).unwrap();
    assert!(flat_store.tensors.contains_key("part0.weight"));
    assert!(flat_store.tensors.contains_key("part1.weight"));
}

#[cfg(unix)]
#[test]
fn clef2_renamed_split_gguf_symlink_resolves_canonical_and_opens_both_shards() {
    use mlx_core::models::qwen4_exp::weights::Store;
    use std::os::unix::fs::symlink;

    let ext = TempDir::new("renamed-split-ext");
    let ext_q6 = ext.path().join("UD-Q6_K");
    fs::create_dir_all(&ext_q6).unwrap();
    let ext_shard1 = ext_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    let ext_shard2 = ext_q6.join("Clef-2-UD-Q6_K-00002-of-00002.gguf");
    write_minimal_qwen4_split_gguf(&ext_shard1, 0, 2, "part0.weight");
    write_minimal_qwen4_split_gguf(&ext_shard2, 1, 2, "part1.weight");
    fs::write(
        ext.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    fs::write(ext.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(ext.path().join("joint_head.safetensors"), b"stub").unwrap();

    // 1. Renamed symlink lacking `-00001-of-00002` resolves to canonical shard 1
    //    and opens tensors from BOTH split shards.
    let link_dir = TempDir::new("renamed-split-link");
    let renamed = link_dir.path().join("custom-name.gguf");
    symlink(&ext_shard1, &renamed).unwrap();

    assert!(clef2::is_checkpoint(&renamed).unwrap());
    assert!(Store::open_descriptors(&renamed).is_err());

    let resolved = clef2::resolve_weight_target_for_test(&renamed);
    assert_eq!(resolved, ext_shard1.canonicalize().unwrap());
    let store = Store::open_descriptors(&resolved).unwrap();
    assert!(store.tensors.contains_key("part0.weight"));
    assert!(store.tensors.contains_key("part1.weight"));

    // 2. Even if an `engram/` directory sits beside the renamed symlink, the
    //    renamed stem cannot resolve shards locally so canonical shard 1 wins.
    fs::create_dir_all(link_dir.path().join("engram")).unwrap();
    assert_eq!(
        clef2::resolve_weight_target_for_test(&renamed),
        ext_shard1.canonicalize().unwrap()
    );

    // 3. Renamed symlink pointing to a split shard 1 whose canonical parent
    //    holds an `engram/` sidecar (instead of shard 2) also resolves to canonical.
    let ext_engram = TempDir::new("renamed-split-engram-ext");
    let ext_engram_q6 = ext_engram.path().join("UD-Q6_K");
    fs::create_dir_all(&ext_engram_q6).unwrap();
    fs::create_dir_all(ext_engram.path().join("engram")).unwrap();
    let ext_engram_shard1 = ext_engram_q6.join("Clef-2-UD-Q6_K-00001-of-00002.gguf");
    write_minimal_qwen4_split_gguf(&ext_engram_shard1, 0, 2, "part0.weight");
    let engram_link_dir = TempDir::new("renamed-split-engram-link");
    let renamed_engram = engram_link_dir.path().join("custom-engram.gguf");
    symlink(&ext_engram_shard1, &renamed_engram).unwrap();
    assert_eq!(
        clef2::resolve_weight_target_for_test(&renamed_engram),
        ext_engram_shard1.canonicalize().unwrap()
    );

    // 4. Renamed symlink to a non-split single GGUF preserves its logical path.
    let single_gguf = ext.path().join("Clef-2-Q8_0.gguf");
    write_minimal_gguf_with_arch(&single_gguf, "qwen4exp");
    let single_link = link_dir.path().join("custom-single.gguf");
    symlink(&single_gguf, &single_link).unwrap();
    assert_eq!(
        clef2::resolve_weight_target_for_test(&single_link),
        single_link
    );
}

#[test]
fn clef2_is_checkpoint_does_not_block_legacy_clef1_gguf_near_qwen4_config() {
    // 1. Sibling directory with a Qwen4 config.json (and NO joint_head*):
    //    a legacy CLEF-1 GGUF (`general.architecture = "clef"`) must return
    //    Ok(false) so ClefModel::load falls through to the legacy CLEF-1 loader,
    //    whereas a genuine `qwen4exp` GGUF still errors on missing joint head.
    let dir = TempDir::new("legacy-clef1-near-qwen4");
    fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .unwrap();
    let legacy_sibling = dir.path().join("Clef-1-Q8_0.gguf");
    let qwen4_sibling = dir.path().join("Clef-2-Q8_0.gguf");
    write_minimal_gguf_with_arch(&legacy_sibling, "clef");
    write_minimal_gguf_with_arch(&qwen4_sibling, "qwen4exp");

    assert!(!clef2::is_checkpoint(&legacy_sibling).unwrap());
    let err = clef2::is_checkpoint(&qwen4_sibling).unwrap_err();
    assert_eq!(err.reason, "Clef-2 requires both joint head assets");

    // 2. Subdirectory under a parent holding a Qwen4 config.json (no joint_head*):
    //    legacy CLEF-1 GGUF returns Ok(false), `qwen4exp` GGUF still errors.
    let sub = dir.path().join("sub");
    fs::create_dir_all(&sub).unwrap();
    let legacy_sub = sub.join("Clef-1-Q4_K_M.gguf");
    let qwen4_sub = sub.join("Clef-2-Q6_K.gguf");
    write_minimal_gguf_with_arch(&legacy_sub, "clef");
    write_minimal_gguf_with_arch(&qwen4_sub, "qwen4exp");

    assert!(!clef2::is_checkpoint(&legacy_sub).unwrap());
    let err = clef2::is_checkpoint(&qwen4_sub).unwrap_err();
    assert_eq!(err.reason, "Clef-2 requires both joint head assets");

    // 3. Even when a full Clef-2 checkpoint (config.json + joint_head*) sits in
    //    the same or parent directory, a legacy CLEF-1 GGUF still returns Ok(false)
    //    while the `qwen4exp` GGUF returns Ok(true).
    fs::write(dir.path().join("joint_head_config.json"), "{}").unwrap();
    fs::write(dir.path().join("joint_head.safetensors"), b"stub").unwrap();

    assert!(!clef2::is_checkpoint(&legacy_sibling).unwrap());
    assert!(!clef2::is_checkpoint(&legacy_sub).unwrap());
    assert!(clef2::is_checkpoint(&qwen4_sibling).unwrap());
    assert!(clef2::is_checkpoint(&qwen4_sub).unwrap());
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
