use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use half::{bf16, f16};
use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use mlx_core::array::DType;
use mlx_core::models::clef::encoding::{Request, encode, encode_with_images_budgeted};
use mlx_core::models::clef::tokenizer::{
    self as clef_tokenizer, byte_pair_encode_heap_for_test as heap_bpe,
    byte_pair_encode_linear_for_test as lin_bpe,
};
use mlx_core::models::qwen4_exp::clef as clef2;
use mlx_core::models::qwen4_exp::weights::decode_kquant_cpu_for_test as decode_kquant;
use mlx_core::utils::gguf::{GgufMetaValue as MV, GgufTensorType, embedded_gpt2_tokenizer_json};
use mlx_core::utils::gguf_kquant::{get_scale_min_k4, q4k_code, q5k_code, q6k_code};
use serde_json::json;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mlx-clef2-{tag}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn prep(&self, rel: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        p
    }
    fn write(&self, rel: &str, data: impl AsRef<[u8]>) -> PathBuf {
        let p = self.prep(rel);
        fs::write(&p, data).unwrap();
        p
    }
    #[cfg(unix)]
    fn link(&self, rel: &str, target: &Path) -> PathBuf {
        let p = self.prep(rel);
        std::os::unix::fs::symlink(target, &p).unwrap();
        p
    }
}

impl Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn b64(bytes: impl AsRef<[u8]>) -> String {
    base64_simd::STANDARD.encode_to_string(bytes.as_ref())
}

fn deterministic_bytes(len: usize, mut s: u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 33) as u8
        })
        .collect()
}

fn write_tiktoken_fixture(
    dir: &Path,
    extra: impl IntoIterator<Item = impl AsRef<[u8]>>,
    added: &[&str],
    regex: Option<&str>,
) -> (Vec<Vec<u8>>, usize) {
    fs::create_dir_all(dir).unwrap();
    let mut entries: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    entries.extend(extra.into_iter().map(|t| t.as_ref().to_vec()));
    let mut lines = String::new();
    for (r, bytes) in entries.iter().enumerate() {
        lines.push_str(&format!("{} {r}\n", b64(bytes)));
    }
    fs::write(dir.join("tiktoken.model"), lines).unwrap();
    let base = entries.len();
    let mut dec = serde_json::Map::new();
    for (i, &c) in added.iter().enumerate() {
        let entry = json!({"content": c, "special": true});
        dec.insert((base + i).to_string(), entry);
    }
    let mut cfg = json!({"added_tokens_decoder": dec});
    if let Some(re) = regex {
        cfg["pretokenize_regex"] = json!(re);
    }
    let raw = serde_json::to_vec(&cfg).unwrap();
    fs::write(dir.join("tokenizer_config.json"), raw).unwrap();
    (entries, base)
}

fn write_minimal_gguf(path: &Path, arch: &str, split: Option<(u32, u32)>, tensor: Option<&str>) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let ps = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let mut b = b"GGUF\x03\0\0\0".to_vec();
    b.extend_from_slice(&u64::from(tensor.is_some()).to_le_bytes());
    b.extend_from_slice(&(if split.is_some() { 4u64 } else { 1 }).to_le_bytes());
    ps(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    ps(&mut b, arch);
    if let Some((no, n)) = split {
        for (k, v) in [
            ("split.no", no),
            ("split.count", n),
            ("split.tensors.count", n),
        ] {
            ps(&mut b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(name) = tensor {
        ps(&mut b, name);
        b.extend_from_slice(&[2, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        b.extend_from_slice(&[0u8; 12]); // F32 (0) + offset (0)
        b.resize(b.len().next_multiple_of(32), 0);
        let fill = (split.map_or(0, |(n, _)| n) as f32 + 1.0).to_le_bytes();
        b.extend_from_slice(&[fill; 4].concat());
    }
    fs::write(path, b).unwrap();
}

fn write_clef2_sidecars(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
    fs::write(dir.join("joint_head_config.json"), "{}").unwrap();
    fs::write(dir.join("joint_head.safetensors"), b"stub").unwrap();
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
        if ty == GgufTensorType::Q6K {
            let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
            for j in 0..16 {
                let step = d * f32::from(blk[192 + j] as i8);
                for i in 0..16 {
                    let v = step * (q6k_code(blk, j * 16 + i) as f32 - 32.0);
                    out.push(bf16::from_f32(v).to_f32());
                }
            }
        } else {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let min = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            for j in 0..8 {
                let (a, b) = get_scale_min_k4(j, &blk[4..16]);
                let (step, off) = (d * f32::from(a), min * f32::from(b));
                for i in 0..32 {
                    let p = j * 32 + i;
                    let c = if ty == GgufTensorType::Q4K {
                        q4k_code(blk, p)
                    } else {
                        q5k_code(blk, p)
                    };
                    out.push(bf16::from_f32(step * c as f32 - off).to_f32());
                }
            }
        }
    }
    out
}

#[test]
fn weights_cpu_kquant_decode_matches_reference_for_q4k_q5k_q6k() {
    let (rows, width) = (3usize, 512usize);
    let specs = [
        (GgufTensorType::Q4K, 144usize, &[0usize, 2][..]),
        (GgufTensorType::Q5K, 176usize, &[0usize, 2][..]),
        (GgufTensorType::Q6K, 210usize, &[208usize][..]),
    ];
    for (idx, (ty, blk_sz, offs)) in specs.into_iter().enumerate() {
        let mut payload = deterministic_bytes(rows * (width / 256) * blk_sz, 42 + idx as u64);
        for (bi, blk) in payload.chunks_exact_mut(blk_sz).enumerate() {
            for (si, &off) in offs.iter().enumerate() {
                let s = 0.05 * (bi + 1) as f32 * if si == 0 { 1.0 } else { 0.5 };
                blk[off..off + 2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
            }
        }
        let w = decode_kquant(ty, &payload, rows, width).unwrap().unwrap();
        assert_eq!(w.values.dtype().unwrap(), DType::BFloat16);
        assert_eq!(w.values.shape().unwrap().as_ref(), &[3, 512]);
        let got_f32 = w.values.astype(DType::Float32).unwrap();
        let got: Vec<u32> = got_f32
            .to_float32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let ref_v = reference_kquant_bf16(ty, &payload, rows, width);
        let exp: Vec<u32> = ref_v.into_iter().map(f32::to_bits).collect();
        assert_eq!(got, exp, "{ty:?} decode mismatch");
    }
    let none = decode_kquant(GgufTensorType::F16, &[], 0, 256).unwrap();
    assert!(none.is_none());
    assert!(decode_kquant(GgufTensorType::Q4K, &[0u8; 144], 1, 128).is_err());
    assert!(decode_kquant(GgufTensorType::Q6K, &[0u8; 100], 1, 256).is_err());
}

#[test]
fn clef2_tiktoken_bpe_parity_specials_and_validation() {
    // 1. Monotone vocab parity vs `embedded_gpt2_tokenizer_json`, added tokens & `encode_literal`.
    let root = TempDir::new("tok");
    let extra = "he|ll|lo|hel|hell|hello| w|wo|or|rl|ld|wor|world| world|ab|ba|aba|bab|你|好|你好|🚀|{\"|\":";
    let added_s =
        "<|endoftext|> <|im_start|> <|im_end|> <|image_pad|> <think> </think> <tool_call>";
    let added: Vec<&str> = added_s.split(' ').collect();
    let vocab_size = 296usize;
    let (entries, base) = write_tiktoken_fixture(&root, extra.split('|'), &added, None);
    let tok = clef_tokenizer::load(&root, vocab_size).unwrap();
    assert_eq!(tok.vocab_size(), vocab_size);

    let mut next = 256u32;
    let alpha: [char; 256] = std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => b as u8 as char,
        _ => {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    });
    let mut ranks = HashMap::new();
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut pairs = Vec::new();
    for (rank, raw) in entries.iter().enumerate() {
        for i in 1..raw.len() {
            if let (Some(&a), Some(&b)) = (ranks.get(&raw[..i]), ranks.get(&raw[i..])) {
                pairs.push((rank, a, b));
            }
        }
        ranks.insert(raw.as_slice(), rank);
        tokens.push(raw.iter().map(|&b| alpha[b as usize]).collect());
    }
    pairs.sort_unstable();
    let merges = pairs
        .into_iter()
        .map(|(_, a, b)| format!("{} {}", tokens[a], tokens[b]))
        .collect();
    let mut types = vec![1i32; base];
    types.resize(vocab_size, 3);
    for id in base..vocab_size {
        let tok_s = added.get(id - base).map(|&s| s.to_owned());
        tokens.push(tok_s.unwrap_or_else(|| format!("<|reserved_token_{id}|>")));
    }
    let meta = HashMap::from([
        ("tokenizer.ggml.model".into(), MV::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), MV::String("qwen4".into())),
        ("tokenizer.ggml.tokens".into(), MV::ArrayString(tokens)),
        ("tokenizer.ggml.merges".into(), MV::ArrayString(merges)),
        ("tokenizer.ggml.token_type".into(), MV::ArrayI32(types)),
    ]);
    let ref_json = embedded_gpt2_tokenizer_json(&meta).unwrap().unwrap();
    let ref_bytes = serde_json::to_vec(&ref_json).unwrap();
    let ref_tok = tokenizers::Tokenizer::from_bytes(ref_bytes).unwrap();

    let samples = [
        "",
        "hello world!",
        "ababababa helloworld 12345",
        r#"{"a":"你好","emoji":"🚀","n":42}"#,
        "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n<tool_call>",
        "literal <|image_pad|> inside text",
        "don't I'VE We'll it'S   hello   1   !   \n   \r\n  's \t 's  \t's   ",
        "   \u{2003}hello  \u{00A0}\u{00A0}1  \n  \n  ",
    ]
    .map(str::to_owned);
    let batch = tok.encode_batch_sync(&samples, None).unwrap();
    for (s, got) in samples.iter().zip(batch) {
        let exp = ref_tok.encode(s.as_str(), false).unwrap();
        assert_eq!(got, exp.get_ids(), "{s:?}");
    }

    let b = base as u32;
    let enc = |s: &str| tok.encode_batch_sync(&[s.into()], None).unwrap().remove(0);
    let ctrl = enc("<|im_start|><|im_end|><think></think><tool_call>");
    assert_eq!(ctrl, vec![b + 1, b + 2, b + 4, b + 5, b + 6]);
    assert!(enc("say <|image_pad|> now").contains(&(b + 3)));
    let lit = tok.encode_literal("say <|image_pad|> now", None).unwrap();
    assert!(!lit.contains(&(b + 3)) && lit.iter().all(|&id| id < b));
    assert!(tok.encode_literal("", None).unwrap().is_empty());

    // 2. Validation: out-of-range ID, duplicate content, non-contiguous ranks,
    //    incomplete single-byte vocab & truncated rank tables (`base_count != min_added_id`).
    assert!(clef_tokenizer::load(&root, base + 2).is_err());
    let bad = root.join("bad");
    write_tiktoken_fixture(&bad, extra.split('|'), &["<|dup|>", "<|dup|>"], None);
    assert!(clef_tokenizer::load(&bad, vocab_size).is_err());

    write_tiktoken_fixture(&bad, extra.split('|'), &added, None);
    let full = fs::read_to_string(bad.join("tiktoken.model")).unwrap();
    let lines: Vec<&str> = full.lines().collect();
    assert_eq!(lines.len(), base);

    let nc = format!("{}\n{} 260\n", lines[..255].join("\n"), b64([255u8]));
    fs::write(bad.join("tiktoken.model"), nc).unwrap();
    assert!(clef_tokenizer::load(&bad, vocab_size).is_err());

    for raw in [
        "YQ== 0\n".to_owned(),
        format!("{}\n", lines[..base - 1].join("\n")),
        format!("{}\n", lines[..256].join("\n")),
    ] {
        fs::write(bad.join("tiktoken.model"), raw).unwrap();
        let err = clef_tokenizer::load(&bad, vocab_size).err().unwrap();
        assert_eq!(err.reason, "Incomplete Clef-2 vocabulary");
    }
}

#[test]
fn clef2_tiktoken_bpe_edge_cases_heap_streaming_and_cancellation() {
    let dir = TempDir::new("tok-heap-stream");
    // 256..=261: a^(2..64), 262..=265: ' '^(2..16), 266..: ties & non-monotone merges
    let mut extra: Vec<String> = (1..=6).map(|k| "a".repeat(1 << k)).collect();
    extra.extend((1..=4).map(|k| " ".repeat(1 << k)));
    let rest = "ab|ba|aab|baa|aba|bab|an|anj|ut|ka|kan|anjutkan|utkan|ma|man|ag|ed|aged|managed|abaa|baabaa|utkanm";
    extra.extend(rest.split('|').map(str::to_owned));
    let added_s = "<|im_start|> <|im_start|>_ext <|im_end|> <think> </think> <|image_pad|>";
    let added: Vec<&str> = added_s.split(' ').collect();
    let (_, base) = write_tiktoken_fixture(&dir, &extra, &added, None);
    let tok = clef_tokenizer::load(&dir, base + 8).unwrap();
    let ranks = tok.ranks_for_test().expect("tiktoken ranks");
    let enc = |s: &str| tok.encode_batch_sync(&[s.into()], None).unwrap().remove(0);

    // 1. Non-monotone merge (`rank("utkan") = 278 > rank("anjutkan") = 277`),
    //    leftmost tie-breaking ("aaa", "baaab"), and longest added-token matching.
    assert_eq!(enc("anjutkanmanaged"), vec![277, 284]);
    let ext_got = enc("<|im_start|>_ext<|im_start|>");
    assert_eq!(ext_got, vec![base as u32 + 1, base as u32]);
    assert_eq!(enc("aaa"), vec![256, u32::from(b'a')]);
    assert_eq!(enc("baaab"), vec![269, 266]); // leftmost "aa" 1..3 => ["baa", "ab"]

    // 2. O(N log N) heap == linear == `encode_literal` parity on boundaries, ties & random spans.
    let mut cases: Vec<Vec<u8>> = ["", "a", "aa", "aaa", "baaab"].map(Into::into).into();
    cases.extend([63, 64, 65, 66, 137].map(|n| vec![b'a'; n]));
    let reps = [
        ("anjutkanmanaged", 12),
        ("baaab", 25),
        ("ababababa", 20),
        ("aaabaaabanjutkanmanagedbaaab", 6),
    ];
    cases.extend(reps.map(|(s, n)| s.repeat(n).into_bytes()));
    let alpha = b"abnjutkmgde";
    for seed in 1u64..=32 {
        let len = 65 + (seed as usize * 37) % 240;
        let raw = deterministic_bytes(len, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        cases.push(
            raw.into_iter()
                .map(|b| alpha[b as usize % alpha.len()])
                .collect(),
        );
    }
    for (idx, piece) in cases.iter().enumerate() {
        let exp = lin_bpe(piece, ranks).unwrap();
        assert_eq!(heap_bpe(piece, ranks, None).unwrap(), exp, "case #{idx}");
        if let Ok(s) = std::str::from_utf8(piece)
            && !s.is_empty()
        {
            assert_eq!(tok.encode_literal(s, None).unwrap(), exp);
        }
    }

    // 3. Bounded complexity on 200,003-byte span & streaming on 2M-byte states.
    let (huge_digits, huge_as) = ("1".repeat(2_000_000), "a".repeat(2_000_000));
    let huge = &huge_as[..200_003];
    let t0 = Instant::now();
    let got_huge = enc(huge);
    assert!(t0.elapsed() < Duration::from_secs(1));
    let mut exp_huge = vec![261u32; 200_003 / 64];
    exp_huge.extend_from_slice(&[256, u32::from(b'a')]);
    assert_eq!(got_huge, exp_huge);

    let mk_req = |s: &str| -> Request {
        serde_json::from_value(json!({"state": s, "questions": {"q": {"type": "noul"}}})).unwrap()
    };
    let batch = |f: &[String]| tok.encode_batch_sync(f, None);
    let bnd = |s: &str, lim| tok.encode_text_bounded(s, false, Some(lim), None);
    let max_len = encode(&mk_req(""), batch, 4096).unwrap().input_ids.len() + 256;

    for (text, short_ref, exp_tok) in [
        (&huge_digits, "1".repeat(512), u32::from(b'1')),
        (&huge_as, "a".repeat(256 * 64), 261u32),
    ] {
        let t = Instant::now();
        assert_eq!(bnd(text, 256).unwrap(), vec![exp_tok; 256]);
        assert!(t.elapsed() < Duration::from_millis(50));

        let req = mk_req(text);
        let t = Instant::now();
        let got = encode_with_images_budgeted(&req, batch, bnd, max_len, &[]).unwrap();
        assert!(t.elapsed() < Duration::from_millis(50));
        let exp = encode(&mk_req(&short_ref), batch, max_len).unwrap();
        assert!(got.input_ids == exp.input_ids && got.input_ids.len() == max_len);
    }

    let huge_spaces = format!("{}a", " ".repeat(2_000_000));
    let t = Instant::now();
    let sp = bnd(&huge_spaces, 256).unwrap();
    assert!(t.elapsed() < Duration::from_millis(100) && sp == vec![265u32; 256]);
    let rep_added = bnd(&"<|im_start|>".repeat(100_000), 8).unwrap();
    assert_eq!(rep_added, vec![base as u32; 8]);
    let rep_pad = "<|image_pad|>".repeat(100_000);
    let pad_lit = tok
        .encode_text_bounded(&rep_pad, true, Some(16), None)
        .unwrap();
    assert!(pad_lit.len() == 16 && pad_lit.iter().all(|&id| (id as usize) < base));

    // 4. Cancellation aborts immediately across all encode entry points.
    let c = Some(&AtomicBool::new(true));
    let bnd_c = |lit, lim| tok.encode_text_bounded(&huge_digits, lit, lim, c);
    let huge_s = [huge.to_owned()];
    for err in [
        tok.encode_batch_sync(&huge_s, c).unwrap_err(),
        tok.encode_batch_sync(&[], c).unwrap_err(),
        tok.encode_literal(huge, c).unwrap_err(),
        tok.encode_literal("", c).unwrap_err(),
        heap_bpe(huge.as_bytes(), ranks, c).unwrap_err(),
        bnd_c(false, Some(256)).unwrap_err(),
        bnd_c(true, Some(256)).unwrap_err(),
        bnd_c(false, Some(0)).unwrap_err(),
    ] {
        assert_eq!(err.reason, "CLEF inference cancelled");
    }

    // 5. Custom `pretokenize_regex` exercises `fancy_regex` fallback and respects `max_tokens`.
    let cdir = dir.join("custom");
    let (_, cb) = write_tiktoken_fixture(&cdir, ["aa"], &["<|eos|>"], Some(r"[a-z]+|\s+(?!\S)|\S"));
    let ctok = clef_tokenizer::load(&cdir, cb + 4).unwrap();
    let rep_aa = "aa ".repeat(10_000);
    let got = ctok
        .encode_text_bounded(&rep_aa, false, Some(6), None)
        .unwrap();
    assert_eq!(got, vec![256, 32, 256, 32, 256, 32]);
}

#[test]
#[ignore = "set MLX_CLEF2_PATH to a Clef-2 directory containing tiktoken.model"]
fn clef2_tiktoken_real_model_parity() {
    let dir = PathBuf::from(std::env::var("MLX_CLEF2_PATH").unwrap());
    let tok = clef_tokenizer::load(&dir, 248_320).unwrap();
    let enc = |s: String| tok.encode_batch_sync(&[s], None).unwrap().remove(0);
    let enc_256 = |s: &str| tok.encode_text_bounded(s, false, Some(256), None).unwrap();
    assert_eq!(enc("anjutkanmanaged".into()), vec![157094, 24468]);

    let ranks = tok.ranks_for_test().expect("real Clef-2 tiktoken ranks");
    for (s, n) in [
        ("anjutkanmanaged", 12),
        ("a", 257),
        ("supercalifragilisticexpialidocious", 6),
    ] {
        let p = s.repeat(n);
        let (h, l) = (
            heap_bpe(p.as_bytes(), ranks, None).unwrap(),
            lin_bpe(p.as_bytes(), ranks).unwrap(),
        );
        assert_eq!(h, l);
    }

    let t0 = Instant::now();
    let huge_ids = enc("a".repeat(200_000));
    assert!(t0.elapsed() < Duration::from_secs(1));

    let (digits_4m, as_4m) = ("1".repeat(4_000_000), "a".repeat(4_000_000));
    for (huge, exp) in [
        (&digits_4m, enc("1".repeat(256))),
        (&as_4m, huge_ids[..256].to_vec()),
    ] {
        let t = Instant::now();
        let got = enc_256(huge);
        assert!(t.elapsed() < Duration::from_millis(50) && got == exp);
    }
    assert_eq!(enc_256(&format!("{}x", " ".repeat(4_000_000))).len(), 256);

    let req: Request =
        serde_json::from_value(json!({"state": digits_4m, "questions": {"q": {"type": "noul"}}}))
            .unwrap();
    let t = Instant::now();
    let rec = encode_with_images_budgeted(
        &req,
        |f| tok.encode_batch_sync(f, None),
        |s, b| tok.encode_text_bounded(s, false, Some(b), None),
        256,
        &[],
    )
    .unwrap();
    assert!(t.elapsed() < Duration::from_millis(50) && rec.input_ids.len() == 256);

    if let Ok(path) = std::env::var("MLX_CLEF2_PARITY_JSON") {
        #[derive(serde::Deserialize)]
        struct Case {
            text: String,
            with_added: Vec<u32>,
            literal: Vec<u32>,
        }
        let cases: Vec<Case> = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
        let texts: Vec<String> = cases.iter().map(|c| c.text.clone()).collect();
        let batch = tok.encode_batch_sync(&texts, None).unwrap();
        for (c, got) in cases.iter().zip(batch) {
            assert_eq!(got, c.with_added);
            assert_eq!(tok.encode_literal(&c.text, None).unwrap(), c.literal);
        }
    }
}

const SHARD1: &str = "UD-Q6_K/Clef-2-UD-Q6_K-00001-of-00002.gguf";
const SHARD2: &str = "UD-Q6_K/Clef-2-UD-Q6_K-00002-of-00002.gguf";

#[test]
fn clef2_path_discovery_split_gguf_and_is_checkpoint() {
    use clef2::{
        directory_for_test as dir_of, discover_target_for_test as discover,
        gguf_split_part_for_test as split_part, is_checkpoint, sidecar_dir_for_test as sidecar_dir,
    };

    for (p, exp) in [("model.gguf", "."), ("/tmp/a/model.gguf", "/tmp/a")] {
        assert_eq!(dir_of(Path::new(p)), Path::new(exp));
    }
    for (p, exp) in [
        ("Clef-2-UD-Q6_K-00001-of-00002.gguf", Some((1, 2))),
        ("Clef-2-UD-Q6_K-00002-of-00002.gguf", Some((2, 2))),
        ("Clef-2-Q8_0.gguf", None),
        ("Clef-2-00003-of-00002.gguf", None),
    ] {
        assert_eq!(split_part(Path::new(p)), exp);
    }

    let root = TempDir::new("path");

    // 1. Flat split GGUF + mmproj.
    for f in [
        "flat/Clef-2-Q6_K-00001-of-00002.gguf",
        "flat/Clef-2-Q6_K-00002-of-00002.gguf",
        "flat/mmproj-BF16.gguf",
    ] {
        root.write(f, b"stub");
    }
    let disc = discover(&root.join("flat")).unwrap();
    assert_eq!(disc.file_name().unwrap(), "Clef-2-Q6_K-00001-of-00002.gguf");

    // 2. Quant subfolder (`UD-Q6_K/`) + `engram/` + `MMPROJ-F16.gguf` + parent sidecars.
    let qsub = root.join("qsub");
    let (s1, s2) = (qsub.join(SHARD1), qsub.join(SHARD2));
    write_minimal_gguf(&s1, "qwen4exp", None, None);
    write_minimal_gguf(&s2, "qwen4exp", None, None);
    root.write("qsub/engram/engram-Q8_0.gguf_file", b"stub");
    root.write("qsub/MMPROJ-F16.gguf", b"stub");
    write_clef2_sidecars(&qsub);
    assert_eq!(discover(&qsub).unwrap(), s1);
    assert_eq!(sidecar_dir(&s1), qsub);
    assert!(is_checkpoint(&qsub).unwrap() && is_checkpoint(&s1).unwrap());

    // Ambiguous multiple quant subfolders & incomplete split (shard 2 only).
    root.write(
        "qsub/UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00001-of-00002.gguf",
        b"stub",
    );
    let ambig = discover(&qsub).unwrap_err();
    assert!(
        ambig
            .reason
            .contains("Specify the Clef-2 GGUF file explicitly")
    );

    root.write("inc/Clef-2-00002-of-00002.gguf", b"stub");
    root.write("inc/mmproj-BF16.gguf", b"stub");
    let miss = discover(&root.join("inc")).unwrap_err();
    assert!(miss.reason.contains("missing or incomplete"));

    // 3. `is_checkpoint` edge cases & legacy CLEF-1 guard near Qwen4 `config.json`.
    root.write("bad/config.json", b"not json at all");
    assert!(!is_checkpoint(&root.join("bad")).unwrap());

    let guard = root.join("guard");
    root.write("guard/config.json", r#"{"model_type":"qwen4_moe"}"#);
    let [leg_sib, qw_sib, leg_sub, qw_sub] = [
        ("Clef-1-Q8_0.gguf", "clef"),
        ("Clef-2-Q8_0.gguf", "qwen4exp"),
        ("sub/Clef-1-Q4_K_M.gguf", "clef"),
        ("sub/Clef-2-Q6_K.gguf", "qwen4exp"),
    ]
    .map(|(f, a)| {
        let p = guard.join(f);
        write_minimal_gguf(&p, a, None, None);
        p
    });
    assert!(!is_checkpoint(&leg_sib).unwrap() && !is_checkpoint(&leg_sub).unwrap());
    for target in [&guard, &qw_sib, &qw_sub] {
        let err = is_checkpoint(target).unwrap_err();
        assert_eq!(err.reason, "Clef-2 requires both joint head assets");
    }
    write_clef2_sidecars(&guard);
    assert!(!is_checkpoint(&leg_sib).unwrap() && !is_checkpoint(&leg_sub).unwrap());
    assert!(is_checkpoint(&qw_sib).unwrap() && is_checkpoint(&qw_sub).unwrap());

    root.write("guard/clair_head_config.json", "{}");
    let err = is_checkpoint(&guard).unwrap_err();
    assert_eq!(err.reason, "Ambiguous CLEF and Clairic checkpoint");
}

#[cfg(unix)]
#[test]
fn clef2_symlink_sidecar_and_split_gguf_resolution() {
    use clef2::{
        is_checkpoint, resolve_weight_target_for_test as resolve_wt,
        sidecar_dir_for_test as sidecar_dir,
    };
    use mlx_core::models::qwen4_exp::weights::Store;

    let assert_both = |p: &Path| {
        let s = Store::open_descriptors(p).unwrap();
        assert!(s.tensors.contains_key("part0.weight") && s.tensors.contains_key("part1.weight"));
    };
    let check_canon = |link: &Path, expected: &Path| {
        let r = resolve_wt(link);
        assert_eq!(r, expected);
        assert_both(&r);
    };
    let mk_split = |p1: &Path, p2: &Path| {
        write_minimal_gguf(p1, "qwen4exp", Some((0, 2)), Some("part0.weight"));
        write_minimal_gguf(p2, "qwen4exp", Some((1, 2)), Some("part1.weight"));
    };

    let root = TempDir::new("sym");
    let ext = root.join("ext");
    let (ext_s1, ext_s2) = (ext.join(SHARD1), ext.join(SHARD2));
    let ext_flat = ext.join("Clef-2-UD-Q6_K.gguf");
    mk_split(&ext_s1, &ext_s2);
    write_minimal_gguf(&ext_flat, "qwen4exp", None, None);
    write_clef2_sidecars(&ext);
    let (ext_canon, ext_s1_canon) = (ext.canonicalize().unwrap(), ext_s1.canonicalize().unwrap());

    // 1. Cross-volume managed layout (external has shards only; managed logical parent has sidecars).
    let (eo_s1, eo_s2) = (root.join("eo").join(SHARD1), root.join("eo").join(SHARD2));
    mk_split(&eo_s1, &eo_s2);
    let m_s1 = root.link(&format!("managed/{SHARD1}"), &eo_s1);
    root.link(&format!("managed/{SHARD2}"), &eo_s2);
    write_clef2_sidecars(&root.join("managed"));
    assert_eq!(sidecar_dir(&m_s1), root.join("managed"));
    assert!(is_checkpoint(&m_s1).unwrap() && !is_checkpoint(&eo_s1).unwrap());

    // 2. Bare symlinks to complete external folder (quant-subfolder split + flat single).
    let bare_s1 = root.link("bare/Clef-2-UD-Q6_K-00001-of-00002.gguf", &ext_s1);
    let bare_flat = root.link("bare/Clef-2-UD-Q6_K.gguf", &ext_flat);
    for link in [&bare_s1, &bare_flat] {
        assert!(sidecar_dir(link) == ext_canon && is_checkpoint(link).unwrap());
    }
    assert!(Store::open_descriptors(&bare_s1).is_err());
    check_canon(&bare_s1, &ext_s1_canon);

    // 3. Dual sidecars + both shards linked: logical parent wins for sidecars AND weights.
    let d_s1 = root.link(&format!("dual/{SHARD1}"), &ext_s1);
    root.link(&format!("dual/{SHARD2}"), &ext_s2);
    write_clef2_sidecars(&root.join("dual"));
    assert_eq!(sidecar_dir(&d_s1), root.join("dual"));
    assert!(is_checkpoint(&d_s1).unwrap());
    check_canon(&d_s1, &d_s1);

    // 4. Managed layout with `engram/` in logical parent keeps logical path without shard 2.
    fs::create_dir_all(root.join("m_eng/engram")).unwrap();
    let me_s1 = root.link(&format!("m_eng/{SHARD1}"), &ext_s1);
    assert_eq!(resolve_wt(&me_s1), me_s1);

    // 5. Flat external dir with uppercase `.GGUF` sibling shard 2 resolves to canonical.
    let fl_s1 = root.join("flat_ext/Clef-2-00001-of-00002.gguf");
    mk_split(&fl_s1, &root.join("flat_ext/Clef-2-00002-of-00002.GGUF"));
    let fl_link = root.link("bare/Clef-2-00001-of-00002.gguf", &fl_s1);
    check_canon(&fl_link, &fl_s1.canonicalize().unwrap());

    // 6. Renamed symlinks: split shard resolves to canonical (even with local or canonical-only
    //    `engram/`), while non-split single GGUF preserves its logical path.
    let renamed = root.link("rdir/custom-name.gguf", &ext_s1);
    assert!(is_checkpoint(&renamed).unwrap() && Store::open_descriptors(&renamed).is_err());
    check_canon(&renamed, &ext_s1_canon);

    fs::create_dir_all(root.join("rdir/engram")).unwrap();
    assert_eq!(resolve_wt(&renamed), ext_s1_canon);

    fs::create_dir_all(root.join("ext_eng/engram")).unwrap();
    let ext_eng_s1 = root.join("ext_eng").join(SHARD1);
    write_minimal_gguf(&ext_eng_s1, "qwen4exp", Some((0, 2)), Some("part0.weight"));
    let r_eng = root.link("rdir/custom-engram.gguf", &ext_eng_s1);
    assert_eq!(resolve_wt(&r_eng), ext_eng_s1.canonicalize().unwrap());

    let single_link = root.link("rdir/custom-single.gguf", &ext_flat);
    assert_eq!(resolve_wt(&single_link), single_link);
}

fn encode_jpeg_with_exif_orientation(img: &RgbImage, orientation: u16) -> Vec<u8> {
    let mut cur = Cursor::new(Vec::new());
    img.write_to(&mut cur, ImageFormat::Jpeg).unwrap();
    let raw = cur.into_inner();
    assert_eq!(&raw[0..2], &[0xFF, 0xD8]);
    let [lo, hi] = orientation.to_le_bytes();
    let tiff: [u8; 32] = [
        b'E', b'x', b'i', b'f', 0, 0, b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0,
        0, 0, lo, hi, 0, 0, 0, 0, 0, 0,
    ];
    let mut out = Vec::with_capacity(raw.len() + tiff.len() + 4);
    out.extend_from_slice(&raw[0..2]);
    out.extend_from_slice(&[0xFF, 0xE1, 0, (tiff.len() + 2) as u8]);
    out.extend_from_slice(&tiff);
    out.extend_from_slice(&raw[2..]);
    out
}

#[test]
fn clef2_image_pipeline_case_insensitive_corrupt_rgba_white_and_exif() {
    let decode = |v: serde_json::Value| clef2::parse_and_decode_image_for_test(&v);

    // 1. RGBA PNG compositing over white for rotation 0 (uppercase data URI) and rotation 90.
    let mut rgba = RgbaImage::from_pixel(4, 2, Rgba([200, 10, 20, 255]));
    rgba.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
    let mut cur = Cursor::new(Vec::new());
    rgba.write_to(&mut cur, ImageFormat::Png).unwrap();
    let png = cur.into_inner();
    let png_b64 = b64(&png);

    let (white, red) = (Rgb([255, 255, 255]), Rgb([200, 10, 20]));
    let img0 = decode(json!(format!("DATA:IMAGE/PNG;BASE64,{png_b64}"))).unwrap();
    assert_eq!(img0.dimensions(), (4, 2));
    assert_eq!((*img0.get_pixel(0, 0), *img0.get_pixel(1, 0)), (white, red));

    let req90 = json!({"content_type": "IMAGE/PNG", "base64": png_b64, "rotation": 90});
    let img90 = decode(req90).unwrap();
    assert_eq!(img90.dimensions(), (2, 4));
    assert_eq!(
        (*img90.get_pixel(1, 0), *img90.get_pixel(1, 1)),
        (white, red)
    );

    // 2. EXIF orientation 6 (Rotate90) applies consistently for rotation 0 and 90.
    let mut rect = RgbImage::from_pixel(6, 2, Rgb([10, 20, 30]));
    rect.put_pixel(0, 0, Rgb([240, 240, 240]));
    let exif = b64(encode_jpeg_with_exif_orientation(&rect, 6));
    for (req, exp) in [
        (
            json!({"content_type": "image/jpeg", "base64": exif}),
            (2, 6),
        ),
        (
            json!({"content_type": "image/jpeg", "base64": exif, "rotation": 90}),
            (6, 2),
        ),
    ] {
        assert_eq!(decode(req).unwrap().dimensions(), exp);
    }

    // 3. Corrupt PNG/JPEG, invalid rotation, and MIME mismatch return HTTP 400 (`Invalid CLEF request:`).
    let mut corrupt_png = png.clone();
    if let Some(pos) = corrupt_png.windows(4).position(|w| w == b"IDAT") {
        corrupt_png.truncate(pos + 8);
        corrupt_png.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    }
    for bad in [
        json!(format!("data:image/png;base64,{}", b64(&corrupt_png))),
        json!({"content_type": "image/jpeg", "base64": b64(b"\xff\xd8\xff\xe0garbage")}),
        json!({"content_type": "image/png", "base64": png_b64, "rotation": 45}),
        json!({"content_type": "image/jpeg", "base64": png_b64}),
    ] {
        let err = decode(bad).unwrap_err();
        assert!(
            err.reason.contains("Invalid CLEF request:"),
            "{}",
            err.reason
        );
    }
}

#[test]
fn clef2_parallel_decode_image_misses_order_errors_and_cancel() {
    let make_png_value = |w: u32, h: u32, px: [u8; 3], rot: u16| -> serde_json::Value {
        let img = RgbImage::from_pixel(w, h, Rgb(px));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        json!({
            "content_type": "image/png",
            "base64": b64(cur.into_inner()),
            "rotation": rot,
        })
    };

    let values = vec![
        make_png_value(4, 2, [10, 20, 30], 0),
        make_png_value(6, 2, [40, 50, 60], 90),
        make_png_value(8, 4, [70, 80, 90], 180),
        make_png_value(2, 6, [100, 110, 120], 270),
        make_png_value(5, 3, [130, 140, 150], 0),
        make_png_value(7, 5, [160, 170, 180], 90),
    ];
    let expected: Vec<RgbImage> = values
        .iter()
        .map(|v| clef2::parse_and_decode_image_for_test(v).unwrap())
        .collect();

    // Multi-image parallel decode matches single-image decode in exact input order.
    let cancelled = AtomicBool::new(false);
    let got = clef2::decode_image_misses_for_test(&values, &cancelled).unwrap();
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(g.dimensions(), e.dimensions(), "image {i} dimensions");
        assert_eq!(g.as_raw(), e.as_raw(), "image {i} pixels");
    }

    // Corrupt PNG payload inside a multi-image batch surfaces Invalid CLEF request (HTTP 400).
    let mut cur = Cursor::new(Vec::new());
    RgbImage::from_pixel(4, 4, Rgb([1, 2, 3]))
        .write_to(&mut cur, ImageFormat::Png)
        .unwrap();
    let mut corrupt_png = cur.into_inner();
    if let Some(pos) = corrupt_png.windows(4).position(|w| w == b"IDAT") {
        corrupt_png.truncate(pos + 8);
        corrupt_png.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    }
    let mut with_corrupt = values.clone();
    with_corrupt[2] = json!(format!("data:image/png;base64,{}", b64(&corrupt_png)));
    let err = clef2::decode_image_misses_for_test(&with_corrupt, &cancelled).unwrap_err();
    assert!(
        err.reason.contains("Invalid CLEF request:"),
        "expected Invalid CLEF request, got: {}",
        err.reason
    );

    // Pre-cancelled batch aborts cleanly before decoding.
    let pre_cancelled = AtomicBool::new(true);
    let cancel_err = clef2::decode_image_misses_for_test(&values, &pre_cancelled).unwrap_err();
    assert!(
        !cancel_err.reason.contains("Invalid CLEF request:"),
        "cancellation must not masquerade as HTTP 400: {}",
        cancel_err.reason
    );
}

#[test]
fn clef2_plan_decode_workers_bounds_concurrency_by_dims_and_headroom() {
    use clef2::plan_clef2_decode_workers;

    let one_mp = [(1024, 1024); 4];
    let four_mp = [(2048, 2048); 4];
    let sixteen_mp = [(4000, 4000); 4];

    // 1 MP (16 MiB scratch/worker) with ample or unbounded headroom: full 4-way parallel.
    assert_eq!(plan_clef2_decode_workers(&one_mp, 8, Some(4 << 30)), 4);
    assert_eq!(plan_clef2_decode_workers(&one_mp, 8, None), 4);

    // 4 MP (64 MiB scratch/worker) with ample or unbounded headroom: 128 MiB cap -> 2-way.
    assert_eq!(plan_clef2_decode_workers(&four_mp, 8, Some(4 << 30)), 2);
    assert_eq!(plan_clef2_decode_workers(&four_mp, 8, None), 2);

    // 16 MP (256 MB scratch/worker) even with ample headroom: sequential to avoid spike.
    assert_eq!(plan_clef2_decode_workers(&sixteen_mp, 8, Some(4 << 30)), 1);
    assert_eq!(plan_clef2_decode_workers(&sixteen_mp, 8, None), 1);

    // 1 MP under moderate (64 MiB -> 32 MiB budget) and tight (20 MiB -> 10 MiB budget) headroom.
    assert_eq!(plan_clef2_decode_workers(&one_mp, 8, Some(64 << 20)), 2);
    assert_eq!(plan_clef2_decode_workers(&one_mp, 8, Some(20 << 20)), 1);

    // Mixed batch with one 16 MP image: max scratch dominates -> sequential.
    let mixed = [(1024, 1024), (1024, 1024), (4000, 4000), (1024, 1024)];
    assert_eq!(plan_clef2_decode_workers(&mixed, 8, Some(4 << 30)), 1);

    // Degenerate inputs and 8-worker upper cap.
    assert_eq!(plan_clef2_decode_workers(&[], 8, None), 1);
    assert_eq!(plan_clef2_decode_workers(&[(1024, 1024)], 8, None), 1);
    assert_eq!(plan_clef2_decode_workers(&one_mp, 1, None), 1);
    assert_eq!(plan_clef2_decode_workers(&one_mp, 0, None), 1);
    assert_eq!(
        plan_clef2_decode_workers(&[(0, 1024), (1024, 0)], 8, None),
        1
    );
    assert_eq!(plan_clef2_decode_workers(&[(256, 256); 16], 16, None), 8);
}
