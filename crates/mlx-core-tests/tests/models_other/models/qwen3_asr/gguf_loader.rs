use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mlx_core::models::qwen3_asr::gguf_loader::{
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS, extract_quant_tag, is_gguf_checkpoint, load_gguf_asr,
    repack_q8_0_blocks, resolve_gguf_pair, transpose_oihw_to_ohwi,
};
use mlx_core::models::qwen3_asr::model::AsrQuantization;
use mlx_core::utils::gguf::GgufTensorType;

mod tests {
    use super::*;

    #[test]
    fn q8_0_repack_flips_sign_bit_and_preserves_f16_scale() {
        let mut raw = [0u8; Q8_0_BLOCK_BYTES];
        let scale_bits = half::f16::from_f32(0.125).to_bits();
        raw[0..2].copy_from_slice(&scale_bits.to_le_bytes());
        for i in 0..32usize {
            let signed = (i as i8) - 16; // -16..15
            raw[2 + i] = signed as u8;
        }
        let mut words = [0u32; 8];
        let mut scales = [0u16; 1];
        repack_q8_0_blocks(&raw, &mut words, &mut scales);
        assert_eq!(scales[0], scale_bits);
        for i in 0..32usize {
            let expected_u8 = ((i as i32) - 16 + 128) as u8;
            let got = ((words[i / 4] >> ((i % 4) * 8)) & 0xFF) as u8;
            assert_eq!(got, expected_u8, "lane {i}");
        }
    }

    #[test]
    fn extract_quant_tag_matches_unsloth_naming() {
        assert_eq!(
            extract_quant_tag(Path::new("Qwen3-ASR-1.7B-Q8_0.gguf")).as_deref(),
            Some("q8_0")
        );
        assert_eq!(
            extract_quant_tag(Path::new("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf")).as_deref(),
            Some("q8_0")
        );
        assert_eq!(
            extract_quant_tag(Path::new("mmproj-Qwen3-ASR-1.7B-bf16.gguf")).as_deref(),
            Some("bf16")
        );
    }

    #[test]
    fn transpose_oihw_to_ohwi_places_channels_last() {
        // O=2, I=3, kH=2, kW=2 -> unique values 0..24
        let src: Vec<u16> = (0..24u16).collect();
        let dst = transpose_oihw_to_ohwi(&src, 2, 3, 2, 2);
        for oc in 0..2 {
            for ic in 0..3 {
                for h in 0..2 {
                    for w in 0..2 {
                        let expected = ((oc * 3 + ic) * 2 + h) * 2 + w;
                        let dst_idx = ((oc * 2 + h) * 2 + w) * 3 + ic;
                        assert_eq!(dst[dst_idx] as usize, expected);
                    }
                }
            }
        }
    }

    enum SyntheticKv {
        Uint32(u32),
        Float32(f32),
        Bool(bool),
        String(String),
        ArrayString(Vec<String>),
        ArrayI32(Vec<i32>),
    }

    struct SyntheticTensor {
        name: String,
        /// Row-major (MLX) shape; serialized to GGUF in reversed dimension order.
        mlx_shape: Vec<u64>,
        tensor_type: GgufTensorType,
        data: Vec<u8>,
    }

    fn write_synthetic_gguf(
        path: &Path,
        kvs: &[(&str, SyntheticKv)],
        tensors: &[SyntheticTensor],
    ) -> HashMap<String, usize> {
        const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
        const GGUF_VERSION: u32 = 3;
        const ALIGNMENT: usize = 32;

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let pad_align = |buf: &mut Vec<u8>| {
            let rem = buf.len() % ALIGNMENT;
            if rem != 0 {
                buf.resize(buf.len() + (ALIGNMENT - rem), 0);
            }
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (key, val) in kvs {
            push_str(&mut buf, key);
            match val {
                SyntheticKv::Uint32(v) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SyntheticKv::Float32(v) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SyntheticKv::Bool(v) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                SyntheticKv::String(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, s);
                }
                SyntheticKv::ArrayString(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in items {
                        push_str(&mut buf, item);
                    }
                }
                SyntheticKv::ArrayI32(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in items {
                        buf.extend_from_slice(&item.to_le_bytes());
                    }
                }
            }
        }

        let mut rel_offsets = Vec::with_capacity(tensors.len());
        let mut cursor = 0usize;
        for t in tensors {
            let elems = t.mlx_shape.iter().product::<u64>() as usize;
            let expected_bytes = match t.tensor_type {
                GgufTensorType::F32 => elems * 4,
                GgufTensorType::F16 | GgufTensorType::BF16 => elems * 2,
                GgufTensorType::Q8_0 => {
                    assert!(elems.is_multiple_of(Q8_0_BLOCK_ELEMENTS), "{}", t.name);
                    (elems / Q8_0_BLOCK_ELEMENTS) * Q8_0_BLOCK_BYTES
                }
                other => panic!("unsupported synthetic test tensor type {}", other.name()),
            };
            assert_eq!(t.data.len(), expected_bytes, "size mismatch for {}", t.name);
            rel_offsets.push(cursor);
            cursor += t.data.len();
            let rem = cursor % ALIGNMENT;
            if rem != 0 {
                cursor += ALIGNMENT - rem;
            }
        }

        for (t, &rel_off) in tensors.iter().zip(&rel_offsets) {
            push_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.mlx_shape.len() as u32).to_le_bytes());
            for &dim in t.mlx_shape.iter().rev() {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&(t.tensor_type as u32).to_le_bytes());
            buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        }

        pad_align(&mut buf);
        let data_offset = buf.len();
        let mut abs_offsets = HashMap::with_capacity(tensors.len());
        for (t, &rel_off) in tensors.iter().zip(&rel_offsets) {
            assert_eq!(buf.len(), data_offset + rel_off);
            abs_offsets.insert(t.name.clone(), buf.len());
            buf.extend_from_slice(&t.data);
            pad_align(&mut buf);
        }

        fs::write(path, &buf).unwrap();
        abs_offsets
    }

    fn make_q8_0_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        assert!(cols.is_multiple_of(Q8_0_BLOCK_ELEMENTS));
        let total_blocks = rows * (cols / Q8_0_BLOCK_ELEMENTS);
        let mut out = Vec::with_capacity(total_blocks * Q8_0_BLOCK_BYTES);
        for b in 0..total_blocks {
            let scale = half::f16::from_f32(0.015625 + ((b % 5) as f32) * 0.00390625).to_bits();
            out.extend_from_slice(&scale.to_le_bytes());
            for i in 0..Q8_0_BLOCK_ELEMENTS {
                let q = (((b.wrapping_mul(17).wrapping_add(i).wrapping_add(seed)) % 25) as i8) - 12;
                out.push(q as u8);
            }
        }
        out
    }

    fn make_f32_bytes(len: usize, base: f32, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = base + (((i.wrapping_mul(13).wrapping_add(seed)) % 19) as f32 - 9.0) * 0.005;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_f16_bytes(len: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for i in 0..len {
            let v = (((i.wrapping_mul(11).wrapping_add(seed)) % 21) as f32 - 10.0) * 0.01;
            out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    #[test]
    fn synthetic_q8_0_gguf_pair_loads_from_dir_and_file_and_validates_errors() {
        use mlx_core::models::qwen3_asr::model::{AudioTower, TextDecoder};

        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir =
            std::env::temp_dir().join(format!("mlx-qwen3-asr-gguf-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());

        let decoder_path = dir.join("Qwen3-ASR-Test-Q8_0.gguf");
        let mmproj_path = dir.join("mmproj-Qwen3-ASR-Test-Q8_0.gguf");

        // Tiny decoder config: 1 layer, hidden=128, intermediate=256, heads=2, kv_heads=1, head_dim=64.
        let tokens: Vec<String> = [
            "a",
            "b",
            "ab",
            "h",
            "i",
            "hi",
            "e",
            "l",
            "o",
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            "<asr_text>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        // Mark `<asr_text>` as CONTROL (3) specifically to verify `build_tokenizer`
        // overrides it to `special = false` so `decode_sync(..., true)` preserves it.
        let token_types: Vec<i32> = vec![
            1, 1, 1, 1, 1, 1, 1, 1, 1, // normal BPE pieces (0..9)
            3, 3, 3, 3, 3, 3, // control special tokens (9..15)
            3, // `<asr_text>` as CONTROL (3) -> must be overridden to special=false
        ];
        assert_eq!(tokens.len(), token_types.len());
        let vocab_size = tokens.len();
        let im_start_id = 10u32;
        let im_end_id = 11u32;
        let asr_text_id = 15u32;

        let hidden = 128usize;
        let intermediate = 256usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 64usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let emb_bytes = make_q8_0_bytes(vocab_size, hidden, 1);
        let decoder_kvs: Vec<(&str, SyntheticKv)> = vec![
            (
                "general.architecture",
                SyntheticKv::String("qwen3vl".into()),
            ),
            ("general.type", SyntheticKv::String("model".into())),
            ("qwen3vl.block_count", SyntheticKv::Uint32(1)),
            ("qwen3vl.context_length", SyntheticKv::Uint32(1024)),
            (
                "qwen3vl.embedding_length",
                SyntheticKv::Uint32(hidden as u32),
            ),
            (
                "qwen3vl.feed_forward_length",
                SyntheticKv::Uint32(intermediate as u32),
            ),
            (
                "qwen3vl.attention.head_count",
                SyntheticKv::Uint32(heads as u32),
            ),
            (
                "qwen3vl.attention.head_count_kv",
                SyntheticKv::Uint32(kv_heads as u32),
            ),
            (
                "qwen3vl.attention.key_length",
                SyntheticKv::Uint32(head_dim as u32),
            ),
            ("qwen3vl.rope.freq_base", SyntheticKv::Float32(1_000_000.0)),
            (
                "qwen3vl.attention.layer_norm_rms_epsilon",
                SyntheticKv::Float32(1e-6),
            ),
            ("tokenizer.ggml.model", SyntheticKv::String("gpt2".into())),
            ("tokenizer.ggml.pre", SyntheticKv::String("qwen2".into())),
            ("tokenizer.ggml.tokens", SyntheticKv::ArrayString(tokens)),
            (
                "tokenizer.ggml.token_type",
                SyntheticKv::ArrayI32(token_types),
            ),
            (
                "tokenizer.ggml.merges",
                SyntheticKv::ArrayString(vec!["a b".into(), "h i".into()]),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                SyntheticKv::Uint32(im_end_id),
            ),
        ];
        let decoder_tensors = vec![
            SyntheticTensor {
                name: "token_embd.weight".into(),
                mlx_shape: vec![vocab_size as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: emb_bytes.clone(),
            },
            SyntheticTensor {
                name: "output.weight".into(),
                mlx_shape: vec![vocab_size as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: emb_bytes,
            },
            SyntheticTensor {
                name: "output_norm.weight".into(),
                mlx_shape: vec![hidden as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(hidden, 1.0, 2),
            },
            SyntheticTensor {
                name: "blk.0.attn_norm.weight".into(),
                mlx_shape: vec![hidden as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(hidden, 1.0, 3),
            },
            SyntheticTensor {
                name: "blk.0.ffn_norm.weight".into(),
                mlx_shape: vec![hidden as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(hidden, 1.0, 4),
            },
            SyntheticTensor {
                name: "blk.0.attn_q_norm.weight".into(),
                mlx_shape: vec![head_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(head_dim, 1.0, 5),
            },
            SyntheticTensor {
                name: "blk.0.attn_k_norm.weight".into(),
                mlx_shape: vec![head_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(head_dim, 1.0, 6),
            },
            SyntheticTensor {
                name: "blk.0.attn_q.weight".into(),
                mlx_shape: vec![q_dim as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(q_dim, hidden, 7),
            },
            SyntheticTensor {
                name: "blk.0.attn_k.weight".into(),
                mlx_shape: vec![kv_dim as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(kv_dim, hidden, 8),
            },
            SyntheticTensor {
                name: "blk.0.attn_v.weight".into(),
                mlx_shape: vec![kv_dim as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(kv_dim, hidden, 9),
            },
            SyntheticTensor {
                name: "blk.0.attn_output.weight".into(),
                mlx_shape: vec![hidden as u64, q_dim as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(hidden, q_dim, 10),
            },
            SyntheticTensor {
                name: "blk.0.ffn_gate.weight".into(),
                mlx_shape: vec![intermediate as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(intermediate, hidden, 11),
            },
            SyntheticTensor {
                name: "blk.0.ffn_up.weight".into(),
                mlx_shape: vec![intermediate as u64, hidden as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(intermediate, hidden, 12),
            },
            SyntheticTensor {
                name: "blk.0.ffn_down.weight".into(),
                mlx_shape: vec![hidden as u64, intermediate as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(hidden, intermediate, 13),
            },
        ];
        let decoder_offsets = write_synthetic_gguf(&decoder_path, &decoder_kvs, &decoder_tensors);

        // Tiny audio mmproj: d_model=64, ffn=128, heads=2, blocks=1, num_mel_bins=16,
        // downsample=16, projection_dim=128 (conv_out in_dim = post_cnn_length(16) * 16 = 2 * 16 = 32).
        let d_model = 64usize;
        let ffn_dim = 128usize;
        let audio_heads = 2usize;
        let num_mel_bins = 16usize;
        let downsample = 16usize;
        let proj_dim = hidden; // 128
        let conv_out_in = downsample * 2; // 32

        let mmproj_kvs: Vec<(&str, SyntheticKv)> = vec![
            ("general.architecture", SyntheticKv::String("clip".into())),
            ("general.type", SyntheticKv::String("mmproj".into())),
            ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
            (
                "clip.audio.projector_type",
                SyntheticKv::String("qwen3a".into()),
            ),
            (
                "clip.audio.embedding_length",
                SyntheticKv::Uint32(d_model as u32),
            ),
            (
                "clip.audio.feed_forward_length",
                SyntheticKv::Uint32(ffn_dim as u32),
            ),
            ("clip.audio.block_count", SyntheticKv::Uint32(1)),
            (
                "clip.audio.attention.head_count",
                SyntheticKv::Uint32(audio_heads as u32),
            ),
            (
                "clip.audio.num_mel_bins",
                SyntheticKv::Uint32(num_mel_bins as u32),
            ),
            (
                "clip.audio.projection_dim",
                SyntheticKv::Uint32(proj_dim as u32),
            ),
        ];
        let mmproj_tensors = vec![
            SyntheticTensor {
                name: "a.conv2d.1.weight".into(),
                mlx_shape: vec![downsample as u64, 1, 3, 3],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(downsample * 9, 20),
            },
            SyntheticTensor {
                name: "a.conv2d.1.bias".into(),
                mlx_shape: vec![1, 1, downsample as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(downsample, 0.0, 21),
            },
            SyntheticTensor {
                name: "a.conv2d.2.weight".into(),
                mlx_shape: vec![downsample as u64, downsample as u64, 3, 3],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(downsample * downsample * 9, 22),
            },
            SyntheticTensor {
                name: "a.conv2d.2.bias".into(),
                mlx_shape: vec![1, 1, downsample as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(downsample, 0.0, 23),
            },
            SyntheticTensor {
                name: "a.conv2d.3.weight".into(),
                mlx_shape: vec![downsample as u64, downsample as u64, 3, 3],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(downsample * downsample * 9, 24),
            },
            SyntheticTensor {
                name: "a.conv2d.3.bias".into(),
                mlx_shape: vec![1, 1, downsample as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(downsample, 0.0, 25),
            },
            SyntheticTensor {
                name: "a.conv_out.weight".into(),
                // MLX [d_model=64, conv_out_in=32] -> GGUF dims [32, 64]
                mlx_shape: vec![d_model as u64, conv_out_in as u64],
                tensor_type: GgufTensorType::F16,
                data: make_f16_bytes(d_model * conv_out_in, 26),
            },
            SyntheticTensor {
                name: "a.position_embd.weight".into(),
                mlx_shape: vec![13, d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(13 * d_model, 0.0, 27),
            },
            SyntheticTensor {
                name: "a.blk.0.ln1.weight".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 1.0, 28),
            },
            SyntheticTensor {
                name: "a.blk.0.ln1.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 29),
            },
            SyntheticTensor {
                name: "a.blk.0.ln2.weight".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 1.0, 30),
            },
            SyntheticTensor {
                name: "a.blk.0.ln2.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 31),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_q.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 32),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_q.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 33),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_k.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 34),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_k.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 35),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_v.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 36),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_v.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 37),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_out.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 38),
            },
            SyntheticTensor {
                name: "a.blk.0.attn_out.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 39),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_up.weight".into(),
                mlx_shape: vec![ffn_dim as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(ffn_dim, d_model, 40),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_up.bias".into(),
                mlx_shape: vec![ffn_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(ffn_dim, 0.0, 41),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_down.weight".into(),
                mlx_shape: vec![d_model as u64, ffn_dim as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, ffn_dim, 42),
            },
            SyntheticTensor {
                name: "a.blk.0.ffn_down.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 43),
            },
            SyntheticTensor {
                name: "a.post_ln.weight".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 1.0, 44),
            },
            SyntheticTensor {
                name: "a.post_ln.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 45),
            },
            SyntheticTensor {
                name: "mm.a.mlp.1.weight".into(),
                mlx_shape: vec![d_model as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(d_model, d_model, 46),
            },
            SyntheticTensor {
                name: "mm.a.mlp.1.bias".into(),
                mlx_shape: vec![d_model as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(d_model, 0.0, 47),
            },
            SyntheticTensor {
                name: "mm.a.mlp.2.weight".into(),
                mlx_shape: vec![proj_dim as u64, d_model as u64],
                tensor_type: GgufTensorType::Q8_0,
                data: make_q8_0_bytes(proj_dim, d_model, 48),
            },
            SyntheticTensor {
                name: "mm.a.mlp.2.bias".into(),
                mlx_shape: vec![proj_dim as u64],
                tensor_type: GgufTensorType::F32,
                data: make_f32_bytes(proj_dim, 0.0, 49),
            },
        ];
        write_synthetic_gguf(&mmproj_path, &mmproj_kvs, &mmproj_tensors);

        // 1. Checkpoint detection works for both directory and decoder .gguf file.
        assert!(is_gguf_checkpoint(&dir));
        assert!(is_gguf_checkpoint(&decoder_path));

        // 2. Loading from directory succeeds, validates config & symmetric Q8_0 quantization,
        //    constructs both AudioTower & TextDecoder, and preserves `<asr_text>` on skip-special decode.
        let loaded_dir = load_gguf_asr(&dir).unwrap();
        loaded_dir.config.validate().unwrap();
        let q = loaded_dir
            .text_quantization
            .as_ref()
            .expect("Q8_0 decoder must report symmetric Q8_0 quantization");
        assert_eq!(q.bits, 8);
        assert_eq!(q.group_size, 32);
        assert_eq!(q.mode, "affine");
        assert_eq!(q.symmetric_zero_point, Some(128));
        assert!(q.is_symmetric_q8());
        assert!(
            loaded_dir.params.keys().all(|k| !k.ends_with(".biases")),
            "symmetric Q8_0 GGUF loader must not materialize .biases tensors"
        );
        let _audio_tower =
            AudioTower::from_params(&loaded_dir.params, loaded_dir.config.audio_config.clone())
                .unwrap();
        let (_text_decoder, _) = TextDecoder::from_params(
            &loaded_dir.params,
            loaded_dir.config.text_config.clone(),
            loaded_dir.text_quantization.clone(),
        )
        .unwrap();

        let ids = loaded_dir
            .tokenizer
            .encode_sync("hi<asr_text>ab", Some(false))
            .unwrap();
        assert!(
            ids.contains(&asr_text_id),
            "expected <asr_text> token ID {asr_text_id} in {ids:?}"
        );
        assert_eq!(
            loaded_dir.tokenizer.decode_sync(&ids, true).unwrap(),
            "hi<asr_text>ab",
            "<asr_text> must not be stripped by decode_sync(..., true)"
        );
        // True control tokens (`<|im_start|>`, `<|im_end|>`) remain special and are stripped.
        let mut wrapped = vec![im_start_id];
        wrapped.extend_from_slice(&ids);
        wrapped.push(im_end_id);
        assert_eq!(
            loaded_dir.tokenizer.decode_sync(&wrapped, true).unwrap(),
            "hi<asr_text>ab"
        );

        // 3. Loading directly from the decoder `.gguf` file succeeds and matches directory load.
        let loaded_file = load_gguf_asr(&decoder_path).unwrap();
        loaded_file.config.validate().unwrap();
        assert_eq!(loaded_file.params.len(), loaded_dir.params.len());
        assert_eq!(loaded_file.weight_bytes, loaded_dir.weight_bytes);
        assert_eq!(
            loaded_file.config.audio_config.d_model,
            loaded_dir.config.audio_config.d_model
        );
        assert_eq!(
            loaded_file.config.text_config.hidden_size,
            loaded_dir.config.text_config.hidden_size
        );
        assert_eq!(
            loaded_file.config.text_config.vocab_size,
            loaded_dir.config.text_config.vocab_size
        );
        assert_eq!(
            loaded_file.config.audio_token_id,
            loaded_dir.config.audio_token_id
        );
        assert_eq!(
            loaded_file.config.eos_token_id,
            loaded_dir.config.eos_token_id
        );
        assert_eq!(
            loaded_file.config.pad_token_id,
            loaded_dir.config.pad_token_id
        );
        assert!(
            loaded_file
                .text_quantization
                .as_ref()
                .is_some_and(AsrQuantization::is_symmetric_q8)
        );
        let _audio_tower_file =
            AudioTower::from_params(&loaded_file.params, loaded_file.config.audio_config.clone())
                .unwrap();
        let (_text_decoder_file, _) = TextDecoder::from_params(
            &loaded_file.params,
            loaded_file.config.text_config.clone(),
            loaded_file.text_quantization.clone(),
        )
        .unwrap();

        // 4. Passing the mmproj file directly returns an error cleanly.
        let mmproj_err = load_gguf_asr(&mmproj_path)
            .err()
            .expect("load_gguf_asr must reject passing mmproj directly");
        assert!(
            mmproj_err.reason.contains("mmproj"),
            "unexpected mmproj error: {}",
            mmproj_err.reason
        );

        // 5. Mutating 1 byte of `output.weight` breaks tied-embedding verification cleanly.
        let output_abs_offset = *decoder_offsets.get("output.weight").unwrap();
        let mut decoder_bytes = fs::read(&decoder_path).unwrap();
        decoder_bytes[output_abs_offset + 2] ^= 0x01;
        fs::write(&decoder_path, &decoder_bytes).unwrap();

        for target in [dir.as_path(), decoder_path.as_path()] {
            let untied_err = load_gguf_asr(target)
                .err()
                .expect("untied output.weight must fail load_gguf_asr");
            assert!(
                untied_err.reason.contains("tied word embeddings"),
                "unexpected untied error for {}: {}",
                target.display(),
                untied_err.reason
            );
        }
    }

    #[test]
    fn resolve_gguf_pair_filters_incompatible_mmproj_and_handles_bare_filename() {
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-asr-gguf-select-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());

        // Minimal valid GGUF headers (zero tensors needed for resolve_gguf_pair).
        let decoder_path = dir.join("Qwen3-ASR-1.7B-Q8_0.gguf");
        write_synthetic_gguf(
            &decoder_path,
            &[
                (
                    "general.architecture",
                    SyntheticKv::String("qwen3vl".into()),
                ),
                ("general.type", SyntheticKv::String("model".into())),
                ("qwen3vl.embedding_length", SyntheticKv::Uint32(2048)),
            ],
            &[],
        );

        // Incompatible Q8_0 mmproj (projection_dim=1024 != 2048) AND compatible BF16 mmproj (2048).
        let incompat_q8 = dir.join("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf");
        write_synthetic_gguf(
            &incompat_q8,
            &[
                ("general.architecture", SyntheticKv::String("clip".into())),
                ("general.type", SyntheticKv::String("mmproj".into())),
                ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
                (
                    "clip.audio.projector_type",
                    SyntheticKv::String("qwen3a".into()),
                ),
                ("clip.audio.projection_dim", SyntheticKv::Uint32(1024)),
            ],
            &[],
        );
        let compat_bf16 = dir.join("mmproj-Qwen3-ASR-1.7B-bf16.gguf");
        write_synthetic_gguf(
            &compat_bf16,
            &[
                ("general.architecture", SyntheticKv::String("clip".into())),
                ("general.type", SyntheticKv::String("mmproj".into())),
                ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
                (
                    "clip.audio.projector_type",
                    SyntheticKv::String("qwen3a".into()),
                ),
                ("clip.audio.projection_dim", SyntheticKv::Uint32(2048)),
            ],
            &[],
        );

        // 1. Compatible BF16 projector must beat incompatible Q8_0 projector.
        let (_, _, picked_dir, _) = resolve_gguf_pair(&dir).unwrap();
        assert_eq!(picked_dir, compat_bf16);
        let (_, _, picked_file, _) = resolve_gguf_pair(&decoder_path).unwrap();
        assert_eq!(picked_file, compat_bf16);

        // 2. Bare relative filename in CWD (empty `path.parent()`) must locate companion.
        struct RestoreCwd(PathBuf);
        impl Drop for RestoreCwd {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }
        let prev_cwd = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();
        let _restore = RestoreCwd(prev_cwd);
        let (_, _, picked_bare, _) =
            resolve_gguf_pair(Path::new("Qwen3-ASR-1.7B-Q8_0.gguf")).unwrap();
        assert_eq!(
            picked_bare.file_name(),
            compat_bf16.file_name(),
            "bare GGUF filename must resolve companion mmproj in current directory"
        );
        drop(_restore);

        // 3. Ambiguous compatible projectors with distinct non-matching model identities must error.
        fs::remove_file(&compat_bf16).unwrap();
        for name in ["mmproj-OtherA-Q8_0.gguf", "mmproj-OtherB-Q8_0.gguf"] {
            write_synthetic_gguf(
                &dir.join(name),
                &[
                    ("general.architecture", SyntheticKv::String("clip".into())),
                    ("general.type", SyntheticKv::String("mmproj".into())),
                    ("clip.has_audio_encoder", SyntheticKv::Bool(true)),
                    (
                        "clip.audio.projector_type",
                        SyntheticKv::String("qwen3a".into()),
                    ),
                    ("clip.audio.projection_dim", SyntheticKv::Uint32(2048)),
                ],
                &[],
            );
        }
        let ambig_err = resolve_gguf_pair(&decoder_path)
            .expect_err("ambiguous compatible projectors must fail cleanly");
        assert!(
            ambig_err.reason.contains("Ambiguous"),
            "unexpected ambiguity error: {}",
            ambig_err.reason
        );
    }
}
