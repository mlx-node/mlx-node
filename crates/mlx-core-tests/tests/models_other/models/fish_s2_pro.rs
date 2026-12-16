use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::fish_s2_pro::{
    codec::{FishDacCodec, FishDacConfig},
    config::{FishAudioDecoderConfig, FishS2ProConfig, FishTextConfig},
    model::{
        DualARTransformer, FishS2ProModel, FishS2ProOptions, RAS_HIGH_TEMP, RAS_HIGH_TOP_P,
        RAS_WIN_SIZE, sample_fish_logits, sample_fish_logits_pure_mlx, sample_semantic_with_ras,
        sample_semantic_with_ras_gpu, sample_semantic_with_ras_gpu_pure_mlx,
    },
    prompt::{
        Conversation, FishTokenizer, ReferenceVoiceSlice, group_turns_into_batches,
        split_text_by_speaker,
    },
    weights::{CodecWeights, LmWeights, QuantConfig},
};
use mlx_core::nn::{Activations, Linear, RMSNorm, RoPE};
use mlx_core::utils::safetensors::save_safetensors;
use rand::{SeedableRng, rngs::StdRng};
use tokenizers::Tokenizer;

fn det_tensor(shape: &[i64], seed: u64, scale: f32) -> MxArray {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32);
        vals.push((u * 2.0 - 1.0) * scale);
    }
    MxArray::from_float32(&vals, shape).unwrap()
}

fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
    let av = a.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
    let bv = b.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
    assert_eq!(
        av.len(),
        bv.len(),
        "length mismatch: {} vs {}",
        av.len(),
        bv.len()
    );
    av.iter()
        .zip(bv.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn build_synthetic_tokenizer() -> FishTokenizer {
    let base_words = [
        "<unk>",
        "system",
        "user",
        "assistant",
        "\n",
        "convert",
        "the",
        "provided",
        "text",
        "to",
        "speech",
        "reference",
        "following:",
        "Text:",
        "Speech:",
        "Style",
        "instruction:",
        "Hello",
        "world",
        "[laugh]",
        "warm",
        "<|speaker:0|>",
        "hi",
    ];
    let mut vocab = serde_json::Map::new();
    for (idx, w) in base_words.iter().enumerate() {
        vocab.insert((*w).to_string(), serde_json::json!(idx));
    }
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|text|>",
        "<|voice|>",
        "<|interleave|>",
    ];
    let mut added_tokens = Vec::new();
    for (i, s) in specials.iter().enumerate() {
        let id = base_words.len() + i;
        added_tokens.push(serde_json::json!({
            "id": id,
            "content": s,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let tok = Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    FishTokenizer::from_tokenizer(tok).unwrap()
}

#[test]
fn test_fish_s2_pro_config_validation() {
    let cfg = FishS2ProConfig::default();
    cfg.validate().unwrap();
    assert_eq!(cfg.sample_rate, 44100);
    assert_eq!(cfg.text_config.n_layer, 36);
    assert_eq!(cfg.audio_decoder_config.n_layer, 4);
    assert_eq!(cfg.audio_decoder_config.num_codebooks, 10);

    // Reject unknown model_type
    let mut bad = cfg.clone();
    bad.model_type = "unknown_model".to_string();
    assert!(bad.validate().is_err());

    // Reject semantic span != audio_decoder_config.vocab_size
    let mut bad = cfg.clone();
    bad.semantic_end_token_id = bad.semantic_start_token_id + 100;
    assert!(bad.validate().is_err());

    // Reject eos overlapping semantic range
    let mut bad = cfg.clone();
    bad.eos_token_id = bad.semantic_start_token_id + 5;
    assert!(bad.validate().is_err());

    // Reject n_head not divisible by n_local_heads
    let mut bad = cfg.clone();
    bad.text_config.n_local_heads = 5;
    assert!(bad.validate().is_err());

    // Reject unsupported format version
    let mut bad = cfg.clone();
    bad.mlx_node_tts_format = Some(2);
    assert!(bad.validate().is_err());
}

#[test]
fn test_fish_s2_pro_prompt_encoding() {
    let tok = build_synthetic_tokenizer();
    let im_start = tok.im_start_id();
    let im_end = tok.im_end_id();
    let voice = tok.voice_id();
    assert_eq!(tok.encode_control("<|im_start|>").unwrap(), vec![im_start]);
    assert_eq!(tok.encode_control("<|im_end|>").unwrap(), vec![im_end]);
    assert_eq!(tok.encode_control("<|voice|>").unwrap(), vec![voice]);

    // Prompt with reference audio (3 codebooks, 2 frames) + style instruction + inline [laugh] tag.
    let ref_codes = vec![
        10, 20, // cb0 (semantic)
        3, 4, // cb1
        7, 8, // cb2
    ];
    let refs = [ReferenceVoiceSlice {
        transcript: "hi",
        codes: &ref_codes,
        num_codebooks: 3,
        num_frames: 2,
    }];
    let mut conv = Conversation::build_base(&refs, Some("warm")).unwrap();
    conv.push_user_text("Hello [laugh] <|im_end|> world");
    conv.push_assistant_voice_open();

    let sem_start = 1000;
    let encoded = conv.encode_for_inference(&tok, sem_start, 3).unwrap();
    let row0 = encoded.row(0).unwrap();
    let row1 = encoded.row(1).unwrap();
    let row2 = encoded.row(2).unwrap();
    let row3 = encoded.row(3).unwrap();

    // Starts with <|im_start|>, ends with <|voice|>
    assert_eq!(row0[0], im_start);
    assert_eq!(*row0.last().unwrap(), voice);

    // Exactly 2 <|im_end|> tokens (system close + user close); the injected <|im_end|>
    // inside user text was neutralized!
    let im_end_count = row0.iter().filter(|&&t| t == im_end).count();
    assert_eq!(im_end_count, 2);

    // Verify exact VQ code placement at the 2 semantic positions
    let sem_positions: Vec<usize> = row0
        .iter()
        .enumerate()
        .filter_map(|(idx, &t)| (t >= sem_start).then_some(idx))
        .collect();
    assert_eq!(sem_positions.len(), 2);
    let (p0, p1) = (sem_positions[0], sem_positions[1]);
    assert_eq!(p1, p0 + 1);
    assert_eq!(row0[p0], sem_start + 10);
    assert_eq!(row0[p1], sem_start + 20);
    assert_eq!((row1[p0], row2[p0], row3[p0]), (10, 3, 7));
    assert_eq!((row1[p1], row2[p1], row3[p1]), (20, 4, 8));

    // All non-VQ positions have 0 in rows 1..=3
    for t in 0..encoded.seq_len {
        if t != p0 && t != p1 {
            assert_eq!((row1[t], row2[t], row3[t]), (0, 0, 0));
        }
    }

    // Hand-written speaker turn scanner (no regex)
    assert!(split_text_by_speaker("Plain text without speaker tags").is_empty());
    let turns = split_text_by_speaker("<|speaker:0|> Hello there. <|speaker:1|> General Kenobi!");
    assert_eq!(
        turns,
        vec![
            "<|speaker:0|> Hello there.".to_string(),
            "<|speaker:1|> General Kenobi!".to_string(),
        ]
    );
    let batches = group_turns_into_batches(&turns, 1, 200);
    assert_eq!(batches.len(), 2);

    // If real s2-pro tokenizer is present on disk, verify real special token IDs too.
    let real_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(".cache/models/s2-pro");
    if real_dir.join("tokenizer.json").is_file() {
        let real_tok = FishTokenizer::load(&real_dir).unwrap();
        assert_eq!(real_tok.im_start_id(), 151644);
        assert_eq!(real_tok.im_end_id(), 151645);
        assert_eq!(real_tok.voice_id(), 151673);
        let open = real_tok
            .encode_control("<|im_start|>assistant\n<|voice|>")
            .unwrap();
        assert_eq!(open[0], 151644);
        assert_eq!(*open.last().unwrap(), 151673);
    }
}

struct DacBuilder {
    map: HashMap<String, MxArray>,
    seed: u64,
}

impl DacBuilder {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            seed: 100,
        }
    }

    fn next_seed(&mut self) -> u64 {
        self.seed += 1;
        self.seed
    }

    fn add_wn_conv1d(&mut self, prefix: &str, out_c: i64, in_c: i64, k: i64, wrapped: bool) {
        let s_g = self.next_seed();
        let s_v = self.next_seed();
        let s_b = self.next_seed();
        let g = det_tensor(&[out_c, 1, 1], s_g, 0.08)
            .abs()
            .unwrap()
            .add_scalar(0.05)
            .unwrap();
        let v = det_tensor(&[out_c, in_c, k], s_v, 0.25);
        let b = det_tensor(&[out_c], s_b, 0.02);
        if wrapped {
            self.map.insert(
                format!("{prefix}.conv.parametrizations.weight.original0"),
                g,
            );
            self.map.insert(
                format!("{prefix}.conv.parametrizations.weight.original1"),
                v,
            );
            self.map.insert(format!("{prefix}.conv.bias"), b);
        } else {
            self.map.insert(format!("{prefix}.weight_g"), g);
            self.map.insert(format!("{prefix}.weight_v"), v);
            self.map.insert(format!("{prefix}.bias"), b);
        }
    }

    fn add_wn_transconv1d(&mut self, prefix: &str, in_c: i64, out_c: i64, k: i64) {
        let s_g = self.next_seed();
        let s_v = self.next_seed();
        let s_b = self.next_seed();
        let g = det_tensor(&[in_c, 1, 1], s_g, 0.08)
            .abs()
            .unwrap()
            .add_scalar(0.05)
            .unwrap();
        let v = det_tensor(&[in_c, out_c, k], s_v, 0.25);
        let b = det_tensor(&[out_c], s_b, 0.02);
        self.map.insert(
            format!("{prefix}.conv.parametrizations.weight.original0"),
            g,
        );
        self.map.insert(
            format!("{prefix}.conv.parametrizations.weight.original1"),
            v,
        );
        self.map.insert(format!("{prefix}.conv.bias"), b);
    }

    fn add_snake(&mut self, prefix: &str, dim: i64) {
        let s = self.next_seed();
        let alpha = det_tensor(&[1, dim, 1], s, 0.3)
            .abs()
            .unwrap()
            .add_scalar(0.5)
            .unwrap();
        self.map.insert(format!("{prefix}.alpha"), alpha);
    }

    fn add_transformer(
        &mut self,
        prefix: &str,
        n_layer: usize,
        dim: i64,
        n_head: usize,
        head_dim: i64,
        inter: i64,
    ) {
        let q_size = (n_head as i64) * head_dim;
        self.map.insert(
            format!("{prefix}.causal_mask"),
            MxArray::from_bool(&[false; 16], &[4, 4]).unwrap(),
        );
        self.map.insert(
            format!("{prefix}.freqs_cis"),
            MxArray::zeros(&[4, head_dim / 2, 2], Some(DType::Float32)).unwrap(),
        );
        for l in 0..n_layer {
            let lp = format!("{prefix}.layers.{l}");
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.attention.wqkv.weight"),
                det_tensor(&[3 * q_size, dim], s, 0.15),
            );
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.attention.wo.weight"),
                det_tensor(&[dim, q_size], s, 0.15),
            );
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.feed_forward.w1.weight"),
                det_tensor(&[inter, dim], s, 0.15),
            );
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.feed_forward.w2.weight"),
                det_tensor(&[dim, inter], s, 0.15),
            );
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.feed_forward.w3.weight"),
                det_tensor(&[inter, dim], s, 0.15),
            );
            self.map.insert(
                format!("{lp}.attention_norm.weight"),
                MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
            );
            self.map.insert(
                format!("{lp}.ffn_norm.weight"),
                MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
            );
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.attention_layer_scale.gamma"),
                det_tensor(&[dim], s, 0.1),
            );
            let s = self.next_seed();
            self.map.insert(
                format!("{lp}.ffn_layer_scale.gamma"),
                det_tensor(&[dim], s, 0.1),
            );
        }
        self.map.insert(
            format!("{prefix}.norm.weight"),
            MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
        );
    }

    fn add_convnext(&mut self, prefix: &str, dim: i64) {
        let s = self.next_seed();
        self.map.insert(
            format!("{prefix}.dwconv.conv.weight"),
            det_tensor(&[dim, 1, 7], s, 0.2),
        );
        let s = self.next_seed();
        self.map.insert(
            format!("{prefix}.dwconv.conv.bias"),
            det_tensor(&[dim], s, 0.05),
        );
        self.map.insert(
            format!("{prefix}.norm.weight"),
            MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
        );
        self.map.insert(
            format!("{prefix}.norm.bias"),
            MxArray::zeros(&[dim], Some(DType::Float32)).unwrap(),
        );
        let s = self.next_seed();
        self.map.insert(
            format!("{prefix}.pwconv1.weight"),
            det_tensor(&[dim * 4, dim], s, 0.15),
        );
        let s = self.next_seed();
        self.map.insert(
            format!("{prefix}.pwconv1.bias"),
            det_tensor(&[dim * 4], s, 0.05),
        );
        let s = self.next_seed();
        self.map.insert(
            format!("{prefix}.pwconv2.weight"),
            det_tensor(&[dim, dim * 4], s, 0.15),
        );
        let s = self.next_seed();
        self.map.insert(
            format!("{prefix}.pwconv2.bias"),
            det_tensor(&[dim], s, 0.05),
        );
        let s = self.next_seed();
        self.map
            .insert(format!("{prefix}.gamma"), det_tensor(&[dim], s, 0.1));
    }
}

fn build_synthetic_dac_weights(cfg: &FishDacConfig) -> HashMap<String, MxArray> {
    let mut b = DacBuilder::new();

    // Encoder
    b.add_wn_conv1d("encoder.block.0", cfg.encoder_dim, 1, 7, true);
    let mut d = cfg.encoder_dim;
    for (idx, (&stride, &nt)) in cfg
        .encoder_rates
        .iter()
        .zip(cfg.encoder_transformer_layers.iter())
        .enumerate()
    {
        let in_d = d;
        d *= 2;
        let bp = format!("encoder.block.{}", idx + 1);
        for r in 0..3 {
            let rp = format!("{bp}.block.{r}");
            b.add_snake(&format!("{rp}.block.0"), in_d);
            b.add_wn_conv1d(&format!("{rp}.block.1"), in_d, in_d, 7, true);
            b.add_snake(&format!("{rp}.block.2"), in_d);
            b.add_wn_conv1d(&format!("{rp}.block.3"), in_d, in_d, 1, true);
        }
        b.add_snake(&format!("{bp}.block.3"), in_d);
        b.add_wn_conv1d(&format!("{bp}.block.4"), d, in_d, 2 * stride, true);
        if nt > 0 {
            let hd = if d >= 64 && d % 64 == 0 {
                64
            } else {
                (d / 2).max(2)
            };
            b.add_transformer(
                &format!("{bp}.block.5"),
                nt,
                d,
                (d / hd) as usize,
                hd,
                d * 3,
            );
        }
    }
    let enc_s_idx = cfg.encoder_rates.len() + 1;
    let enc_c_idx = cfg.encoder_rates.len() + 2;
    b.add_snake(&format!("encoder.block.{enc_s_idx}"), d);
    b.add_wn_conv1d(
        &format!("encoder.block.{enc_c_idx}"),
        cfg.latent_dim,
        d,
        3,
        true,
    );

    // Quantizer
    b.add_wn_conv1d(
        "quantizer.semantic_quantizer.quantizers.0.in_proj",
        cfg.codebook_dim,
        cfg.latent_dim,
        1,
        false,
    );
    b.add_wn_conv1d(
        "quantizer.semantic_quantizer.quantizers.0.out_proj",
        cfg.latent_dim,
        cfg.codebook_dim,
        1,
        false,
    );
    let s = b.next_seed();
    b.map.insert(
        "quantizer.semantic_quantizer.quantizers.0.codebook.weight".to_string(),
        det_tensor(
            &[cfg.semantic_codebook_size as i64, cfg.codebook_dim],
            s,
            0.5,
        ),
    );
    for i in 0..cfg.n_residual_codebooks {
        let qp = format!("quantizer.quantizer.quantizers.{i}");
        b.add_wn_conv1d(
            &format!("{qp}.in_proj"),
            cfg.codebook_dim,
            cfg.latent_dim,
            1,
            false,
        );
        b.add_wn_conv1d(
            &format!("{qp}.out_proj"),
            cfg.latent_dim,
            cfg.codebook_dim,
            1,
            false,
        );
        let s = b.next_seed();
        b.map.insert(
            format!("{qp}.codebook.weight"),
            det_tensor(
                &[cfg.residual_codebook_size as i64, cfg.codebook_dim],
                s,
                0.5,
            ),
        );
    }
    for (idx, &f) in cfg.downsample_factor.iter().enumerate() {
        let s = b.next_seed();
        b.map.insert(
            format!("quantizer.downsample.{idx}.0.conv.weight"),
            det_tensor(&[cfg.latent_dim, cfg.latent_dim, f], s, 0.15),
        );
        let s = b.next_seed();
        b.map.insert(
            format!("quantizer.downsample.{idx}.0.conv.bias"),
            det_tensor(&[cfg.latent_dim], s, 0.05),
        );
        b.add_convnext(&format!("quantizer.downsample.{idx}.1"), cfg.latent_dim);
    }
    for (idx, &f) in cfg.downsample_factor.iter().rev().enumerate() {
        let s = b.next_seed();
        b.map.insert(
            format!("quantizer.upsample.{idx}.0.conv.weight"),
            det_tensor(&[cfg.latent_dim, cfg.latent_dim, f], s, 0.15),
        );
        let s = b.next_seed();
        b.map.insert(
            format!("quantizer.upsample.{idx}.0.conv.bias"),
            det_tensor(&[cfg.latent_dim], s, 0.05),
        );
        b.add_convnext(&format!("quantizer.upsample.{idx}.1"), cfg.latent_dim);
    }
    b.add_transformer(
        "quantizer.pre_module",
        cfg.pre_post_n_layer,
        cfg.latent_dim,
        cfg.pre_post_n_head,
        cfg.pre_post_head_dim,
        cfg.pre_post_intermediate,
    );
    b.add_transformer(
        "quantizer.post_module",
        cfg.pre_post_n_layer,
        cfg.latent_dim,
        cfg.pre_post_n_head,
        cfg.pre_post_head_dim,
        cfg.pre_post_intermediate,
    );

    // Decoder
    b.add_wn_conv1d("decoder.model.0", cfg.decoder_dim, cfg.latent_dim, 7, true);
    let mut dec_in = cfg.decoder_dim;
    for (idx, &stride) in cfg.decoder_rates.iter().enumerate() {
        let dec_out = dec_in / 2;
        let dp = format!("decoder.model.{}", idx + 1);
        b.add_snake(&format!("{dp}.block.0"), dec_in);
        b.add_wn_transconv1d(&format!("{dp}.block.1"), dec_in, dec_out, 2 * stride);
        for r in 0..3 {
            let rp = format!("{dp}.block.{}", r + 2);
            b.add_snake(&format!("{rp}.block.0"), dec_out);
            b.add_wn_conv1d(&format!("{rp}.block.1"), dec_out, dec_out, 7, true);
            b.add_snake(&format!("{rp}.block.2"), dec_out);
            b.add_wn_conv1d(&format!("{rp}.block.3"), dec_out, dec_out, 1, true);
        }
        dec_in = dec_out;
    }
    let dec_s_idx = cfg.decoder_rates.len() + 1;
    let dec_c_idx = cfg.decoder_rates.len() + 2;
    b.add_snake(&format!("decoder.model.{dec_s_idx}"), dec_in);
    b.add_wn_conv1d(&format!("decoder.model.{dec_c_idx}"), 1, dec_in, 7, true);

    b.map
}

#[test]
fn test_fish_s2_pro_dac_streaming_matches_batch_and_encode() {
    let cfg = FishDacConfig {
        sample_rate: 44100,
        encoder_dim: 8,
        encoder_rates: vec![2, 2],
        encoder_transformer_layers: vec![0, 1],
        encoder_transformer_window: 4,
        latent_dim: 32,
        decoder_dim: 32,
        decoder_rates: vec![2, 2],
        n_residual_codebooks: 2,
        semantic_codebook_size: 16,
        residual_codebook_size: 8,
        codebook_dim: 4,
        downsample_factor: vec![2],
        pre_post_n_layer: 2,
        pre_post_n_head: 4,
        pre_post_head_dim: 8,
        pre_post_intermediate: 64,
        pre_post_window: 4,
        transformer_rope_base: 10_000.0,
        transformer_norm_eps: 1e-5,
    };
    assert_eq!(cfg.hop_length(), 4);
    assert_eq!(cfg.frame_length(), 8);
    assert_eq!(cfg.num_codebooks(), 3);

    let raw = build_synthetic_dac_weights(&cfg);
    let weights = CodecWeights::from_raw(raw, false).unwrap();
    let codec = FishDacCodec::load(&weights, cfg.clone()).unwrap();

    // 12 frames (> pre_post_window=4 to verify sliding-window KV eviction parity!)
    let n_frames = 12usize;
    let mut code_data = Vec::with_capacity(3 * n_frames);
    for t in 0..n_frames {
        code_data.push(((t * 5 + 1) % 16) as i32);
    }
    for t in 0..n_frames {
        code_data.push(((t * 3 + 2) % 8) as i32);
    }
    for t in 0..n_frames {
        code_data.push(((t * 7 + 4) % 8) as i32);
    }
    let codes = MxArray::from_int32(&code_data, &[1, 3, n_frames as i64]).unwrap();

    let batch_audio = codec.decode(&codes).unwrap();
    assert_eq!(
        batch_audio.shape().unwrap().as_ref(),
        &[1, (n_frames * cfg.frame_length()) as i64]
    );

    // Streaming in uneven chunks exercising T=1, T>1, pre-window, and post-window!
    let chunk_sizes = [1usize, 2, 1, 3, 4, 1];
    assert_eq!(chunk_sizes.iter().sum::<usize>(), n_frames);
    let mut state = codec.new_decode_state();
    let mut streamed_chunks = Vec::new();
    let mut cursor = 0i64;
    for &sz in &chunk_sizes {
        let sub = codes.slice_axis(2, cursor, cursor + sz as i64).unwrap();
        let chunk_audio = codec.streaming_step(&sub, &mut state).unwrap();
        assert_eq!(
            chunk_audio.shape().unwrap().as_ref(),
            &[1, (sz * cfg.frame_length()) as i64]
        );
        streamed_chunks.push(chunk_audio);
        cursor += sz as i64;
    }
    let refs: Vec<&MxArray> = streamed_chunks.iter().collect();
    let streamed_audio = MxArray::concatenate_many(refs, Some(1)).unwrap();

    let diff_default = max_abs_diff(&batch_audio, &streamed_audio);
    eprintln!("[dac parity] default mode max_abs_diff = {diff_default:.8}");

    // Also verify exact IEEE-F32 parity (disabling NAX TF32 GEMM on Apple10+/M5
    // across BOTH graph construction and evaluation).
    mlx_core::array::set_thread_tf32(Some(false));
    let batch_audio_f32 = codec.decode(&codes).unwrap();
    let mut state_f32 = codec.new_decode_state();
    let mut streamed_f32_chunks = Vec::new();
    let mut cursor_f32 = 0i64;
    for &sz in &chunk_sizes {
        let sub = codes
            .slice_axis(2, cursor_f32, cursor_f32 + sz as i64)
            .unwrap();
        streamed_f32_chunks.push(codec.streaming_step(&sub, &mut state_f32).unwrap());
        cursor_f32 += sz as i64;
    }
    let refs_f32: Vec<&MxArray> = streamed_f32_chunks.iter().collect();
    let streamed_audio_f32 = MxArray::concatenate_many(refs_f32, Some(1)).unwrap();

    let av = batch_audio_f32.to_float32_vec().unwrap();
    let bv = streamed_audio_f32.to_float32_vec().unwrap();
    mlx_core::array::set_thread_tf32(None);

    // Ensure waveform did not saturate tanh across the 12 frames so parity is genuine
    let unsaturated = av.iter().filter(|&&x| x.abs() < 0.95).count();
    assert!(
        unsaturated > av.len() / 2,
        "synthetic DAC waveform saturated too much ({unsaturated}/{})",
        av.len()
    );
    let diff = av
        .iter()
        .zip(bv.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[dac parity] unsaturated={unsaturated}/{}, default_diff={diff_default:.8}, ieee_f32_diff={diff:.8}",
        av.len()
    );
    assert!(
        diff < 1e-4,
        "streaming_step diverged from batch decode in IEEE-F32: max_abs_diff = {diff}"
    );
    assert!(
        diff_default < 1e-3,
        "streaming_step diverged from batch decode in default mode: max_abs_diff = {diff_default}"
    );

    // Encode -> decode shape and value checks
    let encoded = codec.encode(&batch_audio).unwrap();
    assert_eq!(encoded.shape().unwrap().as_ref(), &[1, 3, n_frames as i64]);
    let enc_vals = encoded.to_int32().unwrap().to_vec();
    for &c in &enc_vals[..n_frames] {
        assert!((0..16).contains(&c), "semantic code {c} out of range");
    }
    for &c in &enc_vals[n_frames..] {
        assert!((0..8).contains(&c), "residual code {c} out of range");
    }
    let recon = codec.decode(&encoded).unwrap();
    let recon_vals = recon.to_float32_vec().unwrap();
    assert_eq!(recon_vals.len(), n_frames * cfg.frame_length());
    assert!(
        recon_vals
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
}

fn build_synthetic_dual_ar_weights(
    cfg: &FishS2ProConfig,
    use_mlx_keys: bool,
) -> HashMap<String, MxArray> {
    let tc = &cfg.text_config;
    let ac = &cfg.audio_decoder_config;
    let mut map = HashMap::new();
    let mut seed = 500u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    let slow_p = if use_mlx_keys {
        "model"
    } else {
        "text_model.model"
    };
    let fast_p = if use_mlx_keys {
        "model.fast_"
    } else {
        "audio_decoder."
    };
    let cb_key = if use_mlx_keys {
        "model.codebook_embeddings.weight"
    } else {
        "audio_decoder.codebook_embeddings.weight"
    };

    map.insert(
        format!("{slow_p}.embeddings.weight"),
        det_tensor(&[tc.vocab_size as i64, tc.dim], next_seed(), 0.2),
    );
    map.insert(
        cb_key.to_string(),
        det_tensor(
            &[(ac.vocab_size * ac.num_codebooks) as i64, tc.dim],
            next_seed(),
            0.2,
        ),
    );
    let slow_qkv = ((tc.n_head + 2 * tc.n_local_heads) as i64) * tc.head_dim;
    let slow_o_in = (tc.n_head as i64) * tc.head_dim;
    for l in 0..tc.n_layer {
        let lp = format!("{slow_p}.layers.{l}");
        map.insert(
            format!("{lp}.attention.wqkv.weight"),
            det_tensor(&[slow_qkv, tc.dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.attention.wo.weight"),
            det_tensor(&[tc.dim, slow_o_in], next_seed(), 0.15),
        );
        if tc.attention_qk_norm {
            map.insert(
                format!("{lp}.attention.q_norm.weight"),
                MxArray::ones(&[tc.head_dim], Some(DType::Float32)).unwrap(),
            );
            map.insert(
                format!("{lp}.attention.k_norm.weight"),
                MxArray::ones(&[tc.head_dim], Some(DType::Float32)).unwrap(),
            );
        }
        map.insert(
            format!("{lp}.attention_norm.weight"),
            MxArray::ones(&[tc.dim], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            format!("{lp}.feed_forward.w1.weight"),
            det_tensor(&[tc.intermediate_size, tc.dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.feed_forward.w2.weight"),
            det_tensor(&[tc.dim, tc.intermediate_size], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.feed_forward.w3.weight"),
            det_tensor(&[tc.intermediate_size, tc.dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.ffn_norm.weight"),
            MxArray::ones(&[tc.dim], Some(DType::Float32)).unwrap(),
        );
    }
    map.insert(
        format!("{slow_p}.norm.weight"),
        MxArray::ones(&[tc.dim], Some(DType::Float32)).unwrap(),
    );

    map.insert(
        format!("{fast_p}embeddings.weight"),
        det_tensor(&[ac.vocab_size as i64, ac.dim], next_seed(), 0.2),
    );
    let fast_qkv = ((ac.n_head + 2 * ac.n_local_heads) as i64) * ac.head_dim;
    let fast_o_in = (ac.n_head as i64) * ac.head_dim;
    for l in 0..ac.n_layer {
        let lp = format!("{fast_p}layers.{l}");
        map.insert(
            format!("{lp}.attention.wqkv.weight"),
            det_tensor(&[fast_qkv, ac.dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.attention.wo.weight"),
            det_tensor(&[ac.dim, fast_o_in], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.attention_norm.weight"),
            MxArray::ones(&[ac.dim], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            format!("{lp}.feed_forward.w1.weight"),
            det_tensor(&[ac.intermediate_size, ac.dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.feed_forward.w2.weight"),
            det_tensor(&[ac.dim, ac.intermediate_size], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.feed_forward.w3.weight"),
            det_tensor(&[ac.intermediate_size, ac.dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{lp}.ffn_norm.weight"),
            MxArray::ones(&[ac.dim], Some(DType::Float32)).unwrap(),
        );
    }
    map.insert(
        format!("{fast_p}norm.weight"),
        MxArray::ones(&[ac.dim], Some(DType::Float32)).unwrap(),
    );
    map.insert(
        format!("{fast_p}output.weight"),
        det_tensor(&[ac.vocab_size as i64, ac.dim], next_seed(), 0.15),
    );

    map
}

#[test]
fn test_fish_s2_pro_dual_ar_embed_kv_parity_fast_ar_and_ras() {
    let cfg = FishS2ProConfig {
        model_type: "fish_qwen3_omni".to_string(),
        pad_token_id: 0,
        eos_token_id: 2,
        audio_pad_token_id: 3,
        semantic_start_token_id: 32,
        semantic_end_token_id: 47,
        sample_rate: 44100,
        mlx_node_tts_format: None,
        text_config: FishTextConfig {
            vocab_size: 64,
            n_layer: 2,
            n_head: 4,
            dim: 32,
            intermediate_size: 64,
            n_local_heads: 2,
            head_dim: 8,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 128,
            tie_word_embeddings: true,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: true,
        },
        audio_decoder_config: FishAudioDecoderConfig {
            vocab_size: 16,
            n_layer: 2,
            n_head: 4,
            dim: 32,
            intermediate_size: 64,
            n_local_heads: 2,
            head_dim: 8,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 8,
            text_dim: 32,
            num_codebooks: 4,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: false,
        },
        quantization: None,
    };
    cfg.validate().unwrap();

    // Verify BOTH raw HF keys and MLX-sanitized keys load identically!
    let raw_hf = build_synthetic_dual_ar_weights(&cfg, false);
    let raw_mlx = build_synthetic_dual_ar_weights(&cfg, true);
    let w_hf = LmWeights::from_raw(raw_hf, QuantConfig::default()).unwrap();
    let w_mlx = LmWeights::from_raw(raw_mlx, QuantConfig::default()).unwrap();
    let model = DualARTransformer::load(&w_hf, cfg.clone()).unwrap();
    let model_mlx = DualARTransformer::load(&w_mlx, cfg.clone()).unwrap();

    // 1. Verify _embed scaling: non-semantic vs semantic positions
    // Sequence of 6 tokens: [text=5, text=9, sem=35(code=3), sem=40(code=8), text=2, sem=33(code=1)]
    let seq_data: Vec<i32> = vec![
        5, 9, 35, 40, 2, 33, // row 0: text/semantic ids
        9, 9, 3, 8, 9, 1, // cb 0 (non-zero at text pos to ensure mask zeros them!)
        4, 4, 2, 5, 4, 7, // cb 1
        6, 6, 1, 9, 6, 3, // cb 2
        8, 8, 0, 11, 8, 12, // cb 3
    ];
    let inp = MxArray::from_int32(&seq_data, &[1, 5, 6]).unwrap();

    let emb = model.embed(&inp).unwrap();
    let emb_mlx = model_mlx.embed(&inp).unwrap();
    assert!(max_abs_diff(&emb, &emb_mlx) < 1e-6);

    // Manually check position 0 (non-semantic) and position 2 (semantic)
    let text_w = w_hf.get("embeddings.weight").unwrap();
    let cb_w = w_hf.get("codebook_embeddings.weight").unwrap();
    let expected_p0 = text_w
        .slice_axis(0, 5, 6)
        .unwrap()
        .reshape(&[1, 1, 32])
        .unwrap();
    let actual_p0 = emb.slice_axis(1, 0, 1).unwrap();
    assert!(max_abs_diff(&expected_p0, &actual_p0) < 1e-5);

    let mut expected_p2 = text_w.slice_axis(0, 35, 36).unwrap();
    for (cb_idx, code) in [3i64, 2, 1, 0].iter().enumerate() {
        let row = (cb_idx as i64) * 16 + *code;
        expected_p2 = expected_p2
            .add(&cb_w.slice_axis(0, row, row + 1).unwrap())
            .unwrap();
    }
    let expected_p2 = expected_p2
        .div_scalar((5.0f64).sqrt())
        .unwrap()
        .reshape(&[1, 1, 32])
        .unwrap();
    let actual_p2 = emb.slice_axis(1, 2, 3).unwrap();
    assert!(
        max_abs_diff(&expected_p2, &actual_p2) < 1e-5,
        "semantic embedding scaling mismatch"
    );

    // 2. Verify Slow-AR prefill + step KV-cache parity against full uncached forward
    let (full_logits, full_hidden) = model.forward_slow(&inp, None, false).unwrap();
    let mut cache = model.make_slow_cache().unwrap();
    let prefill = inp.slice_axis(2, 0, 4).unwrap();
    let _ = model
        .forward_slow(&prefill, Some(&mut cache), true)
        .unwrap();
    let step4 = inp.slice_axis(2, 4, 5).unwrap();
    let _ = model.forward_slow(&step4, Some(&mut cache), true).unwrap();
    let step5 = inp.slice_axis(2, 5, 6).unwrap();
    let (step_logits, step_hidden) = model.forward_slow(&step5, Some(&mut cache), true).unwrap();

    let ref_logits5 = full_logits.slice_axis(1, 5, 6).unwrap();
    let ref_hidden5 = full_hidden.slice_axis(1, 5, 6).unwrap();
    assert!(
        max_abs_diff(&ref_logits5, &step_logits) < 1e-4,
        "Slow-AR KV-cache logits parity failed"
    );
    assert!(
        max_abs_diff(&ref_hidden5, &step_hidden) < 1e-4,
        "Slow-AR KV-cache hidden parity failed"
    );

    // 3. Verify pre-sliced allowed_lm_head matches full logits slice
    let mut cache2 = model.make_slow_cache().unwrap();
    let (allowed_logits, allowed_hidden) =
        model.forward_slow_allowed(&inp, &mut cache2, 2).unwrap();
    let ref_eos = ref_logits5.slice_axis(2, 2, 3).unwrap();
    let ref_sem = ref_logits5.slice_axis(2, 32, 48).unwrap();
    let ref_allowed = MxArray::concatenate(&ref_eos, &ref_sem, 2)
        .unwrap()
        .reshape(&[1, 17])
        .unwrap();
    assert!(max_abs_diff(&ref_allowed, &allowed_logits) < 1e-4);
    assert!(max_abs_diff(&ref_hidden5, &allowed_hidden) < 1e-4);

    // 4. Verify Fast-AR 2-token prefill parity & 4-codebook generation determinism
    let mut fast_cache_a = model.make_fast_cache().unwrap();
    let mut rng_a = StdRng::seed_from_u64(12345);
    let sem_code_7 = MxArray::from_int32(&[7], &[1, 1]).unwrap();
    let codes_a = model
        .generate_fast_codebooks(
            &step_hidden,
            &sem_code_7,
            &mut fast_cache_a,
            0.7,
            0.7,
            10,
            &mut rng_a,
        )
        .unwrap();
    assert_eq!(codes_a.shape().unwrap().as_ref(), &[1, 4, 1]);
    let vals_a = codes_a.to_int32().unwrap().to_vec();
    assert_eq!(vals_a[0], 7);
    for &c in &vals_a {
        assert!((0..16).contains(&c));
    }
    let mut fast_cache_b = model.make_fast_cache().unwrap();
    let mut rng_b = StdRng::seed_from_u64(12345);
    let codes_b = model
        .generate_fast_codebooks(
            &step_hidden,
            &sem_code_7,
            &mut fast_cache_b,
            0.7,
            0.7,
            10,
            &mut rng_b,
        )
        .unwrap();
    assert_eq!(vals_a, codes_b.to_int32().unwrap().to_vec());

    // 5. Verify Fish sampling + RAS fallback
    let mut logits_vec = vec![-20.0f32; 17];
    logits_vec[3] = 5.0; // semantic index 2 -> token 34
    logits_vec[4] = 4.9; // semantic index 3 -> token 35
    logits_vec[5] = 4.8; // semantic index 4 -> token 36
    let test_logits = MxArray::from_float32(&logits_vec, &[1, 17]).unwrap();

    // Greedy without repetition always picks token 34
    let mut rng = StdRng::seed_from_u64(99);
    let empty_hist: VecDeque<i32> = VecDeque::with_capacity(RAS_WIN_SIZE);
    let tok_no_rep =
        sample_semantic_with_ras(&test_logits, 2, 32, 16, &empty_hist, 0.0, 0.7, 10, &mut rng)
            .unwrap();
    assert_eq!(tok_no_rep, 34);

    // With token 34 in RAS window, RAS triggers high-temp (1.0, top_p=0.9) and draws other tokens!
    let mut rep_hist = VecDeque::new();
    rep_hist.push_back(34);
    let mut saw_other = false;
    for _ in 0..30 {
        let drawn =
            sample_semantic_with_ras(&test_logits, 2, 32, 16, &rep_hist, 0.0, 0.7, 10, &mut rng)
                .unwrap();
        assert!((34..=36).contains(&drawn));
        if drawn != 34 {
            saw_other = true;
        }
    }
    assert!(
        saw_other,
        "RAS fallback failed to sample alternate tokens when repeating"
    );

    // Verify sample_fish_logits respects top_k = 1
    let mut rng_k1 = StdRng::seed_from_u64(7);
    let k1 = sample_fish_logits(&test_logits, 1.5, 0.99, 1, &mut rng_k1)
        .unwrap()
        .item_at_int32(0)
        .unwrap();
    assert_eq!(k1, 3);
}

fn quantize_affine_f32(
    weight: &MxArray,
    group_size: i32,
    bits: i32,
) -> (MxArray, MxArray, MxArray) {
    let bf16 = weight.astype(DType::BFloat16).unwrap();
    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_quantize(
            bf16.as_raw_ptr(),
            group_size,
            bits,
            c"affine".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    assert!(ok, "mlx_quantize affine failed");
    assert!(!out_b.is_null(), "affine quantize must return biases");
    (
        MxArray::from_handle(out_q, "q").unwrap(),
        MxArray::from_handle(out_s, "s").unwrap(),
        MxArray::from_handle(out_b, "b").unwrap(),
    )
}

#[test]
fn test_fish_s2_pro_quantized_dual_ar_loading_and_forward() {
    let cfg = FishS2ProConfig {
        model_type: "fish_qwen3_omni".to_string(),
        pad_token_id: 0,
        eos_token_id: 2,
        audio_pad_token_id: 3,
        semantic_start_token_id: 32,
        semantic_end_token_id: 47,
        sample_rate: 44100,
        mlx_node_tts_format: Some(1),
        text_config: FishTextConfig {
            vocab_size: 64,
            n_layer: 1,
            n_head: 4,
            dim: 64,
            intermediate_size: 128,
            n_local_heads: 2,
            head_dim: 16,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 128,
            tie_word_embeddings: true,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: true,
        },
        audio_decoder_config: FishAudioDecoderConfig {
            vocab_size: 16,
            n_layer: 1,
            n_head: 4,
            dim: 64,
            intermediate_size: 128,
            n_local_heads: 2,
            head_dim: 16,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 8,
            text_dim: 64,
            num_codebooks: 4,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: false,
        },
        quantization: Some(serde_json::json!({
            "group_size": 32,
            "bits": 4,
            "mode": "affine",
            "model.fast_output": false
        })),
    };
    cfg.validate().unwrap();

    let dense_raw = build_synthetic_dual_ar_weights(&cfg, true);
    let mut quant_raw = HashMap::new();
    for (k, v) in dense_raw {
        let should_quant = k.ends_with(".weight")
            && !k.contains("norm")
            && k != "model.fast_output.weight"
            && v.ndim().unwrap() == 2
            && v.shape_at(1).unwrap() % 32 == 0;
        if should_quant {
            let prefix = k.strip_suffix(".weight").unwrap();
            let (q, s, b) = quantize_affine_f32(&v, 32, 4);
            quant_raw.insert(format!("{prefix}.weight"), q);
            quant_raw.insert(format!("{prefix}.scales"), s);
            quant_raw.insert(format!("{prefix}.biases"), b);
        } else {
            quant_raw.insert(k, v.astype(DType::BFloat16).unwrap());
        }
    }

    let q_cfg = QuantConfig::from_config_value(cfg.quantization.as_ref()).unwrap();
    assert!(q_cfg.spec_for("fast_output").is_none());
    assert!(q_cfg.spec_for("layers.0.attention.wqkv").is_some());

    let weights = LmWeights::from_raw(quant_raw, q_cfg).unwrap();
    let mut model = DualARTransformer::load(&weights, cfg.clone()).unwrap();
    model.prepare_allowed_lm_head(2).unwrap();

    let seq_data: Vec<i32> = vec![
        5, 35, 40, // row 0
        0, 3, 8, // cb 0
        0, 2, 5, // cb 1
        0, 1, 9, // cb 2
        0, 0, 11, // cb 3
    ];
    let inp = MxArray::from_int32(&seq_data, &[1, 5, 3]).unwrap();
    let mut slow_cache = model.make_slow_cache().unwrap();
    let (allowed_logits, hidden) = model
        .forward_slow_allowed(&inp, &mut slow_cache, 2)
        .unwrap();
    assert_eq!(allowed_logits.shape().unwrap().as_ref(), &[1, 17]);
    assert_eq!(hidden.shape().unwrap().as_ref(), &[1, 1, 64]);
    let logit_vals = allowed_logits
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert!(logit_vals.iter().all(|v| v.is_finite()));

    let mut fast_cache = model.make_fast_cache().unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    let sem_code_5 = MxArray::from_int32(&[5], &[1, 1]).unwrap();
    let codes = model
        .generate_fast_codebooks(
            &hidden,
            &sem_code_5,
            &mut fast_cache,
            0.7,
            0.7,
            10,
            &mut rng,
        )
        .unwrap();
    assert_eq!(codes.shape().unwrap().as_ref(), &[1, 4, 1]);
    let vals = codes.to_int32().unwrap().to_vec();
    assert_eq!(vals[0], 5);
    assert!(vals.iter().all(|&c| (0..16).contains(&c)));
}

fn build_small_end_to_end_configs() -> (FishS2ProConfig, FishDacConfig) {
    let dac_cfg = FishDacConfig {
        sample_rate: 44100,
        encoder_dim: 8,
        encoder_rates: vec![2, 2],
        encoder_transformer_layers: vec![0, 1],
        encoder_transformer_window: 4,
        latent_dim: 32,
        decoder_dim: 32,
        decoder_rates: vec![2, 2],
        n_residual_codebooks: 2,
        semantic_codebook_size: 16,
        residual_codebook_size: 8,
        codebook_dim: 4,
        downsample_factor: vec![2],
        pre_post_n_layer: 2,
        pre_post_n_head: 4,
        pre_post_head_dim: 8,
        pre_post_intermediate: 64,
        pre_post_window: 4,
        transformer_rope_base: 10_000.0,
        transformer_norm_eps: 1e-5,
    };
    let lm_cfg = FishS2ProConfig {
        model_type: "fish_qwen3_omni".to_string(),
        pad_token_id: 0,
        eos_token_id: 24, // matches synthetic tokenizer <|im_end|>
        audio_pad_token_id: 3,
        semantic_start_token_id: 32,
        semantic_end_token_id: 47,
        sample_rate: 44100,
        mlx_node_tts_format: None,
        text_config: FishTextConfig {
            vocab_size: 64,
            n_layer: 2,
            n_head: 4,
            dim: 32,
            intermediate_size: 64,
            n_local_heads: 2,
            head_dim: 8,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 256,
            tie_word_embeddings: true,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: true,
        },
        audio_decoder_config: FishAudioDecoderConfig {
            vocab_size: 16,
            n_layer: 2,
            n_head: 4,
            dim: 32,
            intermediate_size: 64,
            n_local_heads: 2,
            head_dim: 8,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 8,
            text_dim: 32,
            num_codebooks: 3, // matches dac_cfg.num_codebooks() = 1 + 2
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: false,
        },
        quantization: None,
    };
    lm_cfg.validate().unwrap();
    dac_cfg.validate().unwrap();
    (lm_cfg, dac_cfg)
}

#[test]
fn test_fish_s2_pro_dac_fusions_sliding_trim_and_lazy_encoder() {
    let (_, cfg) = build_small_end_to_end_configs();
    let raw = build_synthetic_dac_weights(&cfg);

    // 1. validate_weights must verify BOTH encoder and decoder completeness.
    let full_weights = CodecWeights::from_raw(raw.clone(), false).unwrap();
    FishDacCodec::validate_weights(&full_weights, &cfg).unwrap();

    let mut missing_enc = raw.clone();
    missing_enc.remove("encoder.block.0.conv.parametrizations.weight.original0");
    let missing_enc_w = CodecWeights::from_raw(missing_enc, false).unwrap();
    assert!(
        FishDacCodec::validate_weights(&missing_enc_w, &cfg).is_err(),
        "validate_weights must reject missing encoder tensors"
    );

    // 2. FishDacCodec::load initializes ONLY the decode path; encoder stays lazy!
    let codec = FishDacCodec::load(&full_weights, cfg.clone()).unwrap();
    assert!(
        !codec.is_encoder_loaded(),
        "encoder must remain unloaded after FishDacCodec::load"
    );

    // 3. Long stream (> window + SLIDING_TRIM_SLACK = 132 frames) exercises:
    //    - lead = 1 chunk 0 + chunk_frames = 4 steady-state chunks + remainder
    //    - cached steady-state sliding-window mask
    //    - amortized retain_recent compaction in WindowLimitedTransformer
    //    - pre-projected RVQ decode + fused bias_snake_beta + add_bias_residual_snake_beta
    //    - deferred async_eval of PCM + retained_arrays()
    let n_frames = 140usize;
    let mut code_data = Vec::with_capacity(3 * n_frames);
    for t in 0..n_frames {
        code_data.push(((t * 5 + 1) % 16) as i32);
    }
    for t in 0..n_frames {
        code_data.push(((t * 3 + 2) % 8) as i32);
    }
    for t in 0..n_frames {
        code_data.push(((t * 7 + 4) % 8) as i32);
    }
    let codes = MxArray::from_int32(&code_data, &[1, 3, n_frames as i64]).unwrap();

    mlx_core::array::set_thread_tf32(Some(false));
    let batch_audio = codec.decode(&codes).unwrap();
    let mut state = codec.new_decode_state();
    let mut deferred: Option<MxArray> = None;
    let mut streamed_samples: Vec<f32> = Vec::with_capacity(n_frames * cfg.frame_length());
    let mut cursor = 0usize;
    let mut width = 1usize; // lead = 1
    while cursor < n_frames {
        let take = width.min(n_frames - cursor);
        let sub = codes
            .slice_axis(2, cursor as i64, (cursor + take) as i64)
            .unwrap();
        let pcm = codec.streaming_step(&sub, &mut state).unwrap();
        if cursor == 0 {
            // Chunk 0 (lead = 1) emitted synchronously
            streamed_samples.extend_from_slice(&pcm.to_float32_vec().unwrap());
        } else {
            if let Some(prev_pcm) = deferred.take() {
                streamed_samples.extend_from_slice(&prev_pcm.to_float32_vec().unwrap());
            }
            let mut to_eval = vec![&pcm];
            to_eval.extend(state.retained_arrays());
            MxArray::async_eval_arrays(&to_eval);
            deferred = Some(pcm);
        }
        cursor += take;
        width = 4;
    }
    if let Some(last_pcm) = deferred.take() {
        streamed_samples.extend_from_slice(&last_pcm.to_float32_vec().unwrap());
    }
    let batch_samples = batch_audio.to_float32_vec().unwrap();
    mlx_core::array::set_thread_tf32(None);

    assert_eq!(batch_samples.len(), streamed_samples.len());
    let max_diff = batch_samples
        .iter()
        .zip(streamed_samples.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "140-frame lead=1 + deferred_pcm + sliding-trim streaming diverged from batch decode: max_abs_diff = {max_diff}"
    );
    assert!(
        !codec.is_encoder_loaded(),
        "decode/streaming_step must never load the lazy encoder"
    );

    // 4. First encode_mono() lazily initializes encoder and returns valid codes.
    let enc_2d = codec
        .encode_mono(&batch_samples[..4 * cfg.frame_length()])
        .unwrap();
    assert!(
        codec.is_encoder_loaded(),
        "encoder must be loaded after first encode_mono()"
    );
    assert_eq!(enc_2d.shape().unwrap().as_ref(), &[3, 4]);
}

#[test]
fn test_fish_s2_pro_fused_math_quantized_stacking_and_gpu_ras() {
    // 1. Verify quantized Linear zero-alloc forward + stacked [w1; w3] SwiGLU parity
    //    against manual dequantize + separate matmul + swiglu_compiled.
    let w1_f32 = det_tensor(&[64, 64], 2001, 0.25);
    let w3_f32 = det_tensor(&[64, 64], 2002, 0.25);
    let (q1, s1, b1) = quantize_affine_f32(&w1_f32, 32, 4);
    let (q3, s3, b3) = quantize_affine_f32(&w3_f32, 32, 4);
    let mut lin1 = Linear::new(64, 64, Some(false)).unwrap();
    lin1.load_quantized_mode(&q1, &s1, Some(&b1), 32, 4, "affine")
        .unwrap();
    let mut lin3 = Linear::new(64, 64, Some(false)).unwrap();
    lin3.load_quantized_mode(&q3, &s3, Some(&b3), 32, 4, "affine")
        .unwrap();

    let x = det_tensor(&[1, 3, 64], 2003, 0.5)
        .astype(DType::BFloat16)
        .unwrap();
    let ref_swiglu =
        Activations::swiglu_compiled(&lin1.forward(&x).unwrap(), &lin3.forward(&x).unwrap())
            .unwrap();

    // Stacked quantized [w1; w3] via swiglu_from_stacked
    let q13 = MxArray::concatenate(&q1, &q3, 0).unwrap();
    let s13 = MxArray::concatenate(&s1, &s3, 0).unwrap();
    let b13 = MxArray::concatenate(&b1, &b3, 0).unwrap();
    let mut lin13 = Linear::new(64, 128, Some(false)).unwrap();
    lin13
        .load_quantized_mode(&q13, &s13, Some(&b13), 32, 4, "affine")
        .unwrap();
    let stacked_swiglu = Activations::swiglu_from_stacked(&lin13.forward(&x).unwrap()).unwrap();
    assert!(
        max_abs_diff(&ref_swiglu, &stacked_swiglu) < 1e-2,
        "stacked quantized SwiGLU diverged from separate projections"
    );

    // 2. Verify fused RMSNorm::forward_residual_add matches separate add + rms_norm.
    let norm_w = det_tensor(&[64], 2004, 0.2)
        .abs()
        .unwrap()
        .add_scalar(0.5)
        .unwrap();
    let rms = RMSNorm::from_weight(&norm_w, Some(1e-6)).unwrap();
    let rx = det_tensor(&[1, 3, 64], 2005, 0.4);
    let rres = det_tensor(&[1, 3, 64], 2006, 0.4);
    let ref_h = rx.add(&rres).unwrap();
    let ref_n = rms.forward(&ref_h).unwrap();
    if let Some((fused_h, fused_n)) = rms.forward_residual_add(&rx, &rres) {
        assert!(max_abs_diff(&ref_h, &fused_h) < 1e-5);
        assert!(max_abs_diff(&ref_n, &fused_n) < 1e-5);
    }

    // 3. Verify DualARTransformer embed_semantic_step parity, quantized allowed_lm_head
    //    parity, and mixed quantized/dense w1/w3 fallback.
    let cfg = FishS2ProConfig {
        model_type: "fish_qwen3_omni".to_string(),
        pad_token_id: 0,
        eos_token_id: 2,
        audio_pad_token_id: 3,
        semantic_start_token_id: 32,
        semantic_end_token_id: 47,
        sample_rate: 44100,
        mlx_node_tts_format: Some(1),
        text_config: FishTextConfig {
            vocab_size: 64,
            n_layer: 1,
            n_head: 4,
            dim: 64,
            intermediate_size: 128,
            n_local_heads: 2,
            head_dim: 16,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 128,
            tie_word_embeddings: true,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: true,
        },
        audio_decoder_config: FishAudioDecoderConfig {
            vocab_size: 16,
            n_layer: 1,
            n_head: 4,
            dim: 64,
            intermediate_size: 128,
            n_local_heads: 2,
            head_dim: 16,
            rope_base: 1_000_000.0,
            norm_eps: 1e-6,
            max_seq_len: 8,
            text_dim: 64,
            num_codebooks: 4,
            attention_qkv_bias: false,
            attention_o_bias: false,
            attention_qk_norm: false,
        },
        quantization: Some(serde_json::json!({
            "group_size": 32,
            "bits": 4,
            "mode": "affine",
            "model.layers.0.feed_forward.w3": false,
            "model.fast_output": false
        })),
    };
    let dense_raw = build_synthetic_dual_ar_weights(&cfg, true);
    let mut mixed_raw = HashMap::new();
    for (k, v) in dense_raw {
        let should_quant = k.ends_with(".weight")
            && !k.contains("norm")
            && k != "model.layers.0.feed_forward.w3.weight"
            && k != "model.fast_output.weight"
            && v.ndim().unwrap() == 2
            && v.shape_at(1).unwrap() % 32 == 0;
        if should_quant {
            let prefix = k.strip_suffix(".weight").unwrap();
            let (q, s, b) = quantize_affine_f32(&v, 32, 4);
            mixed_raw.insert(format!("{prefix}.weight"), q);
            mixed_raw.insert(format!("{prefix}.scales"), s);
            mixed_raw.insert(format!("{prefix}.biases"), b);
        } else {
            mixed_raw.insert(k, v.astype(DType::BFloat16).unwrap());
        }
    }
    let q_cfg = QuantConfig::from_config_value(cfg.quantization.as_ref()).unwrap();
    let weights = LmWeights::from_raw(mixed_raw, q_cfg).unwrap();
    let model = DualARTransformer::load(&weights, cfg).unwrap();

    // T=1 semantic step fast-path matches general embed
    let sem_step = MxArray::from_int32(&[35, 3, 2, 1, 0], &[1, 5, 1]).unwrap();
    let emb_full = model.embed(&sem_step).unwrap();
    let emb_fast = model.embed_semantic_step(&sem_step).unwrap();
    assert!(
        max_abs_diff(&emb_full, &emb_fast) < 1e-5,
        "embed_semantic_step diverged from embed"
    );

    // Quantized pre-sliced allowed_lm_head matches forward_slow + manual slice
    let seq = MxArray::from_int32(
        &[5, 35, 40, 0, 3, 8, 0, 2, 5, 0, 1, 9, 0, 0, 11],
        &[1, 5, 3],
    )
    .unwrap();
    let mut cache_full = model.make_slow_cache().unwrap();
    let (full_logits, full_hidden) = model
        .forward_slow(&seq, Some(&mut cache_full), true)
        .unwrap();
    let ref_eos = full_logits.slice_axis(2, 2, 3).unwrap();
    let ref_sem = full_logits.slice_axis(2, 32, 48).unwrap();
    let ref_allowed = MxArray::concatenate(&ref_eos, &ref_sem, 2)
        .unwrap()
        .reshape(&[1, 17])
        .unwrap();

    let mut cache_allowed = model.make_slow_cache().unwrap();
    let (allowed_logits, allowed_hidden) = model
        .forward_slow_allowed(&seq, &mut cache_allowed, 2)
        .unwrap();
    assert!(
        max_abs_diff(&ref_allowed, &allowed_logits) < 1e-2,
        "quantized pre-sliced allowed_lm_head diverged from full logits slice"
    );
    assert!(max_abs_diff(&full_hidden, &allowed_hidden) < 1e-4);

    // 4. Verify GPU-resident single-sort RAS (`sample_semantic_with_ras_gpu`).
    let mut logits_vec = vec![-20.0f32; 17];
    logits_vec[3] = 5.0; // allowed idx 3
    logits_vec[4] = 4.9; // allowed idx 4
    logits_vec[5] = 4.8; // allowed idx 5
    let test_logits = MxArray::from_float32(&logits_vec, &[1, 17]).unwrap();

    let mut rng = StdRng::seed_from_u64(99);
    let empty_win = MxArray::from_int32(&[-1i32; RAS_WIN_SIZE], &[1, RAS_WIN_SIZE as i64]).unwrap();
    let (sel0, win1) =
        sample_semantic_with_ras_gpu(&test_logits, &empty_win, false, 0.0, 0.7, 10, &mut rng)
            .unwrap();
    assert_eq!(sel0.item_at_int32(0).unwrap(), 3);
    let win1_vals = win1.to_int32().unwrap().to_vec();
    assert_eq!(win1_vals[RAS_WIN_SIZE - 1], 3);
    assert!(win1_vals[..RAS_WIN_SIZE - 1].iter().all(|&v| v == -1));

    // With idx 3 in GPU ras_window, RAS triggers high-temp fallback and draws alternates!
    let mut saw_other = false;
    for _ in 0..30 {
        let (sel, _) =
            sample_semantic_with_ras_gpu(&test_logits, &win1, true, 0.0, 0.7, 10, &mut rng)
                .unwrap();
        let idx = sel.item_at_int32(0).unwrap();
        assert!((3..=5).contains(&idx));
        if idx != 3 {
            saw_other = true;
        }
    }
    assert!(
        saw_other,
        "GPU RAS failed to draw alternate tokens on repeat"
    );

    // EOS (allowed index 0) must NEVER trigger RAS even if 0 appears in ras_window!
    let mut eos_logits_vec = vec![-20.0f32; 17];
    eos_logits_vec[0] = 6.0;
    eos_logits_vec[3] = 5.5;
    let eos_logits = MxArray::from_float32(&eos_logits_vec, &[1, 17]).unwrap();
    let win_with_zero =
        MxArray::from_int32(&[0i32; RAS_WIN_SIZE], &[1, RAS_WIN_SIZE as i64]).unwrap();
    for _ in 0..10 {
        let (sel, _) =
            sample_semantic_with_ras_gpu(&eos_logits, &win_with_zero, true, 0.0, 0.7, 10, &mut rng)
                .unwrap();
        assert_eq!(
            sel.item_at_int32(0).unwrap(),
            0,
            "EOS index 0 must never be overridden by RAS"
        );
    }
}

#[test]
fn test_fish_s2_pro_streaming_lead1_determinism_voice_prefix_cache_and_disk_load() {
    let (lm_cfg, dac_cfg) = build_small_end_to_end_configs();
    let tokenizer = build_synthetic_tokenizer();
    let im_end_id = tokenizer.im_end_id();
    assert_eq!(im_end_id, lm_cfg.eos_token_id);

    let lm_raw = build_synthetic_dual_ar_weights(&lm_cfg, true);
    let lm_w = LmWeights::from_raw(lm_raw.clone(), QuantConfig::default()).unwrap();
    let mut dual_ar = DualARTransformer::load(&lm_w, lm_cfg.clone()).unwrap();
    dual_ar.prepare_allowed_lm_head(im_end_id).unwrap();

    let dac_raw = build_synthetic_dac_weights(&dac_cfg);
    let dac_w = CodecWeights::from_raw(dac_raw.clone(), false).unwrap();
    let codec = FishDacCodec::load(&dac_w, dac_cfg.clone()).unwrap();
    assert!(!codec.is_encoder_loaded());

    let mut model = FishS2ProModel::from_parts(lm_cfg.clone(), dual_ar, tokenizer, codec);
    let cancelled = AtomicBool::new(false);
    let frame_len = model.codec.frame_length();

    // 1. Streaming lead = 1 + deferred_pcm + exact seed determinism
    let run_gen =
        |m: &FishS2ProModel, opts: FishS2ProOptions| -> (Vec<usize>, Vec<f32>, Option<f64>) {
            let mut chunk_lens = Vec::new();
            let mut pcm = Vec::new();
            let stats = m
                .generate("Hello world", opts, &cancelled, |chunk| {
                    chunk_lens.push(chunk.len());
                    pcm.extend_from_slice(&chunk);
                    Ok(())
                })
                .unwrap();
            (chunk_lens, pcm, stats.first_pcm_ms)
        };

    mlx_core::array::set_thread_tf32(Some(false));
    let opts_c4 = FishS2ProOptions {
        seed: Some(42),
        max_frames: Some(10),
        chunk_frames: Some(4),
        temperature: Some(0.8),
        top_p: Some(0.8),
        top_k: Some(8),
        ..Default::default()
    };
    let (lens_a, pcm_a, first_ms_a) = run_gen(&model, opts_c4.clone());
    let (lens_b, pcm_b, _) = run_gen(&model, opts_c4.clone());

    assert!(first_ms_a.is_some());
    assert!(!pcm_a.is_empty());
    assert_eq!(
        lens_a[0], frame_len,
        "chunk 0 must emit lead = 1 frame ({frame_len} samples) immediately, got {:?}",
        lens_a
    );
    assert_eq!(
        lens_a, lens_b,
        "chunk layout must be deterministic for same seed"
    );
    assert_eq!(
        pcm_a, pcm_b,
        "GPU RAS + double-buffered async loop must be deterministic for same seed"
    );

    // Same seed with chunk_frames = 1 must produce matching waveform to chunk_frames = 4
    let mut opts_c1 = opts_c4.clone();
    opts_c1.chunk_frames = Some(1);
    let (lens_c1, pcm_c1, _) = run_gen(&model, opts_c1);
    assert!(lens_c1.iter().all(|&l| l == frame_len));
    assert_eq!(pcm_a.len(), pcm_c1.len());
    let chunk_parity = pcm_a
        .iter()
        .zip(pcm_c1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        chunk_parity < 1e-4,
        "chunk_frames=4 (lead=1 + deferred_pcm) diverged from chunk_frames=1: max_abs_diff={chunk_parity}"
    );
    mlx_core::array::set_thread_tf32(None);

    // Zero-shot generation must NOT trigger lazy DAC encoder loading
    assert!(!model.codec.is_encoder_loaded());

    // 2. prepare_voice() lazily loads DAC encoder, and repeated cloned-voice
    //    generate() populates + hits the Slow-AR KV prefix cache!
    let ref_audio: Vec<f32> = (0..4 * frame_len)
        .map(|i| ((i as f32) * 0.13).sin() * 0.2)
        .collect();
    let voice_id = model
        .prepare_voice(ref_audio, 44100, "hi".to_string(), &cancelled)
        .unwrap();
    assert!(
        model.codec.is_encoder_loaded(),
        "prepare_voice() must lazily load the Fish DAC encoder"
    );
    assert!(!model.has_cached_voice_prefix(&voice_id, None));
    assert_eq!(model.voice_prefix_cache_hits(), 0);

    let clone_opts = FishS2ProOptions {
        prepared_voice_id: Some(voice_id.clone()),
        seed: Some(77),
        max_frames: Some(8),
        chunk_frames: Some(4),
        temperature: Some(0.8),
        top_p: Some(0.8),
        top_k: Some(8),
        ..Default::default()
    };
    let (_, clone_pcm_1, _) = run_gen(&model, clone_opts.clone());
    assert!(model.has_cached_voice_prefix(&voice_id, None));
    assert_eq!(model.voice_prefix_cache_hits(), 0);

    // Second call with same voice + no instruct hits the cached Slow-AR prefix
    let (_, clone_pcm_2, _) = run_gen(&model, clone_opts.clone());
    assert_eq!(model.voice_prefix_cache_hits(), 1);
    assert_eq!(
        clone_pcm_1, clone_pcm_2,
        "cached Slow-AR voice prefix fork must produce identical audio"
    );

    // Style instruction keys a separate prefix entry
    let mut styled_opts = clone_opts.clone();
    styled_opts.instruct = Some("warm".to_string());
    let (_, styled_pcm_1, _) = run_gen(&model, styled_opts.clone());
    assert!(model.has_cached_voice_prefix(&voice_id, Some("warm")));
    assert_eq!(model.voice_prefix_cache_hits(), 1);

    let (_, styled_pcm_2, _) = run_gen(&model, styled_opts);
    assert_eq!(model.voice_prefix_cache_hits(), 2);
    assert_eq!(styled_pcm_1, styled_pcm_2);

    // Verify Slow-AR prefix-cached split prefill matches single-shot full prefill numerically
    let ref_codes = vec![1i32, 2, 3, 4, 5, 6];
    let refs = [ReferenceVoiceSlice {
        transcript: "hi",
        codes: &ref_codes,
        num_codebooks: 3,
        num_frames: 2,
    }];
    let base_conv = Conversation::build_base(&refs, None).unwrap();
    let mut full_conv = base_conv.clone();
    full_conv.push_user_text("Hello world");
    full_conv.push_assistant_voice_open();
    let suffix_conv = Conversation {
        messages: full_conv.messages[1..].to_vec(),
    };

    let full_enc = full_conv
        .encode_for_inference(&model.tokenizer, lm_cfg.semantic_start_token_id, 3)
        .unwrap();
    let base_enc = base_conv
        .encode_for_inference(&model.tokenizer, lm_cfg.semantic_start_token_id, 3)
        .unwrap();
    let suffix_enc = suffix_conv
        .encode_for_inference(&model.tokenizer, lm_cfg.semantic_start_token_id, 3)
        .unwrap();
    assert_eq!(full_enc.seq_len, base_enc.seq_len + suffix_enc.seq_len);

    let mut full_cache = model.dual_ar.make_slow_cache().unwrap();
    let (full_logits, full_hidden) = model
        .dual_ar
        .forward_slow_allowed(&full_enc.to_mx_array().unwrap(), &mut full_cache, im_end_id)
        .unwrap();

    let mut prefix_cache = model.dual_ar.make_slow_cache().unwrap();
    model
        .dual_ar
        .prefill_slow_kv(&base_enc.to_mx_array().unwrap(), &mut prefix_cache)
        .unwrap();
    for c in &mut prefix_cache {
        c.compact().unwrap();
    }
    let mut forked: Vec<_> = prefix_cache
        .iter()
        .map(|c| c.fork_with_extra_capacity(suffix_enc.seq_len + 16).unwrap())
        .collect();
    let (split_logits, split_hidden) = model
        .dual_ar
        .forward_slow_allowed(&suffix_enc.to_mx_array().unwrap(), &mut forked, im_end_id)
        .unwrap();
    assert!(
        max_abs_diff(&full_logits, &split_logits) < 1e-4,
        "split prefix-cached Slow-AR logits diverged from full prompt prefill"
    );
    assert!(
        max_abs_diff(&full_hidden, &split_hidden) < 1e-4,
        "split prefix-cached Slow-AR hidden diverged from full prompt prefill"
    );

    // 3. Verify FishS2ProModel::load from disk (single config.json read, lazy DAC
    //    encoder from codec.safetensors, byte-budgeted materialize_weights).
    let tmp_dir =
        std::env::temp_dir().join(format!("fish_s2_pro_opt_test_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let cfg_json = serde_json::json!({
        "model_type": "fish_qwen3_omni",
        "pad_token_id": lm_cfg.pad_token_id,
        "eos_token_id": lm_cfg.eos_token_id,
        "audio_pad_token_id": lm_cfg.audio_pad_token_id,
        "semantic_start_token_id": lm_cfg.semantic_start_token_id,
        "semantic_end_token_id": lm_cfg.semantic_end_token_id,
        "sample_rate": lm_cfg.sample_rate,
        "text_config": {
            "vocab_size": lm_cfg.text_config.vocab_size,
            "n_layer": lm_cfg.text_config.n_layer,
            "n_head": lm_cfg.text_config.n_head,
            "dim": lm_cfg.text_config.dim,
            "intermediate_size": lm_cfg.text_config.intermediate_size,
            "n_local_heads": lm_cfg.text_config.n_local_heads,
            "head_dim": lm_cfg.text_config.head_dim,
            "rope_base": lm_cfg.text_config.rope_base,
            "norm_eps": lm_cfg.text_config.norm_eps,
            "max_seq_len": lm_cfg.text_config.max_seq_len,
            "tie_word_embeddings": lm_cfg.text_config.tie_word_embeddings,
            "attention_qkv_bias": lm_cfg.text_config.attention_qkv_bias,
            "attention_o_bias": lm_cfg.text_config.attention_o_bias,
            "attention_qk_norm": lm_cfg.text_config.attention_qk_norm
        },
        "audio_decoder_config": {
            "vocab_size": lm_cfg.audio_decoder_config.vocab_size,
            "n_layer": lm_cfg.audio_decoder_config.n_layer,
            "n_head": lm_cfg.audio_decoder_config.n_head,
            "dim": lm_cfg.audio_decoder_config.dim,
            "intermediate_size": lm_cfg.audio_decoder_config.intermediate_size,
            "n_local_heads": lm_cfg.audio_decoder_config.n_local_heads,
            "head_dim": lm_cfg.audio_decoder_config.head_dim,
            "rope_base": lm_cfg.audio_decoder_config.rope_base,
            "norm_eps": lm_cfg.audio_decoder_config.norm_eps,
            "max_seq_len": lm_cfg.audio_decoder_config.max_seq_len,
            "text_dim": lm_cfg.audio_decoder_config.text_dim,
            "num_codebooks": lm_cfg.audio_decoder_config.num_codebooks,
            "attention_qkv_bias": lm_cfg.audio_decoder_config.attention_qkv_bias,
            "attention_o_bias": lm_cfg.audio_decoder_config.attention_o_bias,
            "attention_qk_norm": lm_cfg.audio_decoder_config.attention_qk_norm
        },
        "codec_config": dac_cfg
    });
    std::fs::write(
        tmp_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    // Write tokenizer.json
    let base_words = [
        "<unk>",
        "system",
        "user",
        "assistant",
        "\n",
        "convert",
        "the",
        "provided",
        "text",
        "to",
        "speech",
        "reference",
        "following:",
        "Text:",
        "Speech:",
        "Style",
        "instruction:",
        "Hello",
        "world",
        "[laugh]",
        "warm",
        "<|speaker:0|>",
        "hi",
    ];
    let mut vocab = serde_json::Map::new();
    for (idx, w) in base_words.iter().enumerate() {
        vocab.insert((*w).to_string(), serde_json::json!(idx));
    }
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|text|>",
        "<|voice|>",
        "<|interleave|>",
    ];
    let added_tokens: Vec<serde_json::Value> = specials
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({
                "id": base_words.len() + i,
                "content": s,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    std::fs::write(
        tmp_dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();

    let mut lm_save = lm_raw;
    save_safetensors(tmp_dir.join("model.safetensors"), &mut lm_save, None).unwrap();
    let mut dac_save = dac_raw;
    dac_save.retain(|k, _| !k.ends_with(".causal_mask") && !k.ends_with(".freqs_cis"));
    save_safetensors(tmp_dir.join("codec.safetensors"), &mut dac_save, None).unwrap();

    let (mut disk_model, loaded_bytes) = FishS2ProModel::load(&tmp_dir).unwrap();
    assert!(loaded_bytes > 0);
    assert!(
        !disk_model.codec.is_encoder_loaded(),
        "FishS2ProModel::load must defer Fish DAC encoder loading"
    );
    let (_, disk_pcm, _) = run_gen(&disk_model, opts_c4);
    assert!(!disk_pcm.is_empty());
    assert!(
        !disk_model.codec.is_encoder_loaded(),
        "zero-shot generate() must leave Fish DAC encoder unloaded"
    );
    let disk_ref: Vec<f32> = (0..3 * frame_len)
        .map(|i| (i as f32 * 0.09).sin() * 0.2)
        .collect();
    let _vid = disk_model
        .prepare_voice(disk_ref, 44100, "hi".to_string(), &cancelled)
        .unwrap();
    assert!(
        disk_model.codec.is_encoder_loaded(),
        "prepare_voice() on disk-loaded model must lazily load encoder from codec.safetensors"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
#[ignore]
fn test_fish_s2_pro_real_weights() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(".cache/models/s2-pro");
    assert!(
        model_dir.join("config.json").is_file(),
        "Expected real s2-pro checkpoint at {}",
        model_dir.display()
    );

    let load_start = std::time::Instant::now();
    let (mut model, total_bytes) = FishS2ProModel::load(&model_dir).unwrap();
    eprintln!(
        "[fish_s2_pro real] loaded in {:.2}s ({:.2} GiB), metadata={}",
        load_start.elapsed().as_secs_f64(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        model.metadata()
    );

    let meta: serde_json::Value = serde_json::from_str(&model.metadata()).unwrap();
    assert_eq!(meta["family"], "fish_s2_pro");
    assert_eq!(meta["sampleRate"], 44100);
    assert_eq!(meta["samplesPerFrame"], 2048);
    assert_eq!(meta["numCodebooks"], 10);

    // 1. Zero-shot synthesis
    let cancelled = AtomicBool::new(false);
    let mut chunks = Vec::new();
    let mut pcm_all = Vec::new();
    let stats = model
        .generate(
            "Hello from Fish Audio S2 Pro.",
            FishS2ProOptions {
                seed: Some(42),
                max_frames: Some(200),
                chunk_frames: Some(8),
                ..Default::default()
            },
            &cancelled,
            |chunk| {
                chunks.push(chunk.len());
                pcm_all.extend_from_slice(&chunk);
                Ok(())
            },
        )
        .unwrap();

    assert!(!pcm_all.is_empty(), "synthesized audio is empty");
    assert_eq!(pcm_all.len() % 2048, 0);
    assert!(pcm_all.iter().all(|v| v.is_finite()));
    let rms = (pcm_all
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / pcm_all.len() as f64)
        .sqrt();
    let peak = pcm_all.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!(
        "[fish_s2_pro real] zero-shot: chunks={}, samples={} ({:.2}s @ 44.1kHz), rms={:.4}, peak={:.4}, reason={}, synthesis_ms={:.1}, first_pcm_ms={:?}",
        chunks.len(),
        pcm_all.len(),
        pcm_all.len() as f64 / 44100.0,
        rms,
        peak,
        stats.reason,
        stats.synthesis_ms,
        stats.first_pcm_ms
    );
    assert!(rms > 1e-3, "synthesized audio appears silent (rms={rms})");
    assert!(
        peak > 0.01 && peak <= 1.0,
        "unexpected peak amplitude {peak}"
    );

    // 1b. Verify real-weight Fish DAC batch decode vs streaming_step numerical parity
    let sample_slice = &pcm_all[..pcm_all.len().min(10 * 2048)];
    let enc_2d = model.codec.encode_mono(sample_slice).unwrap();
    let n_enc = enc_2d.shape_at(1).unwrap() as usize;
    assert!(n_enc >= 4, "expected >=4 encoded frames, got {n_enc}");
    let enc_3d = enc_2d.reshape(&[1, 10, n_enc as i64]).unwrap();

    mlx_core::array::set_thread_tf32(Some(false));
    let real_batch = model.codec.decode(&enc_3d).unwrap();
    let mut real_state = model.codec.new_decode_state();
    let mut real_stream_chunks = Vec::new();
    let split = [1usize, 2, n_enc.saturating_sub(3)];
    let mut pos = 0i64;
    for &sz in &split {
        if sz == 0 {
            continue;
        }
        let sub = enc_3d.slice_axis(2, pos, pos + sz as i64).unwrap();
        real_stream_chunks.push(model.codec.streaming_step(&sub, &mut real_state).unwrap());
        pos += sz as i64;
    }
    let refs: Vec<&MxArray> = real_stream_chunks.iter().collect();
    let real_streamed = MxArray::concatenate_many(refs, Some(1)).unwrap();
    let rb = real_batch.to_float32_vec().unwrap();
    let rs = real_streamed.to_float32_vec().unwrap();
    mlx_core::array::set_thread_tf32(None);
    let real_dac_diff = rb
        .iter()
        .zip(rs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[fish_s2_pro real] DAC batch vs streaming ({n_enc} frames, IEEE-F32): max_abs_diff = {real_dac_diff:.8}"
    );
    assert!(
        real_dac_diff < 1e-4,
        "Real-weight DAC streaming_step diverged from batch decode: max_abs_diff = {real_dac_diff}"
    );

    // 2. Voice cloning round-trip: prepare_voice -> synthesize with prepared_voice_id
    let voice_id = model
        .prepare_voice(
            pcm_all.clone(),
            44100,
            "Hello from Fish Audio S2 Pro.".to_string(),
            &cancelled,
        )
        .unwrap();
    assert!(model.voice_ids().any(|id| id == voice_id));

    let mut cloned_pcm = Vec::new();
    let clone_stats = model
        .generate(
            "Voice cloning works natively.",
            FishS2ProOptions {
                prepared_voice_id: Some(voice_id.clone()),
                seed: Some(43),
                max_frames: Some(200),
                chunk_frames: Some(8),
                ..Default::default()
            },
            &cancelled,
            |chunk| {
                cloned_pcm.extend_from_slice(&chunk);
                Ok(())
            },
        )
        .unwrap();

    assert!(!cloned_pcm.is_empty(), "cloned audio is empty");
    assert_eq!(cloned_pcm.len() % 2048, 0);
    assert!(cloned_pcm.iter().all(|v| v.is_finite()));
    let clone_rms = (cloned_pcm
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / cloned_pcm.len() as f64)
        .sqrt();
    let clone_peak = cloned_pcm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!(
        "[fish_s2_pro real] voice-clone: samples={} ({:.2}s @ 44.1kHz), rms={:.4}, peak={:.4}, reason={}, synthesis_ms={:.1}, first_pcm_ms={:?}",
        cloned_pcm.len(),
        cloned_pcm.len() as f64 / 44100.0,
        clone_rms,
        clone_peak,
        clone_stats.reason,
        clone_stats.synthesis_ms,
        clone_stats.first_pcm_ms
    );
    assert!(
        clone_rms > 1e-3,
        "cloned audio appears silent (rms={clone_rms})"
    );
    assert!(clone_peak > 0.01 && clone_peak <= 1.0);

    model.release_voice(&voice_id);
    assert!(!model.voice_ids().any(|id| id == voice_id));
}

#[test]
fn test_fused_qk_norm_rope_traditional_parity() {
    let head_dim = 128i64;
    let n_heads = 32i64;
    let n_kv_heads = 8i64;
    let q_size = n_heads * head_dim;
    let kv_size = n_kv_heads * head_dim;
    let eps = 1e-6f64;
    let rope_base = 1_000_000.0f64;

    // Test both Slow-AR (apply_norm = true) and Fast-AR (apply_norm = false),
    // both F32 and BF16, both T=1 decode and T>1 prefill, batch > 1, and partial RoPE.
    let cases = [
        (
            "slow_decode_f32",
            DType::Float32,
            1i64,
            1i64,
            vec![73i32],
            128i32,
            true,
        ),
        (
            "slow_prefill_bf16",
            DType::BFloat16,
            1,
            11,
            vec![5],
            128,
            true,
        ),
        ("fast_decode_f32", DType::Float32, 1, 1, vec![4], 128, false),
        (
            "fast_prefill_bf16",
            DType::BFloat16,
            1,
            9,
            vec![0],
            128,
            false,
        ),
        (
            "batched_partial_f32",
            DType::Float32,
            2,
            7,
            vec![0, 19],
            64,
            true,
        ),
        (
            "batched_partial_nonorm_bf16",
            DType::BFloat16,
            2,
            5,
            vec![3, 27],
            64,
            false,
        ),
    ];

    for (idx, (label, dt, bsz, seqlen, offsets_vec, rope_dims, apply_norm)) in
        cases.into_iter().enumerate()
    {
        let s = 80_000 + (idx as u64) * 100;
        // Slice Q and K directly out of a packed QKV buffer (strided `[B, T, H, D]`)
        // matching `DualARAttention::forward`.
        let qkv = det_tensor(&[bsz, seqlen, q_size + 2 * kv_size], s + 1, 0.8)
            .astype(dt)
            .unwrap();
        let q_bthd = qkv
            .slice_axis(2, 0, q_size)
            .unwrap()
            .reshape(&[bsz, seqlen, n_heads, head_dim])
            .unwrap();
        let k_bthd = qkv
            .slice_axis(2, q_size, q_size + kv_size)
            .unwrap()
            .reshape(&[bsz, seqlen, n_kv_heads, head_dim])
            .unwrap();
        let wq = det_tensor(&[head_dim], s + 2, 0.3)
            .add_scalar(1.0)
            .unwrap()
            .astype(dt)
            .unwrap();
        let wk = det_tensor(&[head_dim], s + 3, 0.3)
            .add_scalar(1.0)
            .unwrap()
            .astype(dt)
            .unwrap();
        let q_norm = RMSNorm::from_weight(&wq, Some(eps)).unwrap();
        let k_norm = RMSNorm::from_weight(&wk, Some(eps)).unwrap();
        let rope = RoPE::new(rope_dims, Some(true), Some(rope_base), None);
        let offsets = MxArray::from_int32(&offsets_vec, &[bsz]).unwrap();

        // Unfused reference: transpose -> optional RMSNorm -> RoPE(traditional=true)
        let mut ref_q = q_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
        let mut ref_k = k_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
        if apply_norm {
            ref_q = q_norm.forward(&ref_q).unwrap();
            ref_k = k_norm.forward(&ref_k).unwrap();
        }
        ref_q = rope.forward_with_offsets(&ref_q, &offsets).unwrap();
        ref_k = rope.forward_with_offsets(&ref_k, &offsets).unwrap();

        let fused = rope
            .fused_qk_norm_rope(
                &q_bthd,
                &k_bthd,
                apply_norm.then_some(&q_norm),
                apply_norm.then_some(&k_norm),
                &offsets,
            )
            .unwrap();

        if let Some((fq, fk)) = fused {
            assert_eq!(
                fq.shape().unwrap().as_ref(),
                &[bsz, n_heads, seqlen, head_dim]
            );
            assert_eq!(
                fk.shape().unwrap().as_ref(),
                &[bsz, n_kv_heads, seqlen, head_dim]
            );
            assert_eq!(fq.dtype().unwrap(), dt);
            assert_eq!(fk.dtype().unwrap(), dt);

            let tol = if dt == DType::Float32 { 1e-4 } else { 1e-2 };
            let dq = max_abs_diff(&ref_q, &fq);
            let dk = max_abs_diff(&ref_k, &fk);
            assert!(
                dq < tol && dk < tol,
                "{label}: fused_qk_norm_rope diverged (dq={dq}, dk={dk}, tol={tol})"
            );
        } else {
            // Only non-Metal builds should return None for eligible inputs.
            assert!(
                !mlx_core::accelerator::metal_ops_available(),
                "{label}: Metal is available but mlx_qk_norm_rope_ext returned false"
            );
        }
    }
}

#[test]
fn test_fused_sample_fish_logits_and_ras_parity() {
    let call_fused = |logits: &MxArray,
                      u_normal: f32,
                      temperature: f64,
                      top_p: f64,
                      top_k: i32,
                      ras_window: Option<&MxArray>,
                      use_ras: bool,
                      u_high: f32,
                      high_temp: f64,
                      high_top_p: f64,
                      eos_index: i32|
     -> Option<i32> {
        let mut out_ptr = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_sample_fish_logits(
                logits.as_raw_ptr(),
                u_normal,
                temperature as f32,
                top_p as f32,
                top_k,
                ras_window.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                use_ras,
                u_high,
                high_temp as f32,
                high_top_p as f32,
                eos_index,
                &mut out_ptr,
            )
        };
        if !ok || out_ptr.is_null() {
            return None;
        }
        let arr = MxArray::from_handle(out_ptr, "test_sample_fish_logits").unwrap();
        assert_eq!(arr.shape().unwrap().as_ref(), &[1, 1]);
        Some(arr.item_at_int32(0).unwrap())
    };

    // 1. Direct parity across V=4096 (Fast-AR) and V=4097 (Slow-AR), F32/BF16/F16,
    //    top_k=30 / top_k=0 / top_k=1 / top_k=300, top_p=0.7 / 1.0 / 0.01.
    let uniforms = [0.0f32, 0.07, 0.25, 0.51, 0.78, 0.93, 0.999];
    let configs = [
        (
            "v4096_f32_k30_p07",
            4096i64,
            DType::Float32,
            0.7f64,
            0.7f64,
            30i32,
        ),
        ("v4097_f32_k30_p07", 4097, DType::Float32, 0.7, 0.7, 30),
        ("v4096_bf16_k30_p07", 4096, DType::BFloat16, 0.7, 0.7, 30),
        ("v4097_f16_k30_p10", 4097, DType::Float16, 0.85, 1.0, 30),
        ("v4096_f32_k0_p07", 4096, DType::Float32, 0.7, 0.7, 0),
        ("v4097_f32_k0_p10", 4097, DType::Float32, 0.9, 1.0, 0),
        ("v4097_f32_k300_p07", 4097, DType::Float32, 0.7, 0.7, 300),
        ("v4096_f32_k1_p07", 4096, DType::Float32, 1.2, 0.7, 1),
        ("v4097_f32_rank0_p001", 4097, DType::Float32, 0.8, 0.01, 30),
    ];

    for (c_idx, &(label, vocab, dt, temp, top_p, top_k)) in configs.iter().enumerate() {
        let logits = det_tensor(&[1, vocab], 91_000 + c_idx as u64, 3.0)
            .astype(dt)
            .unwrap();
        for &u in &uniforms {
            let expected = sample_fish_logits_pure_mlx(&logits, u, temp, top_p, top_k)
                .unwrap()
                .item_at_int32(0)
                .unwrap();
            if let Some(got) = call_fused(
                &logits, u, temp, top_p, top_k, None, false, 0.0, 1.0, 1.0, 0,
            ) {
                assert_eq!(
                    got, expected,
                    "{label} u={u}: fused token {got} != pure-MLX {expected}"
                );
            } else {
                assert!(
                    !mlx_core::accelerator::metal_ops_available(),
                    "{label}: Metal available but mlx_sample_fish_logits returned false"
                );
            }
        }
    }

    // 2. Ties at top_k and top_p boundaries (both k <= 256 and k > 256).
    let mut tied_vals = vec![-10.0f32; 4097];
    tied_vals[5] = 4.0;
    for &idx in &[10usize, 20, 30, 40, 50, 60] {
        tied_vals[idx] = 3.5;
    }
    let tied_logits = MxArray::from_float32(&tied_vals, &[1, 4097]).unwrap();
    for &(top_k, top_p) in &[(4i32, 0.9f64), (0, 0.65), (300, 0.65)] {
        for &u in &uniforms {
            let expected = sample_fish_logits_pure_mlx(&tied_logits, u, 0.7, top_p, top_k)
                .unwrap()
                .item_at_int32(0)
                .unwrap();
            if let Some(got) = call_fused(
                &tied_logits,
                u,
                0.7,
                top_p,
                top_k,
                None,
                false,
                0.0,
                1.0,
                1.0,
                0,
            ) {
                assert_eq!(
                    got, expected,
                    "tied k={top_k} p={top_p} u={u}: fused={got} != pure={expected}"
                );
            }
        }
    }

    // 3. RAS repeat trigger, non-repeat, greedy+RAS, and EOS non-resample guard on V=4097.
    let mut ras_vals = vec![-20.0f32; 4097];
    ras_vals[123] = 5.0; // rank 0
    ras_vals[456] = 4.5; // rank 1
    ras_vals[789] = 4.2; // rank 2
    ras_vals[2048] = 3.9; // rank 3
    let ras_logits = MxArray::from_float32(&ras_vals, &[1, 4097]).unwrap();
    let win_with_123 = MxArray::from_int32(
        &[-1, -1, -1, -1, -1, -1, -1, -1, -1, 123],
        &[1, RAS_WIN_SIZE as i64],
    )
    .unwrap();
    let win_empty = MxArray::from_int32(&[-1; RAS_WIN_SIZE], &[1, RAS_WIN_SIZE as i64]).unwrap();

    for &(top_k, temp) in &[(30i32, 0.7f64), (0, 0.7), (30, 0.0)] {
        for &u_norm in &[0.05f32, 0.45, 0.92] {
            for &u_high in &[0.05f32, 0.45, 0.85, 0.98] {
                for (win_label, win) in [("hit", &win_with_123), ("miss", &win_empty)] {
                    let (ref_tok, _) = sample_semantic_with_ras_gpu_pure_mlx(
                        &ras_logits,
                        win,
                        true,
                        u_norm,
                        u_high,
                        temp,
                        0.7,
                        top_k,
                    )
                    .unwrap();
                    let expected = ref_tok.item_at_int32(0).unwrap();
                    if let Some(got) = call_fused(
                        &ras_logits,
                        u_norm,
                        temp,
                        0.7,
                        top_k,
                        Some(win),
                        true,
                        u_high,
                        RAS_HIGH_TEMP,
                        RAS_HIGH_TOP_P,
                        0,
                    ) {
                        assert_eq!(
                            got, expected,
                            "RAS({win_label}) k={top_k} temp={temp} u=({u_norm},{u_high}): fused={got} != pure={expected}"
                        );
                    }
                }
            }
        }
    }

    // EOS (index 0) must NEVER be RAS-resampled even when 0 is in ras_window!
    let mut eos_vals = vec![-20.0f32; 4097];
    eos_vals[0] = 8.0;
    eos_vals[100] = 5.0;
    let eos_logits = MxArray::from_float32(&eos_vals, &[1, 4097]).unwrap();
    let win_zero = MxArray::from_int32(&[0i32; RAS_WIN_SIZE], &[1, RAS_WIN_SIZE as i64]).unwrap();
    for &u_high in &[0.1f32, 0.5, 0.99] {
        let (ref_tok, _) = sample_semantic_with_ras_gpu_pure_mlx(
            &eos_logits,
            &win_zero,
            true,
            0.01,
            u_high,
            0.7,
            0.7,
            30,
        )
        .unwrap();
        assert_eq!(ref_tok.item_at_int32(0).unwrap(), 0);
        if let Some(got) = call_fused(
            &eos_logits,
            0.01,
            0.7,
            0.7,
            30,
            Some(&win_zero),
            true,
            u_high,
            RAS_HIGH_TEMP,
            RAS_HIGH_TOP_P,
            0,
        ) {
            assert_eq!(got, 0, "EOS index 0 must never be overridden by RAS");
        }
    }

    // 4. Seeded public API parity: `sample_fish_logits` & `sample_semantic_with_ras_gpu`.
    let pub_logits = det_tensor(&[1, 4097], 99_123, 2.5);
    let mut rng_a = StdRng::seed_from_u64(12345);
    let mut rng_b = StdRng::seed_from_u64(12345);
    for _ in 0..10 {
        let got = sample_fish_logits(&pub_logits, 0.7, 0.7, 30, &mut rng_a)
            .unwrap()
            .item_at_int32(0)
            .unwrap();
        let u: f32 = rand::RngExt::random(&mut rng_b);
        let want = sample_fish_logits_pure_mlx(&pub_logits, u, 0.7, 0.7, 30)
            .unwrap()
            .item_at_int32(0)
            .unwrap();
        assert_eq!(got, want);
    }

    let mut win_a = win_with_123.clone();
    let mut win_b = win_with_123.clone();
    for _ in 0..10 {
        let (tok_a, next_a) =
            sample_semantic_with_ras_gpu(&ras_logits, &win_a, true, 0.7, 0.7, 30, &mut rng_a)
                .unwrap();
        let u_n: f32 = rand::RngExt::random(&mut rng_b);
        let u_h: f32 = rand::RngExt::random(&mut rng_b);
        let (tok_b, next_b) = sample_semantic_with_ras_gpu_pure_mlx(
            &ras_logits,
            &win_b,
            true,
            u_n,
            u_h,
            0.7,
            0.7,
            30,
        )
        .unwrap();
        assert_eq!(
            tok_a.item_at_int32(0).unwrap(),
            tok_b.item_at_int32(0).unwrap()
        );
        assert_eq!(
            next_a.to_int32().unwrap().to_vec(),
            next_b.to_int32().unwrap().to_vec()
        );
        win_a = next_a;
        win_b = next_b;
    }
}

fn build_synthetic_fish_model(prefix_limits: Option<(usize, u64)>) -> FishS2ProModel {
    let (lm_cfg, dac_cfg) = build_small_end_to_end_configs();
    let tokenizer = build_synthetic_tokenizer();
    let im_end_id = tokenizer.im_end_id();

    let lm_raw = build_synthetic_dual_ar_weights(&lm_cfg, true);
    let lm_w = LmWeights::from_raw(lm_raw, QuantConfig::default()).unwrap();
    let mut dual_ar = DualARTransformer::load(&lm_w, lm_cfg.clone()).unwrap();
    dual_ar.prepare_allowed_lm_head(im_end_id).unwrap();

    let dac_raw = build_synthetic_dac_weights(&dac_cfg);
    let dac_w = CodecWeights::from_raw(dac_raw, false).unwrap();
    let codec = FishDacCodec::load(&dac_w, dac_cfg).unwrap();

    match prefix_limits {
        Some((max_entries, max_bytes)) => FishS2ProModel::from_parts_with_prefix_limits(
            lm_cfg,
            dual_ar,
            tokenizer,
            codec,
            max_entries,
            max_bytes,
        ),
        None => FishS2ProModel::from_parts(lm_cfg, dual_ar, tokenizer, codec),
    }
}

#[test]
fn test_fish_s2_pro_voice_prefix_cache_budget_and_release() {
    let cancelled = AtomicBool::new(false);
    let make_audio = |frame_len: usize, variant: usize| -> Vec<f32> {
        let freq = 0.07 + (variant as f32) * 0.031;
        let phase = (variant as f32) * 0.53;
        (0..4 * frame_len)
            .map(|i| ((i as f32) * freq + phase).sin() * 0.25)
            .collect()
    };
    let run_voice = |m: &FishS2ProModel, voice_id: &str, instruct: Option<&str>| {
        let mut pcm = Vec::new();
        m.generate(
            "Hello world",
            FishS2ProOptions {
                prepared_voice_id: Some(voice_id.to_string()),
                instruct: instruct.map(str::to_string),
                seed: Some(11),
                max_frames: Some(2),
                chunk_frames: Some(2),
                temperature: Some(0.7),
                top_p: Some(0.7),
                top_k: Some(8),
                ..Default::default()
            },
            &cancelled,
            |chunk| {
                pcm.extend_from_slice(&chunk);
                Ok(())
            },
        )
        .unwrap();
        assert!(!pcm.is_empty());
    };

    // 1. Measure single-voice Slow-AR KV prefix size and verify release immediately
    //    purges the heavy KV prefix while preserving lightweight voice dedup.
    let mut probe = build_synthetic_fish_model(None);
    let frame_len = probe.codec.frame_length();
    assert_eq!(probe.cached_voice_prefix_bytes(), 0);
    let probe_audio = make_audio(frame_len, 0);
    let probe_v0 = probe
        .prepare_voice(probe_audio.clone(), 44100, "hi".to_string(), &cancelled)
        .unwrap();
    run_voice(&probe, &probe_v0, None);
    let one_prefix_bytes = probe.cached_voice_prefix_bytes();
    assert!(
        one_prefix_bytes > 0,
        "expected non-zero KV prefix bytes after cloned-voice generation"
    );
    assert!(probe.has_cached_voice_prefix(&probe_v0, None));

    probe.release_voice(&probe_v0);
    assert_eq!(
        probe.cached_voice_prefix_bytes(),
        0,
        "releasing the last handle for a voice must immediately free its KV prefix"
    );
    assert!(!probe.has_cached_voice_prefix(&probe_v0, None));

    // Re-preparing the same audio succeeds via FishVoiceStore LRU without stale KV resident.
    let probe_v0_reused = probe
        .prepare_voice(probe_audio, 44100, "hi".to_string(), &cancelled)
        .unwrap();
    assert!(!probe.has_cached_voice_prefix(&probe_v0_reused, None));
    assert_eq!(probe.cached_voice_prefix_bytes(), 0);
    run_voice(&probe, &probe_v0_reused, None);
    assert_eq!(probe.cached_voice_prefix_bytes(), one_prefix_bytes);
    probe.release_voice(&probe_v0_reused);
    assert_eq!(probe.cached_voice_prefix_bytes(), 0);

    // 2. Enforce strict model-wide byte budget across multiple distinct voices:
    //    allow at most 2.5x one unstyled prefix so a 3rd voice MUST evict LRU.
    let max_bytes = one_prefix_bytes * 2 + one_prefix_bytes / 2;
    let mut model = build_synthetic_fish_model(Some((8, max_bytes)));
    let v0_audio = make_audio(frame_len, 1);
    let v0 = model
        .prepare_voice(v0_audio.clone(), 44100, "hi".to_string(), &cancelled)
        .unwrap();
    let v1 = model
        .prepare_voice(
            make_audio(frame_len, 2),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    let v2 = model
        .prepare_voice(
            make_audio(frame_len, 3),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    let v3 = model
        .prepare_voice(
            make_audio(frame_len, 4),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();

    run_voice(&model, &v0, None);
    assert!(model.has_cached_voice_prefix(&v0, None));
    assert_eq!(model.cached_voice_prefix_bytes(), one_prefix_bytes);
    assert_eq!(model.voice_prefix_cache_hits(), 0);

    // Repeat v0 -> hit while live
    run_voice(&model, &v0, None);
    assert_eq!(model.voice_prefix_cache_hits(), 1);
    assert_eq!(model.cached_voice_prefix_bytes(), one_prefix_bytes);

    // Populate v1 -> both v0 and v1 resident within budget
    run_voice(&model, &v1, None);
    assert!(model.has_cached_voice_prefix(&v0, None));
    assert!(model.has_cached_voice_prefix(&v1, None));
    assert_eq!(model.cached_voice_prefix_bytes(), 2 * one_prefix_bytes);
    assert!(model.cached_voice_prefix_bytes() <= max_bytes);

    // Touch v0 so v1 becomes LRU and v0 is MRU
    run_voice(&model, &v0, None);
    assert_eq!(model.voice_prefix_cache_hits(), 2);

    // Populate v2 -> over budget, so LRU (v1) is evicted while v0 and v2 stay cached
    run_voice(&model, &v2, None);
    assert!(
        model.cached_voice_prefix_bytes() <= max_bytes,
        "cached_voice_prefix_bytes {} exceeded max_bytes {}",
        model.cached_voice_prefix_bytes(),
        max_bytes
    );
    assert_eq!(model.cached_voice_prefix_bytes(), 2 * one_prefix_bytes);
    assert!(
        !model.has_cached_voice_prefix(&v1, None),
        "LRU voice v1 must be evicted when model-wide byte budget is exceeded"
    );
    assert!(model.has_cached_voice_prefix(&v0, None));
    assert!(model.has_cached_voice_prefix(&v2, None));

    // Repeat v2 -> cache hit while live
    run_voice(&model, &v2, None);
    assert_eq!(model.voice_prefix_cache_hits(), 3);

    // Duplicate live handle for v0: releasing one handle keeps KV resident until
    // the final handle for that VoiceKey is released.
    let v0_dup = model
        .prepare_voice(v0_audio, 44100, "hi".to_string(), &cancelled)
        .unwrap();
    assert!(model.has_cached_voice_prefix(&v0_dup, None));
    model.release_voice(&v0);
    assert!(
        model.has_cached_voice_prefix(&v0_dup, None),
        "KV prefix must remain live while another handle references the same voice"
    );
    assert_eq!(model.cached_voice_prefix_bytes(), 2 * one_prefix_bytes);
    model.release_voice(&v0_dup);
    assert_eq!(model.cached_voice_prefix_bytes(), one_prefix_bytes);
    assert!(model.has_cached_voice_prefix(&v2, None));

    // Add a styled prefix for v2, verify budget holds, then releasing all handles
    // frees every cached KV prefix across all instruct keys.
    run_voice(&model, &v2, Some("warm"));
    assert!(model.has_cached_voice_prefix(&v2, Some("warm")));
    assert!(model.cached_voice_prefix_bytes() <= max_bytes);
    assert!(model.cached_voice_prefix_bytes() > 0);

    // Populate v3 as well to exercise one more cross-voice eviction before full release.
    run_voice(&model, &v3, None);
    assert!(model.cached_voice_prefix_bytes() <= max_bytes);

    model.release_voice(&v1);
    model.release_voice(&v2);
    model.release_voice(&v3);
    assert_eq!(
        model.cached_voice_prefix_bytes(),
        0,
        "cached_voice_prefix_bytes must drop to 0 after releasing all voice handles"
    );

    // 3. Auto-evicting the oldest handle past VOICE_LIMITS.ids (8) purges its KV prefix.
    let mut fifo_ids = Vec::new();
    for i in 0..8 {
        let id = model
            .prepare_voice(
                make_audio(frame_len, 20 + i),
                44100,
                "hi".to_string(),
                &cancelled,
            )
            .unwrap();
        fifo_ids.push(id);
    }
    run_voice(&model, &fifo_ids[0], None);
    assert!(model.has_cached_voice_prefix(&fifo_ids[0], None));
    assert_eq!(model.cached_voice_prefix_bytes(), one_prefix_bytes);

    let fifo_overflow = model
        .prepare_voice(
            make_audio(frame_len, 28),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    assert!(
        !model.has_cached_voice_prefix(&fifo_ids[0], None),
        "auto-evicted oldest voice ID must lose its cached KV prefix"
    );
    assert_eq!(
        model.cached_voice_prefix_bytes(),
        0,
        "auto-evicting the last live handle for a voice must purge its KV prefix"
    );
    for id in fifo_ids.iter().skip(1) {
        model.release_voice(id);
    }
    model.release_voice(&fifo_overflow);
    assert_eq!(model.cached_voice_prefix_bytes(), 0);

    // 4. Entry-count cap eviction and single-entry oversize refusal.
    let mut entry_capped = build_synthetic_fish_model(Some((2, 256 * 1024 * 1024)));
    let e0 = entry_capped
        .prepare_voice(
            make_audio(frame_len, 40),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    let e1 = entry_capped
        .prepare_voice(
            make_audio(frame_len, 41),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    let e2 = entry_capped
        .prepare_voice(
            make_audio(frame_len, 42),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    run_voice(&entry_capped, &e0, None);
    run_voice(&entry_capped, &e1, None);
    run_voice(&entry_capped, &e2, None);
    assert!(!entry_capped.has_cached_voice_prefix(&e0, None));
    assert!(entry_capped.has_cached_voice_prefix(&e1, None));
    assert!(entry_capped.has_cached_voice_prefix(&e2, None));
    assert_eq!(
        entry_capped.cached_voice_prefix_bytes(),
        2 * one_prefix_bytes
    );
    entry_capped.release_voice(&e0);
    entry_capped.release_voice(&e1);
    entry_capped.release_voice(&e2);
    assert_eq!(entry_capped.cached_voice_prefix_bytes(), 0);

    let mut tiny_budget = build_synthetic_fish_model(Some((8, one_prefix_bytes - 1)));
    let big = tiny_budget
        .prepare_voice(
            make_audio(frame_len, 50),
            44100,
            "hi".to_string(),
            &cancelled,
        )
        .unwrap();
    run_voice(&tiny_budget, &big, None);
    assert_eq!(
        tiny_budget.cached_voice_prefix_bytes(),
        0,
        "prefix exceeding max_bytes must be refused admission"
    );
    assert!(!tiny_budget.has_cached_voice_prefix(&big, None));
}

#[test]
fn test_fused_sample_fish_logits_high_simd_group_stress() {
    let mut case_idx = 0u64;
    for vocab in [4097usize, 4096usize] {
        // Place ALL high logits in the final SIMD group(s) `3840..vocab` while
        // setting `0..3840` (including SIMD group 0 `0..256`) to `-1000.0` so
        // SG 0 has zero surviving probability mass.
        let mut vals = vec![-1000.0f32; vocab];
        let top10: [usize; RAS_WIN_SIZE] = [
            vocab - 1, // 4096 (SG 16) for V=4097; 4095 (SG 15) for V=4096
            3840,
            3855,
            3888,
            3921,
            3954,
            3987,
            4020,
            4053,
            4086,
        ];
        for (rank, &idx) in top10.iter().enumerate() {
            vals[idx] = 5.0 - (rank as f32) * 0.1;
        }
        // Add 35 secondary candidates inside `3840..vocab` so both `top_k = 30`
        // and `top_k = 0` have rich tails and RAS pass 1 (top_p = 0.9) expands
        // beyond `top10`, while pass 0 (top_p = 0.7) stays strictly inside `top10`.
        let mut extra_placed = 0usize;
        for (idx, val) in vals.iter_mut().enumerate().skip(3841) {
            if top10.contains(&idx) {
                continue;
            }
            if extra_placed >= 35 {
                break;
            }
            *val = 3.1 - (extra_placed as f32) * 0.06;
            extra_placed += 1;
        }
        assert_eq!(extra_placed, 35);

        let logits = MxArray::from_float32(&vals, &[1, vocab as i64]).unwrap();
        let top10_i32: Vec<i32> = top10.iter().map(|&i| i as i32).collect();
        let ras_win_hit = MxArray::from_int32(&top10_i32, &[1, RAS_WIN_SIZE as i64]).unwrap();

        // Sanity-check that on Metal the fused kernel is actually active for this shape.
        if mlx_core::accelerator::metal_ops_available() {
            let mut probe_out = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_sample_fish_logits(
                    logits.as_raw_ptr(),
                    0.5,
                    0.7,
                    0.7,
                    30,
                    ras_win_hit.as_raw_ptr(),
                    true,
                    0.5,
                    RAS_HIGH_TEMP as f32,
                    RAS_HIGH_TOP_P as f32,
                    0,
                    &mut probe_out,
                )
            };
            assert!(
                ok && !probe_out.is_null(),
                "V={vocab}: expected Metal mlx_sample_fish_logits to succeed"
            );
            let _ = MxArray::from_handle(probe_out, "high_simd_probe").unwrap();
        }

        for top_k in [30i32, 0i32] {
            for allow_ras in [false, true] {
                let seed = 0x51AD_F154_0000u64 + case_idx;
                case_idx += 1;
                let mut rng_fused = StdRng::seed_from_u64(seed);
                let mut rng_ref = StdRng::seed_from_u64(seed);
                let mut saw_pass1_outside_top10 = false;

                for iter in 0..50 {
                    let (tok_fused, win_fused) = sample_semantic_with_ras_gpu(
                        &logits,
                        &ras_win_hit,
                        allow_ras,
                        0.7,
                        0.7,
                        top_k,
                        &mut rng_fused,
                    )
                    .unwrap();
                    let u_n: f32 = rand::RngExt::random(&mut rng_ref);
                    let u_h: f32 = if allow_ras {
                        rand::RngExt::random(&mut rng_ref)
                    } else {
                        0.0
                    };
                    let (tok_ref, win_ref) = sample_semantic_with_ras_gpu_pure_mlx(
                        &logits,
                        &ras_win_hit,
                        allow_ras,
                        u_n,
                        u_h,
                        0.7,
                        0.7,
                        top_k,
                    )
                    .unwrap();

                    let got = tok_fused.item_at_int32(0).unwrap();
                    let want = tok_ref.item_at_int32(0).unwrap();
                    assert_eq!(
                        got, want,
                        "V={vocab} top_k={top_k} allow_ras={allow_ras} iter={iter}: fused={got} != pure_mlx={want}"
                    );
                    assert!(
                        (3840..vocab as i32).contains(&got),
                        "V={vocab} top_k={top_k} allow_ras={allow_ras} iter={iter}: sampled out-of-support token {got}"
                    );
                    assert_eq!(
                        win_fused.to_int32().unwrap().to_vec(),
                        win_ref.to_int32().unwrap().to_vec(),
                        "V={vocab} top_k={top_k} allow_ras={allow_ras} iter={iter}: ras_window mismatch"
                    );
                    if allow_ras && !top10_i32.contains(&got) {
                        saw_pass1_outside_top10 = true;
                    }
                }

                if allow_ras {
                    assert!(
                        saw_pass1_outside_top10,
                        "V={vocab} top_k={top_k}: expected RAS pass 1 to sample outside top10 at least once across 50 iterations"
                    );
                }
            }
        }
    }
}
