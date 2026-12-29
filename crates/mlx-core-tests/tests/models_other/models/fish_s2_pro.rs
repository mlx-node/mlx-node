use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use mlx_core::array::{DType, MxArray, scaled_dot_product_attention_windowed, set_thread_tf32};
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
use mlx_tokenizer::Tokenizer;
use rand::{SeedableRng, rngs::StdRng};

struct DisableTf32Guard;

impl DisableTf32Guard {
    fn new() -> Self {
        set_thread_tf32(Some(false));
        Self
    }
}

impl Drop for DisableTf32Guard {
    fn drop(&mut self) {
        set_thread_tf32(None);
    }
}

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
    let mut max_diff = 0.0f32;
    for (&x, &y) in av.iter().zip(bv.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return f32::INFINITY;
        }
        let d = (x - y).abs();
        if !d.is_finite() {
            return f32::INFINITY;
        }
        if d > max_diff {
            max_diff = d;
        }
    }
    max_diff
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
    let _tf32 = DisableTf32Guard::new();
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
            // Only non-GPU builds should return None for eligible inputs.
            assert!(
                !(mlx_core::accelerator::metal_ops_available()
                    || mlx_core::accelerator::cuda_ops_available()),
                "{label}: GPU ops available but mlx_qk_norm_rope_ext returned false"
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
                    !(mlx_core::accelerator::metal_ops_available()
                        || mlx_core::accelerator::cuda_ops_available()),
                    "{label}: GPU ops available but mlx_sample_fish_logits returned false"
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

    // 2b. Near-tied logits at the top_p boundary (V=512, top_k=0, top_p=0.8):
    //     [0.0, 1e-9, ln(2)] -> probs [0.25, 0.25+eps, 0.5] must keep all 3 tokens
    //     in the nucleus without threshold mis-ranking between 0.0 and 1e-9.
    {
        let mut edge_vals = vec![-1e9f32; 512];
        edge_vals[0] = 0.0f32;
        edge_vals[1] = 1e-9f32;
        edge_vals[2] = 2.0f32.ln();
        let edge_logits = MxArray::from_float32(&edge_vals, &[1, 512]).unwrap();
        let edge_uniforms = [0.0f32, 0.3, 0.49, 0.51, 0.7, 0.76, 0.99];
        for &u in &edge_uniforms {
            let expected = sample_fish_logits_pure_mlx(&edge_logits, u, 1.0, 0.8, 0)
                .unwrap()
                .item_at_int32(0)
                .unwrap();
            if let Some(got) =
                call_fused(&edge_logits, u, 1.0, 0.8, 0, None, false, 0.0, 1.0, 1.0, 0)
            {
                assert_eq!(
                    got, expected,
                    "near-tie top_p edge V=512 u={u}: fused={got} != pure={expected}"
                );
            } else {
                assert!(
                    !(mlx_core::accelerator::metal_ops_available()
                        || mlx_core::accelerator::cuda_ops_available()),
                    "near-tie top_p edge V=512: GPU ops available but mlx_sample_fish_logits returned false"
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

        // Sanity-check that on Metal or CUDA the fused kernel is actually active for this shape.
        if mlx_core::accelerator::metal_ops_available()
            || mlx_core::accelerator::cuda_ops_available()
        {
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
                "V={vocab}: expected GPU mlx_sample_fish_logits to succeed"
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

#[test]
fn test_fused_qk_norm_rope_d64_and_all_modes_parity() {
    let bsz = 2i64;
    let seqlen = 5i64;
    let n_heads = 4i64;
    let n_kv_heads = 2i64;
    let rope_base = 1_000_000.0f64;
    let eps = 1e-6f64;
    let offsets = MxArray::from_int32(&[7, 29], &[bsz]).unwrap();
    let gpu_ops =
        mlx_core::accelerator::metal_ops_available() || mlx_core::accelerator::cuda_ops_available();

    let mut case_idx = 0u64;
    for &head_dim in &[64i64, 96, 128, 256] {
        for &traditional in &[false, true] {
            for &apply_norm in &[false, true] {
                for &dt in &[DType::Float32, DType::BFloat16, DType::Float16] {
                    for &rope_dims in &[head_dim, head_dim / 2] {
                        let s = 120_000 + case_idx * 17;
                        case_idx += 1;
                        let label = format!(
                            "D={head_dim} trad={traditional} norm={apply_norm} dt={dt:?} rot={rope_dims}"
                        );

                        // Strided QKV slices along axis 2 (`[B, T, Hq + 2*Hk, D]`) so both
                        // `B` and `T` strides are non-contiguous while `strides(3) == 1`.
                        let qkv = det_tensor(
                            &[bsz, seqlen, n_heads + 2 * n_kv_heads, head_dim],
                            s + 1,
                            0.8,
                        )
                        .astype(dt)
                        .unwrap();
                        let q_bthd = qkv.slice_axis(2, 0, n_heads).unwrap();
                        let k_bthd = qkv.slice_axis(2, n_heads, n_heads + n_kv_heads).unwrap();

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
                        let rope =
                            RoPE::new(rope_dims as i32, Some(traditional), Some(rope_base), None);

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
                                &[bsz, n_heads, seqlen, head_dim],
                                "{label}: q shape mismatch"
                            );
                            assert_eq!(
                                fk.shape().unwrap().as_ref(),
                                &[bsz, n_kv_heads, seqlen, head_dim],
                                "{label}: k shape mismatch"
                            );
                            assert_eq!(fq.dtype().unwrap(), dt, "{label}: q dtype mismatch");
                            assert_eq!(fk.dtype().unwrap(), dt, "{label}: k dtype mismatch");

                            let tol = if dt == DType::Float32 { 1e-4 } else { 1e-2 };
                            let dq = max_abs_diff(&ref_q, &fq);
                            let dk = max_abs_diff(&ref_k, &fk);
                            assert!(
                                dq < tol && dk < tol,
                                "{label}: fused_qk_norm_rope diverged (dq={dq}, dk={dk}, tol={tol})"
                            );
                        } else {
                            assert!(
                                !gpu_ops,
                                "{label}: GPU ops available but fused_qk_norm_rope returned None"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_sdpa_f32_windowed_causal_parity() {
    let _tf32 = DisableTf32Guard::new();
    let bsz = 2i64;
    let seq_cases = [
        (1i64, 1i64, 128i32),
        (1, 64, 16),
        (4, 4, 128),
        (4, 131, 128),
        (17, 17, 8),
        (64, 64, 16),
        (64, 160, 128),
        (19, 19, -1),
    ];

    let mut case_idx = 0u64;
    for &d in &[64i64, 128] {
        let scale = 1.0 / (d as f64).sqrt();
        for &(hq, hkv) in &[(4i64, 4i64), (8, 2)] {
            for &(tq, tkv, window) in &seq_cases {
                for &sliced_kv in &[false, true] {
                    let s = 140_000 + case_idx * 19;
                    case_idx += 1;
                    let label = format!(
                        "D={d} Hq={hq} Hkv={hkv} Tq={tq} Tkv={tkv} win={window} sliced={sliced_kv}"
                    );

                    let q = det_tensor(&[bsz, hq, tq, d], s + 1, 0.5);
                    let (k, v) = if sliced_kv {
                        let k_buf = det_tensor(&[bsz, hkv, tkv + 37, d], s + 2, 0.5);
                        let v_buf = det_tensor(&[bsz, hkv, tkv + 37, d], s + 3, 0.5);
                        (
                            k_buf.slice_axis(2, 13, 13 + tkv).unwrap(),
                            v_buf.slice_axis(2, 13, 13 + tkv).unwrap(),
                        )
                    } else {
                        (
                            det_tensor(&[bsz, hkv, tkv, d], s + 2, 0.5),
                            det_tensor(&[bsz, hkv, tkv, d], s + 3, 0.5),
                        )
                    };

                    let out = scaled_dot_product_attention_windowed(
                        &q, &k, &v, scale, window, "causal", None,
                    )
                    .unwrap();
                    assert_eq!(out.dtype().unwrap(), DType::Float32, "{label}");
                    assert_eq!(out.shape().unwrap().as_ref(), &[bsz, hq, tq, d], "{label}");

                    // Explicit unfused F32 causal / sliding-window attention reference.
                    let (k_exp, v_exp) = if hq == hkv {
                        (k.clone(), v.clone())
                    } else {
                        let repeat = hq / hkv;
                        let ke = k
                            .reshape(&[bsz, hkv, 1, tkv, d])
                            .unwrap()
                            .broadcast_to(&[bsz, hkv, repeat, tkv, d])
                            .unwrap()
                            .reshape(&[bsz, hq, tkv, d])
                            .unwrap();
                        let ve = v
                            .reshape(&[bsz, hkv, 1, tkv, d])
                            .unwrap()
                            .broadcast_to(&[bsz, hkv, repeat, tkv, d])
                            .unwrap()
                            .reshape(&[bsz, hq, tkv, d])
                            .unwrap();
                        (ke, ve)
                    };
                    let scores = q
                        .matmul(&k_exp.transpose(Some(&[0, 1, 3, 2])).unwrap())
                        .unwrap()
                        .mul_scalar(scale)
                        .unwrap();

                    let mut mask_vals = vec![0.0f32; (tq * tkv) as usize];
                    let causal_offset = tkv - tq;
                    for qi in 0..tq {
                        let q_pos = causal_offset + qi;
                        let win_lo = if window > 0 {
                            (q_pos - i64::from(window) + 1).max(0)
                        } else {
                            0
                        };
                        for ki in 0..tkv {
                            if ki > q_pos || ki < win_lo {
                                mask_vals[(qi * tkv + ki) as usize] = f32::NEG_INFINITY;
                            }
                        }
                    }
                    let add_mask = MxArray::from_float32(&mask_vals, &[1, 1, tq, tkv]).unwrap();
                    let probs =
                        Activations::softmax(&scores.add(&add_mask).unwrap(), Some(-1)).unwrap();
                    let expected = probs.matmul(&v_exp).unwrap();

                    let diff = max_abs_diff(&expected, &out);
                    assert!(
                        diff < 1e-5,
                        "{label}: F32 windowed SDPA diverged from unfused reference (max_abs_diff={diff})"
                    );
                }
            }
        }
    }

    // Verify autograd (`value_and_grad`) through F32 windowed causal SDPA succeeds
    // and produces finite, non-zero gradients (bypassing the forward-only CUDA kernel
    // while grad tracing is active).
    {
        let d = 64i64;
        let tq = 8i64;
        let scale = 1.0 / (d as f64).sqrt();
        let q = det_tensor(&[1, 2, tq, d], 149_001, 0.5);
        let k = det_tensor(&[1, 2, tq, d], 149_002, 0.5);
        let v = det_tensor(&[1, 2, tq, d], 149_003, 0.5);
        let (loss, grads) = mlx_core::autograd::value_and_grad(vec![&q, &k, &v], move |params| {
            let out = scaled_dot_product_attention_windowed(
                &params[0], &params[1], &params[2], scale, 8, "causal", None,
            )?;
            out.square()?.sum(None, None)
        })
        .unwrap();
        let loss_val = loss.item_at_float32(0).unwrap();
        assert!(
            loss_val.is_finite() && loss_val > 0.0,
            "windowed SDPA autograd loss must be finite & positive, got {loss_val}"
        );
        assert_eq!(grads.len(), 3);
        for (name, g) in ["dQ", "dK", "dV"].iter().zip(grads.iter()) {
            let vals = g.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            assert!(
                vals.iter().all(|x| x.is_finite()),
                "windowed SDPA autograd {name} contains non-finite values"
            );
            let max_abs = vals.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
            assert!(
                max_abs > 1e-6,
                "windowed SDPA autograd {name} unexpectedly zero (max_abs={max_abs})"
            );
        }
    }
}

#[test]
fn test_linear_quantized_cuda_fast_paths_parity() {
    let ref_qmm_bf16 = |input: &MxArray,
                        weight: &MxArray,
                        scales: &MxArray,
                        biases: Option<&MxArray>,
                        group_size: i32,
                        bits: i32,
                        mode_c: &std::ffi::CStr,
                        additive_bias: Option<&MxArray>|
     -> MxArray {
        let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let handle = unsafe {
            mlx_sys::mlx_quantized_matmul(
                input.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases_ptr,
                true,
                group_size,
                bits,
                mode_c.as_ptr(),
            )
        };
        let mut out = MxArray::from_handle(handle, "test_linear_ref_qmm").unwrap();
        if let Some(b) = additive_bias {
            out = out.add(b).unwrap();
        }
        if out.dtype().unwrap() != DType::BFloat16 {
            out = out.astype(DType::BFloat16).unwrap();
        }
        out
    };

    let assert_bf16_close = |label: &str,
                             got: &MxArray,
                             want: &MxArray,
                             rel_tol: f32,
                             abs_rel: f32,
                             abs_floor: f32| {
        assert_eq!(got.dtype().unwrap(), DType::BFloat16, "{label}: dtype");
        assert_eq!(
            got.shape().unwrap().as_ref(),
            want.shape().unwrap().as_ref(),
            "{label}: shape"
        );
        let gv = got
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let wv = want
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&g, &w) in gv.iter().zip(wv.iter()) {
            assert!(g.is_finite(), "{label}: non-finite output {g}");
            let d = (g - w).abs();
            max_abs = max_abs.max(d);
            max_ref = max_ref.max(w.abs());
            diff_sq += (d as f64) * (d as f64);
            ref_sq += (w as f64) * (w as f64);
        }
        let rel_l2 = (diff_sq / ref_sq.max(1e-12)).sqrt() as f32;
        let abs_tol = (abs_rel * max_ref).max(abs_floor);
        assert!(
            max_abs <= abs_tol && rel_l2 <= rel_tol,
            "{label}: diverged (max_abs={max_abs}, abs_tol={abs_tol}, max_ref={max_ref}, rel_l2={rel_l2}, rel_tol={rel_tol})"
        );
    };

    let quantize_raw = |w: &MxArray, group_size: i32, bits: i32, mode_c: &std::ffi::CStr| {
        let mut packed = std::ptr::null_mut();
        let mut scales = std::ptr::null_mut();
        let mut biases = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                w.as_raw_ptr(),
                group_size,
                bits,
                mode_c.as_ptr(),
                &mut packed,
                &mut scales,
                &mut biases,
            )
        };
        assert!(ok && !packed.is_null() && !scales.is_null());
        let packed = MxArray::from_handle(packed, "test_quantize_packed").unwrap();
        let scales = MxArray::from_handle(scales, "test_quantize_scales").unwrap();
        let biases = if biases.is_null() {
            None
        } else {
            Some(MxArray::from_handle(biases, "test_quantize_biases").unwrap())
        };
        (packed, scales, biases)
    };

    // 1. MXFP8 (bits=8, group_size=32): M=1, 4 -> mxfp8_few AND M=48 -> mxfp8_prefill.
    {
        let (k, n) = (256i64, 64i64);
        let w_bf16 = det_tensor(&[n, k], 160_001, 0.25)
            .astype(DType::BFloat16)
            .unwrap();
        let (packed, scales, biases) = quantize_raw(&w_bf16, 32, 8, c"mxfp8");
        assert!(biases.is_none());
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);
        let add_bias = det_tensor(&[n], 160_002, 0.25)
            .astype(DType::BFloat16)
            .unwrap();

        for &with_bias in &[false, true] {
            let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
            lin.load_quantized_mode(&packed, &scales, None, 32, 8, "mxfp8")
                .unwrap();
            lin.set_bias(with_bias.then_some(&add_bias)).unwrap();

            for &m in &[1i64, 4, 48] {
                let x = det_tensor(&[1, m, k], 160_100 + m as u64, 0.5)
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = lin.forward(&x).unwrap();
                let want = ref_qmm_bf16(
                    &x,
                    &packed,
                    &scales,
                    None,
                    32,
                    8,
                    c"mxfp8",
                    with_bias.then_some(&add_bias),
                );
                let label = format!("mxfp8 M={m} bias={with_bias}");
                assert_bf16_close(&label, &got, &want, 1.5e-2, 0.04, 0.05);
            }
        }
    }

    // 2. Affine Q8 (bits=8, group_size=32): scales in F32/BF16/F16, symmetric & affine, M=1, 4, 48.
    {
        let (k, n) = (256i64, 64i64);
        let w_f32 = det_tensor(&[n, k], 161_001, 0.25);
        let (aff_packed, aff_scales_f32, aff_biases_f32) = quantize_raw(&w_f32, 32, 8, c"affine");
        let aff_biases_f32 = aff_biases_f32.unwrap();

        // Deterministic packed uint32 codes for symmetric Q8 (`w = (q_u8 - 128) * s`).
        let mut sym_state = 0x51A8_F154_1234u64;
        let sym_words: Vec<u32> = (0..(n * (k / 4)) as usize)
            .map(|_| {
                sym_state = sym_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (sym_state >> 32) as u32
            })
            .collect();
        let sym_packed = MxArray::from_uint32(&sym_words, &[n, k / 4]).unwrap();
        let sym_scales_f32 = det_tensor(&[n, k / 32], 161_002, 0.02)
            .abs()
            .unwrap()
            .add_scalar(0.005)
            .unwrap();

        let add_bias = det_tensor(&[n], 161_003, 0.25)
            .astype(DType::BFloat16)
            .unwrap();

        for &scale_dt in &[DType::Float32, DType::BFloat16, DType::Float16] {
            let aff_scales = aff_scales_f32.astype(scale_dt).unwrap();
            let aff_biases = aff_biases_f32.astype(scale_dt).unwrap();
            let sym_scales = sym_scales_f32.astype(scale_dt).unwrap();
            let sym_biases = sym_scales
                .mul_scalar(-128.0)
                .unwrap()
                .astype(scale_dt)
                .unwrap();

            for &(kind, packed, scales, biases) in &[
                ("affine", &aff_packed, &aff_scales, &aff_biases),
                ("symmetric", &sym_packed, &sym_scales, &sym_biases),
            ] {
                for &with_bias in &[false, true] {
                    let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
                    lin.load_quantized_mode(packed, scales, Some(biases), 32, 8, "affine")
                        .unwrap();
                    lin.set_bias(with_bias.then_some(&add_bias)).unwrap();

                    for &m in &[1i64, 4, 48] {
                        let x = det_tensor(&[1, m, k], 161_100 + m as u64, 0.5)
                            .astype(DType::BFloat16)
                            .unwrap();
                        let got = lin.forward(&x).unwrap();
                        let want = ref_qmm_bf16(
                            &x,
                            packed,
                            scales,
                            Some(biases),
                            32,
                            8,
                            c"affine",
                            with_bias.then_some(&add_bias),
                        );
                        // M=48 with F16 scales (bias-free) hits `q8_prefill_cuda` exact BF16 MMA (`gs_shift = -2`).
                        let (rel_tol, abs_rel, abs_floor) = (1.0e-2, 0.04, 0.05);
                        let label = format!("q8_{kind} scales={scale_dt:?} M={m} bias={with_bias}");
                        assert_bf16_close(&label, &got, &want, rel_tol, abs_rel, abs_floor);

                        // Also verify CUDA `biases = None` symmetric Q8 kernels directly against
                        // the same `mlx_quantized_matmul(..., Some(-128 * scales))` reference.
                        if kind == "symmetric"
                            && !with_bias
                            && mlx_core::accelerator::cuda_ops_available()
                        {
                            if m <= 32 {
                                let sym_out =
                                    mlx_core::kernels::linear::test_hooks::affine_bf16_matmul_few(
                                        &x, packed, scales, None, 32, 8,
                                    )
                                    .unwrap()
                                    .expect("CUDA symmetric Q8 few must dispatch");
                                assert_bf16_close(
                                    &format!("{label} (biases=None few)"),
                                    &sym_out,
                                    &want,
                                    1.0e-2,
                                    0.04,
                                    0.05,
                                );
                            } else if scale_dt == DType::Float16
                                && let Some(sym_out) =
                                    mlx_core::kernels::linear::test_hooks::q8_prefill_cuda(
                                        &x, packed, scales, None, -1, false,
                                    )
                                    .unwrap()
                            {
                                assert_bf16_close(
                                    &format!("{label} (biases=None prefill)"),
                                    &sym_out,
                                    &want,
                                    2.0e-2,
                                    0.08,
                                    0.1,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Affine Q4 (bits=4, group_size=64, K=1024, N=64, BF16 scales & biases): M=1, 4.
    {
        let (k, n) = (1024i64, 64i64);
        let w_bf16 = det_tensor(&[n, k], 162_001, 0.25)
            .astype(DType::BFloat16)
            .unwrap();
        let (packed, scales, biases) = quantize_raw(&w_bf16, 64, 4, c"affine");
        let scales = scales.astype(DType::BFloat16).unwrap();
        let biases = biases.unwrap().astype(DType::BFloat16).unwrap();
        let add_bias = det_tensor(&[n], 162_002, 0.25)
            .astype(DType::BFloat16)
            .unwrap();

        for &with_bias in &[false, true] {
            let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
            lin.load_quantized_mode(&packed, &scales, Some(&biases), 64, 4, "affine")
                .unwrap();
            lin.set_bias(with_bias.then_some(&add_bias)).unwrap();

            for &m in &[1i64, 4] {
                let x = det_tensor(&[1, m, k], 162_100 + m as u64, 0.5)
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = lin.forward(&x).unwrap();
                let want = ref_qmm_bf16(
                    &x,
                    &packed,
                    &scales,
                    Some(&biases),
                    64,
                    4,
                    c"affine",
                    with_bias.then_some(&add_bias),
                );
                let label = format!("q4_g64 M={m} bias={with_bias}");
                assert_bf16_close(&label, &got, &want, 1.0e-2, 0.04, 0.05);
            }
        }
    }

    // 4. Affine Q8 F32/F16 sidecars WITH additive cancellation bias:
    //    `x @ W^T == 257.0`, `bias == -256.0` -> FP32 promotion before bias yields `1.0`,
    //    whereas rounding `257.0` to BF16 first (`256.0`) would cancel to `0.0`.
    {
        let (k, n) = (256i64, 64i64);
        // Every quantized weight byte is 1 with scale=1.0, bias_q=0.0 -> W[r, c] == 1.0 exactly.
        let packed =
            MxArray::from_uint32(&vec![0x0101_0101u32; (n * (k / 4)) as usize], &[n, k / 4])
                .unwrap();
        let scales_f32 = MxArray::ones(&[n, k / 32], Some(DType::Float32)).unwrap();
        let q_biases_f32 = MxArray::zeros(&[n, k / 32], Some(DType::Float32)).unwrap();
        let add_bias = MxArray::from_float32(&vec![-256.0f32; n as usize], &[n])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        for &scale_dt in &[DType::Float32, DType::Float16] {
            let scales = scales_f32.astype(scale_dt).unwrap();
            let q_biases = q_biases_f32.astype(scale_dt).unwrap();
            let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
            lin.load_quantized_mode(&packed, &scales, Some(&q_biases), 32, 8, "affine")
                .unwrap();
            lin.set_bias(Some(&add_bias)).unwrap();

            for &m in &[1i64, 4, 48] {
                let mut row = vec![1.0f32; k as usize];
                row[0] = 2.0f32; // 2.0 + 255 * 1.0 == 257.0 exactly
                let x_vals: Vec<f32> = (0..m).flat_map(|_| row.iter().copied()).collect();
                let x = MxArray::from_float32(&x_vals, &[1, m, k])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                let got = lin.forward(&x).unwrap();
                let want = ref_qmm_bf16(
                    &x,
                    &packed,
                    &scales,
                    Some(&q_biases),
                    32,
                    8,
                    c"affine",
                    Some(&add_bias),
                );
                let label = format!("q8_cancel_bias scales={scale_dt:?} M={m}");
                assert_eq!(got.dtype().unwrap(), DType::BFloat16, "{label}: dtype");
                let diff = max_abs_diff(&got, &want);
                assert!(
                    diff < 1e-3,
                    "{label}: diverged from FP32-promoted reference (max_abs_diff={diff})"
                );
                let gv = got
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                for (idx, &val) in gv.iter().enumerate() {
                    assert!(
                        (val - 1.0).abs() < 1e-3,
                        "{label}: elem {idx} expected ~1.0 (not 0.0 BF16 cancellation), got {val}"
                    );
                }
            }
        }
    }

    // 5. Affine Q8 F16 sidecars prefill (`M=48, K=256`) with an outlier activation:
    //    `x = [1.0, 1/512, 1/512, ...]` and `W = [0.0, 1.0, 1.0, ...]` -> exact dot product
    //    is `255/512 ≈ 0.498046875`. Dynamic INT8 activation quantization (`gs_shift=-1`)
    //    would round `1/512` to 0 and erase the output to `0.0`; `gs_shift=-2` (BF16 MMA)
    //    preserves `~0.498`.
    {
        let (m, k, n) = (48i64, 256i64, 64i64);
        let words_per_row = (k / 4) as usize;
        let mut words = vec![0x0101_0101u32; (n as usize) * words_per_row];
        for r in 0..(n as usize) {
            // Byte 0 = 0 (ignores outlier x[0]=1.0); bytes 1..3 = 1.
            words[r * words_per_row] = 0x0101_0100u32;
        }
        let packed = MxArray::from_uint32(&words, &[n, k / 4]).unwrap();
        let scales = MxArray::ones(&[n, k / 32], Some(DType::Float16)).unwrap();
        let q_biases = MxArray::zeros(&[n, k / 32], Some(DType::Float16)).unwrap();

        let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
        lin.load_quantized_mode(&packed, &scales, Some(&q_biases), 32, 8, "affine")
            .unwrap();

        let mut row = vec![1.0f32 / 512.0f32; k as usize];
        row[0] = 1.0f32;
        let x_vals: Vec<f32> = (0..m).flat_map(|_| row.iter().copied()).collect();
        let x = MxArray::from_float32(&x_vals, &[1, m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let got = lin.forward(&x).unwrap();
        let want = ref_qmm_bf16(
            &x,
            &packed,
            &scales,
            Some(&q_biases),
            32,
            8,
            c"affine",
            None,
        );
        let expected_val = 255.0f32 / 512.0f32;
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 1e-2,
            "q8_outlier_prefill: diverged from reference (max_abs_diff={diff})"
        );
        let gv = got
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (idx, &val) in gv.iter().enumerate() {
            assert!(
                (val - expected_val).abs() < 1e-2,
                "q8_outlier_prefill: elem {idx} expected ~{expected_val} (not INT8-erased 0.0), got {val}"
            );
        }
    }

    // 6. MXFP8 prefill >= 128 rows (`M=160, K=256, N=128`) with close activation pairs
    //    (`1.0625` vs `1.0`) and alternating `W = [+1.0, -1.0, ...]`: exact dot product
    //    is `128 * (1.0625 - 1.0) = 8.0`. E4M3 activation requantization (cuBLASLt MXFP8
    //    under `Mxfp8PrefillMode::Auto` on Blackwell) rounds `1.0625` to `1.0` and collapses
    //    the output to `0.0`; `Mxfp8PrefillMode::Bf16Tc` preserves full BF16 precision (`8.0`).
    {
        let (m, k, n) = (160i64, 256i64, 128i64);
        let w_row: Vec<f32> = (0..k as usize)
            .map(|i| if i % 2 == 0 { 1.0f32 } else { -1.0f32 })
            .collect();
        let w_vals: Vec<f32> = (0..n).flat_map(|_| w_row.iter().copied()).collect();
        let w_bf16 = MxArray::from_float32(&w_vals, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (packed, scales, biases) = quantize_raw(&w_bf16, 32, 8, c"mxfp8");
        assert!(biases.is_none());
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);

        let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
        lin.load_quantized_mode(&packed, &scales, None, 32, 8, "mxfp8")
            .unwrap();

        let x_row: Vec<f32> = (0..k as usize)
            .map(|i| if i % 2 == 0 { 1.0625f32 } else { 1.0f32 })
            .collect();
        let x_vals: Vec<f32> = (0..m).flat_map(|_| x_row.iter().copied()).collect();
        let x = MxArray::from_float32(&x_vals, &[1, m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let got = lin.forward(&x).unwrap();
        let want = ref_qmm_bf16(&x, &packed, &scales, None, 32, 8, c"mxfp8", None);
        let expected_val = (k as f32 / 2.0) * (1.0625f32 - 1.0f32);
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        assert_eq!(got.shape().unwrap().as_ref(), &[1, m, n]);
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 1e-2,
            "mxfp8_bf16tc_prefill_m160: diverged from reference (max_abs_diff={diff})"
        );
        let gv = got
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (idx, &val) in gv.iter().enumerate() {
            assert!(
                (val - expected_val).abs() < 1e-2,
                "mxfp8_bf16tc_prefill_m160: elem {idx} expected ~{expected_val} (not E4M3-collapsed 0.0), got {val}"
            );
        }
    }

    // 7. `value_and_grad` through a frozen quantized MXFP8 `Linear` (`M=4, K=64, N=32`, BF16 input):
    //    must bypass forward-only CUDA quantized kernels while grad tracing is active and produce
    //    finite, non-zero activation gradients.
    {
        let (m, k, n) = (4i64, 64i64, 32i64);
        let w_bf16 = det_tensor(&[n, k], 163_001, 0.25)
            .astype(DType::BFloat16)
            .unwrap();
        let (packed, scales, biases) = quantize_raw(&w_bf16, 32, 8, c"mxfp8");
        assert!(biases.is_none());

        let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
        lin.load_quantized_mode(&packed, &scales, None, 32, 8, "mxfp8")
            .unwrap();

        let x = det_tensor(&[1, m, k], 163_002, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let (loss, grads) = mlx_core::autograd::value_and_grad(vec![&x], move |params| {
            let y = lin.forward(&params[0])?;
            y.astype(DType::Float32)?.square()?.sum(None, None)
        })
        .unwrap();
        let loss_val = loss.item_at_float32(0).unwrap();
        assert!(
            loss_val.is_finite() && loss_val > 0.0,
            "mxfp8 linear autograd loss must be finite & positive, got {loss_val}"
        );
        assert_eq!(grads.len(), 1);
        let grad_vals = grads[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(grad_vals.len(), (m * k) as usize);
        assert!(
            grad_vals.iter().all(|v| v.is_finite()),
            "mxfp8 linear autograd dX contains non-finite values"
        );
        let max_abs = grad_vals.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            max_abs > 1e-6,
            "mxfp8 linear autograd dX unexpectedly zero (max_abs={max_abs})"
        );
    }
}

#[test]
fn test_wave1_qk_norm_rope_kv_store_ext_and_bthd_parity() {
    use mlx_core::accelerator::cuda_ops_available;
    use mlx_core::transformer::KVCache;
    use mlx_core::transformer::kv_cache::KvBlock;

    if !cuda_ops_available() {
        return;
    }
    let _tf32 = DisableTf32Guard::new();

    struct Case {
        name: &'static str,
        dt: DType,
        b: i64,
        d: i64,
        hq: i64,
        hkv: i64,
        t: i64,
        kv_offset: i32,
        rope_offset: i32,
        rope_base: f32,
        rope_dims: i32,
        traditional: bool,
        apply_norm: bool,
        q_out_bthd: bool,
        seed: u64,
    }

    let cases = [
        // S2-Pro Slow-AR (T=1 decode & T=4 prefill/chunk)
        Case {
            name: "s2_pro_slow_ar_t1",
            dt: DType::BFloat16,
            b: 1,
            d: 128,
            hq: 32,
            hkv: 8,
            t: 1,
            kv_offset: 7,
            rope_offset: 7,
            rope_base: 1_000_000.0,
            rope_dims: 128,
            traditional: true,
            apply_norm: true,
            q_out_bthd: false,
            seed: 201_001,
        },
        Case {
            name: "s2_pro_slow_ar_t4",
            dt: DType::BFloat16,
            b: 1,
            d: 128,
            hq: 32,
            hkv: 8,
            t: 4,
            kv_offset: 0,
            rope_offset: 0,
            rope_base: 1_000_000.0,
            rope_dims: 128,
            traditional: true,
            apply_norm: true,
            q_out_bthd: false,
            seed: 201_101,
        },
        // S2-Pro Fast-AR (T=2 initial prompt & T=1 codebook decode)
        Case {
            name: "s2_pro_fast_ar_t2",
            dt: DType::BFloat16,
            b: 1,
            d: 128,
            hq: 32,
            hkv: 8,
            t: 2,
            kv_offset: 0,
            rope_offset: 0,
            rope_base: 1_000_000.0,
            rope_dims: 128,
            traditional: true,
            apply_norm: false,
            q_out_bthd: false,
            seed: 201_201,
        },
        Case {
            name: "s2_pro_fast_ar_t1",
            dt: DType::BFloat16,
            b: 1,
            d: 128,
            hq: 32,
            hkv: 8,
            t: 1,
            kv_offset: 2,
            rope_offset: 2,
            rope_base: 1_000_000.0,
            rope_dims: 128,
            traditional: true,
            apply_norm: false,
            q_out_bthd: false,
            seed: 201_301,
        },
        // DAC F32 sliding-window with decoupled kv_offset != rope_offset
        Case {
            name: "dac_f32_sliding_window",
            dt: DType::Float32,
            b: 1,
            d: 64,
            hq: 16,
            hkv: 16,
            t: 4,
            kv_offset: 127,
            rope_offset: 255,
            rope_base: 10_000.0,
            rope_dims: 64,
            traditional: true,
            apply_norm: false,
            q_out_bthd: false,
            seed: 201_401,
        },
        // AudioEncoder streaming with decoupled kv_offset != rope_offset (production BHSD)
        Case {
            name: "audio_encoder_streaming_bhsd",
            dt: DType::BFloat16,
            b: 1,
            d: 64,
            hq: 20,
            hkv: 20,
            t: 13,
            kv_offset: 13,
            rope_offset: 65,
            rope_base: 10_000.0,
            rope_dims: 64,
            traditional: true,
            apply_norm: false,
            q_out_bthd: false,
            seed: 201_451,
        },
        // AudioEncoder streaming with decoupled kv_offset != rope_offset AND q_out_bthd=true
        Case {
            name: "audio_encoder_streaming_bthd",
            dt: DType::BFloat16,
            b: 1,
            d: 64,
            hq: 20,
            hkv: 20,
            t: 13,
            kv_offset: 13,
            rope_offset: 65,
            rope_base: 10_000.0,
            rope_dims: 64,
            traditional: true,
            apply_norm: false,
            q_out_bthd: true,
            seed: 201_501,
        },
        // Generic D=96, Float32, split-half RoPE (traditional=false), apply_norm=true
        Case {
            name: "generic_d96_f32_split_half",
            dt: DType::Float32,
            b: 2,
            d: 96,
            hq: 8,
            hkv: 4,
            t: 3,
            kv_offset: 5,
            rope_offset: 11,
            rope_base: 10_000.0,
            rope_dims: 96,
            traditional: false,
            apply_norm: true,
            q_out_bthd: false,
            seed: 201_601,
        },
        // Generic D=96, Float32, split-half RoPE with q_out_bthd=true zero-copy verification
        Case {
            name: "generic_d96_f32_split_half_bthd",
            dt: DType::Float32,
            b: 1,
            d: 96,
            hq: 8,
            hkv: 4,
            t: 3,
            kv_offset: 5,
            rope_offset: 11,
            rope_base: 10_000.0,
            rope_dims: 96,
            traditional: false,
            apply_norm: true,
            q_out_bthd: true,
            seed: 201_701,
        },
    ];

    let eps = 1e-6f32;
    for c in &cases {
        // Strided QKV slices along axis 2 (`[B, T, Hq + 2*Hkv, D]`), matching production QKV proj.
        let qkv = det_tensor(&[c.b, c.t, c.hq + 2 * c.hkv, c.d], c.seed, 0.7)
            .astype(c.dt)
            .unwrap();
        let q_bthd = qkv.slice_axis(2, 0, c.hq).unwrap();
        let k_bthd = qkv.slice_axis(2, c.hq, c.hq + c.hkv).unwrap();
        let v_bthd = qkv.slice_axis(2, c.hq + c.hkv, c.hq + 2 * c.hkv).unwrap();

        let (q_w, k_w) = if c.apply_norm {
            let qw = det_tensor(&[c.d], c.seed + 1, 0.25)
                .add_scalar(1.0)
                .unwrap()
                .astype(c.dt)
                .unwrap();
            let kw = det_tensor(&[c.d], c.seed + 2, 0.25)
                .add_scalar(1.0)
                .unwrap()
                .astype(c.dt)
                .unwrap();
            (Some(qw), Some(kw))
        } else {
            (None, None)
        };

        let mut cache_fused = KVCache::new();
        let mut cache_ref = KVCache::new();
        if c.kv_offset > 0 {
            let pre_k = det_tensor(&[c.b, c.hkv, i64::from(c.kv_offset), c.d], c.seed + 3, 0.5)
                .astype(c.dt)
                .unwrap();
            let pre_v = det_tensor(&[c.b, c.hkv, i64::from(c.kv_offset), c.d], c.seed + 4, 0.5)
                .astype(c.dt)
                .unwrap();
            cache_fused
                .store_block(&KvBlock::Bf16 {
                    keys: pre_k.clone(),
                    values: pre_v.clone(),
                })
                .unwrap();
            cache_ref
                .store_block(&KvBlock::Bf16 {
                    keys: pre_k,
                    values: pre_v,
                })
                .unwrap();
            MxArray::eval_arrays(&[
                cache_fused.keys_ref().unwrap(),
                cache_fused.values_ref().unwrap(),
                cache_ref.keys_ref().unwrap(),
                cache_ref.values_ref().unwrap(),
            ])
            .unwrap();
        }
        assert_eq!(cache_fused.get_offset(), c.kv_offset, "{}", c.name);

        // Unfused reference: transpose -> optional RMSNorm -> RoPE(rope_offset) -> store_block
        let mut ref_q = q_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
        let mut ref_k = k_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
        let ref_v = v_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
        if c.apply_norm {
            let qn = RMSNorm::from_weight(q_w.as_ref().unwrap(), Some(f64::from(eps))).unwrap();
            let kn = RMSNorm::from_weight(k_w.as_ref().unwrap(), Some(f64::from(eps))).unwrap();
            ref_q = qn.forward(&ref_q).unwrap();
            ref_k = kn.forward(&ref_k).unwrap();
        }
        let rope = RoPE::new(
            c.rope_dims,
            Some(c.traditional),
            Some(f64::from(c.rope_base)),
            Some(1.0),
        );
        ref_q = rope.forward(&ref_q, Some(c.rope_offset)).unwrap();
        ref_k = rope.forward(&ref_k, Some(c.rope_offset)).unwrap();
        cache_ref
            .store_block(&KvBlock::Bf16 {
                keys: ref_k,
                values: ref_v,
            })
            .unwrap();
        let total_len = i64::from(c.kv_offset) + c.t;
        let ref_k_all = cache_ref
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, total_len)
            .unwrap();
        let ref_v_all = cache_ref
            .values_ref()
            .unwrap()
            .slice_axis(2, 0, total_len)
            .unwrap();

        // Fused CUDA path
        let (got_q, got_k_all, got_v_all) = cache_fused
            .qk_norm_rope_update_and_fetch_ext(
                &q_bthd,
                &k_bthd,
                &v_bthd,
                q_w.as_ref(),
                k_w.as_ref(),
                c.rope_offset,
                eps,
                c.rope_base,
                1.0,
                c.rope_dims,
                c.traditional,
                c.q_out_bthd,
            )
            .unwrap()
            .unwrap_or_else(|| {
                panic!(
                    "{}: qk_norm_rope_update_and_fetch_ext returned None on CUDA",
                    c.name
                )
            });

        assert_eq!(cache_fused.get_offset(), total_len as i32, "{}", c.name);
        assert_eq!(
            got_q.shape().unwrap().as_ref(),
            &[c.b, c.hq, c.t, c.d],
            "{}: q logical shape",
            c.name
        );
        assert_eq!(
            got_k_all.shape().unwrap().as_ref(),
            &[c.b, c.hkv, total_len, c.d],
            "{}: k shape",
            c.name
        );
        assert_eq!(
            got_v_all.shape().unwrap().as_ref(),
            &[c.b, c.hkv, total_len, c.d],
            "{}: v shape",
            c.name
        );
        assert_eq!(got_q.dtype().unwrap(), c.dt, "{}: q dtype", c.name);
        assert_eq!(got_k_all.dtype().unwrap(), c.dt, "{}: k dtype", c.name);
        assert_eq!(got_v_all.dtype().unwrap(), c.dt, "{}: v dtype", c.name);

        let tol = if c.dt == DType::Float32 { 1e-4 } else { 1e-2 };
        let dq = max_abs_diff(&ref_q, &got_q);
        let dk = max_abs_diff(&ref_k_all, &got_k_all);
        let dv = max_abs_diff(&ref_v_all, &got_v_all);
        assert!(
            dq < tol && dk < tol && dv < tol,
            "{}: parity mismatch (dq={dq}, dk={dk}, dv={dv}, tol={tol})",
            c.name
        );

        // Verify zero-copy BTHD physical layout when `q_out_bthd == true && T > 1 && Hq > 1`.
        if c.q_out_bthd && c.t > 1 && c.hq > 1 {
            let q_bthd_flat = got_q
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap()
                .reshape(&[c.b, c.t, c.hq * c.d])
                .unwrap();
            MxArray::eval_arrays(&[&got_q, &q_bthd_flat]).unwrap();
            assert!(
                !got_q.buffer_ptr().is_null() && got_q.buffer_ptr() == q_bthd_flat.buffer_ptr(),
                "{}: q_out_bthd=true must share backing buffer across transpose+reshape (q={:?}, flat={:?})",
                c.name,
                got_q.buffer_ptr(),
                q_bthd_flat.buffer_ptr()
            );
            let ref_q_flat = ref_q
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap()
                .reshape(&[c.b, c.t, c.hq * c.d])
                .unwrap();
            let dflat = max_abs_diff(&ref_q_flat, &q_bthd_flat);
            assert!(
                dflat < tol,
                "{}: BTHD flattened Q diverged (diff={dflat}, tol={tol})",
                c.name
            );
        }
    }

    // Also verify `RoPE::fused_qk_norm_rope` (BHSD, AudioEncoder offline path: T=39, H=20, D=64)
    // matches unfused transpose + RoPE::forward.
    {
        let (b, t, h, d) = (1i64, 39i64, 20i64, 64i64);
        let q_bthd = det_tensor(&[b, t, h, d], 201_901, 0.7)
            .astype(DType::BFloat16)
            .unwrap();
        let k_bthd = det_tensor(&[b, t, h, d], 201_902, 0.7)
            .astype(DType::BFloat16)
            .unwrap();
        let rope = RoPE::new(d as i32, Some(true), Some(10_000.0), Some(1.0));
        let offsets = MxArray::from_int32(&[0], &[1]).unwrap();
        let (q_got, k_got) = rope
            .fused_qk_norm_rope(&q_bthd, &k_bthd, None, None, &offsets)
            .unwrap()
            .expect("fused_qk_norm_rope must dispatch on CUDA");
        let q_ref = rope
            .forward(&q_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap(), Some(0))
            .unwrap();
        let k_ref = rope
            .forward(&k_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap(), Some(0))
            .unwrap();
        assert_eq!(q_got.shape().unwrap().as_ref(), &[b, h, t, d]);
        assert_eq!(k_got.shape().unwrap().as_ref(), &[b, h, t, d]);
        assert!(max_abs_diff(&q_ref, &q_got) < 1e-2);
        assert!(max_abs_diff(&k_ref, &k_got) < 1e-2);
    }
}

#[test]
fn test_wave1_sdpa_small_k_bthd_and_dac_fused_ops_parity() {
    use mlx_core::accelerator::cuda_ops_available;
    use mlx_core::array::{scaled_dot_product_attention, scaled_dot_product_attention_causal};
    use mlx_core::nn::Conv1d;
    use mlx_core::nn::causal_conv::{CausalConv1d, CausalTransposeConv1d, ConvState};

    let _tf32 = DisableTf32Guard::new();
    let has_cuda = cuda_ops_available();

    // 1. `sdpa_few_bthd` via `mlx_sdpa_tc_few_masked_bthd_cuda` across small-K / GQA / D=128,256.
    if has_cuda {
        let (hq, hkv) = (32i64, 8i64);
        let mut idx = 0u64;
        for &d in &[128i64, 256] {
            let scale = (1.0 / (d as f64).sqrt()) as f32;
            for &q_len in &[1i64, 2, 4] {
                for &k_len in &[2i64, 3, 10, 32, 64] {
                    for &is_causal in &[false, true] {
                        if is_causal && k_len < q_len {
                            continue;
                        }
                        idx += 1;
                        let s = 210_000 + idx * 17;
                        let label =
                            format!("sdpa_few_bthd D={d} Q={q_len} K={k_len} causal={is_causal}");
                        let q = det_tensor(&[1, hq, q_len, d], s + 1, 0.5)
                            .astype(DType::BFloat16)
                            .unwrap();
                        let k = det_tensor(&[1, hkv, k_len, d], s + 2, 0.5)
                            .astype(DType::BFloat16)
                            .unwrap();
                        let v = det_tensor(&[1, hkv, k_len, d], s + 3, 0.5)
                            .astype(DType::BFloat16)
                            .unwrap();

                        let handle = unsafe {
                            mlx_sys::mlx_sdpa_tc_few_masked_bthd_cuda(
                                q.as_raw_ptr(),
                                k.as_raw_ptr(),
                                v.as_raw_ptr(),
                                std::ptr::null_mut(),
                                scale,
                                is_causal,
                            )
                        };
                        assert!(!handle.is_null(), "{label}: CUDA kernel declined contract");
                        let got = MxArray::from_handle(handle, "test_sdpa_few_bthd").unwrap();
                        assert_eq!(got.dtype().unwrap(), DType::BFloat16, "{label}: dtype");
                        assert_eq!(
                            got.shape().unwrap().as_ref(),
                            &[1, q_len, hq * d],
                            "{label}: shape"
                        );

                        let ref_bhqd = if is_causal {
                            scaled_dot_product_attention_causal(&q, &k, &v, f64::from(scale))
                                .unwrap()
                        } else {
                            scaled_dot_product_attention(&q, &k, &v, f64::from(scale), None)
                                .unwrap()
                        };
                        let want = ref_bhqd
                            .transpose(Some(&[0, 2, 1, 3]))
                            .unwrap()
                            .reshape(&[1, q_len, hq * d])
                            .unwrap();
                        let diff = max_abs_diff(&got, &want);
                        assert!(
                            diff < 2e-2,
                            "{label}: diverged from reference SDPA+transpose+reshape (max_abs_diff={diff})"
                        );
                    }
                }
            }
        }
    }

    // 2. `mlx_causal_depthwise_conv1d_cuda`: k=7, C=1024, T in [4, 8, 16] (including T=4 < k-1=6),
    //    with & without history and bias, F32 & BF16, vs true unfused Conv1d reference.
    if has_cuda {
        let (k, c) = (7i64, 1024i64);
        let hist_len = k - 1;
        let mut idx = 0u64;
        for &dt in &[DType::Float32, DType::BFloat16] {
            let tol = if dt == DType::Float32 { 1e-5 } else { 2e-2 };
            for &t in &[4i64, 8, 16] {
                for &has_history in &[false, true] {
                    for &has_bias in &[false, true] {
                        idx += 1;
                        let s = 220_000 + idx * 19;
                        let label =
                            format!("dwconv1d dt={dt:?} T={t} hist={has_history} bias={has_bias}");
                        let x = det_tensor(&[1, t, c], s + 1, 0.5).astype(dt).unwrap();
                        let weight = det_tensor(&[c, k, 1], s + 2, 0.3).astype(dt).unwrap();
                        let hist = has_history.then(|| {
                            det_tensor(&[1, hist_len, c], s + 3, 0.5)
                                .astype(dt)
                                .unwrap()
                        });
                        let bias =
                            has_bias.then(|| det_tensor(&[c], s + 4, 0.25).astype(dt).unwrap());

                        // Direct CUDA fused op
                        let mut out_ptr = std::ptr::null_mut();
                        let mut next_hist_ptr = std::ptr::null_mut();
                        let ok = unsafe {
                            mlx_sys::mlx_causal_depthwise_conv1d_cuda(
                                x.as_raw_ptr(),
                                hist.as_ref()
                                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                                weight.as_raw_ptr(),
                                bias.as_ref()
                                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                                &mut out_ptr,
                                &mut next_hist_ptr,
                            )
                        };
                        assert!(
                            ok && !out_ptr.is_null() && !next_hist_ptr.is_null(),
                            "{label}: mlx_causal_depthwise_conv1d_cuda declined contract"
                        );
                        let got_out = MxArray::from_handle(out_ptr, "test_dwconv:out").unwrap();
                        let got_hist =
                            MxArray::from_handle(next_hist_ptr, "test_dwconv:next_hist").unwrap();

                        // True unfused Conv1d reference (does not route through fused CUDA kernel)
                        let ref_conv = Conv1d::from_weights(
                            &weight,
                            bias.as_ref(),
                            Some(1),
                            Some(0),
                            Some(1),
                            Some(c as u32),
                        )
                        .unwrap();
                        let x_pad = match &hist {
                            Some(h) => MxArray::concatenate_many(vec![h, &x], Some(1)).unwrap(),
                            None => x.pad(&[0, 0, hist_len as i32, 0, 0, 0], 0.0).unwrap(),
                        };
                        let ref_hist = x_pad
                            .slice_axis(1, t, t + hist_len)
                            .unwrap()
                            .deep_copy()
                            .unwrap();
                        let mut ref_out = ref_conv.forward_without_bias(&x_pad).unwrap();
                        if let Some(ref b) = bias {
                            ref_out = ref_out.add(b).unwrap();
                        }

                        assert_eq!(got_out.shape().unwrap().as_ref(), &[1, t, c], "{label}");
                        assert_eq!(
                            got_hist.shape().unwrap().as_ref(),
                            &[1, hist_len, c],
                            "{label}"
                        );
                        let dout = max_abs_diff(&got_out, &ref_out);
                        let dhist = max_abs_diff(&got_hist, &ref_hist);
                        assert!(
                            dout < tol && dhist < tol,
                            "{label}: mismatch vs unfused Conv1d (dout={dout}, dhist={dhist}, tol={tol})"
                        );

                        // Also verify CausalConv1d::step wrapper matches unfused reference.
                        let layer = CausalConv1d::new(&weight, bias.as_ref(), 1, c as u32).unwrap();
                        let mut st = ConvState {
                            history: hist.clone(),
                        };
                        let wrap_out = layer.step(&x, &mut st).unwrap();
                        let wrap_hist = st.history.unwrap();
                        assert!(
                            max_abs_diff(&wrap_out, &ref_out) < tol
                                && max_abs_diff(&wrap_hist, &ref_hist) < tol,
                            "{label}: CausalConv1d::step wrapper mismatch"
                        );
                    }
                }
            }
        }
    }

    // Pure-MLX reference for F32 SnakeBeta: `z + sin(z * alpha)^2 * inv_beta`.
    let ref_snake_f32 = |z: &MxArray, alpha: &MxArray, inv_beta: &MxArray| -> MxArray {
        let s = z.mul(alpha).unwrap().sin().unwrap();
        z.add(&s.mul(&s).unwrap().mul(inv_beta).unwrap()).unwrap()
    };

    // 3a. `CausalTransposeOverlapAdd` & `CausalTransposeOverlapAddSnake` vs pure-MLX reference,
    //     covering BOTH `float4`-eligible aligned shapes (`C=192, S=4` and `C=96, S=2`) AND
    //     non-multiple-of-4 scalar fallback shape (`C=30, S=4`).
    for &(case_idx, stride, in_ch, out_ch) in &[
        (0u64, 4i32, 64i64, 192i64),
        (1u64, 2i32, 64i64, 96i64),
        (2u64, 4i32, 32i64, 30i64),
    ] {
        let kernel = i64::from(stride) * 2;
        let stride_i64 = i64::from(stride);
        for &has_bias in &[false, true] {
            let s = 230_000 + case_idx * 1000 + u64::from(has_bias) * 100;
            let weight = det_tensor(&[out_ch, kernel, in_ch], s + 1, 0.25);
            let bias = has_bias.then(|| det_tensor(&[out_ch], s + 2, 0.2));
            let alpha = det_tensor(&[out_ch], s + 3, 0.5)
                .abs()
                .unwrap()
                .add_scalar(0.5)
                .unwrap();
            let inv_alpha = alpha.add_scalar(1e-9).unwrap().reciprocal().unwrap();

            let tconv = CausalTransposeConv1d::new(weight, bias.clone(), stride).unwrap();
            let mut st_fused = ConvState::default();
            let mut st_step = ConvState::default();
            let mut ref_prev_tail: Option<MxArray> = None;

            // Run 2 streaming chunks: chunk 0 has `tail = None`, chunk 1 has `tail = Some(...)`.
            for (chunk_idx, &frames) in [4i64, 8].iter().enumerate() {
                let label = format!(
                    "overlap_add_snake C={out_ch} S={stride} bias={has_bias} chunk={chunk_idx} frames={frames}"
                );
                let x = det_tensor(&[1, frames, in_ch], s + 10 + chunk_idx as u64, 0.5);

                // Ground-truth pure-MLX overlap-add + SnakeBeta reference (independent of CUDA float4).
                let y = x
                    .reshape(&[frames, in_ch])
                    .unwrap()
                    .matmul(tconv.gemm_weight_ref().unwrap())
                    .unwrap()
                    .reshape(&[1, frames, 2, stride_i64, out_ch])
                    .unwrap();
                let y0 = y
                    .slice_axis(2, 0, 1)
                    .unwrap()
                    .reshape(&[1, frames, stride_i64, out_ch])
                    .unwrap();
                let y1 = y
                    .slice_axis(2, 1, 2)
                    .unwrap()
                    .reshape(&[1, frames, stride_i64, out_ch])
                    .unwrap();
                let prev_first = match &ref_prev_tail {
                    Some(t) => t.reshape(&[1, 1, stride_i64, out_ch]).unwrap(),
                    None => {
                        MxArray::zeros(&[1, 1, stride_i64, out_ch], Some(DType::Float32)).unwrap()
                    }
                };
                let prev_all = if frames > 1 {
                    let y1_prev = y1.slice_axis(1, 0, frames - 1).unwrap();
                    MxArray::concatenate(&prev_first, &y1_prev, 1).unwrap()
                } else {
                    prev_first
                };
                let mut emit_ref = y0
                    .add(&prev_all)
                    .unwrap()
                    .reshape(&[1, frames * stride_i64, out_ch])
                    .unwrap();
                if let Some(ref b) = bias {
                    emit_ref = emit_ref.add(b).unwrap();
                }
                let tail_ref = y1
                    .slice_axis(1, frames - 1, frames)
                    .unwrap()
                    .reshape(&[1, stride_i64, out_ch])
                    .unwrap();
                let snake_ref = ref_snake_f32(&emit_ref, &alpha, &inv_alpha);

                let emit_step = tconv.step(&x, &mut st_step).unwrap();
                let (emit_fused, snake_fused) = tconv
                    .step_fused_snake(&x, &mut st_fused, &alpha, &inv_alpha)
                    .unwrap();

                let dstep = max_abs_diff(&emit_step, &emit_ref);
                let dstep_tail = max_abs_diff(st_step.history.as_ref().unwrap(), &tail_ref);
                let demit = max_abs_diff(&emit_fused, &emit_ref);
                let dsnake = max_abs_diff(&snake_fused, &snake_ref);
                let dtail = max_abs_diff(st_fused.history.as_ref().unwrap(), &tail_ref);
                assert!(
                    dstep < 1e-5
                        && dstep_tail < 1e-5
                        && demit < 1e-5
                        && dsnake < 1e-5
                        && dtail < 1e-5,
                    "{label}: diverged vs pure-MLX ref (dstep={dstep}, dstep_tail={dstep_tail}, demit={demit}, dsnake={dsnake}, dtail={dtail})"
                );

                // On CUDA, also directly test `mlx_causal_transpose_overlap_add_snake` with
                // `out_emit = null_mut()` (dead-emit-skip variant).
                if has_cuda {
                    let mut out_snake = std::ptr::null_mut();
                    let mut out_tail = std::ptr::null_mut();
                    let ok = unsafe {
                        mlx_sys::mlx_causal_transpose_overlap_add_snake(
                            y.as_raw_ptr(),
                            ref_prev_tail
                                .as_ref()
                                .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                            bias.as_ref()
                                .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                            alpha.as_raw_ptr(),
                            inv_alpha.as_raw_ptr(),
                            std::ptr::null_mut(),
                            &mut out_snake,
                            &mut out_tail,
                        )
                    };
                    assert!(
                        ok && !out_snake.is_null() && !out_tail.is_null(),
                        "{label}: direct overlap_add_snake(no_emit) failed on CUDA"
                    );
                    let got_snake =
                        MxArray::from_handle(out_snake, "test_oas_no_emit:snake").unwrap();
                    let got_tail = MxArray::from_handle(out_tail, "test_oas_no_emit:tail").unwrap();
                    assert!(
                        max_abs_diff(&got_snake, &snake_ref) < 1e-5
                            && max_abs_diff(&got_tail, &tail_ref) < 1e-5,
                        "{label}: direct overlap_add_snake(no_emit) diverged"
                    );
                }

                ref_prev_tail = Some(tail_ref);
            }
        }
    }

    // 3b. `SnakeBeta`, `BiasSnakeBeta`, and `AddBiasResidualSnakeBeta` (`write_h_out=true/false`)
    //     across `float4`-eligible aligned shapes (`C=192`, `C=96`), 4-byte unaligned slice view
    //     (`C=96` +1-float offset), and non-multiple-of-4 scalar fallback (`C=30`).
    for &(case_idx, t, c, unalign) in &[
        (0u64, 256i64, 192i64, false),
        (1u64, 256i64, 96i64, false),
        (2u64, 256i64, 96i64, true),
        (3u64, 256i64, 30i64, false),
    ] {
        let s = 231_000 + case_idx * 100;
        let (x, residual) = if unalign {
            let x_buf = det_tensor(&[t * c + 1], s + 1, 0.5);
            let r_buf = det_tensor(&[t * c + 1], s + 2, 0.5);
            MxArray::eval_arrays(&[&x_buf, &r_buf]).unwrap();
            let x_view = x_buf
                .slice_axis(0, 1, t * c + 1)
                .unwrap()
                .reshape(&[1, t, c])
                .unwrap();
            let r_view = r_buf
                .slice_axis(0, 1, t * c + 1)
                .unwrap()
                .reshape(&[1, t, c])
                .unwrap();
            (x_view, r_view)
        } else {
            (
                det_tensor(&[1, t, c], s + 1, 0.5),
                det_tensor(&[1, t, c], s + 2, 0.5),
            )
        };
        let bias = det_tensor(&[c], s + 3, 0.25);
        let alpha = det_tensor(&[c], s + 4, 0.5)
            .abs()
            .unwrap()
            .add_scalar(0.5)
            .unwrap();
        let inv_beta = alpha.add_scalar(1e-9).unwrap().reciprocal().unwrap();

        let label_base = format!("dac_snake C={c} unalign={unalign}");
        let got_snake = Activations::snake_beta(&x, &alpha, &inv_beta).unwrap();
        let ref_snake = ref_snake_f32(&x, &alpha, &inv_beta);
        let d_snake = max_abs_diff(&got_snake, &ref_snake);
        assert!(
            d_snake < 1e-5,
            "{label_base}: snake_beta diverged (max_abs_diff={d_snake})"
        );

        let got_bsnake = Activations::bias_snake_beta(&x, &bias, &alpha, &inv_beta).unwrap();
        let ref_bsnake = ref_snake_f32(&x.add(&bias).unwrap(), &alpha, &inv_beta);
        let d_bsnake = max_abs_diff(&got_bsnake, &ref_bsnake);
        assert!(
            d_bsnake < 1e-5,
            "{label_base}: bias_snake_beta diverged (max_abs_diff={d_bsnake})"
        );

        for &with_bias in &[false, true] {
            let b_opt = with_bias.then_some(&bias);
            let h_ref = if with_bias {
                x.add(&bias).unwrap().add(&residual).unwrap()
            } else {
                x.add(&residual).unwrap()
            };
            let y_ref = ref_snake_f32(&h_ref, &alpha, &inv_beta);

            let (h_full, y_full) =
                Activations::add_bias_residual_snake_beta(&x, b_opt, &residual, &alpha, &inv_beta)
                    .unwrap();
            let y_only = Activations::add_bias_residual_snake_beta_only(
                &x, b_opt, &residual, &alpha, &inv_beta,
            )
            .unwrap();
            let dh = max_abs_diff(&h_full, &h_ref);
            let dy_full = max_abs_diff(&y_full, &y_ref);
            let dy_only = max_abs_diff(&y_only, &y_ref);
            assert!(
                dh < 1e-5 && dy_full < 1e-5 && dy_only < 1e-5,
                "{label_base} bias={with_bias}: add_bias_residual_snake_beta diverged (dh={dh}, dy_full={dy_full}, dy_only={dy_only})"
            );
        }
    }

    // 4. `mlx_mel_log_norm_transpose` vs unfused 5-op chain.
    {
        let (n_frames, n_mels) = (300i64, 128i64);
        // Mix normal positive values, sub-floor values, and sub-1e-10/negative values to hit both clamps.
        let mut raw_vals = Vec::with_capacity((n_frames * n_mels) as usize);
        let mut state = 240_001u64;
        for i in 0..(n_frames * n_mels) as usize {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            let v = match i % 11 {
                0 => 0.0f32,
                1 => 1e-12f32,
                2 => 1e-6f32,
                _ => u * 50.0f32,
            };
            raw_vals.push(v);
        }
        let mel = MxArray::from_float32(&raw_vals, &[n_frames, n_mels]).unwrap();
        let (floor, offset, scale) = (-4.0f32, 4.0f32, 4.0f32);
        let inv_scale = (1.0f64 / f64::from(scale)) as f32;

        let handle = unsafe {
            mlx_sys::mlx_mel_log_norm_transpose(mel.as_raw_ptr(), floor, offset, inv_scale)
        };
        assert!(
            !handle.is_null(),
            "mlx_mel_log_norm_transpose returned null"
        );
        let got = MxArray::from_handle(handle, "test_mel_log_norm_transpose").unwrap();

        let eps = MxArray::scalar_float(1e-10).unwrap();
        let floor_arr = MxArray::scalar_float(f64::from(floor)).unwrap();
        let want = mel
            .maximum(&eps)
            .unwrap()
            .log10()
            .unwrap()
            .transpose(Some(&[1, 0]))
            .unwrap()
            .maximum(&floor_arr)
            .unwrap()
            .add_scalar(f64::from(offset))
            .unwrap()
            .div_scalar(f64::from(scale))
            .unwrap();

        assert_eq!(got.dtype().unwrap(), DType::Float32);
        assert_eq!(got.shape().unwrap().as_ref(), &[n_mels, n_frames]);
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 1e-6,
            "mlx_mel_log_norm_transpose diverged (max_abs_diff={diff})"
        );
    }

    // 5. `nn::Linear::forward` affine Q8 `group_size=64` (K=256, N=64, M in [1, 4, 8],
    //    F32/BF16/F16 scales, with & without additive bias) vs `mlx_quantized_matmul`.
    {
        let (k, n) = (256i64, 64i64);
        let w_f32 = det_tensor(&[n, k], 250_001, 0.25);
        let mut packed_ptr = std::ptr::null_mut();
        let mut scales_ptr = std::ptr::null_mut();
        let mut biases_ptr = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                w_f32.as_raw_ptr(),
                64,
                8,
                c"affine".as_ptr(),
                &mut packed_ptr,
                &mut scales_ptr,
                &mut biases_ptr,
            )
        };
        assert!(ok && !packed_ptr.is_null() && !scales_ptr.is_null() && !biases_ptr.is_null());
        let packed = MxArray::from_handle(packed_ptr, "test_q8_g64_packed").unwrap();
        let scales_f32 = MxArray::from_handle(scales_ptr, "test_q8_g64_scales").unwrap();
        let biases_f32 = MxArray::from_handle(biases_ptr, "test_q8_g64_biases").unwrap();
        let add_bias = det_tensor(&[n], 250_002, 0.25)
            .astype(DType::BFloat16)
            .unwrap();

        let ref_qmm = |x: &MxArray,
                       scales: &MxArray,
                       q_biases: &MxArray,
                       additive_bias: Option<&MxArray>|
         -> MxArray {
            let handle = unsafe {
                mlx_sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    packed.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    q_biases.as_raw_ptr(),
                    true,
                    64,
                    8,
                    c"affine".as_ptr(),
                )
            };
            let mut out = MxArray::from_handle(handle, "test_q8_g64_ref").unwrap();
            if let Some(b) = additive_bias {
                out = out.add(b).unwrap();
            }
            if out.dtype().unwrap() != DType::BFloat16 {
                out = out.astype(DType::BFloat16).unwrap();
            }
            out
        };

        for &scale_dt in &[DType::Float32, DType::BFloat16, DType::Float16] {
            let scales = scales_f32.astype(scale_dt).unwrap();
            let q_biases = biases_f32.astype(scale_dt).unwrap();

            for &with_bias in &[false, true] {
                let mut lin = Linear::new(k as u32, n as u32, Some(false)).unwrap();
                lin.load_quantized_mode(&packed, &scales, Some(&q_biases), 64, 8, "affine")
                    .unwrap();
                lin.set_bias(with_bias.then_some(&add_bias)).unwrap();

                for &m in &[1i64, 4, 8] {
                    let x = det_tensor(&[1, m, k], 250_100 + m as u64, 0.5)
                        .astype(DType::BFloat16)
                        .unwrap();
                    let got = lin.forward(&x).unwrap();
                    let want = ref_qmm(&x, &scales, &q_biases, with_bias.then_some(&add_bias));
                    let label = format!("q8_g64 scales={scale_dt:?} M={m} bias={with_bias}");
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16, "{label}: dtype");
                    assert_eq!(got.shape().unwrap().as_ref(), &[1, m, n], "{label}: shape");
                    let diff = max_abs_diff(&got, &want);
                    if scale_dt == DType::BFloat16 {
                        // BF16 scales dispatch directly to MLX native `mlx_quantized_matmul`
                        // (exact 0 diff vs reference).
                        assert_eq!(
                            diff, 0.0,
                            "{label}: Linear::forward with BF16 scales must match native mlx_quantized_matmul exactly (max_abs_diff={diff})"
                        );
                    } else {
                        assert!(
                            diff < 5e-2,
                            "{label}: Linear::forward diverged from mlx_quantized_matmul (max_abs_diff={diff})"
                        );
                    }

                    // Confirm the CUDA `affine_q8_g64_few_cuda` fast path dispatches for F32/F16
                    // scales (`bias = None`), and verify direct hook tolerance (<= 1 BF16 ULP at
                    // ~8.09, i.e. 0.0625) if BF16 scales also dispatch through the hook.
                    if has_cuda && !with_bias {
                        let direct_opt =
                            mlx_core::kernels::linear::test_hooks::affine_bf16_matmul_few(
                                &x,
                                &packed,
                                &scales,
                                Some(&q_biases),
                                64,
                                8,
                            )
                            .unwrap();
                        if scale_dt == DType::BFloat16 {
                            if let Some(direct) = direct_opt {
                                let d_direct = max_abs_diff(&direct, &want);
                                assert!(
                                    d_direct <= 0.0625,
                                    "{label}: direct affine_q8_g64_few_cuda diverged beyond 1 BF16 ULP (max_abs_diff={d_direct})"
                                );
                            }
                        } else {
                            let direct = direct_opt.unwrap_or_else(|| {
                                panic!("{label}: affine_q8_g64_few_cuda returned None on CUDA")
                            });
                            let d_direct = max_abs_diff(&direct, &want);
                            assert!(
                                d_direct < 5e-2,
                                "{label}: direct affine_q8_g64_few_cuda diverged (max_abs_diff={d_direct})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_causal_conv_broadcast_biases_and_error_state_preservation() {
    use mlx_core::nn::causal_conv::{CausalConv1d, CausalTransposeConv1d, ConvState};

    // 1. CausalTransposeConv1d (K == stride) with time-axis [2, 1] bias and scalar [1] bias:
    //    must preserve broadcast semantics instead of misinterpreting as per-channel bias.
    let w_t = MxArray::zeros(&[2, 2, 1], Some(DType::Float32)).unwrap(); // [O=2, K=2, I=1]
    let x_t = MxArray::zeros(&[1, 1, 1], Some(DType::Float32)).unwrap(); // [B=1, T=1, I=1]
    let time_bias = MxArray::from_float32(&[1.0, 3.0], &[2, 1]).unwrap();
    let tconv_time = CausalTransposeConv1d::new(w_t.clone(), Some(time_bias), 2).unwrap();
    let out_time = tconv_time
        .step(&x_t, &mut ConvState::default())
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(out_time.as_ref(), &[1.0, 1.0, 3.0, 3.0]);

    let scalar_bias = MxArray::from_float32(&[2.5], &[1]).unwrap();
    let tconv_scalar = CausalTransposeConv1d::new(w_t.clone(), Some(scalar_bias), 2).unwrap();
    let out_scalar = tconv_scalar
        .step(&x_t, &mut ConvState::default())
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(out_scalar.as_ref(), &[2.5, 2.5, 2.5, 2.5]);

    let chan_bias = MxArray::from_float32(&[1.0, 3.0], &[2]).unwrap();
    let tconv_chan = CausalTransposeConv1d::new(w_t, Some(chan_bias), 2).unwrap();
    let out_chan = tconv_chan
        .step(&x_t, &mut ConvState::default())
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(out_chan.as_ref(), &[1.0, 3.0, 1.0, 3.0]);

    // 2. CausalConv1d (dense, B=2) with per-batch [B, 1, O] broadcast bias:
    //    must broadcast across time on [B, T, O] instead of failing on flattened [B*T, O].
    let w_c = MxArray::zeros(&[2, 3, 2], Some(DType::Float32)).unwrap(); // [O=2, K=3, I=2]
    let batch_bias = MxArray::from_float32(&[1.0, 2.0, 10.0, 20.0], &[2, 1, 2]).unwrap();
    let conv_b = CausalConv1d::new(&w_c, Some(&batch_bias), 1, 1).unwrap();
    let x_b = MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap();
    let mut st = ConvState::default();
    let out_b = conv_b.step(&x_b, &mut st).unwrap().to_float32().unwrap();
    assert_eq!(
        out_b.as_ref(),
        &[1.0, 2.0, 1.0, 2.0, 10.0, 20.0, 10.0, 20.0]
    );

    // 3. CausalConv1d must not mutate ConvState::history if an invalid step errors (empty T=0).
    let prev_hist = st.history.as_ref().unwrap().to_float32().unwrap();
    let x_empty = MxArray::zeros(&[2, 0, 2], Some(DType::Float32)).unwrap();
    let err = conv_b.step(&x_empty, &mut st);
    assert!(err.is_err(), "expected empty-input error for T=0");
    let after_hist = st.history.as_ref().unwrap().to_float32().unwrap();
    assert_eq!(
        after_hist.as_ref(),
        prev_hist.as_ref(),
        "ConvState::history was mutated before step error"
    );

    // 4. CausalTransposeConv1d::step_fused_snake fallback must not mutate state on SnakeBeta error.
    let w_tc3 = MxArray::from_float32(&[1.0, 2.0, 3.0, 0.5, 1.5, 2.5], &[1, 3, 2]).unwrap(); // K=3 != 2*S (forces fallback)
    let tc_fb = CausalTransposeConv1d::new(w_tc3, None, 2).unwrap();
    let x_fb = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]).unwrap();
    let bad_alpha = MxArray::ones(&[5], Some(DType::Float32)).unwrap();
    let good_alpha = MxArray::ones(&[1], Some(DType::Float32)).unwrap();
    let mut st_retry = ConvState::default();
    let _ = tc_fb.step_fused_snake(&x_fb, &mut st_retry, &bad_alpha, &bad_alpha);
    // Even if MLX rejected bad_alpha during construction or eval, a clean retry with good_alpha
    // must match a fresh ConvState bit-for-bit.
    if st_retry.history.is_none() {
        let (emit_retry, snake_retry) = tc_fb
            .step_fused_snake(&x_fb, &mut st_retry, &good_alpha, &good_alpha)
            .unwrap();
        let (emit_clean, snake_clean) = tc_fb
            .step_fused_snake(&x_fb, &mut ConvState::default(), &good_alpha, &good_alpha)
            .unwrap();
        assert_eq!(
            emit_retry.to_float32().unwrap().as_ref(),
            emit_clean.to_float32().unwrap().as_ref()
        );
        assert_eq!(
            snake_retry.to_float32().unwrap().as_ref(),
            snake_clean.to_float32().unwrap().as_ref()
        );
    }

    // 5. Fused MxArray::addmm parity across dtypes, 1D bias, 2D C, 3D batched A, alpha/beta,
    //    alpha==0 fallback, and mixed BF16+F32 bias fallback.
    for dt in [DType::Float32, DType::BFloat16, DType::Float16] {
        let a = det_tensor(&[5, 16], 701, 0.5).astype(dt).unwrap();
        let b = det_tensor(&[16, 12], 702, 0.5).astype(dt).unwrap();
        let bias = det_tensor(&[12], 703, 0.5).astype(dt).unwrap();
        let got = a.addmm(&bias, &b, None, None).unwrap();
        let expected = a.matmul(&b).unwrap().add(&bias).unwrap();
        let tol = if dt == DType::Float32 { 1e-4 } else { 5e-2 };
        assert!(
            max_abs_diff(&got, &expected) < tol,
            "addmm 1D bias mismatch for {dt:?}: diff={}",
            max_abs_diff(&got, &expected)
        );

        let c2d = det_tensor(&[5, 12], 704, 0.5).astype(dt).unwrap();
        let got_ab = a.addmm(&c2d, &b, Some(1.5), Some(0.5)).unwrap();
        let exp_ab = a
            .matmul(&b)
            .unwrap()
            .mul_scalar(1.5)
            .unwrap()
            .add(&c2d.mul_scalar(0.5).unwrap())
            .unwrap();
        assert!(
            max_abs_diff(&got_ab, &exp_ab) < tol,
            "addmm alpha/beta mismatch for {dt:?}"
        );

        let got_zero = a.addmm(&c2d, &b, Some(0.0), Some(1.0)).unwrap();
        assert!(
            max_abs_diff(&got_zero, &c2d) < tol,
            "addmm alpha==0 must keep C intact for {dt:?}"
        );

        let a3d = det_tensor(&[2, 5, 16], 705, 0.5).astype(dt).unwrap();
        let got3d = a3d.addmm(&bias, &b, None, None).unwrap();
        let exp3d = a3d.matmul(&b).unwrap().add(&bias).unwrap();
        assert!(
            max_abs_diff(&got3d, &exp3d) < tol,
            "addmm 3D A + 1D bias mismatch for {dt:?}"
        );
    }
    // Mixed BF16 inputs + F32 bias must stay on matmul+add without crashing
    let a_bf = det_tensor(&[4, 16], 706, 0.5)
        .astype(DType::BFloat16)
        .unwrap();
    let b_bf = det_tensor(&[16, 8], 707, 0.5)
        .astype(DType::BFloat16)
        .unwrap();
    let c_f32 = det_tensor(&[8], 708, 0.5);
    let got_mix = a_bf.addmm(&c_f32, &b_bf, None, None).unwrap();
    let exp_mix = a_bf.matmul(&b_bf).unwrap().add(&c_f32).unwrap();
    assert!(max_abs_diff(&got_mix, &exp_mix) < 1e-5);
}

#[test]
#[ignore]
fn bench_fish_cuda_optimizations() {
    use mlx_core::accelerator::{CudaGraphsGuard, cuda_ops_available};
    use mlx_core::array::{
        scaled_dot_product_attention, scaled_dot_product_attention_causal, synchronize,
        synchronize_and_clear_cache,
    };
    use mlx_core::models::fish_atd::FishAtdInner;
    use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
    use mlx_core::nn::Conv1d;
    use mlx_core::transformer::KVCache;
    use mlx_core::transformer::kv_cache::KvBlock;

    if !cuda_ops_available() {
        return;
    }

    // Lock GPU clocks to P0 before timing any kernel, and provide a short keepalive
    // pulse after CPU tensor construction so P0->P8 downclocking never skews timings.
    let p0_a = MxArray::random_normal(&[2048, 2048], 0.0, 0.05, Some(DType::BFloat16)).unwrap();
    let p0_b = MxArray::random_normal(&[2048, 2048], 0.0, 0.05, Some(DType::BFloat16)).unwrap();
    MxArray::eval_arrays(&[&p0_a, &p0_b]).unwrap();
    let gpu_p0_spin = |min_ms: u64| {
        let t0 = std::time::Instant::now();
        let mut live = Vec::new();
        while t0.elapsed().as_millis() < u128::from(min_ms) {
            let c = p0_a.matmul(&p0_b).unwrap();
            MxArray::async_eval_arrays(&[&c]);
            live.push(c);
            if live.len() >= 8 {
                synchronize();
                live.clear();
            }
        }
        synchronize();
    };
    gpu_p0_spin(50);

    fn bench_us_batched(
        warmup: usize,
        iters: usize,
        batch: usize,
        mut f: impl FnMut() -> Vec<MxArray>,
    ) -> f64 {
        let batch = batch.max(1);
        for _ in 0..warmup {
            let mut batch_outs = Vec::with_capacity(batch);
            for _ in 0..batch {
                let outs = f();
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::async_eval_arrays(&refs);
                batch_outs.push(outs);
            }
            synchronize();
            drop(batch_outs);
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut batch_outs = Vec::with_capacity(batch);
            let t0 = std::time::Instant::now();
            for _ in 0..batch {
                let outs = f();
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::async_eval_arrays(&refs);
                batch_outs.push(outs);
            }
            synchronize();
            samples.push(t0.elapsed().as_secs_f64() * 1e6 / (batch as f64));
            drop(batch_outs);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    fn bench_us(warmup: usize, iters: usize, f: impl FnMut() -> Vec<MxArray>) -> f64 {
        bench_us_batched(warmup, iters, 1, f)
    }

    let (warmup, iters) = (20usize, 30usize);
    let mut rows: Vec<(String, f64, f64)> = Vec::new();

    // 1. SampleFishLogitsCuda (1x V=4097 RAS + 9x V=4096, 1 frame) vs sample_fish_logits_pure_mlx
    {
        let sem_logits = det_tensor(&[1, 4097], 301_001, 2.0);
        let ras_window = MxArray::from_int32(
            &(0..RAS_WIN_SIZE as i32).map(|i| i + 10).collect::<Vec<_>>(),
            &[1, RAS_WIN_SIZE as i64],
        )
        .unwrap();
        let cb_logits: Vec<MxArray> = (0..9)
            .map(|i| det_tensor(&[1, 4096], 301_010 + i as u64, 2.0))
            .collect();
        let mut init_refs: Vec<&MxArray> = vec![&sem_logits, &ras_window];
        init_refs.extend(cb_logits.iter());
        MxArray::eval_arrays(&init_refs).unwrap();
        gpu_p0_spin(8);

        let base_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(11);
            let (tok0, win) = sample_semantic_with_ras_gpu_pure_mlx(
                &sem_logits,
                &ras_window,
                true,
                0.42,
                0.73,
                0.8,
                0.8,
                30,
            )
            .unwrap();
            outs.push(tok0);
            outs.push(win);
            for l in &cb_logits {
                outs.push(sample_fish_logits_pure_mlx(l, 0.37, 0.8, 0.8, 30).unwrap());
            }
            outs
        });

        let mut rng = StdRng::seed_from_u64(301_999);
        let opt_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(11);
            let (tok0, win) = sample_semantic_with_ras_gpu(
                &sem_logits,
                &ras_window,
                true,
                0.8,
                0.8,
                30,
                &mut rng,
            )
            .unwrap();
            outs.push(tok0);
            outs.push(win);
            for l in &cb_logits {
                outs.push(sample_fish_logits(l, 0.8, 0.8, 30, &mut rng).unwrap());
            }
            outs
        });
        rows.push((
            "1. SampleFishLogitsCuda (1x4097 RAS + 9x4096)".to_string(),
            base_us,
            opt_us,
        ));
    }

    // 2. QkNormRopeKvStoreExtCuda (72x D=128, Hq=32, Hkv=8, T=1, BF16 = 1 S2-Pro frame)
    //    vs QkNormRopeCuda + KvStoreRows AND vs unfused transpose + norm + rope + store
    {
        let n_layers = 72usize;
        let (hq, hkv, d, cap, pos) = (32i64, 8i64, 128i64, 256i64, 64i32);
        let qkv = det_tensor(&[1, 1, hq + 2 * hkv, d], 302_001, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let q_bthd = qkv.slice_axis(2, 0, hq).unwrap();
        let k_bthd = qkv.slice_axis(2, hq, hq + hkv).unwrap();
        let v_bthd = qkv.slice_axis(2, hq + hkv, hq + 2 * hkv).unwrap();
        let qw = det_tensor(&[d], 302_002, 0.2)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let kw = det_tensor(&[d], 302_003, 0.2)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let q_norm = RMSNorm::from_weight(&qw, Some(1e-6)).unwrap();
        let k_norm = RMSNorm::from_weight(&kw, Some(1e-6)).unwrap();
        let rope = RoPE::new(d as i32, Some(true), Some(1_000_000.0), Some(1.0));
        let offsets = MxArray::from_int32(&[pos], &[1]).unwrap();
        MxArray::eval_arrays(&[&qkv, &qw, &kw, &offsets]).unwrap();

        let make_caches = || -> Vec<KVCache> {
            let mut caches = Vec::with_capacity(n_layers);
            let mut to_eval = Vec::with_capacity(n_layers * 2);
            for _ in 0..n_layers {
                let mut c = KVCache::with_growth_step(cap as usize).unwrap();
                // Materialize distinct dense contiguous KV buffers (not 0-stride broadcast zeros).
                let kb = MxArray::zeros(&[1, hkv, cap, d], Some(DType::BFloat16))
                    .unwrap()
                    .deep_copy()
                    .unwrap();
                let vb = MxArray::zeros(&[1, hkv, cap, d], Some(DType::BFloat16))
                    .unwrap()
                    .deep_copy()
                    .unwrap();
                c.set_keys(kb);
                c.set_values(vb);
                c.set_offset(pos);
                caches.push(c);
            }
            for c in &caches {
                to_eval.push(c.keys_ref().unwrap());
                to_eval.push(c.values_ref().unwrap());
            }
            MxArray::eval_arrays(&to_eval).unwrap();
            caches
        };

        // Pre-allocate all three cache sets before timing any variant.
        let mut caches_unfused = make_caches();
        let mut caches_mid = make_caches();
        let mut caches_opt = make_caches();
        gpu_p0_spin(8);

        let unfused_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(n_layers * 3);
            for c in &mut caches_unfused {
                c.set_offset(pos);
                let qt = q_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
                let kt = k_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
                let vt = v_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
                let qn = q_norm.forward(&qt).unwrap();
                let kn = k_norm.forward(&kt).unwrap();
                let qr = rope.forward(&qn, Some(pos)).unwrap();
                let kr = rope.forward(&kn, Some(pos)).unwrap();
                c.store_block(&KvBlock::Bf16 {
                    keys: kr,
                    values: vt,
                })
                .unwrap();
                outs.push(qr);
                outs.push(c.keys_ref().unwrap().clone());
                outs.push(c.values_ref().unwrap().clone());
            }
            outs
        });

        let mid_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(n_layers * 3);
            for c in &mut caches_mid {
                c.set_offset(pos);
                let (qr, kr) = rope
                    .fused_qk_norm_rope(&q_bthd, &k_bthd, Some(&q_norm), Some(&k_norm), &offsets)
                    .unwrap()
                    .unwrap();
                let vt = v_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
                c.store_block(&KvBlock::Bf16 {
                    keys: kr,
                    values: vt,
                })
                .unwrap();
                outs.push(qr);
                outs.push(c.keys_ref().unwrap().clone());
                outs.push(c.values_ref().unwrap().clone());
            }
            outs
        });

        let opt_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(n_layers * 3);
            for c in &mut caches_opt {
                c.set_offset(pos);
                let (qr, k_all, v_all) = c
                    .qk_norm_rope_update_and_fetch_ext(
                        &q_bthd,
                        &k_bthd,
                        &v_bthd,
                        Some(&qw),
                        Some(&kw),
                        pos,
                        1e-6,
                        1_000_000.0,
                        1.0,
                        d as i32,
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                outs.push(qr);
                outs.push(k_all);
                outs.push(v_all);
            }
            outs
        });

        rows.push((
            "2a. QkNormRopeKvStoreExt 72x (vs unfused)".to_string(),
            unfused_us,
            opt_us,
        ));
        rows.push((
            "2b. QkNormRopeKvStoreExt 72x (vs QkRope+Store)".to_string(),
            mid_us,
            opt_us,
        ));
    }

    // 3. Fast-AR SDPA (4x T=2,K=2 causal + 32x T=1,K=3..10 unmasked, D=128, Hq=32, Hkv=8, BF16)
    {
        let (hq, hkv, d) = (32i64, 8i64, 128i64);
        let scale = (1.0 / (d as f64).sqrt()) as f32;
        let q2 = det_tensor(&[1, hq, 2, d], 303_001, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let k2 = det_tensor(&[1, hkv, 2, d], 303_002, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let v2 = det_tensor(&[1, hkv, 2, d], 303_003, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let q1 = det_tensor(&[1, hq, 1, d], 303_004, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let kv_steps: Vec<(MxArray, MxArray)> = (3i64..=10)
            .map(|k_len| {
                let k = det_tensor(&[1, hkv, k_len, d], 303_100 + k_len as u64, 0.5)
                    .astype(DType::BFloat16)
                    .unwrap();
                let v = det_tensor(&[1, hkv, k_len, d], 303_200 + k_len as u64, 0.5)
                    .astype(DType::BFloat16)
                    .unwrap();
                (k, v)
            })
            .collect();
        let mut init_refs: Vec<&MxArray> = vec![&q2, &k2, &v2, &q1];
        for (k, v) in &kv_steps {
            init_refs.push(k);
            init_refs.push(v);
        }
        MxArray::eval_arrays(&init_refs).unwrap();
        gpu_p0_spin(8);

        let base_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(36);
            for _ in 0..4 {
                let o = scaled_dot_product_attention_causal(&q2, &k2, &v2, f64::from(scale))
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[1, 2, hq * d])
                    .unwrap();
                outs.push(o);
            }
            for (k, v) in &kv_steps {
                for _ in 0..4 {
                    let o = scaled_dot_product_attention(&q1, k, v, f64::from(scale), None)
                        .unwrap()
                        .transpose(Some(&[0, 2, 1, 3]))
                        .unwrap()
                        .reshape(&[1, 1, hq * d])
                        .unwrap();
                    outs.push(o);
                }
            }
            outs
        });

        let opt_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(36);
            for _ in 0..4 {
                let h = unsafe {
                    mlx_sys::mlx_sdpa_tc_few_masked_bthd_cuda(
                        q2.as_raw_ptr(),
                        k2.as_raw_ptr(),
                        v2.as_raw_ptr(),
                        std::ptr::null_mut(),
                        scale,
                        true,
                    )
                };
                outs.push(MxArray::from_handle(h, "bench_fast_ar_causal").unwrap());
            }
            for (k, v) in &kv_steps {
                for _ in 0..4 {
                    let h = unsafe {
                        mlx_sys::mlx_sdpa_tc_few_masked_bthd_cuda(
                            q1.as_raw_ptr(),
                            k.as_raw_ptr(),
                            v.as_raw_ptr(),
                            std::ptr::null_mut(),
                            scale,
                            false,
                        )
                    };
                    outs.push(MxArray::from_handle(h, "bench_fast_ar_unmasked").unwrap());
                }
            }
            outs
        });

        rows.push((
            "3. Fast-AR SDPA (4xT2K2 + 32xT1K3..10 BTHD)".to_string(),
            base_us,
            opt_us,
        ));
    }

    // 4. Q8-g64 Linear ([1, 2560] @ [2560, 9728], bits=8, gs=64):
    //    4a. F32 scales -> fused `mlx_affine_q8_g64_few_cuda` (avoids 4 astype launches)
    //    4b. BF16 scales -> MLX native `mlx_quantized_matmul` (~1.00x, zero regression)
    {
        let (k, n) = (2560i64, 9728i64);
        let w = MxArray::random_normal(&[n, k], 0.0, 0.2, Some(DType::Float32)).unwrap();
        let mut p_ptr = std::ptr::null_mut();
        let mut s_ptr = std::ptr::null_mut();
        let mut b_ptr = std::ptr::null_mut();
        assert!(unsafe {
            mlx_sys::mlx_quantize(
                w.as_raw_ptr(),
                64,
                8,
                c"affine".as_ptr(),
                &mut p_ptr,
                &mut s_ptr,
                &mut b_ptr,
            )
        });
        let packed = MxArray::from_handle(p_ptr, "bench_q8g64_p").unwrap();
        let scales_f32 = MxArray::from_handle(s_ptr, "bench_q8g64_sf32").unwrap();
        let biases_f32 = MxArray::from_handle(b_ptr, "bench_q8g64_bf32").unwrap();
        let scales_bf16 = scales_f32.astype(DType::BFloat16).unwrap();
        let biases_bf16 = biases_f32.astype(DType::BFloat16).unwrap();
        let x = MxArray::random_normal(&[1, 1, k], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        MxArray::eval_arrays(&[
            &packed,
            &scales_f32,
            &biases_f32,
            &scales_bf16,
            &biases_bf16,
            &x,
        ])
        .unwrap();

        let mut lin_f32 = Linear::new(k as u32, n as u32, Some(false)).unwrap();
        lin_f32
            .load_quantized_mode(&packed, &scales_f32, Some(&biases_f32), 64, 8, "affine")
            .unwrap();
        let mut lin_bf16 = Linear::new(k as u32, n as u32, Some(false)).unwrap();
        lin_bf16
            .load_quantized_mode(&packed, &scales_bf16, Some(&biases_bf16), 64, 8, "affine")
            .unwrap();
        gpu_p0_spin(8);

        for (tag, scales, q_biases, lin) in [
            (
                "4a. Q8-g64 Linear [1,2560]@[2560,9728] F32 scales",
                &scales_f32,
                &biases_f32,
                &lin_f32,
            ),
            (
                "4b. Q8-g64 Linear [1,2560]@[2560,9728] BF16 scales",
                &scales_bf16,
                &biases_bf16,
                &lin_bf16,
            ),
        ] {
            let base_us = bench_us_batched(warmup, iters, 8, || {
                let h = unsafe {
                    mlx_sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        packed.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        q_biases.as_raw_ptr(),
                        true,
                        64,
                        8,
                        c"affine".as_ptr(),
                    )
                };
                let mut out = MxArray::from_handle(h, "bench_qmm_ref").unwrap();
                if out.dtype().unwrap() != DType::BFloat16 {
                    out = out.astype(DType::BFloat16).unwrap();
                }
                vec![out]
            });

            let opt_us = bench_us_batched(warmup, iters, 8, || vec![lin.forward(&x).unwrap()]);
            rows.push((tag.to_string(), base_us, opt_us));
        }
    }

    // 5. DAC SdpaF32WindowedCuda (8L x D=64, H=16, T=4,K=131,W=128 + batch T=160,K=160,W=128, F32)
    {
        let (h, d, win) = (16i64, 64i64, 128i32);
        let scale = 1.0 / (d as f64).sqrt();
        let cases: Vec<(&str, i64, MxArray, MxArray, MxArray, MxArray)> = [
            (
                "5a. DAC SDPA F32 Windowed 8L (T=4,K=131,W=128)",
                4i64,
                131i64,
                305_001u64,
            ),
            (
                "5b. DAC SDPA F32 Windowed 8L (T=160,K=160,W=128)",
                160i64,
                160i64,
                305_101u64,
            ),
        ]
        .iter()
        .map(|&(tag, tq, tkv, seed)| {
            let q = det_tensor(&[1, h, tq, d], seed, 0.5);
            let k = det_tensor(&[1, h, tkv, d], seed + 1, 0.5);
            let v = det_tensor(&[1, h, tkv, d], seed + 2, 0.5);
            let mut mask_vals = vec![0.0f32; (tq * tkv) as usize];
            let causal_off = tkv - tq;
            for qi in 0..tq {
                let q_pos = causal_off + qi;
                let lo = (q_pos - i64::from(win) + 1).max(0);
                for ki in 0..tkv {
                    if ki > q_pos || ki < lo {
                        mask_vals[(qi * tkv + ki) as usize] = f32::NEG_INFINITY;
                    }
                }
            }
            let add_mask = MxArray::from_float32(&mask_vals, &[1, 1, tq, tkv]).unwrap();
            (tag, tq, q, k, v, add_mask)
        })
        .collect();
        let mut init_refs: Vec<&MxArray> = Vec::with_capacity(cases.len() * 4);
        for (_, _, q, k, v, add_mask) in &cases {
            init_refs.extend([q, k, v, add_mask]);
        }
        MxArray::eval_arrays(&init_refs).unwrap();
        gpu_p0_spin(8);

        for (tag, tq, q, k, v, add_mask) in &cases {
            let tq = *tq;
            let base_us = bench_us(warmup, iters, || {
                (0..8)
                    .map(|_| {
                        scaled_dot_product_attention(q, k, v, scale, Some(add_mask))
                            .unwrap()
                            .transpose(Some(&[0, 2, 1, 3]))
                            .unwrap()
                            .reshape(&[1, tq, h * d])
                            .unwrap()
                    })
                    .collect()
            });
            let opt_us = bench_us(warmup, iters, || {
                (0..8)
                    .map(|_| {
                        scaled_dot_product_attention_windowed(q, k, v, scale, win, "causal", None)
                            .unwrap()
                            .transpose(Some(&[0, 2, 1, 3]))
                            .unwrap()
                            .reshape(&[1, tq, h * d])
                            .unwrap()
                    })
                    .collect()
            });
            rows.push(((*tag).to_string(), base_us, opt_us));
        }
    }

    // 6. DAC CausalDepthwiseConv1dCuda (k=7, C=1024, T=8 + T=16, F32)
    {
        let (k, c) = (7i64, 1024i64);
        let hist_len = k - 1;
        let weight = det_tensor(&[c, k, 1], 306_001, 0.3);
        let bias = det_tensor(&[c], 306_002, 0.2);
        let hist = det_tensor(&[1, hist_len, c], 306_003, 0.5);
        let conv = Conv1d::from_weights(
            &weight,
            Some(&bias),
            Some(1),
            Some(0),
            Some(1),
            Some(c as u32),
        )
        .unwrap();
        let x8 = det_tensor(&[1, 8, c], 306_101, 0.5);
        let x16 = det_tensor(&[1, 16, c], 306_201, 0.5);
        MxArray::eval_arrays(&[&weight, &bias, &hist, &x8, &x16]).unwrap();
        gpu_p0_spin(8);

        for (tag, t, x) in [
            ("6a. DAC CausalDWConv1d F32 (k=7,C=1024,T=8)", 8i64, &x8),
            ("6b. DAC CausalDWConv1d F32 (k=7,C=1024,T=16)", 16i64, &x16),
        ] {
            let base_us = bench_us_batched(warmup, iters, 8, || {
                let x_pad = MxArray::concatenate_many(vec![&hist, x], Some(1)).unwrap();
                let next_hist = x_pad
                    .slice_axis(1, t, t + hist_len)
                    .unwrap()
                    .deep_copy()
                    .unwrap();
                let out = conv
                    .forward_without_bias(&x_pad)
                    .unwrap()
                    .add(&bias)
                    .unwrap();
                vec![out, next_hist]
            });
            let opt_us = bench_us_batched(warmup, iters, 8, || {
                let mut out_ptr = std::ptr::null_mut();
                let mut next_hist_ptr = std::ptr::null_mut();
                assert!(unsafe {
                    mlx_sys::mlx_causal_depthwise_conv1d_cuda(
                        x.as_raw_ptr(),
                        hist.as_raw_ptr(),
                        weight.as_raw_ptr(),
                        bias.as_raw_ptr(),
                        &mut out_ptr,
                        &mut next_hist_ptr,
                    )
                });
                vec![
                    MxArray::from_handle(out_ptr, "bench_dwconv:out").unwrap(),
                    MxArray::from_handle(next_hist_ptr, "bench_dwconv:hist").unwrap(),
                ]
            });
            rows.push((tag.to_string(), base_us, opt_us));
        }
    }

    // 7. DAC OverlapAdd+Snake & Dead-h_out-Skip with realistic Fish DAC strides:
    //    (T=4096, C=192, S=4) and (T=8192, C=96, S=2), F32.
    //    Pre-construct & eval ALL tensors for BOTH shapes BEFORE timing either pair so CPU
    //    setup never idles the GPU into P8 between cases.
    {
        struct DacOasCase {
            tag_oas: &'static str,
            tag_skip: &'static str,
            y: MxArray,
            tail: MxArray,
            bias: MxArray,
            alpha: MxArray,
            inv_alpha: MxArray,
            x: MxArray,
            res: MxArray,
        }

        let dac_cases: Vec<DacOasCase> = [
            (
                "7a. DAC OverlapAdd+Snake F32 (T=4096,C=192,S=4)",
                "7b. DAC Dead-h_out-Skip Snake F32 (T=4096,C=192)",
                4096i64,
                192i64,
                4i64,
                307_001u64,
            ),
            (
                "7c. DAC OverlapAdd+Snake F32 (T=8192,C=96,S=2)",
                "7d. DAC Dead-h_out-Skip Snake F32 (T=8192,C=96)",
                8192i64,
                96i64,
                2i64,
                307_101u64,
            ),
        ]
        .iter()
        .map(|&(tag_oas, tag_skip, t_emit, c, stride, seed)| {
            let frames = t_emit / stride;
            let y = det_tensor(&[1, frames, 2, stride, c], seed, 0.5);
            let tail = det_tensor(&[1, stride, c], seed + 1, 0.5);
            let bias = det_tensor(&[c], seed + 2, 0.2);
            let alpha = det_tensor(&[c], seed + 3, 0.5)
                .abs()
                .unwrap()
                .add_scalar(0.5)
                .unwrap();
            let inv_alpha = alpha.add_scalar(1e-9).unwrap().reciprocal().unwrap();
            let x = det_tensor(&[1, t_emit, c], seed + 4, 0.5);
            let res = det_tensor(&[1, t_emit, c], seed + 5, 0.5);
            DacOasCase {
                tag_oas,
                tag_skip,
                y,
                tail,
                bias,
                alpha,
                inv_alpha,
                x,
                res,
            }
        })
        .collect();

        let mut all_refs: Vec<&MxArray> = Vec::with_capacity(dac_cases.len() * 7);
        for c in &dac_cases {
            all_refs.extend([&c.y, &c.tail, &c.bias, &c.alpha, &c.inv_alpha, &c.x, &c.res]);
        }
        MxArray::eval_arrays(&all_refs).unwrap();
        gpu_p0_spin(8);

        for c in &dac_cases {
            let base_oas_us = bench_us_batched(warmup, iters, 8, || {
                let mut emit_ptr = std::ptr::null_mut();
                let mut next_tail_ptr = std::ptr::null_mut();
                assert!(unsafe {
                    mlx_sys::mlx_causal_transpose_overlap_add(
                        c.y.as_raw_ptr(),
                        c.tail.as_raw_ptr(),
                        c.bias.as_raw_ptr(),
                        &mut emit_ptr,
                        &mut next_tail_ptr,
                    )
                });
                let emit = MxArray::from_handle(emit_ptr, "bench_oa:emit").unwrap();
                let next_tail = MxArray::from_handle(next_tail_ptr, "bench_oa:tail").unwrap();
                let snake = Activations::snake_beta(&emit, &c.alpha, &c.inv_alpha).unwrap();
                vec![emit, snake, next_tail]
            });
            let opt_oas_us = bench_us_batched(warmup, iters, 8, || {
                let mut emit_ptr = std::ptr::null_mut();
                let mut snake_ptr = std::ptr::null_mut();
                let mut next_tail_ptr = std::ptr::null_mut();
                assert!(unsafe {
                    mlx_sys::mlx_causal_transpose_overlap_add_snake(
                        c.y.as_raw_ptr(),
                        c.tail.as_raw_ptr(),
                        c.bias.as_raw_ptr(),
                        c.alpha.as_raw_ptr(),
                        c.inv_alpha.as_raw_ptr(),
                        &mut emit_ptr,
                        &mut snake_ptr,
                        &mut next_tail_ptr,
                    )
                });
                vec![
                    MxArray::from_handle(emit_ptr, "bench_oas:emit").unwrap(),
                    MxArray::from_handle(snake_ptr, "bench_oas:snake").unwrap(),
                    MxArray::from_handle(next_tail_ptr, "bench_oas:tail").unwrap(),
                ]
            });
            rows.push((c.tag_oas.to_string(), base_oas_us, opt_oas_us));

            let base_skip_us = bench_us_batched(warmup, iters, 8, || {
                let (h_out, y_out) = Activations::add_bias_residual_snake_beta(
                    &c.x,
                    Some(&c.bias),
                    &c.res,
                    &c.alpha,
                    &c.inv_alpha,
                )
                .unwrap();
                vec![h_out, y_out]
            });
            let opt_skip_us = bench_us_batched(warmup, iters, 8, || {
                let y_out = Activations::add_bias_residual_snake_beta_only(
                    &c.x,
                    Some(&c.bias),
                    &c.res,
                    &c.alpha,
                    &c.inv_alpha,
                )
                .unwrap();
                vec![y_out]
            });
            rows.push((c.tag_skip.to_string(), base_skip_us, opt_skip_us));
        }
    }

    // 8. AudioEncoder Streaming (32L x D=64, H=20, T=13, BF16, production `q_out_bthd=false`):
    //    QkNormRopeKvStoreExt(q_out_bthd=false) + SDPA + reshape
    //    vs QkNormRope + slice_assign_axis_inplace + SDPA + reshape
    {
        let (n_layers, h, d, t, cap, write_pos, rope_off) =
            (32usize, 20i64, 64i64, 13i64, 128i64, 13i32, 65i32);
        let scale = 1.0 / (d as f64).sqrt();
        let qkv = det_tensor(&[1, t, 3 * h, d], 308_001, 0.5)
            .astype(DType::BFloat16)
            .unwrap();
        let q_bthd = qkv.slice_axis(2, 0, h).unwrap();
        let k_bthd = qkv.slice_axis(2, h, 2 * h).unwrap();
        let v_bthd = qkv.slice_axis(2, 2 * h, 3 * h).unwrap();
        let rope = RoPE::new(d as i32, Some(true), Some(10_000.0), Some(1.0));
        let offsets = MxArray::from_int32(&[rope_off], &[1]).unwrap();
        MxArray::eval_arrays(&[&qkv, &offsets]).unwrap();

        let make_kv_pair = |seed_base: u64| -> (Vec<MxArray>, Vec<MxArray>) {
            let mut ks = Vec::with_capacity(n_layers);
            let mut vs = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                ks.push(
                    det_tensor(&[1, h, cap, d], seed_base + l as u64 * 2, 0.25)
                        .astype(DType::BFloat16)
                        .unwrap(),
                );
                vs.push(
                    det_tensor(&[1, h, cap, d], seed_base + l as u64 * 2 + 1, 0.25)
                        .astype(DType::BFloat16)
                        .unwrap(),
                );
            }
            let refs: Vec<&MxArray> = ks.iter().chain(vs.iter()).collect();
            MxArray::eval_arrays(&refs).unwrap();
            (ks, vs)
        };

        let (kc_base, vc_base) = make_kv_pair(308_100);
        let (mut kc_opt, mut vc_opt) = make_kv_pair(308_300);
        gpu_p0_spin(8);

        let base_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(n_layers * 3);
            let end_pos = i64::from(write_pos) + t;
            for l in 0..n_layers {
                let (q, k) = rope
                    .fused_qk_norm_rope(&q_bthd, &k_bthd, None, None, &offsets)
                    .unwrap()
                    .unwrap();
                let v = v_bthd.transpose(Some(&[0, 2, 1, 3])).unwrap();
                unsafe {
                    assert!(mlx_sys::mlx_array_slice_assign_axis_inplace(
                        kc_base[l].as_raw_ptr(),
                        k.as_raw_ptr(),
                        2,
                        i64::from(write_pos),
                        end_pos,
                    ));
                    assert!(mlx_sys::mlx_array_slice_assign_axis_inplace(
                        vc_base[l].as_raw_ptr(),
                        v.as_raw_ptr(),
                        2,
                        i64::from(write_pos),
                        end_pos,
                    ));
                }
                let k_all = kc_base[l].slice_axis(2, 0, end_pos).unwrap();
                let v_all = vc_base[l].slice_axis(2, 0, end_pos).unwrap();
                let o = scaled_dot_product_attention(&q, &k_all, &v_all, scale, None)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[1, t, h * d])
                    .unwrap();
                outs.push(o);
                outs.push(kc_base[l].clone());
                outs.push(vc_base[l].clone());
            }
            outs
        });

        let opt_us = bench_us(warmup, iters, || {
            let mut outs = Vec::with_capacity(n_layers * 3);
            let end_pos = i64::from(write_pos) + t;
            for l in 0..n_layers {
                let mut out_q = std::ptr::null_mut();
                let mut out_k = std::ptr::null_mut();
                let mut out_v = std::ptr::null_mut();
                assert!(unsafe {
                    mlx_sys::mlx_qk_norm_rope_kv_store_ext_cuda(
                        q_bthd.as_raw_ptr(),
                        k_bthd.as_raw_ptr(),
                        v_bthd.as_raw_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        kc_opt[l].as_raw_ptr(),
                        vc_opt[l].as_raw_ptr(),
                        write_pos,
                        rope_off,
                        0.0,
                        10_000.0,
                        1.0,
                        d as i32,
                        true,
                        false,
                        false,
                        &mut out_q,
                        &mut out_k,
                        &mut out_v,
                    )
                });
                let q = MxArray::from_handle(out_q, "bench_ae_stream:q").unwrap();
                let new_k = MxArray::from_handle(out_k, "bench_ae_stream:k").unwrap();
                let new_v = MxArray::from_handle(out_v, "bench_ae_stream:v").unwrap();
                let k_all = new_k.slice_axis(2, 0, end_pos).unwrap();
                let v_all = new_v.slice_axis(2, 0, end_pos).unwrap();
                let o = scaled_dot_product_attention(&q, &k_all, &v_all, scale, None)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[1, t, h * d])
                    .unwrap();
                kc_opt[l] = new_k;
                vc_opt[l] = new_v;
                outs.push(o);
                outs.push(kc_opt[l].clone());
                outs.push(vc_opt[l].clone());
            }
            outs
        });

        rows.push((
            "8. AudioEncoder Streaming 32L (T=13,BHSD+Store)".to_string(),
            base_us,
            opt_us,
        ));
    }

    // 9. ATD `forward_chunk` (64L = 32L AudioEncoder + 32L Hybrid Qwen3.5 LM + turn_rows):
    //    9a. CUDA Graphs ON (Wave 2B) vs OFF (`CudaGraphsGuard::disable_for_prefill()`)
    //    9b. AudioEncoder tail-slice + Layer 31 pruning (`forward_chunk`) vs full unpruned 64L
    {
        let tmp_dir = std::env::temp_dir().join(format!(
            "fish_atd_bench_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let (ds, d_model, enc_heads, enc_ffn, enc_layers) = (64i64, 256i64, 4i64, 512i64, 32usize);
        let (hidden, intermediate, vocab) = (256i64, 768i64, 64i64);
        let (num_heads, num_kv_heads, head_dim) = (4i64, 2i64, 128i64);
        let (lin_k_heads, lin_v_heads, lin_head_dim) = (2i64, 4i64, 128i64);
        let conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim;
        let value_dim = lin_v_heads * lin_head_dim;
        let lm_layers = 32usize;
        let layer_types: Vec<&str> = (0..lm_layers)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();

        let cfg_json = serde_json::json!({
            "model_type": "fish_atd",
            "architectures": ["FishAtdForConditionalGeneration"],
            "tie_word_embeddings": true,
            "audio_encoder_config": {
                "model_type": "fish_atd_audio_encoder",
                "attention_segment_mode": "sample",
                "attention_window_size": [255, 0],
                "conv_block_limit": 500,
                "d_model": d_model,
                "downsample_hidden_size": ds,
                "encoder_attention_heads": enc_heads,
                "encoder_ffn_dim": enc_ffn,
                "encoder_layers": enc_layers,
                "max_source_positions": 1024,
                "n_window": 50,
                "n_window_infer": 800,
                "num_mel_bins": 128,
                "output_dim": hidden,
                "pe_mode": "rope",
                "rope_base": 10000.0,
                "scale_embedding": false
            },
            "text_config": {
                "model_type": "fish_atd_text",
                "attention_bias": false,
                "attn_output_gate": true,
                "eos_token_id": 2,
                "full_attention_interval": 4,
                "head_dim": head_dim,
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "layer_types": layer_types,
                "layernorm_zero_centered_gamma": true,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": lin_head_dim,
                "linear_num_key_heads": lin_k_heads,
                "linear_num_value_heads": lin_v_heads,
                "linear_value_head_dim": lin_head_dim,
                "max_position_embeddings": 1024,
                "mlp_layer_types": vec!["dense"; lm_layers],
                "num_attention_heads": num_heads,
                "num_hidden_layers": lm_layers,
                "num_key_value_heads": num_kv_heads,
                "pad_token_id": 0,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000.0,
                    "rope_type": "default"
                },
                "rotary_interleaved": false,
                "tie_word_embeddings": true,
                "use_qk_norm": true,
                "vocab_size": vocab
            },
            "turn_detection": {
                "chunk_duration_sec": 0.32,
                "tokens_per_chunk": 8,
                "audio_slots_per_chunk": 4,
                "chunk_frames": 300,
                "chunk_encoder_frames": [35, 39],
                "preroll_chunks": 4,
                "max_chunks": 2000,
                "turn_token_ids": [10, 11, 12, 13, 14, 15, 16, 17],
                "turn_token_names": [
                    "<|background_user_silent|>",
                    "<|background_user_speak|>",
                    "<|background_third_party|>",
                    "<|user_turn_taken|>",
                    "<|user_backchannel|>",
                    "<|user_turn_end_eager|>",
                    "<|user_turn_resumed|>",
                    "<|user_turn_end|>"
                ],
                "background_token_ids": [10, 11, 12],
                "state_token_ids": { "playing": 18, "idle": 19 },
                "turn_slot_token_id": 20,
                "audio_start_token_id": 21,
                "audio_end_token_id": 22,
                "audio_pad_token_id": 23,
                "mel_calibration": {
                    "sample_rate": 16000,
                    "n_fft": 400,
                    "win_length": 400,
                    "hop_length": 160,
                    "n_mels": 128,
                    "f_min": 0.0,
                    "f_max": 8000.0,
                    "center": false,
                    "floor": -6.558402478694916,
                    "norm_offset": 4.0,
                    "norm_scale": 4.0
                }
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_json).unwrap(),
        )
        .unwrap();

        let rnd_bf16 = |shape: &[i64], std: f64| {
            MxArray::random_normal(shape, 0.0, std, Some(DType::BFloat16)).unwrap()
        };
        let mut raw = HashMap::new();
        // AudioEncoder 32L (BF16, PyTorch OIHW convs)
        raw.insert(
            "audio_encoder.conv2d1.weight".to_string(),
            rnd_bf16(&[ds, 1, 3, 3], 0.05),
        );
        raw.insert(
            "audio_encoder.conv2d1.bias".to_string(),
            MxArray::zeros(&[ds], Some(DType::BFloat16)).unwrap(),
        );
        raw.insert(
            "audio_encoder.conv2d2.weight".to_string(),
            rnd_bf16(&[ds, ds, 3, 3], 0.05),
        );
        raw.insert(
            "audio_encoder.conv2d2.bias".to_string(),
            MxArray::zeros(&[ds], Some(DType::BFloat16)).unwrap(),
        );
        raw.insert(
            "audio_encoder.conv2d3.weight".to_string(),
            rnd_bf16(&[ds, ds, 3, 3], 0.05),
        );
        raw.insert(
            "audio_encoder.conv2d3.bias".to_string(),
            MxArray::zeros(&[ds], Some(DType::BFloat16)).unwrap(),
        );
        raw.insert(
            "audio_encoder.conv_out.weight".to_string(),
            rnd_bf16(&[d_model, ds * 16], 0.04),
        );
        for l in 0..enc_layers {
            let lp = format!("audio_encoder.layers.{l}.");
            raw.insert(
                format!("{lp}self_attn_layer_norm.weight"),
                MxArray::ones(&[d_model], Some(DType::BFloat16)).unwrap(),
            );
            raw.insert(
                format!("{lp}self_attn_layer_norm.bias"),
                MxArray::zeros(&[d_model], Some(DType::BFloat16)).unwrap(),
            );
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                raw.insert(
                    format!("{lp}self_attn.{proj}.weight"),
                    rnd_bf16(&[d_model, d_model], 0.04),
                );
                raw.insert(
                    format!("{lp}self_attn.{proj}.bias"),
                    MxArray::zeros(&[d_model], Some(DType::BFloat16)).unwrap(),
                );
            }
            raw.insert(
                format!("{lp}final_layer_norm.weight"),
                MxArray::ones(&[d_model], Some(DType::BFloat16)).unwrap(),
            );
            raw.insert(
                format!("{lp}final_layer_norm.bias"),
                MxArray::zeros(&[d_model], Some(DType::BFloat16)).unwrap(),
            );
            raw.insert(
                format!("{lp}fc1.weight"),
                rnd_bf16(&[enc_ffn, d_model], 0.04),
            );
            raw.insert(
                format!("{lp}fc1.bias"),
                MxArray::zeros(&[enc_ffn], Some(DType::BFloat16)).unwrap(),
            );
            raw.insert(
                format!("{lp}fc2.weight"),
                rnd_bf16(&[d_model, enc_ffn], 0.04),
            );
            raw.insert(
                format!("{lp}fc2.bias"),
                MxArray::zeros(&[d_model], Some(DType::BFloat16)).unwrap(),
            );
        }
        raw.insert(
            "audio_encoder.ln_post.weight".to_string(),
            MxArray::ones(&[d_model], Some(DType::BFloat16)).unwrap(),
        );
        raw.insert(
            "audio_encoder.ln_post.bias".to_string(),
            MxArray::zeros(&[d_model], Some(DType::BFloat16)).unwrap(),
        );
        raw.insert(
            "audio_encoder.proj1.weight".to_string(),
            rnd_bf16(&[d_model, d_model], 0.04),
        );
        raw.insert(
            "audio_encoder.proj1.bias".to_string(),
            MxArray::zeros(&[d_model], Some(DType::BFloat16)).unwrap(),
        );
        raw.insert(
            "audio_encoder.proj2.weight".to_string(),
            rnd_bf16(&[hidden, d_model], 0.04),
        );
        raw.insert(
            "audio_encoder.proj2.bias".to_string(),
            MxArray::zeros(&[hidden], Some(DType::BFloat16)).unwrap(),
        );

        // Hybrid Qwen3.5 LM 32L (24 GDN + 8 FullAttn, raw HF zero-centered norms)
        raw.insert(
            "model.language_model.embed_tokens.weight".to_string(),
            rnd_bf16(&[vocab, hidden], 0.05),
        );
        raw.insert(
            "model.language_model.norm.weight".to_string(),
            MxArray::zeros(&[hidden], Some(DType::BFloat16)).unwrap(),
        );
        for l in 0..lm_layers {
            let lp = format!("model.language_model.layers.{l}.");
            raw.insert(
                format!("{lp}input_layernorm.weight"),
                MxArray::zeros(&[hidden], Some(DType::BFloat16)).unwrap(),
            );
            raw.insert(
                format!("{lp}post_attention_layernorm.weight"),
                MxArray::zeros(&[hidden], Some(DType::BFloat16)).unwrap(),
            );
            if (l + 1) % 4 != 0 {
                raw.insert(
                    format!("{lp}linear_attn.in_proj_qkv.weight"),
                    rnd_bf16(&[conv_dim, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}linear_attn.in_proj_z.weight"),
                    rnd_bf16(&[value_dim, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}linear_attn.in_proj_a.weight"),
                    rnd_bf16(&[lin_v_heads, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}linear_attn.in_proj_b.weight"),
                    rnd_bf16(&[lin_v_heads, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}linear_attn.conv1d.weight"),
                    rnd_bf16(&[conv_dim, 1, 4], 0.04),
                );
                raw.insert(
                    format!("{lp}linear_attn.A_log"),
                    MxArray::random_normal(&[lin_v_heads], 0.0, 0.2, Some(DType::Float32)).unwrap(),
                );
                raw.insert(
                    format!("{lp}linear_attn.dt_bias"),
                    MxArray::random_normal(&[lin_v_heads], 0.0, 0.2, Some(DType::Float32)).unwrap(),
                );
                raw.insert(
                    format!("{lp}linear_attn.norm.weight"),
                    MxArray::ones(&[lin_head_dim], Some(DType::Float32)).unwrap(),
                );
                raw.insert(
                    format!("{lp}linear_attn.out_proj.weight"),
                    rnd_bf16(&[hidden, value_dim], 0.04),
                );
            } else {
                raw.insert(
                    format!("{lp}self_attn.q_proj.weight"),
                    rnd_bf16(&[2 * num_heads * head_dim, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}self_attn.k_proj.weight"),
                    rnd_bf16(&[num_kv_heads * head_dim, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}self_attn.v_proj.weight"),
                    rnd_bf16(&[num_kv_heads * head_dim, hidden], 0.04),
                );
                raw.insert(
                    format!("{lp}self_attn.o_proj.weight"),
                    rnd_bf16(&[hidden, num_heads * head_dim], 0.04),
                );
                raw.insert(
                    format!("{lp}self_attn.q_norm.weight"),
                    MxArray::zeros(&[head_dim], Some(DType::BFloat16)).unwrap(),
                );
                raw.insert(
                    format!("{lp}self_attn.k_norm.weight"),
                    MxArray::zeros(&[head_dim], Some(DType::BFloat16)).unwrap(),
                );
            }
            raw.insert(
                format!("{lp}mlp.gate_proj.weight"),
                rnd_bf16(&[intermediate, hidden], 0.04),
            );
            raw.insert(
                format!("{lp}mlp.up_proj.weight"),
                rnd_bf16(&[intermediate, hidden], 0.04),
            );
            raw.insert(
                format!("{lp}mlp.down_proj.weight"),
                rnd_bf16(&[hidden, intermediate], 0.04),
            );
        }

        save_safetensors(tmp_dir.join("model.safetensors"), &mut raw, None).unwrap();
        drop(raw);

        let (mut atd_model, _bytes) = FishAtdInner::load(&tmp_dir).unwrap();
        let mel = MxArray::random_normal(&[128, 300], 0.0, 0.5, Some(DType::Float32)).unwrap();
        let text_emb_base = rnd_bf16(&[1, 4, hidden], 0.05);
        MxArray::eval_arrays(&[&mel, &text_emb_base]).unwrap();
        let prefix_id = atd_model.config.turn_detection.turn_slot_token_id;
        let [lo, hi] = atd_model.config.turn_detection.chunk_encoder_frames;

        // 8 warmup + 20 timed chunks (= 28 chunks = 224 tokens <= 256 initial KV cap).
        let (atd_warmup, atd_iters) = (8usize, 20usize);
        fn bench_atd_median(warmup: usize, iters: usize, mut step_fn: impl FnMut()) -> f64 {
            for _ in 0..warmup {
                step_fn();
            }
            synchronize();
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                step_fn();
                synchronize();
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        }

        gpu_p0_spin(8);

        // 9a baseline: `forward_chunk` with CUDA Graphs OFF.
        let atd_graphs_off_us = {
            let _no_graphs = CudaGraphsGuard::disable_for_prefill();
            let mut caches = Qwen3_5LayerCache::fresh_layer_caches(&atd_model.config.text_config);
            bench_atd_median(atd_warmup, atd_iters, || {
                let _ = atd_model
                    .forward_chunk(&mel, prefix_id, false, &mut caches)
                    .unwrap();
            })
        };

        // 9a optimized / 9b optimized: `forward_chunk` with CUDA Graphs ON + tail/L31 pruning.
        let atd_graphs_on_us = {
            let mut caches = Qwen3_5LayerCache::fresh_layer_caches(&atd_model.config.text_config);
            bench_atd_median(atd_warmup, atd_iters, || {
                let _ = atd_model
                    .forward_chunk(&mel, prefix_id, false, &mut caches)
                    .unwrap();
            })
        };

        // 9b baseline: unpruned 32L AudioEncoder + unpruned 32L LM + full final_norm (Graphs ON).
        let atd_unpruned_us = {
            let mut caches = Qwen3_5LayerCache::fresh_layer_caches(&atd_model.config.text_config);
            bench_atd_median(atd_warmup, atd_iters, || {
                let audio_full = atd_model.audio_encoder.forward(&mel).unwrap();
                let audio_slice = audio_full.slice_axis(0, lo as i64, hi as i64).unwrap();
                let left = text_emb_base.slice_axis(1, 0, 2).unwrap();
                let mid = audio_slice.reshape(&[1, 4, hidden]).unwrap();
                let right = text_emb_base.slice_axis(1, 2, 4).unwrap();
                let mut h = MxArray::concatenate_many(vec![&left, &mid, &right], Some(1)).unwrap();
                for (layer, cache) in atd_model.lm.layers.iter_mut().zip(caches.iter_mut()) {
                    h = layer.forward(&h, None, Some(cache), None, true).unwrap();
                }
                let normed = atd_model.lm.final_norm.forward(&h).unwrap();
                let last_h = normed
                    .slice_axis(1, 7, 8)
                    .unwrap()
                    .reshape(&[1, hidden])
                    .unwrap();
                let logits_f32 = last_h
                    .matmul(&atd_model.turn_rows_t)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap();
                let mut to_eval: Vec<&MxArray> = Vec::with_capacity(caches.len() * 2 + 1);
                to_eval.push(&logits_f32);
                for c in &caches {
                    c.collect_arrays(&mut to_eval);
                }
                MxArray::eval_arrays(&to_eval).unwrap();
                let _ = logits_f32.to_float32().unwrap();
            })
        };

        rows.push((
            "9a. ATD forward_chunk 64L (Graphs ON vs OFF)".to_string(),
            atd_graphs_off_us,
            atd_graphs_on_us,
        ));
        rows.push((
            "9b. ATD forward_chunk 64L (Tail+L31 Pruned vs Full)".to_string(),
            atd_unpruned_us,
            atd_graphs_on_us,
        ));

        drop(atd_model);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        synchronize_and_clear_cache();
    }

    // 10. Frontend Mel Tail ([300, 128] F32): mlx_mel_log_norm_transpose vs 5-op unfused chain
    {
        let mel = det_tensor(&[300, 128], 310_001, 5.0)
            .abs()
            .unwrap()
            .add_scalar(1e-4)
            .unwrap();
        let eps = MxArray::scalar_float(1e-10).unwrap();
        let floor_arr = MxArray::scalar_float(-4.0).unwrap();
        MxArray::eval_arrays(&[&mel, &eps, &floor_arr]).unwrap();
        gpu_p0_spin(8);

        let base_us = bench_us_batched(warmup, iters, 8, || {
            let out = mel
                .maximum(&eps)
                .unwrap()
                .log10()
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap()
                .maximum(&floor_arr)
                .unwrap()
                .add_scalar(4.0)
                .unwrap()
                .div_scalar(4.0)
                .unwrap();
            vec![out]
        });

        let opt_us = bench_us_batched(warmup, iters, 8, || {
            let h =
                unsafe { mlx_sys::mlx_mel_log_norm_transpose(mel.as_raw_ptr(), -4.0, 4.0, 0.25) };
            vec![MxArray::from_handle(h, "bench_mel_tail").unwrap()]
        });

        rows.push((
            "10. Frontend Mel Tail [300,128] F32".to_string(),
            base_us,
            opt_us,
        ));
    }

    // 11. Fish DAC End-to-End `streaming_step` (production `FishDacConfig::s2_pro()` geometry:
    //     LayerScale folded + fused SDPA + fused DWConv + fused OverlapAdd+Snake float4,
    //     T=4 frames = 8192 samples = 185.8 ms @ 44.1 kHz).
    let dac_summary: (f64, f64) = {
        let cfg = FishDacConfig::s2_pro();
        let mut raw = HashMap::new();
        let rnd_f32 = |shape: &[i64], std: f64| {
            MxArray::random_normal(shape, 0.0, std, Some(DType::Float32)).unwrap()
        };
        let add_wn_conv1d = |map: &mut HashMap<String, MxArray>,
                             prefix: &str,
                             out_c: i64,
                             in_c: i64,
                             k: i64,
                             wrapped: bool| {
            let g = MxArray::ones(&[out_c, 1, 1], Some(DType::Float32))
                .unwrap()
                .mul_scalar(0.1)
                .unwrap();
            let v = rnd_f32(&[out_c, in_c, k], 0.15);
            let b = MxArray::zeros(&[out_c], Some(DType::Float32)).unwrap();
            if wrapped {
                map.insert(
                    format!("{prefix}.conv.parametrizations.weight.original0"),
                    g,
                );
                map.insert(
                    format!("{prefix}.conv.parametrizations.weight.original1"),
                    v,
                );
                map.insert(format!("{prefix}.conv.bias"), b);
            } else {
                map.insert(format!("{prefix}.weight_g"), g);
                map.insert(format!("{prefix}.weight_v"), v);
                map.insert(format!("{prefix}.bias"), b);
            }
        };
        let add_wn_transconv1d =
            |map: &mut HashMap<String, MxArray>, prefix: &str, in_c: i64, out_c: i64, k: i64| {
                let g = MxArray::ones(&[in_c, 1, 1], Some(DType::Float32))
                    .unwrap()
                    .mul_scalar(0.1)
                    .unwrap();
                let v = rnd_f32(&[in_c, out_c, k], 0.15);
                let b = MxArray::zeros(&[out_c], Some(DType::Float32)).unwrap();
                map.insert(
                    format!("{prefix}.conv.parametrizations.weight.original0"),
                    g,
                );
                map.insert(
                    format!("{prefix}.conv.parametrizations.weight.original1"),
                    v,
                );
                map.insert(format!("{prefix}.conv.bias"), b);
            };
        let add_snake = |map: &mut HashMap<String, MxArray>, prefix: &str, dim: i64| {
            map.insert(
                format!("{prefix}.alpha"),
                MxArray::ones(&[1, dim, 1], Some(DType::Float32)).unwrap(),
            );
        };

        // Quantizer decode tables
        add_wn_conv1d(
            &mut raw,
            "quantizer.semantic_quantizer.quantizers.0.out_proj",
            cfg.latent_dim,
            cfg.codebook_dim,
            1,
            false,
        );
        raw.insert(
            "quantizer.semantic_quantizer.quantizers.0.codebook.weight".to_string(),
            rnd_f32(&[cfg.semantic_codebook_size as i64, cfg.codebook_dim], 0.3),
        );
        for i in 0..cfg.n_residual_codebooks {
            let qp = format!("quantizer.quantizer.quantizers.{i}");
            add_wn_conv1d(
                &mut raw,
                &format!("{qp}.out_proj"),
                cfg.latent_dim,
                cfg.codebook_dim,
                1,
                false,
            );
            raw.insert(
                format!("{qp}.codebook.weight"),
                rnd_f32(&[cfg.residual_codebook_size as i64, cfg.codebook_dim], 0.3),
            );
        }

        // Upsample stages (TransConv + ConvNeXt with LayerScale gamma)
        for (idx, &f) in cfg.downsample_factor.iter().rev().enumerate() {
            raw.insert(
                format!("quantizer.upsample.{idx}.0.conv.weight"),
                rnd_f32(&[cfg.latent_dim, cfg.latent_dim, f], 0.08),
            );
            raw.insert(
                format!("quantizer.upsample.{idx}.0.conv.bias"),
                MxArray::zeros(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            let cp = format!("quantizer.upsample.{idx}.1");
            raw.insert(
                format!("{cp}.dwconv.conv.weight"),
                rnd_f32(&[cfg.latent_dim, 1, 7], 0.1),
            );
            raw.insert(
                format!("{cp}.dwconv.conv.bias"),
                MxArray::zeros(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{cp}.norm.weight"),
                MxArray::ones(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{cp}.norm.bias"),
                MxArray::zeros(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{cp}.pwconv1.weight"),
                rnd_f32(&[cfg.latent_dim * 4, cfg.latent_dim], 0.05),
            );
            raw.insert(
                format!("{cp}.pwconv1.bias"),
                MxArray::zeros(&[cfg.latent_dim * 4], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{cp}.pwconv2.weight"),
                rnd_f32(&[cfg.latent_dim, cfg.latent_dim * 4], 0.05),
            );
            raw.insert(
                format!("{cp}.pwconv2.bias"),
                MxArray::zeros(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{cp}.gamma"),
                MxArray::ones(&[cfg.latent_dim], Some(DType::Float32))
                    .unwrap()
                    .mul_scalar(0.1)
                    .unwrap(),
            );
        }

        // Post-module 8L WindowLimitedTransformer (with LayerScale gammas folded at load)
        let q_size = (cfg.pre_post_n_head as i64) * cfg.pre_post_head_dim;
        for l in 0..cfg.pre_post_n_layer {
            let lp = format!("quantizer.post_module.layers.{l}");
            raw.insert(
                format!("{lp}.attention.wqkv.weight"),
                rnd_f32(&[3 * q_size, cfg.latent_dim], 0.05),
            );
            raw.insert(
                format!("{lp}.attention.wo.weight"),
                rnd_f32(&[cfg.latent_dim, q_size], 0.05),
            );
            raw.insert(
                format!("{lp}.feed_forward.w1.weight"),
                rnd_f32(&[cfg.pre_post_intermediate, cfg.latent_dim], 0.05),
            );
            raw.insert(
                format!("{lp}.feed_forward.w2.weight"),
                rnd_f32(&[cfg.latent_dim, cfg.pre_post_intermediate], 0.05),
            );
            raw.insert(
                format!("{lp}.feed_forward.w3.weight"),
                rnd_f32(&[cfg.pre_post_intermediate, cfg.latent_dim], 0.05),
            );
            raw.insert(
                format!("{lp}.attention_norm.weight"),
                MxArray::ones(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{lp}.ffn_norm.weight"),
                MxArray::ones(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{lp}.attention_layer_scale.gamma"),
                MxArray::ones(&[cfg.latent_dim], Some(DType::Float32))
                    .unwrap()
                    .mul_scalar(0.1)
                    .unwrap(),
            );
            raw.insert(
                format!("{lp}.ffn_layer_scale.gamma"),
                MxArray::ones(&[cfg.latent_dim], Some(DType::Float32))
                    .unwrap()
                    .mul_scalar(0.1)
                    .unwrap(),
            );
        }
        raw.insert(
            "quantizer.post_module.norm.weight".to_string(),
            MxArray::ones(&[cfg.latent_dim], Some(DType::Float32)).unwrap(),
        );

        // Decoder (1536 -> 768 -> 384 -> 192 -> 96 -> 1)
        add_wn_conv1d(
            &mut raw,
            "decoder.model.0",
            cfg.decoder_dim,
            cfg.latent_dim,
            7,
            true,
        );
        let mut dec_in = cfg.decoder_dim;
        for (idx, &stride) in cfg.decoder_rates.iter().enumerate() {
            let dec_out = dec_in / 2;
            let dp = format!("decoder.model.{}", idx + 1);
            add_snake(&mut raw, &format!("{dp}.block.0"), dec_in);
            add_wn_transconv1d(
                &mut raw,
                &format!("{dp}.block.1"),
                dec_in,
                dec_out,
                2 * stride,
            );
            for r in 0..3 {
                let rp = format!("{dp}.block.{}", r + 2);
                add_snake(&mut raw, &format!("{rp}.block.0"), dec_out);
                add_wn_conv1d(
                    &mut raw,
                    &format!("{rp}.block.1"),
                    dec_out,
                    dec_out,
                    7,
                    true,
                );
                add_snake(&mut raw, &format!("{rp}.block.2"), dec_out);
                add_wn_conv1d(
                    &mut raw,
                    &format!("{rp}.block.3"),
                    dec_out,
                    dec_out,
                    1,
                    true,
                );
            }
            dec_in = dec_out;
        }
        let dec_s_idx = cfg.decoder_rates.len() + 1;
        let dec_c_idx = cfg.decoder_rates.len() + 2;
        add_snake(&mut raw, &format!("decoder.model.{dec_s_idx}"), dec_in);
        add_wn_conv1d(
            &mut raw,
            &format!("decoder.model.{dec_c_idx}"),
            1,
            dec_in,
            7,
            true,
        );

        let weights = CodecWeights::from_raw(raw, false).unwrap();
        let codec = FishDacCodec::load(&weights, cfg.clone()).unwrap();
        drop(weights);

        let chunk_frames = 4usize;
        let n_cb = cfg.num_codebooks();
        let mut code_data = Vec::with_capacity(n_cb * chunk_frames);
        for cb in 0..n_cb {
            let max_code = if cb == 0 {
                cfg.semantic_codebook_size
            } else {
                cfg.residual_codebook_size
            };
            for t in 0..chunk_frames {
                code_data.push(((cb * 31 + t * 17 + 3) % max_code) as i32);
            }
        }
        let codes =
            MxArray::from_int32(&code_data, &[1, n_cb as i64, chunk_frames as i64]).unwrap();
        codes.eval();

        let (dac_warmup, dac_iters) = (6usize, 20usize);
        let bench_dac = |disable_graphs: bool| -> f64 {
            let _guard = disable_graphs.then(CudaGraphsGuard::disable_for_prefill);
            let mut state = codec.new_decode_state();
            let mut step = || {
                let audio = codec.streaming_step(&codes, &mut state).unwrap();
                let mut to_eval: Vec<&MxArray> = Vec::with_capacity(65);
                to_eval.push(&audio);
                to_eval.extend(state.retained_arrays());
                MxArray::eval_arrays(&to_eval).unwrap();
            };
            for _ in 0..dac_warmup {
                step();
            }
            synchronize();
            let mut samples = Vec::with_capacity(dac_iters);
            for _ in 0..dac_iters {
                let t0 = std::time::Instant::now();
                step();
                synchronize();
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        };

        gpu_p0_spin(8);
        let dac_graphs_off_us = bench_dac(true);
        let dac_graphs_on_us = bench_dac(false);
        rows.push((
            "11. Fish DAC s2-pro streaming_step (T=4, Graphs)".to_string(),
            dac_graphs_off_us,
            dac_graphs_on_us,
        ));

        drop(codec);
        synchronize_and_clear_cache();
        (dac_graphs_on_us, chunk_frames as f64)
    };

    // 12. Fused MxArray::addmm (cuBLASLt CUBLASLT_EPILOGUE_BIAS) vs matmul + add
    {
        let cases: &[(&str, i64, i64, i64, DType, u64)] = &[
            (
                "12a. addmm M=1 BF16 [1,2048]@[2048,2048]",
                1,
                2048,
                2048,
                DType::BFloat16,
                312_001,
            ),
            (
                "12b. addmm M=13 BF16 [13,1280]@[1280,1280]",
                13,
                1280,
                1280,
                DType::BFloat16,
                312_010,
            ),
            (
                "12c. addmm M=39 BF16 [39,1280]@[1280,5120]",
                39,
                1280,
                5120,
                DType::BFloat16,
                312_020,
            ),
            (
                "12d. addmm M=256 F32 [256,7168]@[7168,1024]",
                256,
                7168,
                1024,
                DType::Float32,
                312_030,
            ),
        ];
        let prebuilt: Vec<(&str, MxArray, MxArray, MxArray)> = cases
            .iter()
            .map(|&(name, m, k, n, dt, seed)| {
                let a = det_tensor(&[m, k], seed, 0.25).astype(dt).unwrap();
                let w_t = det_tensor(&[n, k], seed + 1, 0.1)
                    .astype(dt)
                    .unwrap()
                    .transpose(Some(&[1, 0]))
                    .unwrap();
                let bias = det_tensor(&[n], seed + 2, 0.1).astype(dt).unwrap();
                (name, a, w_t, bias)
            })
            .collect();
        let mut refs: Vec<&MxArray> = Vec::with_capacity(prebuilt.len() * 3);
        for (_, a, w_t, bias) in &prebuilt {
            refs.extend([a, w_t, bias]);
        }
        MxArray::eval_arrays(&refs).unwrap();
        gpu_p0_spin(8);

        for (name, a, w_t, bias) in &prebuilt {
            let base_us = bench_us_batched(warmup, iters, 8, || {
                vec![a.matmul(w_t).unwrap().add(bias).unwrap()]
            });
            let opt_us = bench_us_batched(warmup, iters, 8, || {
                vec![a.addmm(bias, w_t, None, None).unwrap()]
            });
            rows.push(((*name).to_string(), base_us, opt_us));
        }
    }

    println!();
    println!(
        "{:<54} | {:>12} | {:>12} | {:>8}",
        "Fish CUDA Optimization Benchmark (median us/iter)",
        "Baseline us",
        "Optimized us",
        "Speedup"
    );
    println!("{}", "-".repeat(96));
    for (name, base_us, opt_us) in &rows {
        let speedup = if *opt_us > 0.0 {
            base_us / opt_us
        } else {
            f64::INFINITY
        };
        println!(
            "{:<54} | {:>12.1} | {:>12.1} | {:>7.2}x",
            name, base_us, opt_us, speedup
        );
    }
    let (dac_chunk_us, dac_frames) = dac_summary;
    let dac_us_per_frame = dac_chunk_us / dac_frames;
    let audio_us_per_chunk = dac_frames * (2048.0 / 44_100.0) * 1e6;
    println!(
        "Fish DAC s2-pro streaming_step (T={:.0} = 8192 samples = {:.1} ms audio): {:.1} us/chunk ({:.1} us/frame, {:.1}x real-time)",
        dac_frames,
        audio_us_per_chunk / 1e3,
        dac_chunk_us,
        dac_us_per_frame,
        audio_us_per_chunk / dac_chunk_us,
    );
    println!();
}
