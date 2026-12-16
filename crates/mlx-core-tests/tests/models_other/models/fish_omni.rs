use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use mlx_core::array::{DType, MxArray, set_thread_tf32};
use mlx_core::engine::backend::{ChatBackend, ChunkSink, ResetScope};
use mlx_core::engine::plan::SpeculativeKind;
use mlx_core::engine::session::{session_continue, session_start, session_start_stream};
use mlx_core::engine::types::{ChatConfig, ChatStreamChunk};
use mlx_core::models::fish_audio::{
    FishAudioEncoderConfig, FishAudioFrontendConfig, FishCausalAudioEncoder, FishMelExtractor,
    MelNormMode, SAMPLE_RATE,
};
use mlx_core::models::fish_omni::model::{
    MAX_CLIP_DURATION_SECONDS, MAX_INPUT_WAV_SAMPLE_RATE, MAX_TOTAL_AUDIO_DURATION_SECONDS,
    MIN_INPUT_WAV_SAMPLE_RATE,
};
use mlx_core::models::fish_omni::{
    AUDIO_END_TOKEN, AUDIO_PAD_TOKEN, AUDIO_START_TOKEN, FishOmniAudioSessionOptions,
    FishOmniAudioSessionState, FishOmniConfig, FishOmniInner, STREAM_BLOCK_SAMPLES,
    STREAM_BLOCK_WITH_OVERLAP, expand_audio_pad_tokens, load_fish_omni_inner,
    prepare_fish_omni_messages, scatter_audio_embeddings,
};
use mlx_core::models::quantized_linear::LinearProj;
use mlx_core::models::qwen3_5::model::Qwen35Inner;
use mlx_core::models::qwen3_5_moe::config::Qwen3_5MoeConfig;
use mlx_core::nn::Linear;
use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
use napi::Status;
use napi::bindgen_prelude::{Result as NapiResult, Uint8Array};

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

fn workspace_root() -> PathBuf {
    mlx_core_tests::mlx_core_dir()
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn thinker_checkpoint_dir() -> PathBuf {
    workspace_root().join(".cache/models/realtime1-mini-thinker")
}

fn sample_speech_wav_path() -> PathBuf {
    workspace_root().join(".cache/models/realtime1-mini-atd/examples/sample_speech.wav")
}

fn deterministic_tensor(shape: &[i64], seed: u64, scale: f32) -> MxArray {
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed | 1;
    let data: Vec<f32> = (0..total)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            unit * scale
        })
        .collect();
    MxArray::from_float32(&data, shape).unwrap()
}

fn deterministic_ones_perturbed(shape: &[i64], seed: u64, jitter: f32) -> MxArray {
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed | 1;
    let data: Vec<f32> = (0..total)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            1.0 + unit * jitter
        })
        .collect();
    MxArray::from_float32(&data, shape).unwrap()
}

fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
    MxArray::eval_arrays(&[a, b]).unwrap();
    let a_vals = a.astype(DType::Float32).unwrap().to_float32().unwrap();
    let b_vals = b.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert_eq!(a_vals.len(), b_vals.len());
    a_vals
        .iter()
        .zip(b_vals.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn synthetic_pcm(num_samples: usize, sample_rate: u32) -> Vec<f32> {
    (0..num_samples)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 660.0 * t).cos()
        })
        .collect()
}

fn encode_pcm16_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

fn encode_zero_pcm16_wav(num_samples: usize, sample_rate: u32) -> Vec<u8> {
    let data_bytes = (num_samples * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = vec![0u8; (44 + data_bytes) as usize];
    out[0..4].copy_from_slice(b"RIFF");
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    out[8..12].copy_from_slice(b"WAVE");
    out[12..16].copy_from_slice(b"fmt ");
    out[16..20].copy_from_slice(&16u32.to_le_bytes());
    out[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    out[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    out[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    out[28..32].copy_from_slice(&(sample_rate * 2).to_le_bytes());
    out[32..34].copy_from_slice(&2u16.to_le_bytes());
    out[34..36].copy_from_slice(&16u16.to_le_bytes());
    out[36..40].copy_from_slice(b"data");
    out[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    out
}

fn build_synthetic_encoder_weights(
    cfg: &FishAudioEncoderConfig,
    prefix: &str,
) -> HashMap<String, MxArray> {
    let mut w = HashMap::new();
    let ds = cfg.downsample_hidden_size as i64;
    let d_model = cfg.d_model as i64;
    let ffn = cfg.encoder_ffn_dim as i64;
    let conv_in = cfg.conv_out_in_features() as i64;
    let proj_hidden = cfg.proj_hidden_size() as i64;
    let out_dim = cfg.output_dim as i64;

    let mut insert_conv = |name: &str, out_ch: i64, in_ch: i64, seed: u64| {
        let oihw = deterministic_tensor(&[out_ch, in_ch, 3, 3], seed, 0.12);
        let bias = deterministic_tensor(&[out_ch], seed + 1, 0.1);
        w.insert(format!("{prefix}{name}.weight"), oihw);
        w.insert(format!("{prefix}{name}.bias"), bias);
    };

    insert_conv("conv2d1", ds, 1, 101);
    insert_conv("conv2d2", ds, ds, 201);
    insert_conv("conv2d3", ds, ds, 301);

    w.insert(
        format!("{prefix}conv_out.weight"),
        deterministic_tensor(&[d_model, conv_in], 401, 0.08),
    );

    for layer in 0..cfg.encoder_layers {
        let lp = format!("{prefix}layers.{layer}.");
        let base = 1000 + (layer as u64) * 100;
        w.insert(
            format!("{lp}self_attn_layer_norm.weight"),
            deterministic_ones_perturbed(&[d_model], base + 1, 0.08),
        );
        w.insert(
            format!("{lp}self_attn_layer_norm.bias"),
            deterministic_tensor(&[d_model], base + 2, 0.04),
        );
        for (i, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            let s = base + 10 + (i as u64) * 4;
            w.insert(
                format!("{lp}self_attn.{proj}.weight"),
                deterministic_tensor(&[d_model, d_model], s, 0.08),
            );
            w.insert(
                format!("{lp}self_attn.{proj}.bias"),
                deterministic_tensor(&[d_model], s + 1, 0.03),
            );
        }
        w.insert(
            format!("{lp}final_layer_norm.weight"),
            deterministic_ones_perturbed(&[d_model], base + 40, 0.08),
        );
        w.insert(
            format!("{lp}final_layer_norm.bias"),
            deterministic_tensor(&[d_model], base + 41, 0.04),
        );
        w.insert(
            format!("{lp}fc1.weight"),
            deterministic_tensor(&[ffn, d_model], base + 50, 0.08),
        );
        w.insert(
            format!("{lp}fc1.bias"),
            deterministic_tensor(&[ffn], base + 51, 0.03),
        );
        w.insert(
            format!("{lp}fc2.weight"),
            deterministic_tensor(&[d_model, ffn], base + 60, 0.08),
        );
        w.insert(
            format!("{lp}fc2.bias"),
            deterministic_tensor(&[d_model], base + 61, 0.03),
        );
    }

    w.insert(
        format!("{prefix}ln_post.weight"),
        deterministic_ones_perturbed(&[d_model], 9001, 0.08),
    );
    w.insert(
        format!("{prefix}ln_post.bias"),
        deterministic_tensor(&[d_model], 9002, 0.04),
    );
    w.insert(
        format!("{prefix}proj1.weight"),
        deterministic_tensor(&[proj_hidden, d_model], 9010, 0.08),
    );
    w.insert(
        format!("{prefix}proj1.bias"),
        deterministic_tensor(&[proj_hidden], 9011, 0.03),
    );
    w.insert(
        format!("{prefix}proj2.weight"),
        deterministic_tensor(&[out_dim, proj_hidden], 9020, 0.08),
    );
    w.insert(
        format!("{prefix}proj2.bias"),
        deterministic_tensor(&[out_dim], 9021, 0.03),
    );
    w
}

/// Exact Fish Realtime1-Mini-Thinker chat_template.jinja embedded verbatim so isolated CI runs
/// exercise the exact same Qwen3.5 `loop.index0 > ns.last_query_index` prefix-reuse logic as
/// local checkpoint runs.
fn thinker_chat_template() -> String {
    r##"{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {%- if content %}
            {{- '\n\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}"##
        .to_string()
}

fn build_synthetic_tokenizer() -> (Arc<Qwen3Tokenizer>, i32, i32, i32, i32, i32) {
    use tokenizers::{AddedToken, Tokenizer, pre_tokenizers::byte_level::ByteLevel};

    let vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let model: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        })
        .to_string(),
    )
    .unwrap();
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_tokens([
        AddedToken::from("<|endoftext|>", true),
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<think>", false),
        AddedToken::from("</think>", false),
        AddedToken::from(AUDIO_START_TOKEN, true),
        AddedToken::from(AUDIO_END_TOKEN, true),
        AddedToken::from(AUDIO_PAD_TOKEN, true),
    ])
    .unwrap();

    let pad_id = tok.token_to_id("<|endoftext|>").unwrap() as i32;
    let eos_id = tok.token_to_id("<|im_end|>").unwrap() as i32;
    let audio_start_id = tok.token_to_id(AUDIO_START_TOKEN).unwrap() as i32;
    let audio_end_id = tok.token_to_id(AUDIO_END_TOKEN).unwrap() as i32;
    let audio_pad_id = tok.token_to_id(AUDIO_PAD_TOKEN).unwrap() as i32;

    let qwen_tok = Qwen3Tokenizer::from_tokenizer(tok, Some(thinker_chat_template())).unwrap();
    (
        Arc::new(qwen_tok),
        pad_id,
        eos_id,
        audio_start_id,
        audio_end_id,
        audio_pad_id,
    )
}

fn build_synthetic_fish_omni_inner() -> FishOmniInner {
    build_synthetic_fish_omni_inner_opts(2048, 0)
}

fn build_synthetic_fish_omni_inner_with_max_source_positions(
    max_source_positions: usize,
) -> FishOmniInner {
    build_synthetic_fish_omni_inner_opts(max_source_positions, 0)
}

fn build_synthetic_fish_omni_inner_with_mtp() -> FishOmniInner {
    build_synthetic_fish_omni_inner_opts(2048, 1)
}

fn build_synthetic_fish_omni_inner_opts(
    max_source_positions: usize,
    n_mtp_layers: i32,
) -> FishOmniInner {
    build_synthetic_fish_omni_inner_full("sample", 800, max_source_positions, 4096, n_mtp_layers)
}

fn build_synthetic_fish_omni_inner_full(
    attention_segment_mode: &str,
    n_window_infer: usize,
    max_source_positions: usize,
    max_position_embeddings: i32,
    n_mtp_layers: i32,
) -> FishOmniInner {
    let (tokenizer, pad_id, eos_id, audio_start_id, audio_end_id, audio_pad_id) =
        build_synthetic_tokenizer();
    let vocab_size = tokenizer.vocab_size() as i32;
    let hidden_size = 64;

    let enc_cfg = FishAudioEncoderConfig {
        num_mel_bins: 128,
        d_model: 64,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 128,
        output_dim: hidden_size as usize,
        downsample_hidden_size: 16,
        max_source_positions,
        n_window: 50,
        n_window_infer,
        conv_chunksize: 500,
        scale_embedding: false,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000.0,
        attention_segment_mode: attention_segment_mode.to_owned(),
        attention_window_size: Some([15, 0]),
        first_layer_attention_window_size: None,
        proj_hidden_dim: None,
    };

    let text_cfg = Qwen3_5MoeConfig {
        vocab_size,
        hidden_size,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 32,
        rms_norm_eps: 1e-6,
        head_dim: 16,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings,
        pad_token_id: pad_id,
        eos_token_id: eos_id,
        bos_token_id: pad_id,
        linear_num_value_heads: 4,
        linear_num_key_heads: 2,
        linear_key_head_dim: if n_mtp_layers > 0 { 32 } else { 16 },
        linear_value_head_dim: if n_mtp_layers > 0 { 32 } else { 16 },
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.5,
        rope_theta: 10_000.0,
        num_experts: 4,
        num_experts_per_tok: 2,
        decoder_sparse_step: 1,
        shared_expert_intermediate_size: Some(32),
        moe_intermediate_size: Some(32),
        norm_topk_prob: true,
        mlp_only_layers: None,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        rope_scaling: None,
    };

    let frontend_cfg = FishAudioFrontendConfig::default();
    let mut cfg = FishOmniConfig {
        audio_encoder_config: enc_cfg.clone(),
        text_config: text_cfg.clone(),
        fish_audio_frontend: frontend_cfg.clone(),
        audio_pad_token_id: audio_pad_id,
        audio_start_token_id: audio_start_id,
        audio_end_token_id: audio_end_id,
        eos_token_id: eos_id,
        pad_token_id: pad_id,
    };
    cfg.validate().unwrap();
    cfg.resolve_audio_tokens_from_tokenizer(&tokenizer).unwrap();

    let enc_weights = build_synthetic_encoder_weights(&enc_cfg, "audio_encoder.");
    let audio_encoder =
        FishCausalAudioEncoder::from_weights(enc_cfg, &enc_weights, "audio_encoder.").unwrap();
    let mel_extractor = FishMelExtractor::new(frontend_cfg).unwrap();
    let mut lm = Qwen35Inner::new_moe(text_cfg).unwrap();
    // Give `lm_head` deterministic weights biased toward printable ASCII letters (`a`..=`z`)
    // so greedy synthetic decoding stays sensitive to the hidden state while never randomly
    // emitting invalid UTF-8 bytes or accidental `<|im_end|>` / special tokens.
    let mut head = Linear::new(hidden_size as u32, vocab_size as u32, Some(true)).unwrap();
    let head_weight = deterministic_tensor(&[vocab_size as i64, hidden_size as i64], 5001, 0.1);
    head.set_weight(&head_weight).unwrap();
    let mut bias_data = vec![0.0f32; vocab_size as usize];
    for ch in b'a'..=b'z' {
        let s = (ch as char).to_string();
        let ids = tokenizer.encode_sync(&s, Some(false)).unwrap();
        if ids.len() == 1
            && let Some(slot) = bias_data.get_mut(ids[0] as usize)
        {
            *slot = 10.0;
        }
    }
    let bias = MxArray::from_float32(&bias_data, &[vocab_size as i64]).unwrap();
    head.set_bias(Some(&bias)).unwrap();
    lm.lm_head = Some(LinearProj::Standard(head));
    if n_mtp_layers > 0 {
        lm.mtp_weights_loaded = true;
    }
    lm.set_tokenizer(Arc::clone(&tokenizer));

    FishOmniInner::from_parts(cfg, mel_extractor, audio_encoder, lm, tokenizer, None).unwrap()
}

fn text_msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

fn audio_msg(role: &str, content: &str, wav_clips: Vec<Vec<u8>>) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: Some(
            wav_clips
                .into_iter()
                .map(|b| Uint8Array::with_data_copied(&b))
                .collect(),
        ),
    }
}

struct CollectingSink {
    chunks: Mutex<Vec<ChatStreamChunk>>,
    errors: Mutex<Vec<String>>,
}

impl CollectingSink {
    fn new() -> Self {
        Self {
            chunks: Mutex::new(Vec::new()),
            errors: Mutex::new(Vec::new()),
        }
    }
}

impl ChunkSink for CollectingSink {
    fn send(&self, chunk: NapiResult<ChatStreamChunk>) {
        match chunk {
            Ok(c) => self.chunks.lock().unwrap().push(c),
            Err(e) => self.errors.lock().unwrap().push(e.reason),
        }
    }
}

// =========================================================================
// 1. Config parsing & validation tests
// =========================================================================

#[test]
fn test_fish_omni_config_parses_real_checkpoint() {
    let cfg_path = thinker_checkpoint_dir().join("config.json");
    if !cfg_path.exists() {
        eprintln!(
            "Skipping real config.json check: '{}' missing",
            cfg_path.display()
        );
        return;
    }

    let cfg = FishOmniConfig::from_file(&cfg_path).expect("parse realtime1-mini-thinker config");
    assert_eq!(cfg.audio_encoder_config.encoder_layers, 32);
    assert_eq!(cfg.audio_encoder_config.d_model, 1280);
    assert_eq!(cfg.audio_encoder_config.output_dim, 2048);
    assert_eq!(
        cfg.audio_encoder_config.attention_window_size,
        Some([255, 0])
    );
    assert_eq!(cfg.audio_encoder_config.rope_base, 10_000.0);
    assert_eq!(cfg.audio_encoder_config.pe_mode, "rope");

    assert_eq!(cfg.text_config.num_layers, 40);
    assert_eq!(cfg.text_config.hidden_size, 2048);
    assert_eq!(cfg.text_config.num_heads, 16);
    assert_eq!(cfg.text_config.num_kv_heads, 2);
    assert_eq!(cfg.text_config.head_dim, 256);
    assert_eq!(cfg.text_config.num_experts, 256);
    assert_eq!(cfg.text_config.num_experts_per_tok, 8);
    assert_eq!(cfg.text_config.full_attention_interval, 4);
    assert_eq!(cfg.text_config.vocab_size, 252_288);
    assert_eq!(cfg.text_config.n_mtp_layers, 1);

    assert_eq!(cfg.fish_audio_frontend.sample_rate, 16_000);
    assert_eq!(cfg.fish_audio_frontend.n_fft, 400);
    assert_eq!(cfg.fish_audio_frontend.win_length, 400);
    assert_eq!(cfg.fish_audio_frontend.hop_length, 160);
    assert_eq!(cfg.fish_audio_frontend.n_mels, 128);
    assert_eq!(cfg.fish_audio_frontend.pad_multiple, 640);
    assert!(!cfg.fish_audio_frontend.mel_center);

    assert_eq!(cfg.audio_pad_token_id, 248_076);
    assert_eq!(cfg.audio_start_token_id, 248_070);
    assert_eq!(cfg.audio_end_token_id, 248_071);
    assert_eq!(cfg.eos_token_id, 248_046);
    assert_eq!(cfg.pad_token_id, 248_044);

    assert!(cfg.num_parameters() > 30_000_000_000);
    let napi_cfg = cfg.to_napi();
    assert_eq!(napi_cfg.hidden_size, 2048);
    assert_eq!(napi_cfg.encoder_layers, 32);
    assert_eq!(napi_cfg.encoder_output_dim, 2048);
    assert_eq!(napi_cfg.sample_rate, 16_000);
}

fn minimal_valid_fish_omni_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "fish_omni",
        "audio_decoder_config": null,
        "audio_pad_token_id": 248076,
        "eos_token_id": 248046,
        "pad_token_id": 248044,
        "audio_encoder_config": {
            "model_type": "fish_qwen3_audio_encoder",
            "d_model": 64,
            "downsample_hidden_size": 16,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 128,
            "encoder_layers": 2,
            "num_mel_bins": 128,
            "output_dim": 64,
            "pe_mode": "rope",
            "rope_base": 10000,
            "attention_window_size": [15, 0]
        },
        "text_config": {
            "model_type": "fish_omni_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 32,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ],
            "mlp_layer_types": ["moe", "moe", "moe", "moe"],
            "layernorm_zero_centered_gamma": true
        },
        "fish_audio_frontend": {
            "sample_rate": 16000,
            "n_fft": 400,
            "win_length": 400,
            "hop_length": 160,
            "n_mels": 128,
            "pad_multiple": 640,
            "mel_center": false
        }
    })
}

#[test]
fn test_fish_omni_config_rejects_drama3_audio_decoder() {
    let mut raw = minimal_valid_fish_omni_json();
    raw["audio_decoder_config"] = serde_json::json!({
        "model_type": "fish_audio_decoder",
        "hidden_size": 1024
    });

    let err = FishOmniConfig::from_json(&raw).expect_err("must reject Drama 3 TTS config");
    assert!(
        err.reason.contains("audio_decoder_config") || err.reason.contains("TTS"),
        "unexpected error: {}",
        err.reason
    );
}

#[test]
fn test_fish_omni_config_rejects_dim_and_layer_mismatches() {
    // 1. output_dim != hidden_size
    let mut bad_dim = minimal_valid_fish_omni_json();
    bad_dim["audio_encoder_config"]["output_dim"] = serde_json::json!(128);
    let err = FishOmniConfig::from_json(&bad_dim).expect_err("must reject output_dim mismatch");
    assert!(
        err.reason.contains("output_dim"),
        "unexpected: {}",
        err.reason
    );

    // 2. layer_types disagrees with full_attention_interval=4
    let mut bad_layers = minimal_valid_fish_omni_json();
    bad_layers["text_config"]["layer_types"] = serde_json::json!([
        "full_attention",
        "linear_attention",
        "linear_attention",
        "full_attention"
    ]);
    let err = FishOmniConfig::from_json(&bad_layers).expect_err("must reject bad layer_types");
    assert!(
        err.reason.contains("layer_types"),
        "unexpected: {}",
        err.reason
    );

    // 3. non-moe entry in mlp_layer_types
    let mut bad_mlp = minimal_valid_fish_omni_json();
    bad_mlp["text_config"]["mlp_layer_types"] = serde_json::json!(["moe", "dense", "moe", "moe"]);
    let err = FishOmniConfig::from_json(&bad_mlp).expect_err("must reject non-moe mlp_layer_types");
    assert!(
        err.reason.contains("mlp_layer_types"),
        "unexpected: {}",
        err.reason
    );
}

// =========================================================================
// 2. Audio prompt expansion & embedding scatter tests
// =========================================================================

#[test]
fn test_fish_omni_prepare_messages_and_expand_audio_tokens() {
    let dummy_wav = vec![0u8; 8];
    let msgs = vec![
        text_msg("system", "Be concise. stray <|audio_pad|> here"),
        audio_msg("user", "What did they say?", vec![dummy_wav.clone()]),
    ];
    let prepared = prepare_fish_omni_messages(&msgs).unwrap();
    assert_eq!(prepared.len(), 2);
    assert!(prepared[0].audio.is_none());
    assert!(!prepared[0].content.contains(AUDIO_PAD_TOKEN));
    assert!(prepared[1].audio.is_none());
    assert_eq!(
        prepared[1].content,
        format!("What did they say?\n{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}")
    );

    // Empty text produces audio spans with no leading newline.
    let empty_text = vec![audio_msg(
        "user",
        "",
        vec![dummy_wav.clone(), dummy_wav.clone()],
    )];
    let prepared_empty = prepare_fish_omni_messages(&empty_text).unwrap();
    assert_eq!(
        prepared_empty[0].content,
        format!(
            "{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}"
        )
    );

    // Inline placeholder count matching clip count is preserved verbatim.
    let inline = vec![audio_msg(
        "user",
        &format!(
            "Clip A: {AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN} vs B: {AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}"
        ),
        vec![dummy_wav.clone(), dummy_wav.clone()],
    )];
    let prepared_inline = prepare_fish_omni_messages(&inline).unwrap();
    assert_eq!(prepared_inline[0].content, inline[0].content);

    // Non-user audio is rejected.
    let bad_role = vec![audio_msg("assistant", "nope", vec![dummy_wav])];
    assert!(prepare_fish_omni_messages(&bad_role).is_err());

    // Exact token expansion.
    let raw_tokens = vec![10, 248070, 248076, 248071, 20, 248070, 248076, 248071, 30];
    let expanded = expand_audio_pad_tokens(&raw_tokens, &[3, 2], 248076).unwrap();
    assert_eq!(
        expanded,
        vec![
            10, 248070, 248076, 248076, 248076, 248071, 20, 248070, 248076, 248076, 248071, 30
        ]
    );

    // Mismatch and zero-length fail cleanly.
    assert!(expand_audio_pad_tokens(&raw_tokens, &[3], 248076).is_err());
    assert!(expand_audio_pad_tokens(&raw_tokens, &[3, 0], 248076).is_err());
}

#[test]
fn test_fish_omni_scatter_audio_embeddings() {
    let _guard = DisableTf32Guard::new();
    let pad_id: i32 = 248_076;
    let ids: Vec<i32> = vec![1, 2, pad_id, pad_id, pad_id, 3, pad_id, pad_id, 4];
    let seq_len = ids.len() as i64;
    let hidden: i64 = 4;

    // Text rows: row r filled with (r + 1) * 10.0 + c
    let mut text_data = Vec::with_capacity((seq_len * hidden) as usize);
    for r in 0..seq_len {
        for c in 0..hidden {
            text_data.push((r as f32 + 1.0) * 10.0 + c as f32);
        }
    }
    let text_embeds = MxArray::from_float32(&text_data, &[1, seq_len, hidden]).unwrap();
    let prompt_ids = MxArray::from_int32(&ids, &[1, seq_len]).unwrap();

    // 5 audio rows: row k filled with -(k + 1) * 100.0 - c
    let mut audio_data = Vec::with_capacity((5 * hidden) as usize);
    for k in 0..5 {
        for c in 0..hidden {
            audio_data.push(-((k as f32 + 1.0) * 100.0 + c as f32));
        }
    }
    let audio_embeds = MxArray::from_float32(&audio_data, &[5, hidden]).unwrap();

    let merged =
        scatter_audio_embeddings(&text_embeds, &prompt_ids, &audio_embeds, pad_id).unwrap();
    merged.eval();
    assert_eq!(merged.shape().unwrap().as_ref(), &[1, seq_len, hidden]);
    let merged_vals = merged.to_float32().unwrap();

    let mut audio_cursor = 0usize;
    for (r, &tok) in ids.iter().enumerate() {
        let row_start = r * hidden as usize;
        let row = &merged_vals[row_start..row_start + hidden as usize];
        if tok == pad_id {
            let expected_start = audio_cursor * hidden as usize;
            assert_eq!(
                row,
                &audio_data[expected_start..expected_start + hidden as usize],
                "audio row {audio_cursor} at seq pos {r} mismatch"
            );
            audio_cursor += 1;
        } else {
            assert_eq!(
                row,
                &text_data[row_start..row_start + hidden as usize],
                "text row at seq pos {r} was unexpectedly modified"
            );
        }
    }
    assert_eq!(audio_cursor, 5);

    // Mismatched audio row count fails cleanly.
    let wrong_audio = MxArray::from_float32(&audio_data[..12], &[3, hidden]).unwrap();
    assert!(scatter_audio_embeddings(&text_embeds, &prompt_ids, &wrong_audio, pad_id).is_err());
}

// =========================================================================
// 3. Synthetic small-dim FishOmniInner end-to-end tests
// =========================================================================

#[test]
fn test_fish_omni_synthetic_chat_audio_and_text_turns() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    let cancel = Arc::new(AtomicBool::new(false));
    let cfg = ChatConfig {
        max_new_tokens: Some(6),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // 1) Text-only turn + warm session_continue prefix reuse
    let r1 = session_start(
        &mut inner,
        vec![text_msg("user", "hello")],
        cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert!(r1.num_tokens > 0 && r1.num_tokens <= 6);
    assert_eq!(r1.cached_tokens, 0);

    let turn2_msgs = vec![
        text_msg("user", "hello"),
        text_msg("assistant", &r1.text),
        text_msg("user", "again"),
    ];
    let r2 = session_continue(&mut inner, turn2_msgs, cfg.clone(), &cancel).unwrap();
    assert!(r2.num_tokens > 0 && r2.num_tokens <= 6);
    assert!(
        r2.cached_tokens > 0,
        "expected text-only continuation to reuse cached prefix, got cached_tokens=0"
    );

    // 2) Audio-bearing multimodal turn: sync vs streaming parity under greedy decode
    let pcm_16k = synthetic_pcm(16_000, SAMPLE_RATE); // 1.0 s
    let wav_16k = encode_pcm16_wav(&pcm_16k, SAMPLE_RATE);

    let sync_res = session_start(
        &mut inner,
        vec![audio_msg("user", "describe", vec![wav_16k.clone()])],
        cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert!(sync_res.num_tokens > 0 && sync_res.num_tokens <= 6);
    assert!(
        sync_res.prompt_tokens > 13,
        "expected expanded audio tokens in prompt_tokens"
    );

    // Streaming turn with identical input must match greedy sync output exactly
    inner
        .reset_caches(mlx_core::engine::backend::ResetScope::Command)
        .unwrap();
    let sink = CollectingSink::new();
    session_start_stream(
        &mut inner,
        vec![audio_msg("user", "describe", vec![wav_16k])],
        cfg.clone(),
        &sink,
        &cancel,
    );
    assert!(
        sink.errors.lock().unwrap().is_empty(),
        "streaming audio turn errors: {:?}",
        sink.errors.lock().unwrap()
    );
    let chunks = sink.chunks.lock().unwrap();
    let done_chunk = chunks.last().expect("terminal done chunk");
    assert!(done_chunk.done);
    assert_eq!(done_chunk.text, sync_res.text);
    assert_eq!(done_chunk.num_tokens, Some(sync_res.num_tokens));
    assert_eq!(done_chunk.prompt_tokens, Some(sync_res.prompt_tokens));

    // 3) Audio turn followed by text continuation (verifies unmodified chat_template.jinja
    // never crashes on historical audio messages in session_continue).
    let audio_turn1_text = sync_res.text.clone();
    let followup_msgs = vec![
        audio_msg(
            "user",
            "describe",
            vec![encode_pcm16_wav(&pcm_16k, SAMPLE_RATE)],
        ),
        text_msg("assistant", &audio_turn1_text),
        text_msg("user", "repeat"),
    ];
    let followup_res = session_continue(&mut inner, followup_msgs, cfg.clone(), &cancel).unwrap();
    assert!(followup_res.num_tokens > 0 && followup_res.num_tokens <= 6);

    // 4) 48 kHz WAV input exercises resampling path end-to-end
    let pcm_48k = synthetic_pcm(24_000, 48_000); // 0.5 s at 48 kHz -> 8,000 samples at 16 kHz
    let wav_48k = encode_pcm16_wav(&pcm_48k, 48_000);
    let resampled_msgs = vec![audio_msg("user", "hi", vec![wav_48k])];
    let r_48k = session_start(&mut inner, resampled_msgs, cfg, &cancel).unwrap();
    assert!(r_48k.num_tokens > 0);
}

#[test]
fn test_fish_omni_streaming_options_and_cancel() {
    let opts_camel = FishOmniAudioSessionOptions::from_json(Some(
        r#"{"prompt":"hi","systemPrompt":"sys","enableThinking":false,"maxTokens":32,"temperature":0.2,"topP":0.8,"topK":10,"repetitionPenalty":1.1,"seed":42}"#,
    ))
    .unwrap();
    assert_eq!(opts_camel.prompt.as_deref(), Some("hi"));
    assert_eq!(opts_camel.system_prompt.as_deref(), Some("sys"));
    assert!(!opts_camel.enable_thinking);
    assert_eq!(opts_camel.max_tokens, 32);
    assert_eq!(opts_camel.seed, Some(42));

    let opts_snake = FishOmniAudioSessionOptions::from_json(Some(
        r#"{"system_prompt":"s","enable_thinking":true,"max_tokens":16,"top_p":0.95,"top_k":20,"repetition_penalty":1.05}"#,
    ))
    .unwrap();
    assert_eq!(opts_snake.system_prompt.as_deref(), Some("s"));
    assert!(opts_snake.enable_thinking);
    assert_eq!(opts_snake.max_tokens, 16);

    // Invalid max_tokens=0 and top_p=0 fail validation.
    assert!(FishOmniAudioSessionOptions::from_json(Some(r#"{"max_tokens":0}"#)).is_err());
    assert!(FishOmniAudioSessionOptions::from_json(Some(r#"{"top_p":0.0}"#)).is_err());

    // Cancel transitions session to done immediately.
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    let mut session =
        FishOmniAudioSessionState::new(&inner, &FishOmniAudioSessionOptions::default()).unwrap();
    assert!(session.in_thinking());
    // Empty finish_audio fails cleanly.
    assert!(session.finish_audio(&mut inner).is_err());
    // Cancel works and subsequent decode_step returns done=true.
    session.cancel();
    assert!(session.is_done());
    let step = session.decode_step(&mut inner, 1).unwrap();
    assert!(step.done);
    assert_eq!(step.finish_reason.as_deref(), Some("cancelled"));
}

#[test]
fn test_fish_omni_synthetic_streaming_offline_parity_draft_and_next_turn() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();

    // 1.6 s audio clip (25,600 samples = 40 * 640): crosses 1 full 16,240-sample block + 9,600-sample tail.
    let pcm = synthetic_pcm(25_600, SAMPLE_RATE);

    let options = FishOmniAudioSessionOptions {
        prompt: Some("answer".to_owned()),
        enable_thinking: false,
        max_tokens: 6,
        temperature: 0.0,
        ..Default::default()
    };

    let mut session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    assert_eq!(session.prompt_tokens(), 0);
    assert!(!session.is_closed());

    // Feed in 4,000-sample slices until 20,000 samples (crosses 16,240 at slice 5).
    for chunk in pcm[..20_000].chunks(4_000) {
        session.feed_pcm(&mut inner, chunk).unwrap();
    }
    let tokens_after_block0 = session.prompt_tokens();
    let pending_before_draft = session.pending_pcm_len();
    assert!(
        tokens_after_block0 > 13,
        "expected prefix + 13 block-0 audio tokens prefilled, got {tokens_after_block0}"
    );
    assert_eq!(pending_before_draft, 20_000 - STREAM_BLOCK_SAMPLES);

    // Non-destructive draft midway through audio input.
    // Throwaway tentative drafts skip capturing a redundant second `context_snapshot`.
    let mut drafted = session.draft(&mut inner).unwrap();
    assert!(drafted.is_closed());
    assert!(!drafted.has_context_snapshot());
    assert!(drafted.next_turn(&inner, "ok").is_err());
    // Live session must remain untouched!
    assert!(!session.is_closed());
    assert_eq!(session.prompt_tokens(), tokens_after_block0);
    assert_eq!(session.pending_pcm_len(), pending_before_draft);

    let draft_step = drafted.decode_step(&mut inner, 3).unwrap();
    assert_eq!(draft_step.generation_tokens, 3);
    assert!(!draft_step.done);

    // Now finish the original live session with the remaining 5,600 samples.
    session.feed_pcm(&mut inner, &pcm[20_000..]).unwrap();
    let stream_prompt_tokens = session.finish_audio(&mut inner).unwrap();
    assert!(session.has_context_snapshot());
    let stream_logits = session
        .next_logits_ref()
        .expect("streaming logits ready")
        .clone();

    // Compute exact offline reference on the full 25,600-sample clip with the identical prompt.
    let wav = encode_pcm16_wav(&pcm, SAMPLE_RATE);
    let offline_msgs = vec![audio_msg("user", "answer", vec![wav])];
    let offline_chat_cfg = ChatConfig {
        reasoning_effort: Some("none".to_owned()),
        ..Default::default()
    };
    let rendered = inner
        .render_prompt(&inner.tokenizer, &offline_msgs, &offline_chat_cfg, false)
        .unwrap();
    let offline_mel = inner
        .mel_extractor
        .extract_clip(&pcm, MelNormMode::atd_default(), false)
        .unwrap();
    let offline_audio = inner.audio_encoder.forward(&offline_mel).unwrap();
    let n_audio = offline_audio.shape_at(0).unwrap() as usize;
    let expanded = expand_audio_pad_tokens(
        &rendered,
        &[n_audio],
        inner.config.audio_pad_token_id as u32,
    )
    .unwrap();
    assert_eq!(
        stream_prompt_tokens,
        expanded.len(),
        "streaming and offline prompt token counts must match exactly"
    );

    let prompt_ids = MxArray::from_uint32(&expanded, &[1, expanded.len() as i64]).unwrap();
    let text_embeds = inner.lm.embedding.forward(&prompt_ids).unwrap();
    let merged = scatter_audio_embeddings(
        &text_embeds,
        &prompt_ids,
        &offline_audio,
        inner.config.audio_pad_token_id,
    )
    .unwrap();
    let offline_logits = inner.offline_prefill_logits_for_test(&merged).unwrap();

    let diff = max_abs_diff(&stream_logits, &offline_logits);
    assert!(
        diff < 1e-3,
        "streaming vs offline logits max_abs_diff={diff} exceeds 1e-3"
    );

    let stream_top = stream_logits.argmax(-1, Some(false)).unwrap();
    let offline_top = offline_logits.argmax(-1, Some(false)).unwrap();
    MxArray::eval_arrays(&[&stream_top, &offline_top]).unwrap();
    assert_eq!(
        stream_top.item_at_int32(0).unwrap(),
        offline_top.item_at_int32(0).unwrap(),
        "streaming vs offline greedy first token mismatch"
    );

    // Finish decoding remaining steps on the live session.
    let total_steps = loop {
        let step = session.decode_step(&mut inner, 2).unwrap();
        if step.done {
            assert!(step.finish_reason.is_some());
            break step.generation_tokens as usize;
        }
    };
    assert!(total_steps > 0 && total_steps <= 6);

    // Continue Turn 2 from the live session's pre-suffix context_snapshot.
    let mut turn2 = session.next_turn(&inner, "ok").unwrap();
    assert!(!session.has_context_snapshot());
    assert!(!turn2.is_closed());
    let turn2_pcm = synthetic_pcm(STREAM_BLOCK_WITH_OVERLAP + 640, SAMPLE_RATE);
    turn2.feed_pcm(&mut inner, &turn2_pcm).unwrap();
    let turn2_prompt_tokens = turn2.finish_audio(&mut inner).unwrap();
    assert!(turn2_prompt_tokens > 14);
    let turn2_step = turn2.decode_step(&mut inner, 2).unwrap();
    assert_eq!(turn2_step.generation_tokens, 2);
}

#[test]
fn test_fish_omni_wav_sample_rate_and_budget_guards() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();

    // 1) Empty WAV payload (0 samples) is rejected with InvalidArg.
    let empty_wav = encode_zero_pcm16_wav(0, SAMPLE_RATE);
    let err = inner
        .decode_wav_to_16k_mono(&empty_wav)
        .expect_err("must reject empty WAV");
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason.contains("no samples"),
        "unexpected error: {}",
        err.reason
    );

    // 2) Pathological 1 Hz WAV with 50,000 samples (~100 KB) would expand to 800M samples
    //    (~3.2 GB) if resampled; must be rejected immediately with InvalidArg.
    let wav_1hz = encode_zero_pcm16_wav(50_000, 1);
    let err = inner
        .decode_wav_to_16k_mono(&wav_1hz)
        .expect_err("must reject 1 Hz WAV");
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason.contains("sample rate"),
        "unexpected error: {}",
        err.reason
    );

    // 3) Sample rate just below MIN_INPUT_WAV_SAMPLE_RATE and above MAX_INPUT_WAV_SAMPLE_RATE.
    let wav_below_min = encode_zero_pcm16_wav(160, MIN_INPUT_WAV_SAMPLE_RATE - 1);
    let err = inner
        .decode_wav_to_16k_mono(&wav_below_min)
        .expect_err("must reject sample rate below minimum");
    assert_eq!(err.status, Status::InvalidArg);

    let wav_384k = encode_zero_pcm16_wav(160, 384_000);
    let err = inner
        .decode_wav_to_16k_mono(&wav_384k)
        .expect_err("must reject 384 kHz WAV");
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason.contains("sample rate"),
        "unexpected error: {}",
        err.reason
    );

    let wav_above_max = encode_zero_pcm16_wav(160, MAX_INPUT_WAV_SAMPLE_RATE + 1);
    let err = inner
        .decode_wav_to_16k_mono(&wav_above_max)
        .expect_err("must reject sample rate above maximum");
    assert_eq!(err.status, Status::InvalidArg);

    // 4) Boundary sample rates (8 kHz and 192 kHz) succeed on short clips.
    let wav_min_ok = encode_zero_pcm16_wav(800, MIN_INPUT_WAV_SAMPLE_RATE); // 0.1 s -> 1,600 @ 16 kHz
    let decoded_min = inner.decode_wav_to_16k_mono(&wav_min_ok).unwrap();
    assert_eq!(decoded_min.len(), 1_600);

    let wav_max_ok = encode_zero_pcm16_wav(19_200, MAX_INPUT_WAV_SAMPLE_RATE); // 0.1 s -> 1,600 @ 16 kHz
    let decoded_max = inner.decode_wav_to_16k_mono(&wav_max_ok).unwrap();
    assert_eq!(decoded_max.len(), 1_600);

    // 5) Single clip exceeding MAX_CLIP_DURATION_SECONDS (600 s) is rejected BEFORE resampling.
    //    8 kHz PCM16 with 600s + 1 sample = 4,800,001 samples (~9.6 MB payload, fast in memory).
    let over_clip_samples =
        (MAX_CLIP_DURATION_SECONDS as usize) * (MIN_INPUT_WAV_SAMPLE_RATE as usize) + 1;
    let wav_over_clip = encode_zero_pcm16_wav(over_clip_samples, MIN_INPUT_WAV_SAMPLE_RATE);
    let err = inner
        .decode_wav_to_16k_mono(&wav_over_clip)
        .expect_err("must reject single clip exceeding MAX_CLIP_DURATION_SECONDS");
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason.contains("clip duration exceeds maximum"),
        "unexpected error: {}",
        err.reason
    );

    // 6) Budget guard rejects both 16 kHz and resampled 8 kHz clips BEFORE resampling when
    //    predicted 16 kHz output exceeds remaining_samples.
    let wav_1s_16k = encode_zero_pcm16_wav(SAMPLE_RATE as usize, SAMPLE_RATE);
    let err = inner
        .decode_wav_to_16k_mono_with_budget(&wav_1s_16k, SAMPLE_RATE as usize - 1)
        .expect_err("must reject 16 kHz clip exceeding remaining budget");
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason.contains("remaining budget"),
        "unexpected error: {}",
        err.reason
    );
    let ok_exact = inner
        .decode_wav_to_16k_mono_with_budget(&wav_1s_16k, SAMPLE_RATE as usize)
        .unwrap();
    assert_eq!(ok_exact.len(), SAMPLE_RATE as usize);

    let wav_1s_8k = encode_zero_pcm16_wav(
        MIN_INPUT_WAV_SAMPLE_RATE as usize,
        MIN_INPUT_WAV_SAMPLE_RATE,
    );
    let err = inner
        .decode_wav_to_16k_mono_with_budget(&wav_1s_8k, SAMPLE_RATE as usize - 1)
        .expect_err("must reject 8 kHz clip whose resampled output exceeds remaining budget");
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason.contains("remaining budget"),
        "unexpected error: {}",
        err.reason
    );
    let ok_8k = inner
        .decode_wav_to_16k_mono_with_budget(&wav_1s_8k, SAMPLE_RATE as usize)
        .unwrap();
    assert_eq!(ok_8k.len(), SAMPLE_RATE as usize);

    // 7) Multi-clip request exceeding MAX_TOTAL_AUDIO_DURATION_SECONDS (1,800 s) is rejected
    //    inside run_audio_chat_turn before resampling/encoding the overflowing clip.
    let clip_600s_16k = encode_zero_pcm16_wav(
        (MAX_CLIP_DURATION_SECONDS as usize) * (SAMPLE_RATE as usize),
        SAMPLE_RATE,
    );
    let n_full_clips = (MAX_TOTAL_AUDIO_DURATION_SECONDS / MAX_CLIP_DURATION_SECONDS) as usize;
    let mut clips = vec![clip_600s_16k; n_full_clips];
    clips.push(wav_1s_8k);
    let cancel = Arc::new(AtomicBool::new(false));
    let cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        ..Default::default()
    };
    let err = session_start(
        &mut inner,
        vec![audio_msg("user", "too long", clips)],
        cfg,
        &cancel,
    )
    .expect_err(
        "must reject cumulative multi-clip audio exceeding MAX_TOTAL_AUDIO_DURATION_SECONDS",
    );
    assert_eq!(err.status, Status::InvalidArg);
    assert!(
        err.reason
            .contains("total WAV audio duration exceeds maximum"),
        "unexpected error: {}",
        err.reason
    );
}

#[test]
fn test_fish_omni_streaming_cancel_stops_in_flight_decode() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    // Prevent random synthetic weights from hitting EOS naturally during multi-token decode.
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();

    let options = FishOmniAudioSessionOptions {
        prompt: Some("reply".to_owned()),
        enable_thinking: false,
        max_tokens: 128,
        temperature: 0.0,
        ..Default::default()
    };
    let pcm_short = synthetic_pcm(8_000, SAMPLE_RATE); // 0.5 s

    // 1) Flipping cancel_flag BEFORE decode_step immediately stops with zero generated tokens.
    let mut session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    session.feed_pcm(&mut inner, &pcm_short).unwrap();
    session.finish_audio(&mut inner).unwrap();
    let cancel_flag = session.cancel_flag();
    cancel_flag.store(true, Ordering::Release);

    let step = session.decode_step(&mut inner, 8).unwrap();
    assert!(step.done);
    assert_eq!(step.finish_reason.as_deref(), Some("cancelled"));
    assert!(step.text.is_empty());
    assert!(step.reasoning_delta.is_empty());
    assert_eq!(step.generation_tokens, 0);
    assert!(session.generated_ids().is_empty());

    // 2) feed_pcm and finish_audio observe cancel_flag and abort cleanly.
    let mut feed_cancel_session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    feed_cancel_session
        .cancel_flag()
        .store(true, Ordering::Release);
    let err = feed_cancel_session
        .feed_pcm(&mut inner, &pcm_short)
        .expect_err("pre-cancelled feed_pcm must fail");
    assert!(
        err.reason.contains("cancelled"),
        "unexpected error: {}",
        err.reason
    );

    let mut finish_cancel_session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    finish_cancel_session
        .feed_pcm(&mut inner, &pcm_short)
        .unwrap();
    finish_cancel_session
        .cancel_flag()
        .store(true, Ordering::Release);
    let err = finish_cancel_session
        .finish_audio(&mut inner)
        .expect_err("pre-cancelled finish_audio must fail");
    assert!(
        err.reason.contains("cancelled"),
        "unexpected error: {}",
        err.reason
    );

    // 3) Cancelling a draft() child branch does NOT cancel the parent live session,
    //    and cancelling Turn 1 does NOT cancel a next_turn() Turn 2 session.
    let mut live = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    let pcm_live = synthetic_pcm(STREAM_BLOCK_WITH_OVERLAP + 2_000, SAMPLE_RATE);
    live.feed_pcm(&mut inner, &pcm_live).unwrap();

    let mut draft = live.draft(&mut inner).unwrap();
    assert!(!Arc::ptr_eq(&live.cancel_flag(), &draft.cancel_flag()));
    draft.cancel_flag().store(true, Ordering::Release);

    let draft_step = draft.decode_step(&mut inner, 4).unwrap();
    assert!(draft_step.done);
    assert_eq!(draft_step.finish_reason.as_deref(), Some("cancelled"));
    assert!(draft_step.text.is_empty());
    assert_eq!(draft_step.generation_tokens, 0);

    assert!(!live.cancel_flag().load(Ordering::Acquire));
    live.finish_audio(&mut inner).unwrap();
    let live_step = live.decode_step(&mut inner, 2).unwrap();
    assert!(!live_step.done);
    assert_eq!(live_step.generation_tokens, 2);

    // Barge-in cancel on Turn 1 followed by next_turn() into Turn 2.
    live.cancel_flag().store(true, Ordering::Release);
    let cancelled_live = live.decode_step(&mut inner, 4).unwrap();
    assert!(cancelled_live.done);
    assert_eq!(cancelled_live.finish_reason.as_deref(), Some("cancelled"));
    assert!(cancelled_live.text.is_empty());

    let mut turn2 = live.next_turn(&inner, "partial reply").unwrap();
    assert!(!Arc::ptr_eq(&live.cancel_flag(), &turn2.cancel_flag()));
    assert!(!turn2.cancel_flag().load(Ordering::Acquire));
    turn2.feed_pcm(&mut inner, &pcm_short).unwrap();
    turn2.finish_audio(&mut inner).unwrap();
    let turn2_step = turn2.decode_step(&mut inner, 2).unwrap();
    assert!(!turn2_step.done);
    assert_eq!(turn2_step.generation_tokens, 2);

    // 4) Concurrent cancellation from another thread stops an in-flight multi-token decode_step(64)
    //    early and discards any unreturned post-cancel text.
    let mut live_decode = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    live_decode.feed_pcm(&mut inner, &pcm_short).unwrap();
    live_decode.finish_audio(&mut inner).unwrap();
    let flag_for_thread = live_decode.cancel_flag();
    let start_barrier = Arc::new(Barrier::new(2));
    let thread_barrier = Arc::clone(&start_barrier);

    let canceller = std::thread::spawn(move || {
        thread_barrier.wait();
        std::thread::sleep(Duration::from_millis(5));
        flag_for_thread.store(true, Ordering::Release);
    });

    start_barrier.wait();
    let step = live_decode.decode_step(&mut inner, 64).unwrap();
    canceller.join().unwrap();

    assert!(step.done, "concurrent cancel must finish decode_step");
    assert_eq!(step.finish_reason.as_deref(), Some("cancelled"));
    assert!(
        step.text.is_empty(),
        "cancelled decode_step must discard unreturned text, got {:?}",
        step.text
    );
    assert!(
        step.reasoning_delta.is_empty(),
        "cancelled decode_step must discard unreturned reasoning, got {:?}",
        step.reasoning_delta
    );
    assert!(
        step.generation_tokens < 64,
        "expected concurrent cancel to stop decode_step(64) early, got {} tokens",
        step.generation_tokens
    );
}

#[test]
fn test_fish_omni_context_window_offline_audio_and_text() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    // Prevent synthetic random weights from hitting config EOS before hitting the length cap.
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();

    // 1) Config context_limits() and ChatBackend::context_window() reflect max_position_embeddings.
    let limits = inner.config.context_limits();
    assert_eq!(limits.trained_window_tokens, 4096);
    assert_eq!(limits.effective_window_tokens, 4096);
    assert_eq!(limits.paged_block_capacity, 0);
    assert_eq!(limits.paged_block_size, 0);
    assert_eq!(limits.rest_of_window_output_budget, Some(true));
    assert_eq!(inner.context_window(), Some(4096));

    let cancel = Arc::new(AtomicBool::new(false));
    let base_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        ..Default::default()
    };

    // 2) Establish a live audio session so we can assert overflow rejections preserve it untouched.
    let short_pcm = synthetic_pcm(8_000, SAMPLE_RATE); // 0.5 s
    let short_wav = encode_pcm16_wav(&short_pcm, SAMPLE_RATE);
    let live_res = session_start(
        &mut inner,
        vec![audio_msg("user", "hi", vec![short_wav])],
        base_cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert!(live_res.num_tokens > 0);
    assert!(inner.has_live_session());
    let saved_history = inner.cached_token_history().to_vec();
    let saved_audio_key = inner.cached_audio_key;
    assert!(!saved_history.is_empty());
    assert!(saved_audio_key.is_some());
    assert!(inner.lm.caches.is_some());

    // 3) Offline audio turn whose EXPANDED prompt >= max_position_embeddings (while unexpanded < window)
    //    must reject with context_length_exceeded and preserve the earlier live session untouched.
    let long_pcm = synthetic_pcm(32_000, SAMPLE_RATE); // 2.0 s -> 26 audio tokens
    let long_wav = encode_pcm16_wav(&long_pcm, SAMPLE_RATE);
    let unexpanded_tokens = inner
        .render_prompt(
            &inner.tokenizer,
            &[audio_msg("user", "describe", vec![long_wav.clone()])],
            &base_cfg,
            true,
        )
        .unwrap();
    let audio_toks = inner.audio_tokens_for_pcm_len(long_pcm.len());
    let expanded_len = unexpanded_tokens.len() - 1 + audio_toks;
    assert!(
        unexpanded_tokens.len() < expanded_len,
        "test requires audio expansion to grow the prompt"
    );

    // Exact boundary: expanded_len == context_window leaves 0 tokens for output -> must fail.
    inner.config.text_config.max_position_embeddings = expanded_len as i32;
    let err = session_start(
        &mut inner,
        vec![audio_msg("user", "describe", vec![long_wav.clone()])],
        base_cfg.clone(),
        &cancel,
    )
    .expect_err("must reject audio turn whose expanded prompt fills context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "expected context_length_exceeded prefix, got: {}",
        err.reason
    );
    // Live session caches and history MUST be untouched!
    assert!(inner.has_live_session());
    assert_eq!(inner.cached_token_history(), saved_history.as_slice());
    assert_eq!(inner.cached_audio_key, saved_audio_key);
    assert!(inner.lm.caches.is_some());

    // 4) Offline text-only turn exceeding max_position_embeddings is rejected via ChatBackend::context_window()
    //    and preserves the live session untouched.
    let long_text = "word ".repeat(30);
    let long_text_msgs = vec![text_msg("user", &long_text)];
    let text_tokens = inner
        .render_prompt(&inner.tokenizer, &long_text_msgs, &base_cfg, true)
        .unwrap();
    assert!(text_tokens.len() > expanded_len);
    let err = session_start(&mut inner, long_text_msgs, base_cfg.clone(), &cancel)
        .expect_err("must reject text-only turn exceeding context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "expected context_length_exceeded prefix, got: {}",
        err.reason
    );
    assert!(inner.has_live_session());
    assert_eq!(inner.cached_token_history(), saved_history.as_slice());
    assert_eq!(inner.cached_audio_key, saved_audio_key);
    assert!(inner.lm.caches.is_some());

    // 5) Offline audio turn with max_new_tokens > (context_window - expanded_prompt) is clamped.
    let remaining_budget = 3usize;
    let clamp_window = expanded_len + remaining_budget;
    inner.config.text_config.max_position_embeddings = clamp_window as i32;
    let clamp_cfg = ChatConfig {
        max_new_tokens: Some(32),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let clamped_res = session_start(
        &mut inner,
        vec![audio_msg("user", "describe", vec![long_wav])],
        clamp_cfg,
        &cancel,
    )
    .unwrap();
    assert_eq!(clamped_res.prompt_tokens as usize, expanded_len);
    assert_eq!(clamped_res.finish_reason, "length");
    assert_eq!(clamped_res.num_tokens as usize, remaining_budget);
    assert_eq!(
        (clamped_res.prompt_tokens as usize) + (clamped_res.num_tokens as usize),
        clamp_window
    );

    // 6) Text-only turn with max_new_tokens > (context_window - prompt_tokens) is also clamped.
    let short_text_msgs = vec![text_msg("user", "hi")];
    let short_text_tokens = inner
        .render_prompt(&inner.tokenizer, &short_text_msgs, &base_cfg, true)
        .unwrap();
    let text_window = short_text_tokens.len() + 2;
    inner.config.text_config.max_position_embeddings = text_window as i32;
    let text_clamp_cfg = ChatConfig {
        max_new_tokens: Some(16),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let text_res = session_start(&mut inner, short_text_msgs, text_clamp_cfg, &cancel).unwrap();
    assert_eq!(text_res.prompt_tokens as usize, short_text_tokens.len());
    assert_eq!(text_res.finish_reason, "length");
    assert_eq!(text_res.num_tokens, 2);
    assert_eq!(
        (text_res.prompt_tokens as usize) + (text_res.num_tokens as usize),
        text_window
    );
}

#[test]
fn test_fish_omni_context_window_streaming_session() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    // Prevent synthetic random weights from hitting EOS before the context window edge.
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();

    let options = FishOmniAudioSessionOptions {
        prompt: Some("ok".to_owned()),
        enable_thinking: false,
        max_tokens: 64,
        temperature: 0.0,
        ..Default::default()
    };

    // Measure exact prompt token count for a 0.5 s clip (no 1 s block) and a 1.0 s + overlap block.
    let pcm_half_sec = synthetic_pcm(8_000, SAMPLE_RATE); // 0.5 s -> 7 audio tokens
    let half_sec_audio_toks = inner.audio_tokens_for_pcm_len(pcm_half_sec.len());
    let probe_session = {
        let mut s = FishOmniAudioSessionState::new(&inner, &options).unwrap();
        s.feed_pcm(&mut inner, &pcm_half_sec).unwrap();
        s.finish_audio(&mut inner).unwrap()
    };
    let base_prefix_plus_suffix = probe_session - half_sec_audio_toks;
    assert!(base_prefix_plus_suffix > 0);

    // 1) FishOmniAudioSessionState::new rejects when prefix + suffix >= context_window.
    inner.config.text_config.max_position_embeddings = base_prefix_plus_suffix as i32;
    let err = match FishOmniAudioSessionState::new(&inner, &options) {
        Ok(_) => panic!("new() must reject when prefix + suffix fills context_window"),
        Err(e) => e,
    };
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "unexpected error: {}",
        err.reason
    );

    // 2) feed_pcm rejects a 1.0 s block (13 tokens) that would exceed context_window WITHOUT
    //    mutating prompt_tokens, pending_pcm, or caches.
    inner.config.text_config.max_position_embeddings = (base_prefix_plus_suffix + 10) as i32;
    let mut feed_session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    let pcm_one_block = synthetic_pcm(STREAM_BLOCK_WITH_OVERLAP, SAMPLE_RATE);
    let err = feed_session
        .feed_pcm(&mut inner, &pcm_one_block)
        .expect_err("feed_pcm must reject block exceeding context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(feed_session.prompt_tokens(), 0);
    assert_eq!(feed_session.pending_pcm_len(), 0);
    assert!(!feed_session.is_closed());

    // 3) feed_pcm rejects a sub-block tail whose finalized audio + suffix >= context_window
    //    WITHOUT buffering into pending_pcm, and finish_audio also defensively rejects when
    //    the window tightens after buffering WITHOUT closing the session or mutating caches.
    inner.config.text_config.max_position_embeddings =
        (base_prefix_plus_suffix + half_sec_audio_toks) as i32; // exact boundary -> 0 output room
    let mut finish_session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    let err = finish_session
        .feed_pcm(&mut inner, &pcm_half_sec)
        .expect_err("feed_pcm must reject sub-block tail filling context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(finish_session.prompt_tokens(), 0);
    assert_eq!(finish_session.pending_pcm_len(), 0);
    assert!(!finish_session.is_closed());

    // Allow buffering with 1 token of headroom, then tighten the window before finish_audio
    // to exercise finish_audio's own preflight guard without mutating pending_pcm or closed.
    inner.config.text_config.max_position_embeddings =
        (base_prefix_plus_suffix + half_sec_audio_toks + 1) as i32;
    finish_session.feed_pcm(&mut inner, &pcm_half_sec).unwrap();
    assert_eq!(finish_session.prompt_tokens(), 0);
    assert_eq!(finish_session.pending_pcm_len(), pcm_half_sec.len());
    inner.config.text_config.max_position_embeddings =
        (base_prefix_plus_suffix + half_sec_audio_toks) as i32;
    let err = finish_session
        .finish_audio(&mut inner)
        .expect_err("finish_audio must reject tail filling context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "unexpected error: {}",
        err.reason
    );
    assert!(!finish_session.is_closed());
    assert_eq!(finish_session.prompt_tokens(), 0);
    assert_eq!(finish_session.pending_pcm_len(), pcm_half_sec.len());

    // 4) decode_step clamps generation at context_window edge with finish_reason="length".
    let decode_room = 3usize;
    let decode_window = probe_session + decode_room;
    inner.config.text_config.max_position_embeddings = decode_window as i32;
    let mut decode_session = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    decode_session.feed_pcm(&mut inner, &pcm_half_sec).unwrap();
    let prompt_toks = decode_session.finish_audio(&mut inner).unwrap();
    assert_eq!(prompt_toks, probe_session);

    let step = decode_session.decode_step(&mut inner, 16).unwrap();
    assert!(step.done, "expected decode_step to stop at context window");
    assert_eq!(step.finish_reason.as_deref(), Some("length"));
    assert_eq!(step.generation_tokens as usize, decode_room);
    assert_eq!(
        (step.prompt_tokens as usize) + (step.generation_tokens as usize),
        decode_window
    );

    // 5) next_turn rejects when Turn 1 snapshot + continuation + suffix >= context_window
    //    WITHOUT losing context_snapshot, and once admitted enforces the CUMULATIVE window!
    assert!(decode_session.has_context_snapshot());
    let err = match decode_session.next_turn(&inner, "a long spoken reply that overflows") {
        Ok(_) => panic!("next_turn must reject when cumulative tokens exceed context_window"),
        Err(e) => e,
    };
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "unexpected error: {}",
        err.reason
    );
    assert!(
        decode_session.has_context_snapshot(),
        "rejected next_turn must preserve context_snapshot"
    );

    // Measure Turn 2 cumulative size with a generous window first, then pin window to test Turn 2
    // feed_pcm rejection and decode_step clamping against the cumulative snapshot offset!
    inner.config.text_config.max_position_embeddings = 4096;
    let mut measure_t1 = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    measure_t1.feed_pcm(&mut inner, &pcm_half_sec).unwrap();
    measure_t1.finish_audio(&mut inner).unwrap();
    let mut measure_t2 = measure_t1.next_turn(&inner, "ok").unwrap();
    measure_t2.feed_pcm(&mut inner, &pcm_half_sec).unwrap();
    let t2_turn_prompt_toks = measure_t2.finish_audio(&mut inner).unwrap();
    let cumulative_t2_prompt = measure_t2.total_context_tokens();
    assert!(
        cumulative_t2_prompt > t2_turn_prompt_toks,
        "cumulative Turn 2 context ({cumulative_t2_prompt}) must include Turn 1 snapshot"
    );

    let t2_decode_room = 2usize;
    let t2_window = cumulative_t2_prompt + t2_decode_room;
    inner.config.text_config.max_position_embeddings = t2_window as i32;

    let mut turn2 = decode_session.next_turn(&inner, "ok").unwrap();
    // A 1.0 s block (13 audio tokens) exceeds half_sec_audio_toks + 2 -> must reject cleanly!
    let err = turn2
        .feed_pcm(&mut inner, &pcm_one_block)
        .expect_err("Turn 2 feed_pcm must enforce cumulative context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(turn2.prompt_tokens(), 0);
    assert_eq!(turn2.pending_pcm_len(), 0);

    // Feeding 0.5 s fits with exactly 2 tokens of decode room remaining!
    turn2.feed_pcm(&mut inner, &pcm_half_sec).unwrap();
    let t2_final_prompt = turn2.finish_audio(&mut inner).unwrap();
    assert_eq!(t2_final_prompt, t2_turn_prompt_toks);
    let t2_step = turn2.decode_step(&mut inner, 16).unwrap();
    assert!(t2_step.done);
    assert_eq!(t2_step.finish_reason.as_deref(), Some("length"));
    assert_eq!(t2_step.generation_tokens as usize, t2_decode_room);
    assert_eq!(
        turn2.total_context_tokens() + (t2_step.generation_tokens as usize),
        t2_window
    );
}

#[test]
fn test_fish_omni_streaming_encoder_capacity_rejection_preserves_pending_pcm() {
    let _guard = DisableTf32Guard::new();
    // Room for 2 full 1 s blocks (26 encoder tokens), or 1 block (13) + small tail.
    let mut inner = build_synthetic_fish_omni_inner_with_max_source_positions(26);
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();

    let options = FishOmniAudioSessionOptions {
        prompt: Some("ok".to_owned()),
        enable_thinking: false,
        max_tokens: 6,
        temperature: 0.0,
        ..Default::default()
    };

    let mut session = FishOmniAudioSessionState::new(&inner, &options).unwrap();

    // 1) Feed 1.2 s (19,200 samples): 1 full 1 s block (13 tokens) prefilled + 0.2 s (3,200 samples,
    //    3 tail tokens) buffered -> 16 <= 26, succeeds.
    let pcm_1_2s = synthetic_pcm(19_200, SAMPLE_RATE);
    session.feed_pcm(&mut inner, &pcm_1_2s).unwrap();
    let tokens_after_first = session.prompt_tokens();
    let pending_after_first = session.pending_pcm_len();
    assert!(
        tokens_after_first > 13,
        "expected prefix + 13 block-0 audio tokens, got {tokens_after_first}"
    );
    assert_eq!(pending_after_first, 19_200 - STREAM_BLOCK_SAMPLES);
    assert!(!session.is_closed());

    // 2) Feed another 1.5 s (24,000 samples -> 27,200 buffered = 1 block (13) + 11,200 tail (9),
    //    total 13 + 13 + 9 = 35 > 26) -> must reject mentioning max_source_positions WITHOUT
    //    mutating pending_pcm, prompt_tokens, or caches.
    let pcm_1_5s = synthetic_pcm(24_000, SAMPLE_RATE);
    let err = session
        .feed_pcm(&mut inner, &pcm_1_5s)
        .expect_err("feed_pcm must reject audio exceeding max_source_positions");
    assert!(
        err.reason.contains("max_source_positions"),
        "expected max_source_positions error, got: {}",
        err.reason
    );
    assert_eq!(session.pending_pcm_len(), pending_after_first);
    assert_eq!(session.prompt_tokens(), tokens_after_first);
    assert!(!session.is_closed());

    // 3) Even a chunk that lands exactly on a 2nd full block (13 + 13 = 26) leaves the 240-sample
    //    STFT overlap tail (1 token -> 27 > 26), so feed_pcm must reject it before mutating state.
    let pcm_exact_second_block =
        synthetic_pcm(STREAM_BLOCK_WITH_OVERLAP - pending_after_first, SAMPLE_RATE);
    let err = session
        .feed_pcm(&mut inner, &pcm_exact_second_block)
        .expect_err(
            "feed_pcm must account for 240-sample overlap tail against max_source_positions",
        );
    assert!(
        err.reason.contains("max_source_positions"),
        "expected max_source_positions error on overlap tail, got: {}",
        err.reason
    );
    assert_eq!(session.pending_pcm_len(), pending_after_first);
    assert_eq!(session.prompt_tokens(), tokens_after_first);
    assert!(!session.is_closed());

    // 4) Immediately finalize the earlier 1.2 s of accepted audio and decode valid tokens.
    let final_prompt_tokens = session.finish_audio(&mut inner).unwrap();
    assert!(session.is_closed());
    assert_eq!(session.pending_pcm_len(), 0);
    assert!(
        final_prompt_tokens
            > tokens_after_first + inner.audio_tokens_for_pcm_len(pending_after_first),
        "expected tail + suffix tokens to be prefilled cleanly"
    );
    let step = session.decode_step(&mut inner, 3).unwrap();
    assert_eq!(step.generation_tokens, 3);
    assert!(!step.done);
    assert_eq!(session.generated_ids().len(), 3);

    // 5) next_turn starts a fresh audio encoder span (position resets to 0), so Turn 2 can
    //    accept another 1.2 s (16 <= 26) even though Turn 1 + Turn 2 = 32 > 26.
    let mut turn2 = session.next_turn(&inner, "ok").unwrap();
    turn2.feed_pcm(&mut inner, &pcm_1_2s).unwrap();
    turn2.finish_audio(&mut inner).unwrap();
    let turn2_step = turn2.decode_step(&mut inner, 2).unwrap();
    assert_eq!(turn2_step.generation_tokens, 2);

    // 6) Verify that when feed_pcm rejects a sub-block tail due to the LM context_window,
    //    previously accepted pending_pcm is preserved and finish_audio + decode_step still succeed.
    let mut lm_inner = build_synthetic_fish_omni_inner();
    lm_inner.config.eos_token_id = i32::MAX;
    lm_inner.lm.gen_defaults.eos_token_ids.clear();

    let pcm_0_2s = synthetic_pcm(3_200, SAMPLE_RATE); // 3 tail audio tokens
    let pcm_0_5s = synthetic_pcm(8_000, SAMPLE_RATE); // 0.2 s + 0.5 s = 0.7 s -> 9 tail audio tokens
    let small_tail_tokens = lm_inner.audio_tokens_for_pcm_len(pcm_0_2s.len());
    let combined_tail_tokens = lm_inner.audio_tokens_for_pcm_len(pcm_0_2s.len() + pcm_0_5s.len());
    assert!(combined_tail_tokens > small_tail_tokens);

    let probe_prompt = {
        let mut s = FishOmniAudioSessionState::new(&lm_inner, &options).unwrap();
        s.feed_pcm(&mut lm_inner, &pcm_0_2s).unwrap();
        s.finish_audio(&mut lm_inner).unwrap()
    };
    // Allow 0.2 s tail + 2 decode tokens, but NOT the combined 0.7 s tail.
    let decode_room = 2usize;
    let tight_window = probe_prompt + decode_room;
    assert!(
        probe_prompt - small_tail_tokens + combined_tail_tokens >= tight_window,
        "test requires combined tail to exceed tight LM context_window"
    );
    lm_inner.config.text_config.max_position_embeddings = tight_window as i32;

    let mut lm_session = FishOmniAudioSessionState::new(&lm_inner, &options).unwrap();
    lm_session.feed_pcm(&mut lm_inner, &pcm_0_2s).unwrap();
    assert_eq!(lm_session.pending_pcm_len(), pcm_0_2s.len());
    assert_eq!(lm_session.prompt_tokens(), 0);

    let err = lm_session.feed_pcm(&mut lm_inner, &pcm_0_5s).expect_err(
        "feed_pcm must reject tail exceeding LM context_window before mutating pending_pcm",
    );
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "expected context_length_exceeded, got: {}",
        err.reason
    );
    assert_eq!(lm_session.pending_pcm_len(), pcm_0_2s.len());
    assert_eq!(lm_session.prompt_tokens(), 0);
    assert!(!lm_session.is_closed());

    // Finalizing the earlier 0.2 s of accepted audio succeeds and decodes up to the window edge.
    let lm_prompt_tokens = lm_session.finish_audio(&mut lm_inner).unwrap();
    assert_eq!(lm_prompt_tokens, probe_prompt);
    let lm_step = lm_session.decode_step(&mut lm_inner, 4).unwrap();
    assert!(lm_step.done);
    assert_eq!(lm_step.finish_reason.as_deref(), Some("length"));
    assert_eq!(lm_step.generation_tokens as usize, decode_room);
}

#[test]
fn test_fish_omni_multiturn_audio_prefix_reuse_and_feature_cache() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();

    let cancel = Arc::new(AtomicBool::new(false));
    let cfg = ChatConfig {
        max_new_tokens: Some(6),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        ..Default::default()
    };

    let pcm1 = synthetic_pcm(16_000, SAMPLE_RATE); // 1.0 s
    let wav1 = encode_pcm16_wav(&pcm1, SAMPLE_RATE);

    let pcm2: Vec<f32> = (0..12_800)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            0.3 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
        })
        .collect();
    let wav2 = encode_pcm16_wav(&pcm2, SAMPLE_RATE);

    // Distinct clip with the exact same duration as wav1 (for replacement invalidation check).
    let pcm1_alt: Vec<f32> = (0..16_000)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            0.35 * (2.0 * std::f32::consts::PI * 510.0 * t).cos()
        })
        .collect();
    let wav1_alt = encode_pcm16_wav(&pcm1_alt, SAMPLE_RATE);

    // 1) Turn 1: [WAV_1]
    let r1 = session_start(
        &mut inner,
        vec![audio_msg("user", "describe", vec![wav1.clone()])],
        cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert_eq!(r1.cached_tokens, 0);
    assert_eq!(inner.wav_decode_count(), 1);
    assert_eq!(inner.audio_encode_count(), 1);
    assert_eq!(inner.audio_feature_cache_len(), 1);

    // 2) Turn 2a: [WAV_1] + text follow-up reuses Turn 1 prefix with 0 new decodes/encodes
    //    and matches a cold session_start on the identical 2-turn transcript.
    let make_followup_text_msgs = || {
        vec![
            audio_msg("user", "describe", vec![wav1.clone()]),
            text_msg("assistant", &r1.text),
            text_msg("user", "summarize"),
        ]
    };
    let warm_text =
        session_continue(&mut inner, make_followup_text_msgs(), cfg.clone(), &cancel).unwrap();
    assert!(
        warm_text.cached_tokens > 0,
        "expected audio->text follow-up to reuse Turn 1 prefix"
    );
    assert_eq!(inner.wav_decode_count(), 1);
    assert_eq!(inner.audio_encode_count(), 1);

    // Cold baseline for Turn 2a
    inner.reset_caches(ResetScope::Command).unwrap();
    let cold_text =
        session_start(&mut inner, make_followup_text_msgs(), cfg.clone(), &cancel).unwrap();
    assert_eq!(cold_text.cached_tokens, 0);
    assert_eq!(warm_text.text, cold_text.text);
    assert_eq!(warm_text.num_tokens, cold_text.num_tokens);
    assert_eq!(warm_text.prompt_tokens, cold_text.prompt_tokens);

    // 3) Turn 1 [WAV_1] -> Turn 2 [WAV_1, WAV_2]: reuses Turn 1 prefix, decodes/encodes ONLY WAV_2,
    //    and produces identical greedy output to cold session_start on [WAV_1, WAV_2].
    inner.reset_caches(ResetScope::Command).unwrap();
    let dec_before = inner.wav_decode_count();
    let enc_before = inner.audio_encode_count();
    let t1 = session_start(
        &mut inner,
        vec![audio_msg("user", "first", vec![wav1.clone()])],
        cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert_eq!(t1.cached_tokens, 0);
    assert_eq!(inner.wav_decode_count(), dec_before + 1);
    assert_eq!(inner.audio_encode_count(), enc_before + 1);

    let make_turn2_audio_msgs = || {
        vec![
            audio_msg("user", "first", vec![wav1.clone()]),
            text_msg("assistant", &t1.text),
            audio_msg("user", "second", vec![wav2.clone()]),
        ]
    };
    let warm_t2 = session_start(&mut inner, make_turn2_audio_msgs(), cfg.clone(), &cancel).unwrap();
    assert!(
        warm_t2.cached_tokens > 0,
        "expected Turn 2 [WAV_1, WAV_2] to reuse Turn 1 prefix, got cached_tokens=0"
    );
    assert_eq!(
        inner.wav_decode_count(),
        dec_before + 2,
        "expected ONLY WAV_2 to be decoded on Turn 2"
    );
    assert_eq!(
        inner.audio_encode_count(),
        enc_before + 2,
        "expected ONLY WAV_2 to be encoded on Turn 2"
    );
    assert_eq!(inner.audio_feature_cache_len(), 2);

    // 4) Prefix miss (different text prompt) with SAME WAV_1 still hits AudioFeatureCache!
    let dec_before_miss = inner.wav_decode_count();
    let enc_before_miss = inner.audio_encode_count();
    let miss_res = session_start(
        &mut inner,
        vec![audio_msg(
            "user",
            "completely different",
            vec![wav1.clone()],
        )],
        cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert_eq!(miss_res.cached_tokens, 0);
    assert_eq!(
        inner.wav_decode_count(),
        dec_before_miss,
        "expected AudioFeatureCache hit to skip WAV decode on prefix miss"
    );
    assert_eq!(
        inner.audio_encode_count(),
        enc_before_miss,
        "expected AudioFeatureCache hit to skip audio encoder on prefix miss"
    );

    // 5) Replacing WAV_1 with a same-length different clip WAV_1_alt at the same position
    //    MUST NOT reuse stale audio KV cache!
    let dec_before_replace = inner.wav_decode_count();
    let replace_res = session_start(
        &mut inner,
        vec![audio_msg("user", "completely different", vec![wav1_alt])],
        cfg.clone(),
        &cancel,
    )
    .unwrap();
    assert_eq!(
        replace_res.cached_tokens, 0,
        "replacing audio clip at same position must invalidate prefix cache"
    );
    assert_eq!(inner.wav_decode_count(), dec_before_replace + 1);

    // 6) Cold baseline for Turn 2 [WAV_1, WAV_2] must match warm_t2 greedy output exactly.
    inner.reset_caches(ResetScope::Command).unwrap();
    let cold_t2 = session_start(&mut inner, make_turn2_audio_msgs(), cfg, &cancel).unwrap();
    assert_eq!(cold_t2.cached_tokens, 0);
    assert_eq!(warm_t2.text, cold_t2.text);
    assert_eq!(warm_t2.num_tokens, cold_t2.num_tokens);
    assert_eq!(warm_t2.prompt_tokens, cold_t2.prompt_tokens);
}

#[test]
fn test_fish_omni_flat_mtp_text_and_audio_parity() {
    let _guard = DisableTf32Guard::new();

    // Without MTP weights, execution_plan does not advertise speculative decoding.
    let no_mtp = build_synthetic_fish_omni_inner();
    assert!(!no_mtp.has_mtp_weights());
    assert!(no_mtp.execution_plan().speculative.is_none());

    // With MTP weights, execution_plan advertises NativeMtp with audio + streaming support,
    // and default mtp_depth resolves to 1.
    let mut inner = build_synthetic_fish_omni_inner_with_mtp();
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();
    assert!(inner.has_mtp_weights());
    let spec_plan = inner
        .execution_plan()
        .speculative
        .expect("expected NativeMtp speculative plan");
    assert_eq!(spec_plan.kind, SpeculativeKind::NativeMtp);
    assert!(spec_plan.supported_input_media.audio);
    assert!(spec_plan.supported_context_media.audio);
    assert!(spec_plan.supports_streaming);
    assert!(!spec_plan.supports_paged_attention);
    let resolved_defaults = inner.resolve_params(&ChatConfig::default());
    assert_eq!(resolved_defaults.mtp_depth, 1);

    let cancel = Arc::new(AtomicBool::new(false));
    let ar_cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        enable_mtp: Some(false),
        ..Default::default()
    };
    let mtp_cfg = ChatConfig {
        enable_mtp: Some(true),
        mtp_depth: None, // exercises default depth = 1
        ..ar_cfg.clone()
    };
    let mtp_depth3_cfg = ChatConfig {
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        ..ar_cfg.clone()
    };

    // 1) Text-only turn: AR vs MTP (sync, depth 1 & depth 3, streaming, and Turn 2 continuation).
    let make_text_t1 = || vec![text_msg("user", "hello world")];
    let ar_text_t1 = session_start(&mut inner, make_text_t1(), ar_cfg.clone(), &cancel).unwrap();
    let make_text_t2 = || {
        vec![
            text_msg("user", "hello world"),
            text_msg("assistant", &ar_text_t1.text),
            text_msg("user", "follow up"),
        ]
    };
    let ar_text_t2 = session_continue(&mut inner, make_text_t2(), ar_cfg.clone(), &cancel).unwrap();
    assert!(ar_text_t2.cached_tokens > 0);

    // MTP depth=1 sync + Turn 2 continuation
    inner.reset_caches(ResetScope::Command).unwrap();
    let mtp_text_t1 = session_start(&mut inner, make_text_t1(), mtp_cfg.clone(), &cancel).unwrap();
    assert_eq!(mtp_text_t1.text, ar_text_t1.text);
    assert_eq!(mtp_text_t1.num_tokens, ar_text_t1.num_tokens);
    assert_eq!(mtp_text_t1.prompt_tokens, ar_text_t1.prompt_tokens);
    assert_eq!(mtp_text_t1.finish_reason, ar_text_t1.finish_reason);

    let mtp_text_t2 =
        session_continue(&mut inner, make_text_t2(), mtp_cfg.clone(), &cancel).unwrap();
    assert!(
        mtp_text_t2.cached_tokens > 0,
        "expected text MTP Turn 2 to reuse Turn 1 prefix cache"
    );
    assert_eq!(mtp_text_t2.text, ar_text_t2.text);
    assert_eq!(mtp_text_t2.num_tokens, ar_text_t2.num_tokens);
    assert_eq!(mtp_text_t2.prompt_tokens, ar_text_t2.prompt_tokens);

    // MTP depth=3 streaming text turn
    inner.reset_caches(ResetScope::Command).unwrap();
    let text_sink = CollectingSink::new();
    session_start_stream(
        &mut inner,
        make_text_t1(),
        mtp_depth3_cfg.clone(),
        &text_sink,
        &cancel,
    );
    assert!(text_sink.errors.lock().unwrap().is_empty());
    let text_done = text_sink
        .chunks
        .lock()
        .unwrap()
        .last()
        .expect("done chunk")
        .clone();
    assert!(text_done.done);
    assert_eq!(text_done.text, ar_text_t1.text);
    assert_eq!(text_done.num_tokens, Some(ar_text_t1.num_tokens));

    // 2) Audio turn + multi-turn [WAV_1, WAV_2]: AR vs MTP (sync & streaming).
    let wav1 = encode_pcm16_wav(&synthetic_pcm(16_000, SAMPLE_RATE), SAMPLE_RATE);
    let wav2 = encode_pcm16_wav(&synthetic_pcm(12_800, SAMPLE_RATE), SAMPLE_RATE);
    let make_audio_t1 = || vec![audio_msg("user", "listen", vec![wav1.clone()])];

    inner.reset_caches(ResetScope::Command).unwrap();
    let ar_audio_t1 = session_start(&mut inner, make_audio_t1(), ar_cfg.clone(), &cancel).unwrap();
    let make_audio_t2 = || {
        vec![
            audio_msg("user", "listen", vec![wav1.clone()]),
            text_msg("assistant", &ar_audio_t1.text),
            audio_msg("user", "more", vec![wav2.clone()]),
        ]
    };
    let ar_audio_t2 = session_start(&mut inner, make_audio_t2(), ar_cfg.clone(), &cancel).unwrap();
    assert!(ar_audio_t2.cached_tokens > 0);

    inner.reset_caches(ResetScope::Command).unwrap();
    let mtp_audio_t1 =
        session_start(&mut inner, make_audio_t1(), mtp_cfg.clone(), &cancel).unwrap();
    assert_eq!(mtp_audio_t1.text, ar_audio_t1.text);
    assert_eq!(mtp_audio_t1.num_tokens, ar_audio_t1.num_tokens);
    assert_eq!(mtp_audio_t1.prompt_tokens, ar_audio_t1.prompt_tokens);
    assert_eq!(mtp_audio_t1.finish_reason, ar_audio_t1.finish_reason);

    let mtp_audio_t2 =
        session_start(&mut inner, make_audio_t2(), mtp_cfg.clone(), &cancel).unwrap();
    assert!(
        mtp_audio_t2.cached_tokens > 0,
        "expected audio MTP Turn 2 to reuse Turn 1 prefix cache"
    );
    assert_eq!(mtp_audio_t2.text, ar_audio_t2.text);
    assert_eq!(mtp_audio_t2.num_tokens, ar_audio_t2.num_tokens);
    assert_eq!(mtp_audio_t2.prompt_tokens, ar_audio_t2.prompt_tokens);

    // Streaming audio MTP turn
    inner.reset_caches(ResetScope::Command).unwrap();
    let audio_sink = CollectingSink::new();
    session_start_stream(
        &mut inner,
        make_audio_t1(),
        mtp_depth3_cfg.clone(),
        &audio_sink,
        &cancel,
    );
    assert!(audio_sink.errors.lock().unwrap().is_empty());
    let audio_done = audio_sink
        .chunks
        .lock()
        .unwrap()
        .last()
        .expect("done chunk")
        .clone();
    assert!(audio_done.done);
    assert_eq!(audio_done.text, ar_audio_t1.text);
    assert_eq!(audio_done.num_tokens, Some(ar_audio_t1.num_tokens));

    // 3) Mid-cycle EOS rollback test: designate the 2nd generated token of audio_t1 as EOS
    //    so MTP must roll back both full-attention KV and linear GDN state cleanly and remain
    //    reusable on Turn 2.
    let t1_ids = inner
        .tokenizer
        .encode_sync(&ar_audio_t1.text, Some(false))
        .unwrap();
    assert!(t1_ids.len() >= 3, "expected at least 3 generated tokens");
    let forced_eos = t1_ids[1] as i32;
    inner.config.eos_token_id = forced_eos;

    inner.reset_caches(ResetScope::Command).unwrap();
    let ar_eos_t1 = session_start(&mut inner, make_audio_t1(), ar_cfg.clone(), &cancel).unwrap();
    assert_eq!(ar_eos_t1.finish_reason, "stop");
    let make_eos_t2 = || {
        vec![
            audio_msg("user", "listen", vec![wav1.clone()]),
            text_msg("assistant", &ar_eos_t1.text),
            text_msg("user", "after stop"),
        ]
    };
    let ar_eos_t2 = session_continue(&mut inner, make_eos_t2(), ar_cfg, &cancel).unwrap();

    inner.reset_caches(ResetScope::Command).unwrap();
    let mtp_eos_t1 =
        session_start(&mut inner, make_audio_t1(), mtp_depth3_cfg.clone(), &cancel).unwrap();
    assert_eq!(mtp_eos_t1.finish_reason, "stop");
    assert_eq!(mtp_eos_t1.text, ar_eos_t1.text);
    assert_eq!(mtp_eos_t1.num_tokens, ar_eos_t1.num_tokens);

    let mtp_eos_t2 = session_continue(&mut inner, make_eos_t2(), mtp_depth3_cfg, &cancel).unwrap();
    assert!(
        mtp_eos_t2.cached_tokens > 0,
        "expected cache prefix to remain reusable after mid-cycle MTP EOS rollback"
    );
    assert_eq!(mtp_eos_t2.text, ar_eos_t2.text);
    assert_eq!(mtp_eos_t2.num_tokens, ar_eos_t2.num_tokens);
}

#[test]
fn test_fish_omni_streaming_pipelined_decode_batched_blocks_and_thinking() {
    let _guard = DisableTf32Guard::new();
    let mut inner = build_synthetic_fish_omni_inner();
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();

    // 1) Batched multi-block `feed_pcm` (2.6 s = 41,600 samples = 2 full 1.0 s blocks + 0.6 s tail
    //    fed in a SINGLE call) must match offline logits and greedy text token-for-token across
    //    both `decode_step(1)` and `decode_step(4)`.
    let pcm_multi = synthetic_pcm(41_600, SAMPLE_RATE);
    let options = FishOmniAudioSessionOptions {
        prompt: Some("explain".to_owned()),
        enable_thinking: false,
        max_tokens: 8,
        temperature: 0.0,
        ..Default::default()
    };

    let mut s_step1 = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    s_step1.feed_pcm(&mut inner, &pcm_multi).unwrap();
    assert_eq!(s_step1.pending_pcm_len(), 41_600 - 2 * STREAM_BLOCK_SAMPLES);
    let prompt_toks = s_step1.finish_audio(&mut inner).unwrap();
    let batched_logits = s_step1
        .next_logits_ref()
        .expect("batched streaming logits")
        .clone();

    let mut text_step1 = String::new();
    loop {
        let step = s_step1.decode_step(&mut inner, 1).unwrap();
        text_step1.push_str(&step.text);
        assert!(step.reasoning_delta.is_empty());
        if step.done {
            assert_eq!(step.finish_reason.as_deref(), Some("length"));
            assert_eq!(step.generation_tokens, 8);
            break;
        }
    }

    // Same clip decoded with `decode_step(4)` and compared against offline `session_start`.
    let mut s_step4 = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    s_step4.feed_pcm(&mut inner, &pcm_multi).unwrap();
    assert_eq!(s_step4.finish_audio(&mut inner).unwrap(), prompt_toks);
    let mut text_step4 = String::new();
    loop {
        let step = s_step4.decode_step(&mut inner, 4).unwrap();
        text_step4.push_str(&step.text);
        if step.done {
            break;
        }
    }
    assert_eq!(text_step1, text_step4);
    assert_eq!(s_step1.generated_ids(), s_step4.generated_ids());

    // Offline reference on the exact same 2.6 s clip.
    let wav_multi = encode_pcm16_wav(&pcm_multi, SAMPLE_RATE);
    let offline_msgs = vec![audio_msg("user", "explain", vec![wav_multi])];
    let offline_cfg = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        ..Default::default()
    };
    let rendered = inner
        .render_prompt(&inner.tokenizer, &offline_msgs, &offline_cfg, false)
        .unwrap();
    let offline_mel = inner
        .mel_extractor
        .extract_clip(&pcm_multi, MelNormMode::atd_default(), false)
        .unwrap();
    let offline_audio = inner.audio_encoder.forward(&offline_mel).unwrap();
    let n_audio = offline_audio.shape_at(0).unwrap() as usize;
    let expanded = expand_audio_pad_tokens(
        &rendered,
        &[n_audio],
        inner.config.audio_pad_token_id as u32,
    )
    .unwrap();
    let prompt_ids = MxArray::from_uint32(&expanded, &[1, expanded.len() as i64]).unwrap();
    let text_embeds = inner.lm.embedding.forward(&prompt_ids).unwrap();
    let merged = scatter_audio_embeddings(
        &text_embeds,
        &prompt_ids,
        &offline_audio,
        inner.config.audio_pad_token_id,
    )
    .unwrap();
    let offline_logits = inner.offline_prefill_logits_for_test(&merged).unwrap();
    let diff = max_abs_diff(&batched_logits, &offline_logits);
    assert!(
        diff < 1e-3,
        "batched multi-block streaming vs offline logits max_abs_diff={diff} exceeds 1e-3"
    );

    let cancel = Arc::new(AtomicBool::new(false));
    let offline_res = session_start(&mut inner, offline_msgs, offline_cfg, &cancel).unwrap();
    assert_eq!(text_step1, offline_res.text);
    assert_eq!(prompt_toks, offline_res.prompt_tokens as usize);

    // 2) Verify O(1) OwnedDecodeStream handles thinking -> `</think>` -> leading-whitespace
    //    reply transition cleanly across `decode_step(1)` calls without duplicating bytes.
    let end_think_id = inner
        .tokenizer
        .token_to_id("</think>".to_owned())
        .expect("end_think_id");
    let tok_a = inner.tokenizer.encode_sync("a", Some(false)).unwrap()[0];
    let tok_nl = inner.tokenizer.encode_sync("\n", Some(false)).unwrap()[0];
    let tok_b = inner.tokenizer.encode_sync("b", Some(false)).unwrap()[0];

    let set_forced_token = |model: &mut FishOmniInner, target_id: u32| {
        let vocab = model.tokenizer.vocab_size() as usize;
        let hidden = model.config.text_config.hidden_size;
        let mut head = Linear::new(hidden as u32, vocab as u32, Some(true)).unwrap();
        let zeros_w = MxArray::zeros(&[vocab as i64, hidden as i64], Some(DType::Float32)).unwrap();
        let mut bias = vec![-100.0f32; vocab];
        bias[target_id as usize] = 100.0;
        let bias_arr = MxArray::from_float32(&bias, &[vocab as i64]).unwrap();
        head.set_weight(&zeros_w).unwrap();
        head.set_bias(Some(&bias_arr)).unwrap();
        model.lm.lm_head = Some(LinearProj::Standard(head));
    };

    let think_opts = FishOmniAudioSessionOptions {
        prompt: Some("think".to_owned()),
        enable_thinking: true,
        max_tokens: 5,
        temperature: 0.0,
        ..Default::default()
    };
    let pcm_short = synthetic_pcm(8_000, SAMPLE_RATE);

    // Step 0 (`finish_audio`) predicts token 0 = 'a' (reasoning).
    set_forced_token(&mut inner, tok_a);
    let mut think_session = FishOmniAudioSessionState::new(&inner, &think_opts).unwrap();
    assert!(think_session.in_thinking());
    think_session.feed_pcm(&mut inner, &pcm_short).unwrap();
    think_session.finish_audio(&mut inner).unwrap();

    // Next step predicts token 1 = `</think>`, then token 2 = `\n`, then token 3 = `b`, then `b`.
    set_forced_token(&mut inner, end_think_id);
    let st1 = think_session.decode_step(&mut inner, 1).unwrap();
    assert_eq!(st1.reasoning_delta, "a");
    assert!(st1.text.is_empty());
    assert!(think_session.in_thinking());

    set_forced_token(&mut inner, tok_nl);
    let st2 = think_session.decode_step(&mut inner, 1).unwrap();
    assert!(st2.reasoning_delta.is_empty());
    assert!(st2.text.is_empty());
    assert!(!think_session.in_thinking());

    set_forced_token(&mut inner, tok_b);
    let st3 = think_session.decode_step(&mut inner, 1).unwrap();
    // Leading `\n` before first visible reply text is trimmed.
    assert!(st3.reasoning_delta.is_empty());
    assert!(st3.text.is_empty());

    let st4 = think_session.decode_step(&mut inner, 2).unwrap();
    assert!(st4.reasoning_delta.is_empty());
    assert_eq!(st4.text, "bb");
    assert!(st4.done);
    assert_eq!(st4.finish_reason.as_deref(), Some("length"));
}

#[test]
fn test_fish_omni_streaming_block_mode_segment_aware_capacity() {
    let _guard = DisableTf32Guard::new();

    // `attention_segment_mode = "block"`, `n_window = 50`, `n_window_infer = 200` -> `seg_cap = 26`.
    // Setting `max_source_positions = 26` equals exactly one segment, so a 3-second stream
    // (39 encoder tokens = segment 0 of 26 + segment 1 of 13) exceeds `max_source_positions`
    // cumulatively (39 > 26) yet fits per-segment (26 <= 26, 13 <= 26).
    let mut inner = build_synthetic_fish_omni_inner_full("block", 200, 26, 256, 0);
    inner.config.eos_token_id = i32::MAX;
    inner.lm.gen_defaults.eos_token_ids.clear();
    assert_eq!(inner.audio_encoder.block_segment_capacity(), Some(26));

    // 3.0 s (48,000 samples = 75 * 640) -> 298 mel frames -> 39 encoder tokens (26 + 13).
    let pcm_3s = synthetic_pcm(48_000, SAMPLE_RATE);
    assert_eq!(inner.audio_tokens_for_pcm_len(pcm_3s.len()), 39);

    let options = FishOmniAudioSessionOptions {
        prompt: Some("listen".to_owned()),
        enable_thinking: false,
        max_tokens: 6,
        temperature: 0.0,
        ..Default::default()
    };

    // (a) Incremental 0.5 s chunks crossing segment boundary 26 -> 39 tokens.
    let mut session_inc = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    for chunk in pcm_3s.chunks(8_000) {
        session_inc.feed_pcm(&mut inner, chunk).unwrap();
    }
    let inc_prompt_tokens = session_inc.finish_audio(&mut inner).unwrap();
    let inc_logits = session_inc
        .next_logits_ref()
        .expect("incremental block-mode logits")
        .clone();

    // (b) Single batched 3.0 s `feed_pcm` + `finish_audio` also succeeds cleanly.
    let mut session_batch = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    session_batch.feed_pcm(&mut inner, &pcm_3s).unwrap();
    let batch_prompt_tokens = session_batch.finish_audio(&mut inner).unwrap();
    assert_eq!(batch_prompt_tokens, inc_prompt_tokens);
    let batch_logits = session_batch
        .next_logits_ref()
        .expect("batched block-mode logits")
        .clone();

    // Verify direct streaming encoder output and session logits match offline `forward()`.
    let offline_mel = inner
        .mel_extractor
        .extract_clip(&pcm_3s, MelNormMode::atd_default(), false)
        .unwrap();
    let offline_audio = inner.audio_encoder.forward(&offline_mel).unwrap();
    assert_eq!(offline_audio.shape().unwrap().as_ref(), &[39, 64]);

    let mel_blocks = inner
        .mel_extractor
        .extract_streaming_block(
            &pcm_3s
                [..2 * STREAM_BLOCK_SAMPLES + (STREAM_BLOCK_WITH_OVERLAP - STREAM_BLOCK_SAMPLES)],
            MelNormMode::atd_default(),
        )
        .unwrap();
    let mel_tail = inner
        .mel_extractor
        .extract_clip(
            &pcm_3s[2 * STREAM_BLOCK_SAMPLES..],
            MelNormMode::atd_default(),
            false,
        )
        .unwrap();
    let mut enc_cache = inner.audio_encoder.create_streaming_cache();
    let s0 = inner
        .audio_encoder
        .forward_streaming(&mel_blocks, &mut enc_cache, true)
        .unwrap();
    let s1 = inner
        .audio_encoder
        .forward_streaming(&mel_tail, &mut enc_cache, true)
        .unwrap();
    assert_eq!(enc_cache.position(), 39);
    let streamed_audio = MxArray::concatenate_many(vec![&s0, &s1], Some(0)).unwrap();
    let emb_diff = max_abs_diff(&offline_audio, &streamed_audio);
    assert!(
        emb_diff < 1e-4,
        "block-mode streaming audio embeddings diverged from offline forward by {emb_diff}"
    );

    let wav_3s = encode_pcm16_wav(&pcm_3s, SAMPLE_RATE);
    let offline_msgs = vec![audio_msg("user", "listen", vec![wav_3s])];
    let offline_cfg = ChatConfig {
        reasoning_effort: Some("none".to_owned()),
        ..Default::default()
    };
    let rendered = inner
        .render_prompt(&inner.tokenizer, &offline_msgs, &offline_cfg, false)
        .unwrap();
    let expanded =
        expand_audio_pad_tokens(&rendered, &[39], inner.config.audio_pad_token_id as u32).unwrap();
    assert_eq!(inc_prompt_tokens, expanded.len());

    let prompt_ids = MxArray::from_uint32(&expanded, &[1, expanded.len() as i64]).unwrap();
    let text_embeds = inner.lm.embedding.forward(&prompt_ids).unwrap();
    let merged = scatter_audio_embeddings(
        &text_embeds,
        &prompt_ids,
        &offline_audio,
        inner.config.audio_pad_token_id,
    )
    .unwrap();
    let offline_logits = inner.offline_prefill_logits_for_test(&merged).unwrap();
    let inc_diff = max_abs_diff(&inc_logits, &offline_logits);
    assert!(
        inc_diff < 1e-3,
        "incremental block-mode streaming vs offline logits diff={inc_diff}"
    );
    let batch_diff = max_abs_diff(&batch_logits, &offline_logits);
    assert!(
        batch_diff < 1e-3,
        "batched block-mode streaming vs offline logits diff={batch_diff}"
    );

    // (c) Cumulative LM context window is STILL enforced in `"block"` mode even when encoder
    //     segment capacity allows the 39 tokens.
    inner.config.text_config.max_position_embeddings = expanded.len() as i32; // 0 decode room
    let mut lm_tight = FishOmniAudioSessionState::new(&inner, &options).unwrap();
    let err = lm_tight
        .feed_pcm(&mut inner, &pcm_3s)
        .expect_err("block mode must still enforce cumulative LM context_window");
    assert!(
        err.reason.starts_with("context_length_exceeded:"),
        "expected context_length_exceeded, got: {}",
        err.reason
    );
    assert_eq!(lm_tight.pending_pcm_len(), 0);
    assert_eq!(lm_tight.prompt_tokens(), 0);

    // (d) When `max_source_positions = 20 < seg_cap (26)`, feeding a 26-token segment still
    //     fails cleanly without mutating `pending_pcm` or session state.
    let mut tight_enc = build_synthetic_fish_omni_inner_full("block", 200, 20, 256, 0);
    tight_enc.config.eos_token_id = i32::MAX;
    tight_enc.lm.gen_defaults.eos_token_ids.clear();

    // Fresh session rejecting a full 26-token segment (2.0 s = 32,000 samples).
    let pcm_2s = synthetic_pcm(32_000, SAMPLE_RATE);
    assert_eq!(tight_enc.audio_tokens_for_pcm_len(pcm_2s.len()), 26);
    let mut s_fresh = FishOmniAudioSessionState::new(&tight_enc, &options).unwrap();
    let err = s_fresh
        .feed_pcm(&mut tight_enc, &pcm_2s)
        .expect_err("must reject 26-token segment when max_source_positions=20");
    assert!(
        err.reason.contains("max_source_positions"),
        "expected max_source_positions error, got: {}",
        err.reason
    );
    assert_eq!(s_fresh.pending_pcm_len(), 0);
    assert_eq!(s_fresh.prompt_tokens(), 0);
    assert!(!s_fresh.is_closed());

    // Partially filled segment (1.2 s -> 13 committed + 3 tail = 16 <= 20) accepts, then a
    // second feed that pushes segment 0 to 26 > 20 fails WITHOUT mutating pending PCM.
    let pcm_1_2s = synthetic_pcm(19_200, SAMPLE_RATE);
    let mut s_partial = FishOmniAudioSessionState::new(&tight_enc, &options).unwrap();
    s_partial.feed_pcm(&mut tight_enc, &pcm_1_2s).unwrap();
    let pending_before = s_partial.pending_pcm_len();
    let tokens_before = s_partial.prompt_tokens();
    assert_eq!(pending_before, 19_200 - STREAM_BLOCK_SAMPLES);

    let pcm_1s = synthetic_pcm(16_000, SAMPLE_RATE);
    let err = s_partial
        .feed_pcm(&mut tight_enc, &pcm_1s)
        .expect_err("must reject segment overflow beyond max_source_positions=20");
    assert!(
        err.reason.contains("max_source_positions"),
        "expected max_source_positions error, got: {}",
        err.reason
    );
    assert_eq!(s_partial.pending_pcm_len(), pending_before);
    assert_eq!(s_partial.prompt_tokens(), tokens_before);
    assert!(!s_partial.is_closed());

    // Finalizing the previously accepted 1.2 s still succeeds cleanly.
    s_partial.finish_audio(&mut tight_enc).unwrap();
    assert!(s_partial.is_closed());
    let step = s_partial.decode_step(&mut tight_enc, 2).unwrap();
    assert_eq!(step.generation_tokens, 2);
}

// =========================================================================
// 4. Real-weight E2E test (ignored by default; 72 GB BF16 checkpoint)
// =========================================================================

#[test]
#[ignore]
fn test_fish_omni_real_weights() {
    let _guard = DisableTf32Guard::new();
    let model_dir = thinker_checkpoint_dir();
    assert!(
        model_dir.exists(),
        "Expected realtime1-mini-thinker checkpoint at '{}'",
        model_dir.display()
    );
    let wav_path = sample_speech_wav_path();
    assert!(
        wav_path.exists(),
        "Expected sample_speech.wav at '{}'",
        wav_path.display()
    );

    let (mut inner, weight_bytes) =
        load_fish_omni_inner(&model_dir).expect("load realtime1-mini-thinker weights");
    assert!(weight_bytes > 0);

    let wav_bytes = std::fs::read(&wav_path).expect("read sample_speech.wav");
    let messages = vec![audio_msg(
        "user",
        "Briefly describe what the speaker says.",
        vec![wav_bytes],
    )];
    let config = ChatConfig {
        max_new_tokens: Some(128),
        temperature: Some(0.0),
        reasoning_effort: Some("none".to_owned()),
        reuse_cache: Some(true),
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let result = session_start(&mut inner, messages, config, &cancel)
        .expect("run real-weight fish_omni audio turn");
    println!(
        "[fish_omni real weights] prompt_tokens={}, num_tokens={}, finish_reason={}, text={:?}",
        result.prompt_tokens, result.num_tokens, result.finish_reason, result.text
    );
    assert!(result.num_tokens > 0);
    assert!(
        !result.text.trim().is_empty(),
        "expected coherent non-empty reply from realtime1-mini-thinker"
    );
}
