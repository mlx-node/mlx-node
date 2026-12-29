//! End-to-end tests for dense Qwen3.5/3.8 multimodal prefix caching across
//! fresh `cacheOwnerId`s + interleaved scheduled DFlash2 subagents, ViT &
//! full-embedding skip on cached prefixes, shallow-state KV retry, and
//! multimodal DFlash2 speculative decoding.

use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Serializes tests in this module that observe the process-global
/// `SUFFIX_VISION_ENCODE_CALLS` counter so parallel `cargo test` threads cannot
/// perturb each other's ViT-skip assertions.
static VISION_COUNTER_TEST_LOCK: Mutex<()> = Mutex::new(());

use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use napi::bindgen_prelude::Result;

use super::*;
use crate::dflash2_decode::tests::{metal_is_default_device, tiny_dflash_inner_with_config};
use crate::model::dflash2_park_tests::{install_pool, passing_probe};
use mlx_core::engine::backend::{ChatBackend, TurnOutput, WholeTurnArgs};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::plan::{
    DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPath, TurnPlan, TurnRequest,
};
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::model_thread::LoopControl;
use mlx_core::nn::LayerNorm;
use mlx_core::tokenizer::ChatMessage;
use mlx_core::vision::encoder::{VisionAttention, VisionEncoderLayer, VisionMLP};
use mlx_core::vision::processing::ImageProcessorConfig;
use mlx_core::vision::projector::SpatialProjector;
use mlx_core::vision::qwen::cache::{SUFFIX_VISION_ENCODE_CALLS, VisionCacheInner};
use mlx_core::vision::qwen::encoder::{QwenVisionConfig, QwenVisionEncoder};
use mlx_core::vision::qwen::processing::QwenImageProcessor;
use mlx_core::vision::qwen::prompt::{IMAGE_TOKEN_ID, get_rope_index, plan_rope_index_from_grids};

fn encode_solid_png(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let img = RgbImage::from_pixel(width, height, Rgb(color));
    let mut bytes = Vec::new();
    DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .expect("encode solid PNG");
    bytes
}

fn tiny_vlm_processor() -> QwenImageProcessor {
    // 64x64 with patch_size=16, merge_size=2 -> grid [1, 4, 4] -> 4 merged tokens
    // (negative M-RoPE delta: 4 image tokens occupy max_axis+1 = 2 positions -> delta = -2).
    QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 64 * 64,
        max_pixels: 64 * 64,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }))
}

fn wide_gdn(config: &mut mlx_core::models::qwen3_5::config::Qwen3_5Config) {
    config.linear_key_head_dim = 128;
    config.linear_value_head_dim = 128;
    config.linear_num_key_heads = 2;
    config.linear_num_value_heads = 4;
}

fn f32_gates(inner: &mut Qwen35Inner) {
    for layer in inner.layers.iter_mut() {
        if let mlx_core::models::qwen3_5::decoder_layer::AttentionType::Linear(gdn) =
            &mut layer.attn
        {
            let bias = gdn
                .get_dt_bias()
                .astype(mlx_core::array::DType::Float32)
                .expect("f32 dt_bias");
            gdn.set_dt_bias(&bias);
            let a_log = gdn
                .get_a_log()
                .astype(mlx_core::array::DType::Float32)
                .expect("f32 a_log");
            gdn.set_a_log(&a_log).expect("set f32 a_log");
        }
    }
}

fn vlm_test_tokenizer() -> Arc<Qwen3Tokenizer> {
    let mut vocab_entries: Vec<String> = (0..15).map(|i| format!("\"t{i}\": {i}")).collect();
    vocab_entries.push("\"<|im_end|>\": 15".to_string());
    let vocab = vocab_entries.join(", ");
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{ "type": "Whitespace" }},
            "post_processor": null,
            "decoder": null,
            "model": {{
                "type": "WordLevel",
                "vocab": {{ {vocab} }},
                "unk_token": "t0"
            }}
        }}"#
    );
    let tok = mlx_tokenizer::Tokenizer::from_bytes(json.as_bytes())
        .unwrap_or_else(|error| panic!("vlm fixture tokenizer: {error}"));
    Arc::new(
        Qwen3Tokenizer::from_tokenizer(
            tok,
            Some(
                "{% for message in messages %}t1 {% endfor %}{% if add_generation_prompt %}t2 \
                 t3{% endif %}"
                    .to_string(),
            ),
        )
        .expect("vlm test tokenizer"),
    )
}

fn tiny_vlm_dflash2_inner(seed: u64) -> Qwen35Inner {
    let mut inner = tiny_dflash_inner_with_config(seed, wide_gdn);
    f32_gates(&mut inner);
    install_pool(&mut inner, 64, 64, passing_probe()).expect("install paged pool");
    inner.tokenizer = Some(vlm_test_tokenizer());

    unsafe { mlx_sys::mlx_seed(seed ^ 0x7151_0001) };
    let v_hidden = 32i64;
    let v_intermediate = 64i64;
    let v_heads = 4u32;
    let patch = 16i64;
    let merge = 2i64;
    let out_hidden = inner.config.hidden_size as i64;
    let vision_cfg = QwenVisionConfig {
        hidden_size: v_hidden as i32,
        intermediate_size: v_intermediate as i32,
        num_heads: v_heads as i32,
        num_layers: 1,
        patch_size: patch as i32,
        spatial_merge_size: merge as i32,
        image_size: 64,
        out_hidden_size: out_hidden as i32,
    };
    let mut vision_enc = QwenVisionEncoder::new(vision_cfg).expect("construct tiny vision encoder");
    let rand_f32 = |shape: &[i64]| {
        MxArray::random_normal(shape, 0.0, 0.05, Some(mlx_core::array::DType::Float32))
            .expect("random vision weight")
    };
    vision_enc
        .set_patch_embed(&rand_f32(&[v_hidden, patch, patch, 3]), None)
        .expect("set patch_embed");
    let ln1 = LayerNorm::new(v_hidden as u32, None).expect("ln1");
    let ln2 = LayerNorm::new(v_hidden as u32, None).expect("ln2");
    let attn = VisionAttention::new(
        v_hidden as u32,
        v_heads,
        &rand_f32(&[v_hidden * 3, v_hidden]),
        None,
        &rand_f32(&[v_hidden, v_hidden]),
        None,
    )
    .expect("vision attn");
    let mlp = VisionMLP::new(
        &rand_f32(&[v_intermediate, v_hidden]),
        None,
        &rand_f32(&[v_hidden, v_intermediate]),
        None,
    )
    .expect("vision mlp");
    vision_enc.add_layer(&VisionEncoderLayer::new(&ln1, &ln2, &attn, &mlp));
    let merged_dim = merge * merge * v_hidden;
    let merger = SpatialProjector::new(
        merge as u32,
        &MxArray::ones(&[v_hidden], Some(mlx_core::array::DType::Float32)).expect("pre_norm w"),
        &MxArray::zeros(&[v_hidden], Some(mlx_core::array::DType::Float32)).expect("pre_norm b"),
        &rand_f32(&[merged_dim, merged_dim]),
        &MxArray::zeros(&[merged_dim], Some(mlx_core::array::DType::Float32)).expect("l1 b"),
        &rand_f32(&[out_hidden, merged_dim]),
        &MxArray::zeros(&[out_hidden], Some(mlx_core::array::DType::Float32)).expect("l2 b"),
    )
    .expect("spatial projector");
    vision_enc.set_merger(merger);
    inner
        .set_vision_encoder(vision_enc)
        .expect("install vision encoder");
    inner.set_image_processor(tiny_vlm_processor());
    inner
}

fn run_image_turn(
    inner: &mut Qwen35Inner,
    tokens: &[u32],
    images: &[Vec<u8>],
    owner_id: &str,
    max_new_tokens: i32,
    speculative_requested: bool,
    reuse_cache: bool,
) -> Result<(TurnPlan, ChatResult)> {
    let tok = inner.tokenizer.clone().expect("tokenizer");
    inner.set_cache_owner_id(owner_id, None);
    let plan = TurnPlan::resolve(
        inner.execution_plan(),
        TurnRequest {
            is_delta: false,
            input_media: MediaCapabilities::IMAGES,
            context_media: inner.session_media(),
            speculative_requested,
            streaming: false,
        },
    );
    assert_eq!(plan.path(), TurnPath::Multimodal);
    let cfg = ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new_tokens),
        enable_mtp: Some(speculative_requested),
        reuse_cache: Some(reuse_cache),
        report_performance: Some(true),
        reasoning_effort: Some("none".to_string()),
        cache_owner_id: Some(owner_id.to_string()),
        ..ChatConfig::default()
    };
    let params = mlx_core::engine::extract_chat_params(&cfg);
    let mut args = WholeTurnArgs {
        tokens,
        tokenizer: &tok,
        eos_id: 999,
        config: &cfg,
        params: &params,
        thinking: ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        },
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs { images, audio: &[] },
    };
    let TurnOutput::Complete(result) = inner.run_multimodal_turn(&mut args)? else {
        panic!("sync multimodal turn must return TurnOutput::Complete");
    };
    Ok((plan, *result))
}

fn decode_word_tokens(tok: &Qwen3Tokenizer, text: &str) -> Vec<u32> {
    tok.inner()
        .encode(text, false)
        .expect("re-encode generated tokens")
        .ids()
        .to_vec()
}

/// Pure-CPU `plan_rope_index_from_grids` + `build_suffix_position_ids` must be
/// bit-identical to `get_rope_index` across single-image, multi-image, and
/// partial-image suffix splits.
#[test]
fn plan_rope_index_from_grids_matches_get_rope_index() -> Result<()> {
    let img = IMAGE_TOKEN_ID as u32;
    let mut tokens = vec![1u32, 2, 3];
    tokens.extend(std::iter::repeat_n(img, 4)); // image 0: grid [1, 4, 4] (sms=2 -> 1x2x2)
    tokens.extend([4, 5, 6, 7]);
    tokens.extend(std::iter::repeat_n(img, 6)); // image 1: grid [1, 4, 6] (sms=2 -> 1x2x3)
    tokens.extend([8, 9, 10]);

    let grids = vec![[1, 4, 4], [1, 4, 6]];
    let plan = plan_rope_index_from_grids(&tokens, &grids, 2, IMAGE_TOKEN_ID)?;

    let input_ids = MxArray::from_uint32(&tokens, &[1, tokens.len() as i64])?;
    let grid_flat: Vec<i32> = grids.iter().flatten().copied().collect();
    let grid_arr = MxArray::from_int32(&grid_flat, &[2, 3])?;
    let (ref_pos, ref_delta) = get_rope_index(&input_ids, Some(&grid_arr), 2, IMAGE_TOKEN_ID)?;

    assert_eq!(plan.rope_deltas, ref_delta);
    assert_eq!(plan.image_spans, vec![(3, 7), (11, 17)]);
    assert!(plan.suffix_has_image(0));
    assert!(plan.suffix_has_image(6));
    assert!(plan.suffix_has_image(16));
    assert!(!plan.suffix_has_image(17));

    for suffix_start in [0usize, 3, 5, 7, 11, 14, 17, 19] {
        let got = plan.build_suffix_position_ids(suffix_start)?;
        let expected = ref_pos.slice_axis(2, suffix_start as i64, tokens.len() as i64)?;
        assert_eq!(got.to_int32()?.as_ref(), expected.to_int32()?.as_ref());
    }
    Ok(())
}

/// Turn 1 image `Start` (DFlash2) -> interleaved scheduled text DFlash2
/// subagent -> Turn 2 full-history image `Start` with fresh `cacheOwnerId`:
/// - Turn 1 runs DFlash2 (`mtp_cycles > 0`), sets negative `cached_rope_deltas`,
///   and publishes a turn-end `Ordinary` image-keyed state covering `prompt + reply`
///   full blocks.
/// - Interleaved text MTP subagent stays on the scheduled lane (NOT forced to
///   barrier by leaked `cached_rope_deltas`) and completes cleanly.
/// - Turn 2 with a fresh UUID `cacheOwnerId` hits Turn 1's cached prefix
///   (`cached_tokens >= last_full_block(Turn 1)`), skips ViT completely (even
///   after clearing `vision_cache`), runs DFlash2 (`mtp_cycles > 0`), and
///   produces greedy output identical to a cold AR run.
#[test]
fn vlm_dflash2_prefix_cache_across_fresh_owners_and_scheduled_subagent() -> Result<()> {
    const TEST: &str = "vlm_dflash2_prefix_cache_across_fresh_owners_and_scheduled_subagent";
    const SEED: u64 = 0x5A13_9001;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    let _vit_guard = VISION_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let image_a = encode_solid_png(64, 64, [20, 90, 210]);
    let images = vec![image_a];

    // Turn 1 prompt: 18 tokens before expansion -> 21 tokens after expanding 1
    // placeholder to 4 tokens (16-token blocks: 1 full prompt block = 16).
    let mut turn1_tokens: Vec<u32> = vec![1, 2, 3, 4, IMAGE_TOKEN_ID as u32];
    turn1_tokens.extend((0..13).map(|i| (i * 3 + 5) % 13 + 1));

    let inner = tiny_vlm_dflash2_inner(SEED);
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.enable_continuous_batching();

    // 1. Turn 1: image Start with DFlash2 enabled, generating 18 tokens so
    //    `prompt (21) + reply (17)` = 38 tokens -> 2 full blocks (32 tokens >
    //    prompt's 16 tokens!).
    let (plan1, turn1) = run_image_turn(
        &mut state.inner,
        &turn1_tokens,
        &images,
        "owner-turn-1",
        18,
        true,
        true,
    )?;
    assert_eq!(
        plan1.decoder,
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        "dense paged DFlash2 must activate on image turns"
    );
    assert_eq!(turn1.cached_tokens, 0);
    assert!(
        turn1
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "Turn 1 image turn must run DFlash2 cycles; perf={:?}",
        turn1.performance
    );
    assert!(
        state.inner.cached_rope_deltas.unwrap_or(0) < 0,
        "Turn 1 image M-RoPE must produce a negative rope delta, got {:?}",
        state.inner.cached_rope_deltas
    );
    assert!(
        state
            .inner
            .dflash2_states
            .store
            .entries()
            .any(|e| !e.checkpoint() && e.depth() == 32),
        "Turn 1 must publish a turn-end Ordinary image-keyed state covering prompt+reply full blocks (32); depths={:?}",
        state
            .inner
            .dflash2_states
            .store
            .entries()
            .map(|e| (e.depth(), e.checkpoint()))
            .collect::<Vec<_>>()
    );

    // 2. Interleaved text DFlash2/MTP subagent via HybridSchedulerState:
    //    MUST take the scheduled lane, NOT the barrier!
    assert!(
        state.inner.supports_scheduled_speculation(),
        "negative barrier cached_rope_deltas must not disable supports_scheduled_speculation"
    );
    let (sub_tx, mut sub_rx) = tokio::sync::oneshot::channel();
    let subagent_cmd = ChatCmd::SessionStart {
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "t1 t2 t3 t4".to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }],
        config: ChatConfig {
            temperature: Some(0.0),
            max_new_tokens: Some(4),
            enable_mtp: Some(true),
            reasoning_effort: Some("none".to_string()),
            cache_owner_id: Some("subagent-owner-1".to_string()),
            ..ChatConfig::default()
        },
        reply: sub_tx,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
    cmd_tx
        .send(ModelCommand::from_chat(subagent_cmd))
        .expect("enqueue scheduled subagent");
    drop(cmd_tx);
    while matches!(state.drive(&mut cmd_rx), LoopControl::Continue) {}
    let subagent_res = sub_rx.try_recv().expect("subagent reply must be delivered");
    assert!(
        subagent_res.is_ok(),
        "scheduled text subagent must succeed after image turn: {subagent_res:?}"
    );
    assert_eq!(
        state.scheduler_stats().admitted,
        1,
        "text subagent must be admitted on the scheduled lane, not forced onto the exclusive barrier"
    );
    assert_eq!(
        state.scheduler_stats().completed,
        1,
        "text subagent must complete on the scheduled lane"
    );

    // 3. Turn 2: full-history image Start with a FRESH UUID `cacheOwnerId`
    //    (simulating `/v1/messages`), with `vision_cache` cleared to prove ViT
    //    is skipped completely (not merely hitting `vision_cache`).
    let tok = state.inner.tokenizer.clone().expect("tokenizer");
    let turn1_reply_ids = decode_word_tokens(&tok, &turn1.raw_text);
    assert!(
        turn1_reply_ids.len() >= 16,
        "Turn 1 reply must cross a second 16-token block, got {} ids",
        turn1_reply_ids.len()
    );
    let mut turn2_tokens = turn1_tokens.clone();
    turn2_tokens.extend_from_slice(&turn1_reply_ids);
    turn2_tokens.extend([7, 8, 9, 10, 11, 12]);

    {
        let mut cache = state.inner.vision_cache.lock().expect("vision cache lock");
        *cache = VisionCacheInner::new();
    }
    let vit_before = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);
    let (plan2, turn2) = run_image_turn(
        &mut state.inner,
        &turn2_tokens,
        &images,
        "fresh-uuid-owner-turn-2",
        16,
        true,
        true,
    )?;
    let vit_after = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);

    assert_eq!(
        plan2.decoder,
        DecoderPlan::Speculative(SpeculativeKind::DraftModel)
    );
    assert!(
        turn2.cached_tokens >= 32,
        "Turn 2 with fresh cacheOwnerId after subagent must reuse Turn 1's cached prefix (>= 32 tokens), got {}",
        turn2.cached_tokens
    );
    assert_eq!(
        vit_after, vit_before,
        "Turn 2 must completely skip image decode & ViT when Turn 1's image is inside cached_prefix_len"
    );
    assert!(
        turn2
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "Turn 2 cached image turn must run DFlash2 cycles; perf={:?}",
        turn2.performance
    );

    // 3b. Even after barrier seq 0's live session is dropped (e.g. replaced by
    //     another barrier turn), a fresh UUID owner still restores Turn 1's
    //     parked turn-end `Ordinary` state at 32 tokens and skips ViT.
    state.inner.caches = None;
    state.inner.cached_image_key = None;
    state.inner.cached_token_history.clear();
    if let Some(adapter) = state.inner.paged_adapter.as_mut() {
        let _ = adapter.release_request_for(0);
    }
    let vit_before_parked = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);
    let (plan2_parked, turn2_parked) = run_image_turn(
        &mut state.inner,
        &turn2_tokens,
        &images,
        "fresh-uuid-owner-turn-2-parked",
        16,
        true,
        true,
    )?;
    let vit_after_parked = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);
    assert_eq!(
        plan2_parked.decoder,
        DecoderPlan::Speculative(SpeculativeKind::DraftModel)
    );
    assert_eq!(
        turn2_parked.cached_tokens, 32,
        "Turn 2 with fresh cacheOwnerId after live seq 0 eviction must hit Turn 1's turn-end Ordinary state at 32 tokens"
    );
    assert_eq!(
        vit_after_parked, vit_before_parked,
        "Turn 2 parked restore must completely skip image decode & ViT"
    );

    // 4. Greedy parity check against a completely cold AR run on identical weights.
    let mut cold = tiny_vlm_dflash2_inner(SEED);
    let (cold_plan, cold_ar) = run_image_turn(
        &mut cold,
        &turn2_tokens,
        &images,
        "cold-owner",
        16,
        false,
        false,
    )?;
    assert_eq!(cold_plan.decoder, DecoderPlan::Autoregressive);
    assert_eq!(cold_ar.cached_tokens, 0);
    assert_eq!(
        turn2.raw_text, cold_ar.raw_text,
        "cached DFlash2 Turn 2 greedy tokens must match cold AR exactly"
    );
    assert_eq!(turn2.text, cold_ar.text);
    assert_eq!(
        turn2_parked.raw_text, cold_ar.raw_text,
        "parked-restore DFlash2 Turn 2 greedy tokens must match cold AR exactly"
    );
    Ok(())
}

/// Different image bytes with identical dimensions and identical prompt tokens
/// must NOT hit Turn 1's cached state (`cached_tokens == 0`) and MUST run ViT.
#[test]
fn vlm_prefix_cache_rejects_different_image_bytes_with_identical_tokens() -> Result<()> {
    const TEST: &str = "vlm_prefix_cache_rejects_different_image_bytes_with_identical_tokens";
    const SEED: u64 = 0x5A13_9002;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    let _vit_guard = VISION_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let image_a = encode_solid_png(64, 64, [15, 70, 220]);
    let image_b = encode_solid_png(64, 64, [230, 30, 10]);

    let mut tokens: Vec<u32> = vec![1, 2, 3, 4, IMAGE_TOKEN_ID as u32];
    tokens.extend((0..20).map(|i| (i * 5 + 3) % 13 + 1));

    let mut inner = tiny_vlm_dflash2_inner(SEED);
    let (_, turn1) = run_image_turn(&mut inner, &tokens, &[image_a], "owner-a", 12, true, true)?;
    assert_eq!(turn1.cached_tokens, 0);

    let vit_before = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);
    let (_, turn2) = run_image_turn(&mut inner, &tokens, &[image_b], "owner-b", 12, true, true)?;
    let vit_after = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);

    assert_eq!(
        turn2.cached_tokens, 0,
        "different image bytes with identical prompt tokens must not hit Turn 1's cache"
    );
    assert!(
        vit_after > vit_before,
        "different image bytes must execute ViT"
    );
    Ok(())
}

/// When KV has cached full blocks deeper than the deepest restorable
/// image-keyed GDN state (e.g., Turn 1 registered extra reply blocks in KV
/// beyond `prompt_replay` and the turn-end state was absent), VLM prefix
/// preparation must retry at the shallower stored GDN state instead of
/// downgrading to cold (`cached_tokens == 0`).
#[test]
fn vlm_shallow_state_retry_avoids_cold_downgrade() -> Result<()> {
    const TEST: &str = "vlm_shallow_state_retry_avoids_cold_downgrade";
    const SEED: u64 = 0x5A13_9003;
    const IMAGE: u64 = 0xCAFE_BEEF;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }

    let mut inner = tiny_vlm_dflash2_inner(SEED);
    let _plan = SmallPlan::new();

    // Turn 1: 80 tokens (5 full blocks of 16). With `generation_suffix = [2, 3]`,
    // `prompt_replay` lands at 64 (4 blocks), while `finalize_dense_manual_paged_turn`
    // registers ALL 5 full blocks (80 tokens) in KV!
    let mut turn1 = prompt(41, 78); // 80 tokens total -> KV has 80, store has 64!
    let cached1 = image_turn(&mut inner, &turn1, IMAGE)?;
    assert_eq!(cached1, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .entries()
            .any(|e| e.depth() == 64),
        "expected prompt_replay at 64"
    );
    assert!(
        inner.dflash2_states.store.entries().all(|e| e.depth() < 80),
        "no stored GDN state at 80 (simulating extra reply KV blocks past prompt_replay)"
    );

    // Drop Turn 1's live caches & switch owner (simulating fresh `/v1/messages` UUID
    // + interleaved subagent).
    inner.set_cache_owner_id("fresh-owner-2", None);
    inner.caches = None;
    inner.cached_image_key = None;
    inner.cached_token_history.clear();

    // Turn 2 extends Turn 1: uncapped KV lookup hits 80, no GDN state at 80,
    // so shallow retry MUST cap KV lookup to 64 and restore cleanly!
    turn1.extend([5, 6, 7, 8, 9]);
    let keys2 = image_keys(turn1.len(), IMAGE);
    let resolution = inner.prepare_dense_vlm_paged_prefix(
        &turn1,
        turn1.len() as u32,
        16,
        &keys2,
        true,
        false,
        IMAGE,
        0,
    )?;
    assert_eq!(resolution.candidate_cached_prefix_len, 80);
    assert!(!resolution.downgraded_to_cold);
    assert!(resolution.gdn_prefix_already_primed);
    assert_eq!(resolution.effective_plan.cached_prefix_len, 64);
    Ok(())
}

/// Multimodal tokenizer whose jinja template renders `<|image_pad|>` (id
/// `IMAGE_TOKEN_ID`) for image parts and whitespace-separated `t0..t14` tokens
/// for text, so `ChatCmd::SessionStart` and `ChatCmd::SessionContinue` execute
/// end-to-end through `HybridSchedulerState`.
fn vlm_session_test_tokenizer() -> Arc<Qwen3Tokenizer> {
    let mut vocab_entries: Vec<String> = (0..15).map(|i| format!("\"t{i}\": {i}")).collect();
    vocab_entries.push("\"<|im_end|>\": 15".to_string());
    vocab_entries.push(format!("\"<|image_pad|>\": {IMAGE_TOKEN_ID}"));
    let vocab = vocab_entries.join(", ");
    let json = format!(
        r###"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {{
                    "id": 15,
                    "content": "<|im_end|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }},
                {{
                    "id": {img_id},
                    "content": "<|image_pad|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }}
            ],
            "normalizer": null,
            "pre_tokenizer": {{ "type": "WhitespaceSplit" }},
            "post_processor": null,
            "decoder": {{ "type": "WordPiece", "prefix": "##", "cleanup": false }},
            "model": {{
                "type": "WordLevel",
                "vocab": {{ {vocab} }},
                "unk_token": "t0"
            }}
        }}"###,
        img_id = IMAGE_TOKEN_ID,
    );
    let template = concat!(
        "{%- for message in messages -%}",
        "{%- if message.role == 'assistant' -%}t2 t3 {% else -%}t1 {% endif -%}",
        "{%- if message.content is string -%}",
        "{{ message.content }} ",
        "{%- else -%}",
        "{%- for item in message.content -%}",
        "{%- if item.type == 'image' -%}<|image_pad|> ",
        "{%- elif item.text is defined -%}{{ item.text }} ",
        "{%- endif -%}",
        "{%- endfor -%}",
        "{%- endif -%}",
        "<|im_end|> ",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}t2 t3{%- endif -%}",
    );
    let tok = mlx_tokenizer::Tokenizer::from_bytes(json.as_bytes())
        .unwrap_or_else(|error| panic!("vlm session fixture tokenizer: {error}"));
    let wrapped = Arc::new(
        Qwen3Tokenizer::from_tokenizer(tok, Some(template.to_string()))
            .expect("vlm session test tokenizer"),
    );
    assert_eq!(
        wrapped.encode_sync("<|image_pad|>", Some(false)).unwrap(),
        vec![IMAGE_TOKEN_ID as u32],
        "fixture tokenizer must map <|image_pad|> to IMAGE_TOKEN_ID"
    );
    wrapped
}

fn drive_one_chat_cmd(state: &mut HybridSchedulerState<Qwen35Inner>, cmd: ChatCmd) {
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
    cmd_tx
        .send(ModelCommand::from_chat(cmd))
        .expect("enqueue chat cmd");
    drop(cmd_tx);
    while matches!(state.drive(&mut cmd_rx), LoopControl::Continue) {}
}

fn run_text_delta_turn(
    inner: &mut Qwen35Inner,
    tokens: &[u32],
    owner_id: &str,
    max_new_tokens: i32,
    speculative_requested: bool,
) -> Result<(TurnPlan, ChatResult)> {
    let tok = inner.tokenizer.clone().expect("tokenizer");
    inner.set_cache_owner_id(owner_id, None);
    let plan = TurnPlan::resolve(
        inner.execution_plan(),
        TurnRequest {
            is_delta: true,
            input_media: MediaCapabilities::NONE,
            context_media: inner.session_media(),
            speculative_requested,
            streaming: false,
        },
    );
    assert_eq!(plan.path(), TurnPath::Paged);
    let cfg = ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new_tokens),
        enable_mtp: Some(speculative_requested),
        reuse_cache: Some(true),
        report_performance: Some(true),
        reasoning_effort: Some("none".to_string()),
        cache_owner_id: Some(owner_id.to_string()),
        ..ChatConfig::default()
    };
    let params = mlx_core::engine::extract_chat_params(&cfg);
    let mut args = WholeTurnArgs {
        tokens,
        tokenizer: &tok,
        eos_id: 999,
        config: &cfg,
        params: &params,
        thinking: ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        },
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    let TurnOutput::Complete(result) = inner.run_paged_turn(&mut args)? else {
        panic!("sync text delta turn must return TurnOutput::Complete");
    };
    Ok((plan, *result))
}

fn ring_kv_bytes(
    ring: &mlx_core::models::qwen3_5::dflash2::DFlash2ContextCache,
) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for view in ring.window_views() {
        let Some((k, v)) = view else {
            out.push(Vec::new());
            continue;
        };
        let kf = k.astype(mlx_core::array::DType::Float32)?;
        let vf = v.astype(mlx_core::array::DType::Float32)?;
        kf.eval();
        vf.eval();
        let mut bytes = Vec::new();
        for x in kf.to_float32()?.iter().chain(vf.to_float32()?.iter()) {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        out.push(bytes);
    }
    Ok(out)
}

/// Finding 1 regression: an interleaved scheduled text subagent (owner B,
/// scheduled `seq != 0`) MUST NOT overwrite or clear barrier seq 0's live image
/// session (owner A). A subsequent same-owner `SessionContinue` on owner A
/// routed through `HybridSchedulerState` must succeed (NOT fail with
/// `"requires an initialized session"`), preserve image lineage, and reuse the
/// cached prefix without re-running ViT.
#[test]
fn scheduler_preserves_barrier_image_session_across_scheduled_text_subagent() -> Result<()> {
    const TEST: &str = "scheduler_preserves_barrier_image_session_across_scheduled_text_subagent";
    const SEED: u64 = 0x5A13_9011;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    let _vit_guard = VISION_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let image_a = encode_solid_png(64, 64, [25, 110, 215]);
    let mut inner = tiny_vlm_dflash2_inner(SEED);
    inner.tokenizer = Some(vlm_session_test_tokenizer());
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.enable_continuous_batching();

    // 1. Image SessionStart on owner A (barrier seq 0).
    //    Prompt is 16 expanded tokens: t1 + 8 text + 4 image [9..13) + <|im_end|> + t2 t3,
    //    so all image tokens sit strictly inside block 0 (< 16).
    let user_img_msg = ChatMessage {
        role: "user".to_string(),
        content: "t4 t5 t6 t7 t8 t9 t10 t11".to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: Some(vec![napi::bindgen_prelude::Uint8Array::with_data_copied(
            &image_a,
        )]),
        audio: None,
    };
    let (start_tx, mut start_rx) = tokio::sync::oneshot::channel();
    drive_one_chat_cmd(
        &mut state,
        ChatCmd::SessionStart {
            messages: vec![user_img_msg],
            config: ChatConfig {
                temperature: Some(0.0),
                max_new_tokens: Some(10),
                enable_mtp: Some(true),
                reuse_cache: Some(true),
                reasoning_effort: Some("none".to_string()),
                cache_owner_id: Some("owner-a".to_string()),
                ..ChatConfig::default()
            },
            reply: start_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
    );
    let turn1 = start_rx
        .try_recv()
        .expect("owner A start reply delivered")?;
    assert_eq!(
        state.scheduler_stats().admitted,
        0,
        "image start runs on barrier"
    );
    let owner_a_image_key = state
        .inner
        .cached_image_key
        .expect("owner A must retain cached_image_key");
    let owner_a_rope_delta = state
        .inner
        .cached_rope_deltas
        .expect("owner A must retain cached_rope_deltas");
    assert!(owner_a_rope_delta < 0);
    let owner_a_positions = state.inner.cached_paged_image_token_positions.clone();
    assert!(!owner_a_positions.is_empty());
    let owner_a_history_len = state.inner.cached_token_history.len();
    assert!(
        owner_a_history_len >= 16,
        "owner A Turn 1 must populate >= 1 full block, got {owner_a_history_len}"
    );
    assert!(state.inner.caches.is_some());

    // 2. Scheduled text subagent turn on owner B (scheduled seq != 0).
    let (sub_tx, mut sub_rx) = tokio::sync::oneshot::channel();
    drive_one_chat_cmd(
        &mut state,
        ChatCmd::SessionStart {
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "t4 t5 t6 t7".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }],
            config: ChatConfig {
                temperature: Some(0.0),
                max_new_tokens: Some(4),
                enable_mtp: Some(false),
                reuse_cache: Some(true),
                reasoning_effort: Some("none".to_string()),
                cache_owner_id: Some("owner-b-subagent".to_string()),
                ..ChatConfig::default()
            },
            reply: sub_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
    );
    let sub_res = sub_rx.try_recv().expect("subagent reply delivered")?;
    assert!(!sub_res.raw_text.is_empty());
    assert_eq!(
        state.scheduler_stats().admitted,
        1,
        "owner B must be admitted on the scheduled lane"
    );
    assert_eq!(
        state.scheduler_stats().completed,
        1,
        "owner B must complete on the scheduled lane"
    );
    assert!(
        state.inner.parked_barrier_session.is_some(),
        "scheduled subagent must park barrier seq 0's live session instead of overwriting it"
    );

    // 3. Same-owner SessionContinue on owner A through the scheduler: MUST
    //    succeed (NOT fail with `"requires an initialized session"`), preserve
    //    image lineage, skip ViT (even after clearing `vision_cache`), and
    //    reuse the cached prefix!
    {
        let mut cache = state.inner.vision_cache.lock().expect("vision cache lock");
        *cache = VisionCacheInner::new();
    }
    let vit_before = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);
    let (cont_tx, mut cont_rx) = tokio::sync::oneshot::channel();
    drive_one_chat_cmd(
        &mut state,
        ChatCmd::SessionContinue {
            messages: vec![
                ChatMessage {
                    role: "user".to_string(),
                    content: "t4 t5 t6 t7 t8 t9 t10 t11".to_string(),
                    tool_calls: None,
                    tool_call_id: None,
                    is_error: None,
                    reasoning_content: None,
                    thinking_enabled: None,
                    images: Some(vec![napi::bindgen_prelude::Uint8Array::with_data_copied(
                        &image_a,
                    )]),
                    audio: None,
                },
                ChatMessage {
                    role: "assistant".to_string(),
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
                    role: "user".to_string(),
                    content: "t6 t7 t8".to_string(),
                    tool_calls: None,
                    tool_call_id: None,
                    is_error: None,
                    reasoning_content: None,
                    thinking_enabled: None,
                    images: None,
                    audio: None,
                },
            ],
            config: ChatConfig {
                temperature: Some(0.0),
                max_new_tokens: Some(4),
                enable_mtp: Some(true),
                reuse_cache: Some(true),
                reasoning_effort: Some("none".to_string()),
                cache_owner_id: Some("owner-a".to_string()),
                ..ChatConfig::default()
            },
            reply: cont_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
    );
    let turn2 = cont_rx
        .try_recv()
        .expect("owner A continue reply delivered")
        .expect("owner A SessionContinue after scheduled text subagent must succeed");
    let vit_after = SUFFIX_VISION_ENCODE_CALLS.load(Ordering::Relaxed);
    assert_eq!(
        vit_after, vit_before,
        "text SessionContinue must not re-run ViT"
    );
    assert!(
        turn2.cached_tokens >= 16,
        "owner A SessionContinue must reuse cached image prefix, got cached_tokens={}",
        turn2.cached_tokens
    );
    assert_eq!(
        state.inner.cached_image_key,
        Some(owner_a_image_key),
        "owner A must preserve cached_image_key across continue"
    );
    assert_eq!(
        state.inner.cached_rope_deltas,
        Some(owner_a_rope_delta),
        "owner A must preserve cached_rope_deltas across continue"
    );
    assert_eq!(
        state.inner.cached_paged_image_token_positions, owner_a_positions,
        "owner A must preserve image token positions across continue"
    );
    Ok(())
}

/// Finding 2(a) regression: an `Ordinary` AR image anchor without a draft
/// window on a short continuation (`suffix < sliding_window`) requesting
/// DFlash2 MUST fall back to intact live AR (NOT fail with `"holds no window"`
/// and NOT cold-replay `<|image_pad|>` placeholders as plain text).
#[test]
fn dflash2_text_delta_falls_back_to_live_ar_on_windowless_ar_image_anchor() -> Result<()> {
    const TEST: &str = "dflash2_text_delta_falls_back_to_live_ar_on_windowless_ar_image_anchor";
    const SEED: u64 = 0x5A13_9012;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    let _vit_guard = VISION_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let image_a = encode_solid_png(64, 64, [40, 180, 90]);
    let mut turn1_tokens: Vec<u32> = vec![1, 2, 3, 4, IMAGE_TOKEN_ID as u32];
    turn1_tokens.extend((0..13).map(|i| (i * 3 + 5) % 13 + 1)); // 21 expanded tokens

    let mut inner = tiny_vlm_dflash2_inner(SEED);
    // 1. Turn 1: AR image turn (speculative_requested = false) generating 14
    //    tokens so `prompt (21) + reply (13)` = 34 tokens -> publishes an
    //    `Ordinary` AR turn-end anchor at depth 32 with `window: None`.
    let (plan1, turn1) = run_image_turn(
        &mut inner,
        &turn1_tokens,
        std::slice::from_ref(&image_a),
        "owner-ar-img",
        14,
        false,
        true,
    )?;
    assert_eq!(plan1.decoder, DecoderPlan::Autoregressive);
    assert_eq!(turn1.cached_tokens, 0);
    // Remove any entry that does have a draft window so the ONLY covering
    // image-keyed anchor in the store is the window-less AR `Ordinary` anchor.
    let with_window: Vec<_> = inner
        .dflash2_states
        .store
        .entries()
        .filter(|e| e.ram().is_some_and(|a| a.window.is_some()))
        .map(|e| e.id())
        .collect();
    for id in with_window {
        inner.dflash2_states.store.remove(id);
    }
    assert!(
        inner.dflash2_states.store.entries().any(|e| !e.checkpoint()
            && e.depth() == 32
            && e.ram().is_some_and(|a| a.window.is_none())),
        "expected a window-less Ordinary AR anchor at depth 32"
    );

    let turn1_history = inner.cached_token_history.clone();
    let turn1_key = inner.cached_image_key.expect("image key");
    let turn1_delta = inner.cached_rope_deltas.expect("rope delta");

    // 2. Short text delta continuation (`delta_tokens.len() - 32 < sliding_window`)
    //    with DFlash2 requested -> must fall back to intact live AR, keeping all
    //    `turn1_history.len()` live tokens cached and preserving image lineage.
    let mut delta_tokens = turn1_history.clone();
    delta_tokens.extend([7, 8]);
    let sliding_window = inner
        .dflash2
        .as_ref()
        .expect("dflash2")
        .config
        .sliding_window;
    assert!(
        delta_tokens.len() - 32 < sliding_window,
        "precondition: suffix {} past anchor 32 must be < sliding_window {} to require draft window",
        delta_tokens.len() - 32,
        sliding_window,
    );
    let (plan2, turn2) = run_text_delta_turn(&mut inner, &delta_tokens, "owner-ar-img", 6, true)?;
    assert_eq!(
        plan2.decoder,
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        "turn plan enters paged_dflash2_turn before falling back to live AR"
    );
    assert_eq!(
        turn2.cached_tokens as usize,
        turn1_history.len(),
        "must fall back to intact live AR session at full history len {}, got {}",
        turn1_history.len(),
        turn2.cached_tokens
    );
    assert_eq!(
        turn2
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0),
        0,
        "fallback must run autoregressive decode (0 MTP/DFlash2 cycles)"
    );
    assert_eq!(inner.cached_image_key, Some(turn1_key));
    assert_eq!(inner.cached_rope_deltas, Some(turn1_delta));

    // 3. Greedy parity against a fresh cold AR image turn on the exact same
    //    unexpanded prompt + reply + suffix tokens proves `<|image_pad|>` was
    //    NOT replayed as plain text.
    let mut cold = tiny_vlm_dflash2_inner(SEED);
    let mut cold_unexpanded = turn1_tokens.clone();
    // turn1_history has 4 expanded `<|image_pad|>` tokens starting at index 4
    // (replacing the 1 placeholder in turn1_tokens), so tokens after index 21
    // are the exact kept reply tokens + [7, 8, 9, 10].
    cold_unexpanded.extend_from_slice(&delta_tokens[21..]);
    let (_, cold_ar) = run_image_turn(
        &mut cold,
        &cold_unexpanded,
        &[image_a],
        "cold-check",
        6,
        false,
        false,
    )?;
    assert_eq!(
        turn2.raw_text, cold_ar.raw_text,
        "live AR fallback must match cold image AR (not text-only placeholder replay)"
    );
    Ok(())
}

/// Finding 2(b) regression: when `claim_restore` refuses memory during a
/// DFlash2 text delta continuation of an image session:
/// (i) with live seq 0 intact, it MUST fall back to intact live AR (never
///     releasing seq 0 or cold-replaying `<|image_pad|>` as plain text);
/// (ii) with live seq 0 unavailable, it MUST return an `Err` refusing
///     placeholder-only cold replay (never silently embedding `<|image_pad|>`
///     as plain text).
#[test]
fn dflash2_text_delta_claim_refusal_never_replays_image_placeholders_as_text() -> Result<()> {
    const TEST: &str = "dflash2_text_delta_claim_refusal_never_replays_image_placeholders_as_text";
    const SEED: u64 = 0x5A13_9013;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    let _vit_guard = VISION_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    use mlx_core::models::qwen3_5::dflash2_turn::{STATE_CLAIM_SCRIPT, ScriptedClaim};

    struct ClearScript;
    impl Drop for ClearScript {
        fn drop(&mut self) {
            STATE_CLAIM_SCRIPT.with(|s| s.borrow_mut().clear());
        }
    }
    let _clear = ClearScript;

    let image_a = encode_solid_png(64, 64, [210, 60, 140]);
    let mut turn1_tokens: Vec<u32> = vec![1, 2, 3, 4, IMAGE_TOKEN_ID as u32];
    turn1_tokens.extend((0..13).map(|i| (i * 3 + 5) % 13 + 1));

    // Part (i): live seq 0 intact + scripted restore claim refusal -> live AR fallback!
    let mut inner = tiny_vlm_dflash2_inner(SEED);
    let (_, turn1) = run_image_turn(
        &mut inner,
        &turn1_tokens,
        std::slice::from_ref(&image_a),
        "owner-claim-live",
        18,
        true,
        true,
    )?;
    assert_eq!(turn1.cached_tokens, 0);
    let turn1_history = inner.cached_token_history.clone();
    let turn1_key = inner.cached_image_key.expect("image key");
    let turn1_delta = inner.cached_rope_deltas.expect("rope delta");

    let mut delta_tokens = turn1_history.clone();
    delta_tokens.extend([6, 7, 8, 9]);

    STATE_CLAIM_SCRIPT.with(|s| {
        s.borrow_mut().clear();
        s.borrow_mut().push_back(ScriptedClaim::Refuse);
    });
    let (_, turn2) = run_text_delta_turn(&mut inner, &delta_tokens, "owner-claim-live", 6, true)?;
    STATE_CLAIM_SCRIPT.with(|s| s.borrow_mut().clear());

    assert_eq!(
        turn2.cached_tokens as usize,
        turn1_history.len(),
        "claim refusal with intact live seq 0 must fall back to live AR at full history len"
    );
    assert_eq!(inner.cached_image_key, Some(turn1_key));
    assert_eq!(inner.cached_rope_deltas, Some(turn1_delta));

    let mut cold = tiny_vlm_dflash2_inner(SEED);
    let mut cold_unexpanded = turn1_tokens.clone();
    cold_unexpanded.extend_from_slice(&delta_tokens[21..]);
    let (_, cold_ar) = run_image_turn(
        &mut cold,
        &cold_unexpanded,
        std::slice::from_ref(&image_a),
        "cold-claim-check",
        6,
        false,
        false,
    )?;
    assert_eq!(
        turn2.raw_text, cold_ar.raw_text,
        "live AR fallback after claim refusal must match cold image AR exactly"
    );

    // Part (ii): live seq 0 unavailable + scripted restore claim refusal -> MUST Err!
    let mut dead_live = tiny_vlm_dflash2_inner(SEED);
    let _ = run_image_turn(
        &mut dead_live,
        &turn1_tokens,
        &[image_a],
        "owner-claim-dead",
        18,
        true,
        true,
    )?;
    let dead_history = dead_live.cached_token_history.clone();
    if let Some(adapter) = dead_live.paged_adapter.as_mut() {
        adapter
            .release_request_for(0)
            .expect("release live seq 0 to simulate unavailable live session");
    }
    let mut dead_delta = dead_history;
    dead_delta.extend([6, 7, 8, 9]);

    STATE_CLAIM_SCRIPT.with(|s| {
        s.borrow_mut().clear();
        s.borrow_mut().push_back(ScriptedClaim::Refuse);
    });
    let err = run_text_delta_turn(&mut dead_live, &dead_delta, "owner-claim-dead", 6, true)
        .expect_err("claim refusal without live seq 0 must refuse placeholder-only cold replay");
    STATE_CLAIM_SCRIPT.with(|s| s.borrow_mut().clear());
    assert!(
        err.reason.contains("image placeholders"),
        "expected explicit refusal of image-placeholder replay, got: {}",
        err.reason
    );
    Ok(())
}

/// Finding 3 regression: alternating two distinct images A and B whose cached
/// prefixes have the EXACT same length N=32 must NOT let Image B grab Image A's
/// live draft ring via `take_live_dflash2_ring_at(32)` — Image B must rebuild
/// its draft ring from Image B's restored `DraftContextWindow`.
#[test]
fn alternating_images_at_same_depth_do_not_reuse_other_image_draft_ring() -> Result<()> {
    const TEST: &str = "alternating_images_at_same_depth_do_not_reuse_other_image_draft_ring";
    const SEED: u64 = 0x5A13_9014;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    let _vit_guard = VISION_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let image_a = encode_solid_png(64, 64, [10, 30, 240]);
    let image_b = encode_solid_png(64, 64, [245, 220, 15]);

    // 29 unexpanded tokens (1 image placeholder -> 4 expanded tokens) = 32
    // expanded tokens (exact 2 full blocks of 16!). With `max_new_tokens = 1`
    // (drop-last), Turn 1 ends at EXACT depth N = 32 with both a live draft
    // ring at logical_len == 32 AND a parked Ordinary state at depth 32!
    let mut base_tokens: Vec<u32> = vec![1, 2, 3, 4, IMAGE_TOKEN_ID as u32];
    base_tokens.extend((0..24).map(|i| (i * 5 + 2) % 13 + 1));

    let mut follow_tokens = base_tokens.clone();
    follow_tokens.extend([8, 9, 10]);

    // Reference: clean Image B restore at depth 32 (Image A never ran on this
    // model), capturing Image B's exact restored draft ring K/V bytes.
    let mut ref_b = tiny_vlm_dflash2_inner(SEED);
    let (_, ref_b1) = run_image_turn(
        &mut ref_b,
        &base_tokens,
        std::slice::from_ref(&image_b),
        "ref-b-1",
        1,
        true,
        true,
    )?;
    assert_eq!(ref_b1.cached_tokens, 0);
    // Drop live seq 0 so ref_b2 takes the parked-restore path from Image B's
    // stored Ordinary state at depth 32 (same path Turn 3 takes below).
    ref_b.caches = None;
    ref_b.cached_image_key = None;
    ref_b.cached_token_history.clear();
    ref_b.dflash2_context = None;
    if let Some(adapter) = ref_b.paged_adapter.as_mut() {
        let _ = adapter.release_request_for(0);
    }
    let (_, ref_b2) = run_image_turn(
        &mut ref_b,
        &follow_tokens,
        std::slice::from_ref(&image_b),
        "ref-b-2",
        1,
        true,
        true,
    )?;
    assert_eq!(ref_b2.cached_tokens, 32);
    let expected_b_ring = ring_kv_bytes(
        ref_b
            .dflash2_context
            .as_ref()
            .expect("ref Image B must leave draft ring"),
    )?;

    // Main test:
    // 1. Image B runs -> parks Ordinary state with draft window at depth 32.
    let mut inner = tiny_vlm_dflash2_inner(SEED);
    let (_, b1) = run_image_turn(
        &mut inner,
        &base_tokens,
        std::slice::from_ref(&image_b),
        "owner-b-1",
        1,
        true,
        true,
    )?;
    assert_eq!(b1.cached_tokens, 0);
    assert_eq!(inner.cached_token_history.len(), 32);

    // 2. Image A runs on the EXACT same token IDs & depth 32 -> leaves
    //    `inner.dflash2_context` holding Image A's live draft ring at
    //    `logical_len() == 32`!
    let (_, a1) = run_image_turn(
        &mut inner,
        &base_tokens,
        std::slice::from_ref(&image_a),
        "owner-a-1",
        1,
        true,
        true,
    )?;
    assert_eq!(a1.cached_tokens, 0);
    let live_a_ring = inner
        .dflash2_context
        .as_ref()
        .expect("Image A must leave live draft ring");
    assert_eq!(
        live_a_ring.logical_len(),
        32,
        "precondition: Image A leaves live draft ring at exact depth 32"
    );
    let image_a_ring_bytes = ring_kv_bytes(live_a_ring)?;
    // Sanity check: Image A's ring and Image B's ring must actually differ!
    assert_ne!(
        image_a_ring_bytes, expected_b_ring,
        "distinct images A and B must produce distinct draft ring K/V tensors"
    );

    // 3. Image B returns with a 3-token suffix -> restores Image B's parked
    //    state at depth 32 (same depth as Image A's leftover live ring!).
    //    MUST NOT reuse Image A's live ring; MUST match `expected_b_ring`!
    let (_, b2) = run_image_turn(
        &mut inner,
        &follow_tokens,
        &[image_b],
        "owner-b-2",
        1,
        true,
        true,
    )?;
    assert_eq!(
        b2.cached_tokens, 32,
        "Image B must hit its parked state at depth 32"
    );
    let actual_b_ring = ring_kv_bytes(
        inner
            .dflash2_context
            .as_ref()
            .expect("Image B turn 2 must leave draft ring"),
    )?;
    assert_eq!(
        actual_b_ring, expected_b_ring,
        "Image B restored at depth 32 must match clean Image B restored draft ring bit-for-bit (must NOT reuse Image A's live ring)"
    );
    assert_ne!(
        actual_b_ring, image_a_ring_bytes,
        "Image B must NOT carry Image A's draft ring K/V"
    );
    Ok(())
}

/// Finding 4 regression: on a BF16 model with M-RoPE enabled (`mrope_section`
/// non-empty), skipping vision on a cached image prefix (`merge = None` with
/// lightweight `suffix_position_ids` from `ImageRopePlan`) MUST execute the
/// exact same M-RoPE rotary arithmetic as a cold turn (`merge = Some(...)`),
/// producing bit-for-bit identical BF16 suffix KV keys and logits.
#[test]
fn bf16_mrope_cached_vision_suffix_matches_cold_keys_and_logits() -> Result<()> {
    const TEST: &str = "bf16_mrope_cached_vision_suffix_matches_cold_keys_and_logits";
    const SEED: u64 = 0x5A13_9015;
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(TEST) {
        return Ok(());
    }
    use crate::prefill_tail_tests as tail;
    use mlx_core::array::DType;
    use mlx_core::models::qwen3_5::decoder_layer::compute_layer_kinds;
    use mlx_core::models::qwen3_5::paged_forward::{PrefillParts, run_paged_vlm_prefill_suffix};
    use mlx_core::stream::{Stream, StreamContext};

    let build_bf16_mrope_inner = || -> Result<Qwen35Inner> {
        let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner_with_config(
            SEED,
            |cfg| {
                cfg.head_dim = 256;
                cfg.hidden_size = 256;
                cfg.kv_format = Some("bf16".to_string());
                cfg.linear_key_head_dim = 128;
                cfg.linear_value_head_dim = 128;
                cfg.linear_num_key_heads = 2;
                cfg.linear_num_value_heads = 2;
                cfg.num_layers = 4; // layers 0..2 GDN, layer 3 FullAttentionPaged
            },
        );
        // head_dim=256, partial_rotary_factor=0.25 -> rope_dims=64 -> sum([11,11,10])*2 = 64.
        inner.init_mrope_layers(
            vec![11, 11, 10],
            inner.config.rope_theta,
            inner.config.max_position_embeddings,
        )?;
        Ok(inner)
    };

    // 24 expanded tokens: [0..4) text, [4..8) 4-token image (grid [1,4,4], sms=2,
    // rope_deltas = -2), [8..16) text completing block 0 (16 tokens), [16..24)
    // uncached text suffix in block 1 (8 tokens).
    let mut tokens: Vec<u32> = vec![1, 2, 3, 4];
    tokens.extend(std::iter::repeat_n(IMAGE_TOKEN_ID as u32, 4));
    tokens.extend([5, 6, 7, 8, 9, 10, 11, 12]); // end of block 0 (16 tokens)
    tokens.extend([3, 5, 7, 9, 11, 13, 2, 4]); // block 1 text suffix (8 tokens)
    assert_eq!(tokens.len(), 24);

    let grids = vec![[1, 4, 4]];
    let rope_plan = plan_rope_index_from_grids(&tokens, &grids, 2, IMAGE_TOKEN_ID)?;
    assert_eq!(rope_plan.rope_deltas, -2);
    assert!(!rope_plan.suffix_has_image(16));

    // Deterministic synthetic BF16 vision features for the 4 image tokens at [4..8).
    unsafe { mlx_sys::mlx_seed(SEED ^ 0xBEEF) };
    let img_feats = MxArray::random_normal(&[4, 256], 0.0, 0.25, Some(DType::BFloat16))?;
    img_feats.eval();

    let _ctx = StreamContext::new(Stream::generation());

    // 1. Cold run (`merge = Some(...)`, full prompt [0..24) split at block 0
    //    boundary 16 by `gdn_checkpoint_target(24, 0, 16)` -> chunk 0 = [0..16),
    //    chunk 1 = [16..24)).
    let mut cold = build_bf16_mrope_inner()?;
    tail::begin_request(&mut cold, &tokens)?;
    let kinds = compute_layer_kinds(cold.config.num_layers as usize, |i| {
        cold.config.is_linear_layer(i)
    });
    let safe_ids: Vec<u32> = tokens
        .iter()
        .map(|&t| if t == IMAGE_TOKEN_ID as u32 { 0 } else { t })
        .collect();
    let base_embeds = cold
        .embedding
        .forward(&MxArray::from_uint32(&safe_ids, &[1, 24])?)?;
    let merged_embeds = mlx_core::vision::qwen::prompt::merge_input_ids_with_image_features(
        IMAGE_TOKEN_ID,
        &img_feats,
        &base_embeds,
        &MxArray::from_uint32(&tokens, &[1, 24])?,
    )?;
    let full_pos = rope_plan.build_suffix_position_ids(0)?;
    let full_merge = mlx_core::engine::vision::VisionMerge {
        inputs_embeds: merged_embeds.clone(),
        position_ids: full_pos,
        rope_deltas: rope_plan.rope_deltas,
    };
    let cold_embed = cold.embedding.clone();
    let (cold_logits, cold_cps) = {
        let caches = cold.caches.as_mut().expect("caches");
        let adapter = cold.paged_adapter.as_mut().expect("adapter");
        let mut target = PrefillParts {
            layers: &mut cold.layers,
            caches,
            final_norm: &cold.final_norm,
            lm_head: &cold.lm_head,
            adapter,
        };
        run_paged_vlm_prefill_suffix(
            &tokens,
            Some(&full_merge),
            None,
            rope_plan.rope_deltas as i32,
            0,
            false,
            &cold_embed,
            &mut target,
            &kinds,
            None,
            None,
        )?
    };
    let cold_logits_bits = tail::bits(&cold_logits)?;
    let cold_pool = tail::request_pool_bytes(&mut cold)?;
    assert_eq!(cold_pool.len(), 2, "24 tokens occupy 2 blocks of 16");
    let cp16 = cold_cps
        .into_iter()
        .find(|cp| cp.prefix_len == 16)
        .expect("cold VLM prefill must emit GDN checkpoint at block boundary 16");

    // 2. Cached-vision run on the same model after registering block 0 [0..16)
    //    in the prefix cache: `merge = None` (ZERO vision / `inputs_embeds`
    //    merge!) + lightweight `suffix_position_ids` for [16..24).
    let image_positions: Vec<(u32, u64)> = (4u32..8u32).map(|pos| (pos, 0x1234_5678)).collect();
    let extra_keys = engine::build_paged_extra_keys(24, 16, &image_positions);
    {
        let adapter = cold.paged_adapter.as_mut().expect("adapter");
        adapter
            .register_full_blocks_for_reuse_per_block(&extra_keys, 0)
            .expect("register block 0");
        adapter.release_request().expect("release cold request");
        let plan = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                0,
                &tokens,
                24,
                false,
                &extra_keys,
                0,
                false,
                16,
            )
            .expect("prepare cached turn");
        assert_eq!(plan.cached_prefix_len, 16);
    }
    cold.caches = Some(
        clone_dense_linear_layer_caches(&cold.config, &cp16.caches)
            .expect("clone materialized GDN checkpoint at 16"),
    );

    let suffix_pos = rope_plan.build_suffix_position_ids(16)?;
    let (cached_logits, _) = {
        let caches = cold.caches.as_mut().expect("caches");
        let adapter = cold.paged_adapter.as_mut().expect("adapter");
        let mut target = PrefillParts {
            layers: &mut cold.layers,
            caches,
            final_norm: &cold.final_norm,
            lm_head: &cold.lm_head,
            adapter,
        };
        run_paged_vlm_prefill_suffix(
            &tokens,
            None,
            Some(&suffix_pos),
            rope_plan.rope_deltas as i32,
            16,
            true,
            &cold_embed,
            &mut target,
            &kinds,
            None,
            None,
        )?
    };
    let cached_logits_bits = tail::bits(&cached_logits)?;
    let cached_pool = tail::request_pool_bytes(&mut cold)?;
    assert_eq!(cached_pool.len(), 2);

    // Exact bit-for-bit BF16 parity on BOTH suffix KV block keys/values AND
    // final logits!
    assert_eq!(
        cached_pool[1], cold_pool[1],
        "cached-vision BF16 suffix KV keys/values with explicit M-RoPE positions must match cold M-RoPE bit-for-bit"
    );
    assert_eq!(
        cached_logits_bits, cold_logits_bits,
        "cached-vision BF16 suffix logits with explicit M-RoPE positions must match cold M-RoPE bit-for-bit"
    );
    Ok(())
}
