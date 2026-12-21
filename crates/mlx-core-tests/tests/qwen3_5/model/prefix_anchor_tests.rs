//! End-to-end tests for Step 3: multi-head structural prefix breakpoints (`BP1` / `BP2`)
//! wired into `Qwen3.5` dense & MoE (DFlash2 + AR-only, exclusive + scheduled lanes,
//! parked SSD restore, cold fallback, and lifecycle cleanup).

use std::sync::Arc;

use super::*;
use crate::dflash2_decode::tests::{metal_is_default_device, tiny_dflash_inner_with_config};
use crate::dflash2_state::disk::tests::{
    TestTier, attach_tier, corrupt_state_object, drained, persistent_test_tier, state_key_at,
    window,
};
use crate::model::dflash2_park_tests::{install_pool, passing_probe};
use mlx_core::engine::backend::{ChatBackend, PagedPrefix, ResetScope, TurnOutput, WholeTurnArgs};
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefixAdmission};
use mlx_core::engine::plan::{
    DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
};
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::models::qwen3_5::dflash2_state::disk::{adopt_all, close_cache, poll_offload};
use mlx_core::models::qwen3_5::dflash2_state::plan::STATE_WINDOW_OVERRIDE;
use mlx_core::models::qwen3_5::dflash2_state::store::{EntryId, Lineage};
use mlx_core::models::qwen3_5::dflash2_state::write_behind::DELAY_SECONDS;
use mlx_core::models::qwen3_5::paged_forward::PREFILL_CHUNK_ROWS_OVERRIDE;
use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

const QWEN38_TEMPLATE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../mlx-core/src/tokenizer/fixtures/qwen3.8-27b/chat_template.jinja"
));

struct SmallPlanGuard;

impl SmallPlanGuard {
    fn new() -> Self {
        STATE_WINDOW_OVERRIDE.with(|w| w.set(Some(32)));
        PREFILL_CHUNK_ROWS_OVERRIDE.with(|r| r.set(Some(16)));
        Self
    }
}

impl Drop for SmallPlanGuard {
    fn drop(&mut self) {
        STATE_WINDOW_OVERRIDE.with(|w| w.set(None));
        PREFILL_CHUNK_ROWS_OVERRIDE.with(|r| r.set(None));
        AWAIT_READERS.with(|a| a.set(false));
    }
}

/// Word-level `t0`..`t15` tokenizer whose template appends `t2 t3` as its
/// generation suffix so `prompt_replay_boundary` places `prompt_replay` at the
/// last whole block of the prompt body.
fn tiny_tokenizer() -> Arc<Qwen3Tokenizer> {
    let vocab = (0..16)
        .map(|i| format!("\"t{i}\": {i}"))
        .collect::<Vec<_>>()
        .join(", ");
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
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .unwrap_or_else(|error| panic!("fixture tokenizer: {error}"));
    Arc::new(
        Qwen3Tokenizer::from_tokenizer(
            tokenizer,
            Some(
                "{% for message in messages %}t1 {% endfor %}{% if add_generation_prompt %}t2 \
                 t3{% endif %}"
                    .to_string(),
            ),
        )
        .expect("tokenizer"),
    )
}

fn greedy_config() -> ChatConfig {
    ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(2),
        reasoning_effort: Some("none".to_string()),
        ..ChatConfig::default()
    }
}

/// Build a deterministic token slice of `len` body tokens in `1..=13` with
/// `salt` affecting tokens at/after `diverge_at`.
fn segmented_prompt(
    bp1_len: usize,
    bp2_len: usize,
    body_len: usize,
    folder_seed: u32,
    query_seed: u32,
) -> Vec<u32> {
    assert!(bp1_len <= bp2_len && bp2_len <= body_len);
    let mut tokens = Vec::with_capacity(body_len + 2);
    for i in 0..bp1_len {
        tokens.push(((i as u32 * 5 + 3) % 13) + 1);
    }
    for i in bp1_len..bp2_len {
        tokens.push((((i as u32 * 7).wrapping_add(folder_seed)) % 13) + 1);
    }
    for i in bp2_len..body_len {
        tokens.push((((i as u32 * 11).wrapping_add(query_seed)) % 13) + 1);
    }
    tokens.extend([2, 3]);
    tokens
}

fn dflash2_fixture(seed: u64, test: &str, tier: &TestTier) -> Option<Qwen35Inner> {
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(test) {
        return None;
    }
    let mut inner = tiny_dflash_inner_with_config(seed, |cfg| {
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.max_position_embeddings = 1024;
    });
    // Use `sliding_window = 32` so `checkpoint_interval(32, 16) = 64` puts
    // rolling checkpoints at 64, 128, 192 while keeping prompts short and fast.
    inner.dflash2.as_mut().expect("draft").config.sliding_window = 32;
    install_pool(&mut inner, 64, 64, passing_probe()).expect("pool");
    assert_eq!(inner.paged_adapter.as_ref().expect("pool").block_size(), 16);
    let win = window(&inner);
    attach_tier(
        &mut inner.dflash2_states,
        &inner.config,
        inner.paged_adapter.as_ref().expect("pool"),
        tier,
        win.nbytes(),
        win.slots(),
    );
    inner
        .paged_adapter
        .as_mut()
        .expect("pool")
        .set_cold_tier(mlx_core::models::qwen3_5::dflash2_state::disk::state_context(&tier.tier));
    Some(inner)
}

fn ar_dense_fixture(seed: u64, test: &str, tier: &TestTier) -> Option<Qwen35Inner> {
    if !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(test) {
        return None;
    }
    let mut inner = tiny_dflash_inner_with_config(seed, |cfg| {
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.max_position_embeddings = 1024;
    });
    inner.dflash2 = None;
    install_pool(&mut inner, 64, 64, passing_probe()).expect("pool");
    assert_eq!(inner.paged_adapter.as_ref().expect("pool").block_size(), 16);
    attach_tier(
        &mut inner.dflash2_states,
        &inner.config,
        inner.paged_adapter.as_ref().expect("pool"),
        tier,
        0,
        0,
    );
    inner
        .paged_adapter
        .as_mut()
        .expect("pool")
        .set_cold_tier(mlx_core::models::qwen3_5::dflash2_state::disk::state_context(&tier.tier));
    Some(inner)
}

fn ar_moe_fixture(seed: u64, test: &str, tier: &TestTier) -> Option<Qwen35Inner> {
    if !metal_is_default_device() {
        return None;
    }
    unsafe { mlx_sys::mlx_seed(seed) };
    let inner = super::moe_paged_tests::plain_moe_on(tier, test)?;
    assert_eq!(inner.paged_adapter.as_ref().expect("pool").block_size(), 16);
    Some(inner)
}

fn run_whole_turn_with_breakpoints(
    inner: &mut Qwen35Inner,
    tokens: &[u32],
    breakpoints: &[u32],
    decoder: DecoderPlan,
) -> Result<ChatResult> {
    let tokenizer = tiny_tokenizer();
    let config = greedy_config();
    let params = ChatBackend::resolve_params(inner, &config);
    let thinking = ChatBackend::thinking_setup(inner, &config);
    ChatBackend::set_pending_prefix_breakpoints(inner, tokens.len() as u32, breakpoints);
    let mut args = WholeTurnArgs {
        tokens,
        tokenizer: &tokenizer,
        eos_id: u32::MAX,
        config: &config,
        params: &params,
        thinking,
        plan: TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder,
        },
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    match ChatBackend::run_paged_turn(inner, &mut args)? {
        TurnOutput::Complete(result) => Ok(*result),
        TurnOutput::Streamed => Err(Error::from_reason("unexpected streamed turn")),
    }
}

fn drain_write_behind(inner: &mut Qwen35Inner, tier: &TestTier) {
    let run_now = mlx_core::engine::governor::governor().now() + DELAY_SECONDS + 10.0;
    for _ in 0..64 {
        let _ =
            mlx_core::models::qwen3_5::dflash2_state::write_behind::run(inner, run_now, 0, false);
        drained(tier);
        let _ = poll_offload(inner);
        if inner
            .dflash2_states
            .disk
            .as_ref()
            .expect("disk")
            .write_behind
            .snapshot()
            .waiting
            == 0
        {
            break;
        }
    }
}

fn entry_id_for(inner: &Qwen35Inner, prefix: &[u32]) -> Option<EntryId> {
    inner
        .dflash2_states
        .store
        .locate(Lineage::text(prefix, 0))
        .1
}

#[test]
fn render_prompt_with_breakpoints_dense_and_moe_extracts_bp1_and_bp2() -> Result<()> {
    use tokenizers::{
        AddedToken, normalizers::unicode::NFC, pre_tokenizers::byte_level::ByteLevel,
    };

    let vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let model: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        })
        .to_string(),
    )
    .expect("bpe model");
    let mut tok = tokenizers::Tokenizer::new(model);
    tok.with_normalizer(Some(NFC)).expect("nfc");
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    tok.with_post_processor(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_special_tokens([
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<|endoftext|>", true),
        AddedToken::from("<think>", true),
        AddedToken::from("</think>", true),
    ])
    .expect("specials");
    let qwen_tok = Qwen3Tokenizer::from_tokenizer(tok, Some(QWEN38_TEMPLATE.to_string()))?;

    let msg = |role: &str, content: &str| ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    };
    let messages = vec![
        msg("system", &format!("System preamble {}", "S".repeat(2200))),
        msg(
            "user",
            &format!("<user_info>{}</user_info>", "U".repeat(2200)),
        ),
        msg("user", "<user_query>Fix clippy</user_query>"),
    ];
    let cfg = ChatConfig::default();
    let expected_ids = qwen_tok.apply_chat_template_with_config(&messages, true, &cfg, false)?;

    // Both Dense and MoE `Qwen35Inner` share `ChatBackend::render_prompt_with_breakpoints`.
    let dense = tiny_dflash_inner_with_config(0x5B00_0001, |_| {});
    let (dense_ids, dense_bps) =
        ChatBackend::render_prompt_with_breakpoints(&dense, &qwen_tok, &messages, &cfg, false)?;
    assert_eq!(dense_ids, expected_ids);
    assert_eq!(
        dense_bps.len(),
        2,
        "dense must extract [BP1, BP2]: {dense_bps:?}"
    );
    assert!(dense_bps[0] >= 2048);
    assert!(dense_bps[1] - dense_bps[0] >= 2048);
    assert!((dense_bps[1] as usize) < dense_ids.len());

    let moe = Qwen35Inner::new_moe(super::moe_paged_tests::tiny_moe_cfg())?;
    let (moe_ids, moe_bps) =
        ChatBackend::render_prompt_with_breakpoints(&moe, &qwen_tok, &messages, &cfg, false)?;
    assert_eq!(moe_ids, expected_ids);
    assert_eq!(moe_bps, dense_bps, "MoE must extract identical [BP1, BP2]");

    // `session::admit_paged_turn` calls `render_prompt_counted`; both Dense and MoE
    // must preserve the exact same tokens and [BP1, BP2] breakpoints alongside `parts`.
    let (dense_counted_ids, dense_counted_bps, dense_parts) =
        ChatBackend::render_prompt_counted(&dense, &qwen_tok, &messages, &cfg, false)?;
    assert_eq!(dense_counted_ids, expected_ids);
    assert_eq!(dense_counted_bps, dense_bps);
    assert_eq!(
        dense_parts.expect("dense prompt parts").rendered() as usize,
        dense_counted_ids.len()
    );
    let (moe_counted_ids, moe_counted_bps, moe_parts) =
        ChatBackend::render_prompt_counted(&moe, &qwen_tok, &messages, &cfg, false)?;
    assert_eq!(moe_counted_ids, expected_ids);
    assert_eq!(moe_counted_bps, dense_bps);
    assert_eq!(
        moe_parts.expect("moe prompt parts").rendered() as usize,
        moe_counted_ids.len()
    );
    Ok(())
}

#[test]
fn dflash2_turn1_explicit_breakpoints_publish_heads_retire_checkpoints_and_turn2_supersedes_replay()
-> Result<()> {
    let _plan = SmallPlanGuard::new();
    let tier = persistent_test_tier("qwen35-bp-turn1-turn2-dflash2", 1 << 30);
    let Some(mut inner) = dflash2_fixture(
        0x5B01_0001,
        "dflash2_turn1_explicit_breakpoints_publish_heads_retire_checkpoints_and_turn2_supersedes_replay",
        &tier,
    ) else {
        return Ok(());
    };

    // Prompt 1: body = 208 (prompt_replay = 208), BP1 raw = 85 -> 80 (just past rolling
    // checkpoint 64), BP2 raw = 199 -> 192 (16 tokens = 1 block < window=32 before 208,
    // and past rolling checkpoint 128).
    let turn1 = segmented_prompt(80, 192, 208, 100, 10);
    let raw_bps = [85u32, 199u32];

    let res1 = run_whole_turn_with_breakpoints(
        &mut inner,
        &turn1,
        &raw_bps,
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(res1.cached_tokens, 0);

    // End of turn must clear per-sequence breakpoints and turn head boundaries.
    assert!(
        inner.dflash2_states.seq_prefix_breakpoints(0).is_empty(),
        "seq_prefix_breakpoints must clear on turn end"
    );
    assert!(
        inner.dflash2_states.turn_head_boundaries(0).is_empty(),
        "turn_head_boundaries must clear on turn end"
    );

    // Rolling checkpoints at 64 and 128 must have been retired (not orphaned in RAM!)
    // when interior explicit heads 80 and 192 published.
    let remaining_checkpoints: Vec<usize> = inner
        .dflash2_states
        .store
        .entries()
        .filter(|e| e.checkpoint())
        .map(|e| e.depth())
        .collect();
    assert!(
        remaining_checkpoints.is_empty(),
        "interior explicit heads must retire rolling checkpoints instead of orphaning them: {remaining_checkpoints:?}"
    );
    assert!(
        inner.dflash2_states.counters.checkpoint_retirements >= 2,
        "expected rolling checkpoints 64 and 128 to retire, got {}",
        inner.dflash2_states.counters.checkpoint_retirements
    );

    let bp1_id = entry_id_for(&inner, &turn1[..80]).expect("BP1 state at 80");
    let bp2_id = entry_id_for(&inner, &turn1[..192]).expect("BP2 state at 192");
    let replay1_id = entry_id_for(&inner, &turn1[..208]).expect("prompt_replay state at 208");

    assert!(
        inner.dflash2_states.is_prompt_head(bp1_id),
        "BP1 (80) must be marked prompt_head"
    );
    assert!(
        inner.dflash2_states.is_prompt_head(bp2_id),
        "BP2 (192) must be marked prompt_head"
    );
    assert!(
        !inner.dflash2_states.is_prompt_head(replay1_id),
        "prompt_replay (208) must NOT be marked prompt_head when explicit breakpoints exist below it"
    );

    // Verify DraftTapSink snapshotted accurate coalesced DraftContextWindows at both 192 and 208.
    for (id, expected_end) in [(bp1_id, 80u32), (bp2_id, 192u32), (replay1_id, 208u32)] {
        let win = inner
            .dflash2_states
            .store
            .get(id)
            .and_then(|e| e.ram())
            .and_then(|a| a.window.as_ref())
            .expect("RAM draft window");
        assert_eq!(
            win.end(),
            expected_end,
            "draft context window must end exactly at {expected_end}"
        );
    }

    // Turn 2 extends Turn 1 past prompt_replay (body = 240 -> prompt_replay = 240)
    // with the same static structural breakpoints [85, 199].
    let mut turn2 = turn1[..208].to_vec();
    for i in 208..240 {
        turn2.push(((i as u32 * 9 + 5) % 13) + 1);
    }
    turn2.extend([2, 3]);

    let res2 = run_whole_turn_with_breakpoints(
        &mut inner,
        &turn2,
        &raw_bps,
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(
        res2.cached_tokens, 208,
        "Turn 2 must resume from Turn 1's prompt_replay"
    );
    let replay2_id = entry_id_for(&inner, &turn2[..240]).expect("Turn 2 prompt_replay at 240");
    assert!(
        !inner.dflash2_states.is_prompt_head(replay2_id),
        "Turn 2 prompt_replay must remain ordinary non-head"
    );
    assert!(inner.dflash2_states.store.superseded(bp1_id));
    assert!(inner.dflash2_states.store.superseded(bp2_id));
    assert!(inner.dflash2_states.store.superseded(replay1_id));
    assert!(!inner.dflash2_states.store.superseded(replay2_id));

    // Drain write_behind past DELAY_SECONDS:
    // - BP1 (80) and BP2 (192) MUST persist to SSD despite being superseded;
    // - Turn 1 prompt_replay (208) MUST settle as Unneeded (NOT written to SSD);
    // - Turn 2 newest tip (240) MUST persist to SSD.
    drain_write_behind(&mut inner, &tier);
    let snap = inner
        .dflash2_states
        .disk
        .as_ref()
        .expect("disk")
        .write_behind
        .snapshot();
    assert_eq!(snap.waiting, 0);
    assert_eq!(
        snap.durable, 3,
        "BP1 + BP2 + Turn 2 tip must persist: {snap:?}"
    );
    assert_eq!(
        snap.unneeded, 1,
        "Turn 1 prompt_replay must settle as Unneeded: {snap:?}"
    );

    for (label, id) in [("BP1", bp1_id), ("BP2", bp2_id), ("Turn 2 tip", replay2_id)] {
        assert!(
            inner
                .dflash2_states
                .store
                .get(id)
                .expect(label)
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "{label} must be durable on SSD"
        );
    }
    assert!(
        inner
            .dflash2_states
            .store
            .get(replay1_id)
            .expect("Turn 1 replay")
            .disk()
            .is_none(),
        "superseded Turn 1 prompt_replay must NOT be written to SSD"
    );
    Ok(())
}

#[test]
fn dflash2_restart_ssd_roundtrip_restores_bp2_for_new_query_and_bp1_plus_persists_new_bp2_for_new_folder()
-> Result<()> {
    let _plan = SmallPlanGuard::new();
    const TAG: &str = "qwen35-bp-ssd-roundtrip-dflash2";
    let tier = persistent_test_tier(TAG, 1 << 30);
    let Some(mut first) = dflash2_fixture(
        0x5B02_0001,
        "dflash2_restart_ssd_roundtrip_restores_bp2_for_new_query_and_bp1_plus_persists_new_bp2_for_new_folder",
        &tier,
    ) else {
        return Ok(());
    };

    // Turn 1 (Repo A, Query A): BP1=80, BP2=192, prompt_replay=208.
    let prompt_repo_a_q1 = segmented_prompt(80, 192, 208, 100, 10);
    let res1 = run_whole_turn_with_breakpoints(
        &mut first,
        &prompt_repo_a_q1,
        &[85, 199],
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(res1.cached_tokens, 0);
    assert!(close_cache(
        &mut first,
        std::time::Instant::now() + std::time::Duration::from_secs(30)
    ));
    drop(first);

    // Restart 1: adopt BP1 (80), BP2 (192), and prompt_replay (208) from SSD.
    let tier = tier.reopen(TAG, 1 << 30);
    let Some(mut second) = dflash2_fixture(
        0x5B02_0001,
        "dflash2_restart_ssd_roundtrip_restores_bp2_for_new_query_and_bp1_plus_persists_new_bp2_for_new_folder",
        &tier,
    ) else {
        return Ok(());
    };
    let adopted = adopt_all(&mut second);
    assert!(
        adopted >= 2,
        "expected at least BP1 & BP2 adopted, got {adopted}"
    );

    // Session 2a: SAME prefix up to BP2 (192), DIFFERENT <user_query> (query_seed=99)!
    // Must restore BP2 (192) directly from SSD!
    let prompt_repo_a_q2 = segmented_prompt(80, 192, 208, 100, 99);
    assert_eq!(&prompt_repo_a_q1[..192], &prompt_repo_a_q2[..192]);
    assert_ne!(&prompt_repo_a_q1[192..208], &prompt_repo_a_q2[192..208]);

    let res2a = run_whole_turn_with_breakpoints(
        &mut second,
        &prompt_repo_a_q2,
        &[85, 199],
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(
        res2a.cached_tokens, 192,
        "Session 2a (same folder, new query) must restore BP2=192 from SSD"
    );
    let replay2a_id = entry_id_for(&second, &prompt_repo_a_q2[..208]).expect("2a replay");
    assert!(
        !second.dflash2_states.is_prompt_head(replay2a_id),
        "Session 2a prompt_replay must not be pinned as head"
    );

    // Session 2b: DIFFERENT folder (folder_seed=2 != 100 mod 13) diverging right after BP1=80,
    // with its own BP2_new = 208 (raw 215) and prompt_replay = 224!
    // Must restore BP1 (80) from SSD AND STILL persist BP2_new (208) as is_head=true
    // even though BP1 is already a prompt_head ancestor!
    let prompt_repo_b_q1 = segmented_prompt(80, 208, 224, 2, 20);
    assert_eq!(&prompt_repo_a_q1[..80], &prompt_repo_b_q1[..80]);
    assert_ne!(&prompt_repo_a_q1[80..192], &prompt_repo_b_q1[80..192]);

    let res2b = run_whole_turn_with_breakpoints(
        &mut second,
        &prompt_repo_b_q1,
        &[85, 215],
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(
        res2b.cached_tokens, 80,
        "Session 2b (different folder after BP1) must restore BP1=80 from SSD"
    );
    let bp2_b_id = entry_id_for(&second, &prompt_repo_b_q1[..208]).expect("BP2_new at 208");
    let replay2b_id = entry_id_for(&second, &prompt_repo_b_q1[..224]).expect("2b replay at 224");
    assert!(
        second.dflash2_states.is_prompt_head(bp2_b_id),
        "BP2_new (208) must be marked prompt_head even though BP1 (80) is already a prompt_head ancestor"
    );
    assert!(
        !second.dflash2_states.is_prompt_head(replay2b_id),
        "Session 2b prompt_replay must stay ordinary"
    );

    // Supersede Session 2b's prompt_replay before closing, then verify BP2_new still persists to SSD!
    let mut prompt_repo_b_t2 = prompt_repo_b_q1[..224].to_vec();
    for i in 224..240 {
        prompt_repo_b_t2.push(((i as u32 * 3 + 1) % 13) + 1);
    }
    prompt_repo_b_t2.extend([2, 3]);
    let res2b_t2 = run_whole_turn_with_breakpoints(
        &mut second,
        &prompt_repo_b_t2,
        &[85, 215],
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(res2b_t2.cached_tokens, 224);
    assert!(close_cache(
        &mut second,
        std::time::Instant::now() + std::time::Duration::from_secs(30)
    ));
    assert!(
        second
            .dflash2_states
            .store
            .get(bp2_b_id)
            .expect("BP2_new")
            .disk()
            .is_some_and(|c| c.landed && !c.chain_owed),
        "BP2_new must be durable on SSD even after Turn 2 superseded it"
    );
    drop(second);

    // Restart 2: Session 2c (Repo B, Query 2) must restore BP2_new (208) from SSD!
    let tier = tier.reopen(TAG, 1 << 30);
    let Some(mut third) = dflash2_fixture(
        0x5B02_0001,
        "dflash2_restart_ssd_roundtrip_restores_bp2_for_new_query_and_bp1_plus_persists_new_bp2_for_new_folder",
        &tier,
    ) else {
        return Ok(());
    };
    assert!(adopt_all(&mut third) >= 3);
    let prompt_repo_b_q2 = segmented_prompt(80, 208, 224, 2, 777);
    let res2c = run_whole_turn_with_breakpoints(
        &mut third,
        &prompt_repo_b_q2,
        &[85, 215],
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert_eq!(
        res2c.cached_tokens, 208,
        "Session 2c (Repo B, new query) must restore BP2_new=208 from SSD"
    );
    Ok(())
}

#[test]
fn ar_only_dense_and_moe_explicit_breakpoints_persist_and_restore_across_restart() -> Result<()> {
    let _plan = SmallPlanGuard::new();
    for (is_moe, tag, seed) in [
        (false, "qwen35-bp-ar-dense-restart", 0x5B03_0001u64),
        (true, "qwen35-bp-ar-moe-restart", 0x5B03_0002u64),
    ] {
        let tier = persistent_test_tier(tag, 1 << 30);
        let maybe_first = if is_moe {
            ar_moe_fixture(seed, tag, &tier)
        } else {
            ar_dense_fixture(seed, tag, &tier)
        };
        let Some(mut first) = maybe_first else {
            return Ok(());
        };

        let prompt_a_q1 = segmented_prompt(80, 192, 208, 100, 10);
        let res1 = run_whole_turn_with_breakpoints(
            &mut first,
            &prompt_a_q1,
            &[85, 199],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(res1.cached_tokens, 0, "is_moe={is_moe}");
        let bp1_id = entry_id_for(&first, &prompt_a_q1[..80]).expect("BP1");
        let bp2_id = entry_id_for(&first, &prompt_a_q1[..192]).expect("BP2");
        let replay_id = entry_id_for(&first, &prompt_a_q1[..208]).expect("replay");
        assert!(
            first.dflash2_states.is_prompt_head(bp1_id),
            "is_moe={is_moe}"
        );
        assert!(
            first.dflash2_states.is_prompt_head(bp2_id),
            "is_moe={is_moe}"
        );
        assert!(
            !first.dflash2_states.is_prompt_head(replay_id),
            "is_moe={is_moe}"
        );
        assert!(
            first
                .dflash2_states
                .store
                .entries()
                .all(|e| !e.checkpoint()),
            "is_moe={is_moe}: rolling checkpoints must retire at interior explicit heads"
        );
        assert!(close_cache(
            &mut first,
            std::time::Instant::now() + std::time::Duration::from_secs(30)
        ));
        drop(first);

        let tier = tier.reopen(tag, 1 << 30);
        let maybe_second = if is_moe {
            ar_moe_fixture(seed, tag, &tier)
        } else {
            ar_dense_fixture(seed, tag, &tier)
        };
        let Some(mut second) = maybe_second else {
            return Ok(());
        };
        assert!(adopt_all(&mut second) >= 2, "is_moe={is_moe}");

        // Session 2a: same prefix through BP2, different query -> restores BP2 (192).
        let prompt_a_q2 = segmented_prompt(80, 192, 208, 100, 77);
        let res2a = run_whole_turn_with_breakpoints(
            &mut second,
            &prompt_a_q2,
            &[85, 199],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(
            res2a.cached_tokens, 192,
            "is_moe={is_moe}: AR-only must restore BP2=192 from SSD"
        );

        // Session 2b: diverges after BP1 -> restores BP1 (80) and marks new BP2 (208) as head.
        let prompt_b_q1 = segmented_prompt(80, 208, 224, 2, 20);
        assert_eq!(&prompt_a_q1[..80], &prompt_b_q1[..80]);
        assert_ne!(&prompt_a_q1[80..192], &prompt_b_q1[80..192]);
        let res2b = run_whole_turn_with_breakpoints(
            &mut second,
            &prompt_b_q1,
            &[85, 215],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(
            res2b.cached_tokens, 80,
            "is_moe={is_moe}: AR-only must restore BP1=80 from SSD"
        );
        let bp2_b_id = entry_id_for(&second, &prompt_b_q1[..208]).expect("BP2_new");
        assert!(
            second.dflash2_states.is_prompt_head(bp2_b_id),
            "is_moe={is_moe}: new BP2 must be marked head even after reusing BP1"
        );
    }
    Ok(())
}

#[test]
fn scheduled_lane_parked_restore_cold_fallback_normalization_and_cleanup() -> Result<()> {
    let _plan = SmallPlanGuard::new();
    const TAG: &str = "qwen35-bp-sched-parked-restore";
    let tier = persistent_test_tier(TAG, 1 << 30);
    let Some(mut first) = dflash2_fixture(
        0x5B04_0001,
        "scheduled_lane_parked_restore_cold_fallback_normalization_and_cleanup",
        &tier,
    ) else {
        return Ok(());
    };

    // 1. Normalization & capping check (`block_size = 16`, `max_block = 176`, cap = 4).
    HybridSchedulerBackend::set_seq_prefix_breakpoints(
        &mut first,
        192,
        192,
        &[0, 15, 16, 33, 47, 48, 65, 81, 97, 176, 192, 250],
    );
    assert_eq!(
        first.dflash2_states.seq_prefix_breakpoints(192),
        &[16, 32, 48, 64]
    );
    assert_eq!(
        HybridSchedulerBackend::extra_prefill_breaks_for(&first, 192, 192, 32),
        vec![48, 64]
    );
    HybridSchedulerBackend::scheduled_turn_closed(&mut first, 192);
    assert!(first.dflash2_states.seq_prefix_breakpoints(192).is_empty());

    // 2. Seed persistent SSD tier with Turn 1 (`BP1=80`, `BP2=192`, `prompt_replay=208`).
    let prompt_a = segmented_prompt(80, 192, 208, 100, 10);
    run_whole_turn_with_breakpoints(
        &mut first,
        &prompt_a,
        &[85, 199],
        DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    )?;
    assert!(close_cache(
        &mut first,
        std::time::Instant::now() + std::time::Duration::from_secs(30)
    ));
    drop(first);

    // 3. Reopen tier so `BP1=80` is disk-only, then exercise scheduled lane parked SSD restore
    //    (Armed landing) for a new folder diverging after BP1=80 with BP2_new=192!
    let tier = tier.reopen(TAG, 1 << 30);
    let Some(mut second) = dflash2_fixture(
        0x5B04_0001,
        "scheduled_lane_parked_restore_cold_fallback_normalization_and_cleanup",
        &tier,
    ) else {
        return Ok(());
    };
    assert!(adopt_all(&mut second) >= 2);
    AWAIT_READERS.with(|a| a.set(true));

    let prompt_b = segmented_prompt(80, 192, 208, 2, 20);
    assert_eq!(&prompt_a[..80], &prompt_b[..80]);
    assert_ne!(&prompt_a[80..192], &prompt_b[80..192]);
    let seq_armed: SeqId = 7;
    second.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));
    HybridSchedulerBackend::set_seq_prefix_breakpoints(
        &mut second,
        seq_armed,
        prompt_b.len() as u32,
        &[85, 199],
    );
    let admission = HybridSchedulerBackend::prepare_contended_prefix(
        &mut second,
        seq_armed,
        &prompt_b,
        &[],
        true,
        0,
        16,
    )?;
    let mut restore = match admission {
        ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
        ScheduledPrefixAdmission::Ready(_) => {
            panic!("disk-only BP1=80 must park behind Waiting restore ticket")
        }
    };
    assert_eq!(
        second.dflash2_states.seq_prefix_breakpoints(seq_armed),
        &[80, 192],
        "seq_prefix_breakpoints must survive parking in prepare_parked_prefix"
    );

    let mut uploads = RestoreUploadBudget::chunks(usize::MAX);
    while !Qwen35Inner::scheduled_restore_lands(&restore) {
        let _ = HybridSchedulerBackend::poll_scheduled_restore(
            &mut second,
            seq_armed,
            &mut restore,
            &mut uploads,
            &prompt_b,
            &[],
            false,
        )?;
    }
    second.activate_paged_seq(seq_armed)?;
    let landed = HybridSchedulerBackend::land_scheduled_restore(
        &mut second,
        seq_armed,
        &mut restore,
        &prompt_b,
        &[],
        false,
    )?
    .expect("armed restore must land");
    assert_eq!(landed.prefix.effective_cached_prefix_len(), 80);
    assert_eq!(
        landed.extra_prefill_breaks,
        vec![192],
        "landed restore must return remaining structural breakpoints strictly past resume=80"
    );
    assert_eq!(
        second.dflash2_states.turn_head_boundaries(seq_armed),
        &[192],
        "landed scheduled turn must plan BP2_new=192 as a prompt head"
    );

    // Run scheduled prefill slices across BP2_new=192 and prompt_replay=208.
    let gen_stream = Stream::generation();
    for (idx, (start, end)) in [(80usize, 160usize), (160usize, prompt_b.len())]
        .into_iter()
        .enumerate()
    {
        second.activate_paged_seq(seq_armed)?;
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            &mut second,
            seq_armed,
            &prompt_b,
            &landed.prefix,
            start,
            end,
            gen_stream,
            idx == 0,
        )?;
    }
    let bp2_b_id = entry_id_for(&second, &prompt_b[..192]).expect("scheduled BP2_new at 192");
    let replay_b_id = entry_id_for(&second, &prompt_b[..208]).expect("scheduled replay at 208");
    assert!(second.dflash2_states.is_prompt_head(bp2_b_id));
    assert!(!second.dflash2_states.is_prompt_head(replay_b_id));

    HybridSchedulerBackend::release_scheduled_cache(&mut second, seq_armed)?;
    HybridSchedulerBackend::scheduled_turn_closed(&mut second, seq_armed);
    assert!(
        second
            .dflash2_states
            .seq_prefix_breakpoints(seq_armed)
            .is_empty(),
        "scheduled_turn_closed must clear seq_prefix_breakpoints"
    );
    assert!(
        second
            .dflash2_states
            .turn_head_boundaries(seq_armed)
            .is_empty(),
        "scheduled_turn_closed must clear turn_head_boundaries"
    );
    drop(second);

    // 4. Cold landing fallback after parked restore when the state blob is corrupted:
    //    seq_prefix_breakpoints MUST survive into `prime_cold` and return `[80, 192]`!
    let tier = tier.reopen(TAG, 1 << 30);
    let Some(mut third) = dflash2_fixture(
        0x5B04_0001,
        "scheduled_lane_parked_restore_cold_fallback_normalization_and_cleanup",
        &tier,
    ) else {
        return Ok(());
    };
    assert!(adopt_all(&mut third) >= 2);
    let bp1_key = state_key_at(&third.dflash2_states, 80);
    corrupt_state_object(&tier, bp1_key);

    let seq_cold: SeqId = 9;
    third.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));
    HybridSchedulerBackend::set_seq_prefix_breakpoints(
        &mut third,
        seq_cold,
        prompt_b.len() as u32,
        &[85, 199],
    );
    let admission_cold = HybridSchedulerBackend::prepare_contended_prefix(
        &mut third,
        seq_cold,
        &prompt_b,
        &[],
        true,
        0,
        16,
    )?;
    match admission_cold {
        ScheduledPrefixAdmission::Waiting { mut restore, .. } => {
            let mut uploads = RestoreUploadBudget::chunks(usize::MAX);
            while !Qwen35Inner::scheduled_restore_lands(&restore) {
                let _ = HybridSchedulerBackend::poll_scheduled_restore(
                    &mut third,
                    seq_cold,
                    &mut restore,
                    &mut uploads,
                    &prompt_b,
                    &[],
                    false,
                )?;
            }
            third.activate_paged_seq(seq_cold)?;
            let landed_cold = HybridSchedulerBackend::land_scheduled_restore(
                &mut third,
                seq_cold,
                &mut restore,
                &prompt_b,
                &[],
                false,
            )?
            .expect("cold fallback restore must land");
            assert_eq!(landed_cold.prefix.effective_cached_prefix_len(), 0);
            assert_eq!(
                landed_cold.extra_prefill_breaks,
                vec![80, 192],
                "cold fallback landing must preserve all structural breakpoints"
            );
            assert_eq!(
                third.dflash2_states.turn_head_boundaries(seq_cold),
                &[80, 192],
                "cold fallback landing must plan both BP1 and BP2 as prompt heads"
            );
        }
        ScheduledPrefixAdmission::Ready(prefix) => {
            assert_eq!(prefix.effective_cached_prefix_len(), 0);
            assert_eq!(
                third.dflash2_states.seq_prefix_breakpoints(seq_cold),
                &[80, 192]
            );
            assert_eq!(
                third.dflash2_states.turn_head_boundaries(seq_cold),
                &[80, 192]
            );
        }
    }

    // 5. `restart_turn_cold` preserves `seq_prefix_breakpoints`; `ResetScope::Command` clears all!
    mlx_core::models::qwen3_5::dflash2_turn::restart_turn_cold(&mut third, &prompt_b, &[], 0)?;
    assert_eq!(
        third.dflash2_states.seq_prefix_breakpoints(seq_cold),
        &[80, 192],
        "restart_turn_cold must preserve seq_prefix_breakpoints"
    );

    HybridSchedulerBackend::set_seq_prefix_breakpoints(
        &mut third,
        0,
        prompt_b.len() as u32,
        &[85, 199],
    );
    ChatBackend::reset_caches(&mut third, ResetScope::Command)?;
    assert!(
        third.dflash2_states.seq_prefix_breakpoints.is_empty(),
        "ResetScope::Command must clear all seq_prefix_breakpoints"
    );
    assert!(
        third.dflash2_states.turn_head_boundaries.is_empty(),
        "ResetScope::Command must clear all turn_head_boundaries"
    );
    Ok(())
}

/// Finding 2 regression: when an explicit structural breakpoint lands **exactly**
/// on a reused rolling `StateClass::Checkpoint` (`cached == BP1 < prompt_replay`),
/// ALL admission paths (serial DFlash2, scheduled DFlash2, and AR-only) must:
/// 1. promote the checkpoint to `Ordinary` and clear `turn.latest_checkpoint` so
///    later rolling checkpoints never retire it;
/// 2. mark `BP1` in `prompt_heads` and enqueue persistent-head SSD write-behind;
/// 3. persist `BP1` across deeper superseding turns and restore it as an
///    `Ordinary` prompt head after restart.
#[test]
fn exact_checkpoint_hit_at_explicit_head_promotes_and_persists_across_restart() -> Result<()> {
    let _plan = SmallPlanGuard::new();

    // --- 1. Serial DFlash2 (`admit_resumed`) ---
    {
        const TAG: &str = "qwen35-bp-exact-cp-hit-serial-dflash2";
        let tier = persistent_test_tier(TAG, 1 << 30);
        let Some(mut first) = dflash2_fixture(
            0x5B05_0001,
            "exact_checkpoint_hit_at_explicit_head_serial_dflash2",
            &tier,
        ) else {
            return Ok(());
        };

        // Turn 0 (no explicit breakpoints, body = 96 -> prompt_replay = 96):
        // leaves a rolling `StateClass::Checkpoint` at 64 (`checkpoint_interval(32, 16) = 64`),
        // kept because `prompt_replay` has `keeps = true`.
        let seed_prompt = segmented_prompt(64, 96, 96, 100, 10);
        let res0 = run_whole_turn_with_breakpoints(
            &mut first,
            &seed_prompt,
            &[],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(res0.cached_tokens, 0);
        let cp_id = entry_id_for(&first, &seed_prompt[..64]).expect("rolling checkpoint at 64");
        // Erase the seed turn's deeper replay at 96 (simulating an interrupted prefill
        // that only left the rolling checkpoint at 64) so Turn 1 & Turn 2 form a single
        // linear lineage superseding `cp_id` — proving `head = true` is what keeps `cp_id`
        // from settling as `Unneeded` during write-behind!
        let seed_replay_id = entry_id_for(&first, &seed_prompt[..96]).expect("seed replay at 96");
        assert!(mlx_core::models::qwen3_5::dflash2_state::disk::erase(
            &mut first.dflash2_states,
            seed_replay_id
        ));
        first.sync_gdn_state_marks();
        assert!(
            first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "seed turn must leave 64 as a disposable rolling StateClass::Checkpoint"
        );
        assert!(!first.dflash2_states.is_prompt_head(cp_id));
        assert!(
            first
                .dflash2_states
                .store
                .get(cp_id)
                .unwrap()
                .disk()
                .is_none()
        );

        // Turn 1 diverges right after 64 with explicit breakpoints [64, 192] and prompt_replay=208.
        // Resumes at `cached == 64 == BP1 < prompt_replay`, then crosses rolling checkpoint 128,
        // explicit head 192, and prompt_replay 208.
        let turn1 = segmented_prompt(64, 192, 208, 2, 20);
        assert_eq!(&seed_prompt[..64], &turn1[..64]);
        assert_ne!(&seed_prompt[64..96], &turn1[64..96]);
        let dedup_before = first
            .dflash2_states
            .counters
            .deduplicated_state_publications;
        let res1 = run_whole_turn_with_breakpoints(
            &mut first,
            &turn1,
            &[64, 192],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(res1.cached_tokens, 64);
        assert!(
            first
                .dflash2_states
                .counters
                .deduplicated_state_publications
                > dedup_before,
            "serial DFlash2 exact checkpoint hit must count deduplicated promotion"
        );
        let bp1_entry = first
            .dflash2_states
            .store
            .get(cp_id)
            .expect("promoted BP1=64 must survive later rolling checkpoint at 128");
        assert!(
            !bp1_entry.checkpoint(),
            "BP1=64 must be promoted from Checkpoint to Ordinary"
        );
        assert!(
            first.dflash2_states.is_prompt_head(cp_id),
            "BP1=64 must be marked in prompt_heads"
        );

        // Turn 2 supersedes BP1 and Turn 1's replay, then flush/close SSD tier.
        let mut turn2 = turn1[..208].to_vec();
        for i in 208..240 {
            turn2.push(((i as u32 * 5 + 1) % 13) + 1);
        }
        turn2.extend([2, 3]);
        let res2 = run_whole_turn_with_breakpoints(
            &mut first,
            &turn2,
            &[64, 192],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(res2.cached_tokens, 208);
        assert!(first.dflash2_states.store.superseded(cp_id));
        assert!(close_cache(
            &mut first,
            std::time::Instant::now() + std::time::Duration::from_secs(30)
        ));
        assert!(
            first
                .dflash2_states
                .store
                .get(cp_id)
                .unwrap()
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "serial DFlash2 promoted BP1=64 must be durable on SSD after close_cache"
        );
        drop(first);

        // Restart & adopt: BP1=64 must come back as Ordinary prompt head and restore on a fresh session!
        let tier = tier.reopen(TAG, 1 << 30);
        let Some(mut second) = dflash2_fixture(
            0x5B05_0001,
            "exact_checkpoint_hit_at_explicit_head_serial_dflash2",
            &tier,
        ) else {
            return Ok(());
        };
        assert!(adopt_all(&mut second) >= 2);
        let adopted_bp1 = entry_id_for(&second, &turn1[..64]).expect("adopted BP1=64 on SSD");
        assert!(
            !second
                .dflash2_states
                .store
                .get(adopted_bp1)
                .unwrap()
                .checkpoint(),
            "adopted BP1=64 must be Ordinary on SSD"
        );
        assert!(second.dflash2_states.is_prompt_head(adopted_bp1));

        let fresh_session = segmented_prompt(64, 192, 208, 7, 33);
        assert_eq!(&turn1[..64], &fresh_session[..64]);
        assert_ne!(&turn1[64..192], &fresh_session[64..192]);
        let res3 = run_whole_turn_with_breakpoints(
            &mut second,
            &fresh_session,
            &[64, 192],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(
            res3.cached_tokens, 64,
            "fresh serial DFlash2 session must restore promoted BP1=64 from SSD"
        );
    }

    // --- 2. Scheduled DFlash2 (`prime_scheduled_draft_lane` -> `open_lane_turn_at`) ---
    {
        const TAG: &str = "qwen35-bp-exact-cp-hit-sched-dflash2";
        let tier = persistent_test_tier(TAG, 1 << 30);
        let Some(mut first) = dflash2_fixture(
            0x5B05_0002,
            "exact_checkpoint_hit_at_explicit_head_sched_dflash2",
            &tier,
        ) else {
            return Ok(());
        };

        let seed_prompt = segmented_prompt(64, 96, 96, 100, 10);
        let res0 = run_whole_turn_with_breakpoints(
            &mut first,
            &seed_prompt,
            &[],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(res0.cached_tokens, 0);
        let cp_id = entry_id_for(&first, &seed_prompt[..64]).expect("rolling checkpoint at 64");
        let seed_replay_id = entry_id_for(&first, &seed_prompt[..96]).expect("seed replay at 96");
        assert!(mlx_core::models::qwen3_5::dflash2_state::disk::erase(
            &mut first.dflash2_states,
            seed_replay_id
        ));
        first.sync_gdn_state_marks();
        assert!(first.dflash2_states.store.get(cp_id).unwrap().checkpoint());
        assert!(!first.dflash2_states.is_prompt_head(cp_id));

        let sched_prompt = segmented_prompt(64, 192, 208, 3, 21);
        assert_eq!(&seed_prompt[..64], &sched_prompt[..64]);
        assert_ne!(&seed_prompt[64..96], &sched_prompt[64..96]);
        let seq: SeqId = 11;
        first.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));
        HybridSchedulerBackend::set_seq_prefix_breakpoints(
            &mut first,
            seq,
            sched_prompt.len() as u32,
            &[64, 192],
        );
        let waiting_before = first
            .dflash2_states
            .disk
            .as_ref()
            .expect("disk")
            .write_behind
            .snapshot()
            .waiting;
        let admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut first,
            seq,
            &sched_prompt,
            &[],
            true,
            0,
            16,
        )?;
        let prefix = match admission {
            ScheduledPrefixAdmission::Ready(prefix) => prefix,
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("RAM rolling checkpoint at 64 must admit Ready immediately")
            }
        };
        assert_eq!(prefix.effective_cached_prefix_len(), 64);
        assert!(
            first
                .dflash2_states
                .disk
                .as_ref()
                .expect("disk")
                .write_behind
                .snapshot()
                .waiting
                > waiting_before,
            "scheduled DFlash2 exact checkpoint hit must enqueue BP1=64 into write_behind as a persistent head"
        );
        assert!(
            !first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "scheduled admission must promote BP1=64 to Ordinary"
        );
        assert!(
            first.dflash2_states.is_prompt_head(cp_id),
            "scheduled admission must mark BP1=64 as prompt_head"
        );
        assert!(
            first
                .dflash2_states
                .turns
                .get(&seq)
                .unwrap()
                .latest_checkpoint
                .is_none(),
            "promoted BP1=64 must not be tracked as disposable turn.latest_checkpoint"
        );

        let gen_stream = Stream::generation();
        for (idx, (start, end)) in [(64usize, 144usize), (144usize, sched_prompt.len())]
            .into_iter()
            .enumerate()
        {
            first.activate_paged_seq(seq)?;
            let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
                &mut first,
                seq,
                &sched_prompt,
                &prefix,
                start,
                end,
                gen_stream,
                idx == 0,
            )?;
        }
        HybridSchedulerBackend::release_scheduled_cache(&mut first, seq)?;
        HybridSchedulerBackend::scheduled_turn_closed(&mut first, seq);

        assert!(
            first.dflash2_states.store.get(cp_id).is_some()
                && !first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "BP1=64 must survive scheduled prefill crossing rolling checkpoint 128"
        );
        assert!(
            first.dflash2_states.store.superseded(cp_id),
            "scheduled Turn 1 must supersede BP1=64 so persistence proves head=true"
        );
        assert!(close_cache(
            &mut first,
            std::time::Instant::now() + std::time::Duration::from_secs(30)
        ));
        assert!(
            first
                .dflash2_states
                .store
                .get(cp_id)
                .unwrap()
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "scheduled DFlash2 promoted BP1=64 must be durable on SSD after close_cache"
        );
        drop(first);

        let tier = tier.reopen(TAG, 1 << 30);
        let Some(mut second) = dflash2_fixture(
            0x5B05_0002,
            "exact_checkpoint_hit_at_explicit_head_sched_dflash2",
            &tier,
        ) else {
            return Ok(());
        };
        assert!(adopt_all(&mut second) >= 2);
        let adopted_bp1 = entry_id_for(&second, &sched_prompt[..64]).expect("adopted BP1=64");
        assert!(
            !second
                .dflash2_states
                .store
                .get(adopted_bp1)
                .unwrap()
                .checkpoint()
        );
        assert!(second.dflash2_states.is_prompt_head(adopted_bp1));

        let fresh_session = segmented_prompt(64, 192, 208, 9, 44);
        let res3 = run_whole_turn_with_breakpoints(
            &mut second,
            &fresh_session,
            &[64, 192],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(
            res3.cached_tokens, 64,
            "fresh session after restart must restore scheduled-promoted BP1=64 from SSD"
        );
    }

    // --- 3. AR-only (`open_dense_lane_turn` -> `open_lane_turn_at`) ---
    {
        const TAG: &str = "qwen35-bp-exact-cp-hit-ar-only";
        let tier = persistent_test_tier(TAG, 1 << 30);
        let Some(mut first) = ar_dense_fixture(
            0x5B05_0003,
            "exact_checkpoint_hit_at_explicit_head_ar_only",
            &tier,
        ) else {
            return Ok(());
        };

        let seed_prompt = segmented_prompt(64, 96, 96, 100, 10);
        let res0 = run_whole_turn_with_breakpoints(
            &mut first,
            &seed_prompt,
            &[],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(res0.cached_tokens, 0);
        // Drop legacy ladder rungs and erase the seed turn's 96-token replay so AR-only
        // resume restores directly from `cp_id` at 64 and Turn 1/Turn 2 supersede `cp_id`.
        first.drop_gdn_states_for_test();
        let seed_replay_id = entry_id_for(&first, &seed_prompt[..96]).expect("AR seed replay");
        assert!(mlx_core::models::qwen3_5::dflash2_state::disk::erase(
            &mut first.dflash2_states,
            seed_replay_id
        ));
        first.sync_gdn_state_marks();
        let cp_id = entry_id_for(&first, &seed_prompt[..64]).expect("AR rolling checkpoint at 64");
        assert!(
            first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "AR seed turn must leave 64 as a rolling StateClass::Checkpoint"
        );
        assert!(!first.dflash2_states.is_prompt_head(cp_id));

        let turn1 = segmented_prompt(64, 192, 208, 4, 22);
        assert_eq!(&seed_prompt[..64], &turn1[..64]);
        assert_ne!(&seed_prompt[64..96], &turn1[64..96]);
        let res1 = run_whole_turn_with_breakpoints(
            &mut first,
            &turn1,
            &[64, 192],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(res1.cached_tokens, 64);
        assert!(
            !first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "AR-only exact checkpoint hit must leave BP1=64 Ordinary"
        );
        assert!(
            first.dflash2_states.is_prompt_head(cp_id),
            "AR-only exact checkpoint hit must mark BP1=64 in prompt_heads"
        );

        let mut turn2 = turn1[..208].to_vec();
        for i in 208..240 {
            turn2.push(((i as u32 * 7 + 3) % 13) + 1);
        }
        turn2.extend([2, 3]);
        let res2 = run_whole_turn_with_breakpoints(
            &mut first,
            &turn2,
            &[64, 192],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(res2.cached_tokens, 208);
        assert!(first.dflash2_states.store.superseded(cp_id));
        assert!(close_cache(
            &mut first,
            std::time::Instant::now() + std::time::Duration::from_secs(30)
        ));
        assert!(
            first
                .dflash2_states
                .store
                .get(cp_id)
                .unwrap()
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "AR-only promoted BP1=64 must be durable on SSD after close_cache"
        );
        drop(first);

        let tier = tier.reopen(TAG, 1 << 30);
        let Some(mut second) = ar_dense_fixture(
            0x5B05_0003,
            "exact_checkpoint_hit_at_explicit_head_ar_only",
            &tier,
        ) else {
            return Ok(());
        };
        assert!(adopt_all(&mut second) >= 2);
        let adopted_bp1 = entry_id_for(&second, &turn1[..64]).expect("AR adopted BP1=64");
        assert!(
            !second
                .dflash2_states
                .store
                .get(adopted_bp1)
                .unwrap()
                .checkpoint()
        );
        assert!(second.dflash2_states.is_prompt_head(adopted_bp1));

        let fresh_session = segmented_prompt(64, 192, 208, 11, 55);
        let res3 = run_whole_turn_with_breakpoints(
            &mut second,
            &fresh_session,
            &[64, 192],
            DecoderPlan::Autoregressive,
        )?;
        assert_eq!(
            res3.cached_tokens, 64,
            "fresh AR-only session after restart must restore promoted BP1=64 from SSD"
        );
    }

    Ok(())
}

/// Finding 2 (Round 2): When an exact resume promotes a `StateClass::Checkpoint`
/// whose SSD blob is ALREADY landed (with `checkpoint: true`) OR still in flight
/// (`PendingWrite` carrying `checkpoint: true`), `StateDiskEngine` must relabel
/// the SSD file to `checkpoint: false` before `close_cache` returns so restart
/// adopts it as an `Ordinary` `prompt_head` that survives a subsequent turn
/// without explicit hints.
#[test]
fn promoted_ssd_checkpoint_relabels_on_disk_for_already_landed_and_in_flight_writes() -> Result<()>
{
    let _plan = SmallPlanGuard::new();

    for (in_flight, tag, seed) in [
        (false, "qwen35-bp-relabel-landed-cp", 0x5B06_0001u64),
        (true, "qwen35-bp-relabel-inflight-cp", 0x5B06_0002u64),
    ] {
        let tier = persistent_test_tier(tag, 1 << 30);
        let Some(mut first) = dflash2_fixture(seed, tag, &tier) else {
            return Ok(());
        };

        // 1. Seed a rolling `StateClass::Checkpoint` at 64 (no explicit hints)
        //    and erase the 96-token replay so Turn 1 resumes directly at 64.
        let seed_prompt = segmented_prompt(64, 96, 96, 100, 10);
        let res0 = run_whole_turn_with_breakpoints(
            &mut first,
            &seed_prompt,
            &[],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(res0.cached_tokens, 0, "in_flight={in_flight}");
        let cp_id = entry_id_for(&first, &seed_prompt[..64]).expect("rolling checkpoint at 64");
        let seed_replay_id = entry_id_for(&first, &seed_prompt[..96]).expect("seed replay at 96");
        assert!(mlx_core::models::qwen3_5::dflash2_state::disk::erase(
            &mut first.dflash2_states,
            seed_replay_id
        ));
        first.sync_gdn_state_marks();
        assert!(
            first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "in_flight={in_flight}: seed 64 must start as Checkpoint"
        );

        // 2. Persist `cp_id` to SSD with `checkpoint: true` — either fully landed
        //    on SSD or paused in flight (`PendingWrite` queued on the writer).
        let pause_guard = if in_flight {
            Some(
                tier.tier
                    .manager
                    .pause_writer_for_test()
                    .expect("pause writer"),
            )
        } else {
            None
        };
        assert_eq!(
            mlx_core::models::qwen3_5::dflash2_state::disk::stage(
                &mut first,
                cp_id,
                mlx_paged_attn::MakeRoom::Evict,
                true,
            ),
            mlx_core::models::qwen3_5::dflash2_state::disk::Staged::Started,
            "in_flight={in_flight}: staging Checkpoint must succeed"
        );
        let cp_key = first
            .dflash2_states
            .store
            .get(cp_id)
            .unwrap()
            .disk()
            .unwrap()
            .key;
        if !in_flight {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                drained(&tier);
                let _ = poll_offload(&mut first);
                let step = mlx_core::models::qwen3_5::dflash2_state::disk::chain_step(
                    &mut first, deadline,
                );
                let durable = first
                    .dflash2_states
                    .store
                    .get(cp_id)
                    .unwrap()
                    .disk()
                    .is_some_and(|c| c.landed && !c.chain_owed);
                if durable {
                    break;
                }
                assert!(!step.failed, "landing Checkpoint KV chain must not fail");
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out landing Checkpoint to SSD"
                );
            }
            let (_, on_disk_label) = tier
                .tier
                .manager
                .state_label(cp_key, tier.tier.state_fingerprint)
                .expect("landed Checkpoint header on SSD");
            assert!(
                on_disk_label.checkpoint,
                "pre-promotion SSD header must carry checkpoint=true"
            );
        } else {
            assert!(
                !first
                    .dflash2_states
                    .store
                    .get(cp_id)
                    .unwrap()
                    .disk()
                    .unwrap()
                    .landed,
                "in-flight Checkpoint write must not have landed while writer is paused"
            );
        }

        // 3. Turn 1 resumes at `cached == 64 == BP1` with explicit breakpoints
        //    `[64, 192]`, promoting `cp_id` in RAM and triggering SSD relabel.
        let turn1 = segmented_prompt(64, 192, 208, 2, 20);
        assert_eq!(&seed_prompt[..64], &turn1[..64]);
        let res1 = run_whole_turn_with_breakpoints(
            &mut first,
            &turn1,
            &[64, 192],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(res1.cached_tokens, 64, "in_flight={in_flight}");
        assert!(
            !first.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "in_flight={in_flight}: Turn 1 must promote cp_id in RAM"
        );
        assert!(
            first.dflash2_states.is_prompt_head(cp_id),
            "in_flight={in_flight}: Turn 1 must mark cp_id as prompt_head"
        );
        if in_flight {
            assert!(
                first
                    .dflash2_states
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .has_pending_relabel(cp_id),
                "in-flight Checkpoint promotion must queue pending relabel until initial write lands"
            );
        }
        drop(pause_guard);

        // 4. Close cache (drains initial write if in-flight, dispatches & drains
        //    checkpoint->ordinary relabel, and flushes KV chain).
        assert!(
            close_cache(
                &mut first,
                std::time::Instant::now() + std::time::Duration::from_secs(30)
            ),
            "in_flight={in_flight}: close_cache must flush relabel cleanly"
        );
        let (_, relabeled) = tier
            .tier
            .manager
            .state_label(cp_key, tier.tier.state_fingerprint)
            .expect("relabeled state header on SSD");
        assert!(
            !relabeled.checkpoint,
            "in_flight={in_flight}: SSD header must be relabeled to checkpoint=false before close"
        );
        drop(first);

        // 5. Restart & adopt into a fresh `Qwen35Inner`: `cp_id` must come back
        //    as `!checkpoint()` AND `is_prompt_head == true`.
        let tier = tier.reopen(tag, 1 << 30);
        let Some(mut second) = dflash2_fixture(seed, tag, &tier) else {
            return Ok(());
        };
        assert!(adopt_all(&mut second) >= 1, "in_flight={in_flight}");
        let adopted_bp1 =
            entry_id_for(&second, &turn1[..64]).expect("adopted promoted BP1=64 after restart");
        assert!(
            !second
                .dflash2_states
                .store
                .get(adopted_bp1)
                .unwrap()
                .checkpoint(),
            "in_flight={in_flight}: adopted entry must have checkpoint=false"
        );
        assert!(
            second.dflash2_states.is_prompt_head(adopted_bp1),
            "in_flight={in_flight}: adopted entry must be in prompt_heads"
        );

        // 6. Run a subsequent turn WITHOUT explicit breakpoint hints that
        //    resumes at 64 and crosses rolling checkpoint 128 -> promoted anchor
        //    must NOT be retired/deleted and must survive!
        let follow_up_no_hints = segmented_prompt(64, 192, 208, 7, 55);
        assert_eq!(&turn1[..64], &follow_up_no_hints[..64]);
        assert_ne!(&turn1[64..192], &follow_up_no_hints[64..192]);
        let res_follow = run_whole_turn_with_breakpoints(
            &mut second,
            &follow_up_no_hints,
            &[],
            DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        )?;
        assert_eq!(
            res_follow.cached_tokens, 64,
            "in_flight={in_flight}: unhinted follow-up turn must restore promoted BP1=64"
        );
        let surviving = second.dflash2_states.store.get(adopted_bp1).expect(
            "promoted BP1=64 must NOT be retired by later rolling checkpoint on unhinted turn",
        );
        assert!(
            !surviving.checkpoint(),
            "in_flight={in_flight}: promoted BP1=64 must remain Ordinary"
        );
        assert!(
            second.dflash2_states.is_prompt_head(adopted_bp1),
            "in_flight={in_flight}: promoted BP1=64 must remain in prompt_heads"
        );
    }

    Ok(())
}

#[test]
fn explicit_heads_filter_keeps_pre_image_head_and_rejects_image_or_later() {
    use mlx_core::models::qwen3_5::dflash2_turn::filter_explicit_heads;

    let block = 16u32;
    let prompt_replay = 256u32;

    // Image begins in block 5 (tokens 80..96); blocks 0..5 (tokens 0..80) are pure text.
    let mut extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 16];
    extra_keys[5] = vec![1, 2, 3];
    extra_keys[6] = vec![1, 2, 3];

    // Pre-image heads (64 = blocks 0..4, 80 = blocks 0..5) are kept;
    // heads covering block 5 (96) or later (112, 160) are rejected.
    assert_eq!(
        filter_explicit_heads(&[64, 80, 96, 112, 160], block, prompt_replay, &extra_keys),
        vec![64, 80],
        "filter must keep pre-image heads covering only empty extra_keys blocks and reject image/post-image heads"
    );

    // An unaligned raw breakpoint at 85 (e.g. system prompt ending at token 85
    // right before an image starting at token 86 in block 5) floors to 80,
    // which covers only pure-text blocks 0..5 and is kept.
    assert_eq!(
        filter_explicit_heads(&[85], block, prompt_replay, &extra_keys),
        vec![80],
        "floored pre-image head at first_media_block * block covers only blocks 0..first_media_block"
    );

    // An unaligned raw breakpoint at 96..111 floors to 96 (covering image block 5) -> rejected.
    assert_eq!(
        filter_explicit_heads(&[96, 100, 111], block, prompt_replay, &extra_keys),
        Vec::<u32>::new(),
        "any head covering the first image block or later must be rejected"
    );

    // Image in block 0 -> every head is rejected.
    let mut img_block0: Vec<Vec<u64>> = vec![Vec::new(); 8];
    img_block0[0] = vec![42];
    assert_eq!(
        filter_explicit_heads(&[16, 32, 64], block, prompt_replay, &img_block0),
        Vec::<u32>::new(),
        "image in block 0 must reject all explicit heads"
    );

    // Pure-text lineage (empty extra_keys or all-empty per-block vecs) keeps all heads <= prompt_replay.
    assert_eq!(
        filter_explicit_heads(&[64, 192, 256, 272], block, prompt_replay, &[]),
        vec![64, 192, 256],
        "pure-text lineage keeps all aligned heads in (0, prompt_replay]"
    );
    let all_empty = vec![Vec::new(); 16];
    assert_eq!(
        filter_explicit_heads(&[64, 192, 256, 272], block, prompt_replay, &all_empty),
        vec![64, 192, 256],
        "all-empty extra_keys behaves identically to empty slice"
    );

    // `prompt_replay` still caps heads even when the first media block sits past `prompt_replay`.
    let mut late_image: Vec<Vec<u64>> = vec![Vec::new(); 20];
    late_image[18] = vec![99];
    assert_eq!(
        filter_explicit_heads(&[80, 256, 272], block, prompt_replay, &late_image),
        vec![80, 256],
        "prompt_replay cap must still apply when media starts past prompt_replay"
    );
}
