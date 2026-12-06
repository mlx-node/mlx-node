use mlx_core::array::MxArray;
use mlx_core::engine::backend::ChatBackend;
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::model_thread::ModelThread;
use mlx_core::models::qwen4_exp::load_plan::estimate_qwen4_exp_context_window;
use mlx_core::models::qwen4_exp::*;
use mlx_core::stream::Stream;
use mlx_core::tokenizer::ChatMessage;
use mlx_core::tokenizer::Qwen3Tokenizer;
use mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID;
use napi::Error;
use napi::Result;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
#[path = "draft_attach_tests.rs"]
mod draft_attach;
#[path = "draft_cycle_tests.rs"]
mod draft_cycle;
#[path = "draft_rows_tests.rs"]
mod draft_rows;
#[path = "draft_switch_tests.rs"]
mod draft_switch;
#[path = "draft_turns_tests.rs"]
mod draft_turns;
#[path = "draft_view_tests.rs"]
mod draft_view;
#[path = "hidden_taps_tests.rs"]
mod hidden_taps;
#[path = "lanes_tests.rs"]
mod lanes;
#[path = "mmproj_tests.rs"]
mod mmproj;
#[path = "optimizations_tests.rs"]
mod optimizations;
#[path = "prefill_store_tests.rs"]
mod prefill_store;
#[path = "prefix_disk_tests.rs"]
mod prefix_disk_tests;
#[path = "prefix_reuse_tests.rs"]
mod prefix_reuse;
#[path = "promote_tests.rs"]
mod promote;
#[path = "route_step_tests.rs"]
mod route_step;
fn fixture() -> PathBuf {
    mlx_core_tests::fixture("qwen4-exp")
}

/// The `QWEN4_EXP_REAL_CASES` names of the real-checkpoint tests.
pub(super) fn real_cases() -> Vec<String> {
    std::env::var("QWEN4_EXP_REAL_CASES")
        .unwrap_or_else(|_| "6k,16k".into())
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The token ids of case `name` in a benchmark `inputs.json`.
pub(super) fn real_prompt(inputs: &Path, name: &str) -> Vec<u32> {
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(inputs).unwrap()).unwrap();
    cases
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("case {name} in {}", inputs.display()))["tokenIds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}

pub(super) fn argmax(logits: &MxArray) -> u32 {
    let last = logits.shape().unwrap().len() as i32 - 1;
    logits
        .argmax(last, Some(false))
        .unwrap()
        .item_at_uint32(0)
        .unwrap()
}

/// The served load with `anonymous_need` bytes of the plan beside the
/// experts.
pub(super) fn go_live(decoder: &mut decoder::Decoder, anonymous_need: u64) {
    decoder.weights.plan_fixture_store().unwrap();
    decoder.register_cache_limit();
    decoder.weights.select_residency(anonymous_need).unwrap();
    decoder.weights.prepare_hot().unwrap();
    decoder.weights.start_direct_fill().unwrap();
    decoder.weights.publish_live();
    decoder.residency_changed();
}

/// Small direct-ready Qwen4 checkpoint: the stock tensors plus Q5_1 routed
/// experts and a minimal embedded tokenizer. The returned config matches the
/// widened routed geometry used by the GGUF metadata.
pub(super) fn write_direct_gguf_fixture(path: &Path) -> config::Config {
    write_direct_gguf_fixture_typed(path, [1, 3, 4, 4, 4, 4])
}

/// [`write_direct_gguf_fixture`] with `token_types` for its vocabulary
/// `old`, `<|im_end|>`, `<tool_call>`, `</tool_call>`, `<think>`, `</think>`.
fn write_direct_gguf_fixture_typed(path: &Path, token_types: [i32; 6]) -> config::Config {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let fixture = fixture().join("bf16/paged");
    let source_path = fixture.join("model.gguf");
    let source = parse_gguf(&source_path).unwrap();
    let source_bytes = std::fs::read(&source_path).unwrap();
    let mut raw_config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture.join("config.json")).unwrap()).unwrap();
    raw_config["text_config"]["moe_intermediate_size"] = 32.into();
    let config = config::Config::parse(&raw_config).unwrap();
    let experts = config.num_experts;
    let mut tensors = Vec::new();
    for tensor in &source.tensors {
        if let Some((layer, part)) = weights::routed_expert_tensor(&tensor.name) {
            let mut data = Vec::new();
            for block in 0..experts * 32 {
                data.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
                data.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
                for byte in 0..20 {
                    data.push((block * 29 + byte * 17 + layer * 31 + part * 43) as u8);
                }
            }
            tensors.push((
                tensor.name.clone(),
                vec![32, 32, experts as u64],
                GgufTensorType::Q5_1,
                data,
            ));
        } else {
            let start = usize::try_from(source.data_offset + tensor.offset).unwrap();
            let end = start + usize::try_from(tensor.data_size().unwrap()).unwrap();
            tensors.push((
                tensor.name.clone(),
                tensor.dims.clone(),
                tensor.tensor_type,
                source_bytes[start..end].to_vec(),
            ));
        }
    }
    let mut metadata: Vec<(String, GgufMetaValue)> = source
        .metadata
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    for (key, value) in [
        (
            "qwen4exp.expert_count",
            GgufMetaValue::Uint32(experts as u32),
        ),
        (
            "qwen4exp.expert_feed_forward_length",
            GgufMetaValue::Uint32(32),
        ),
        (
            "qwen4exp.expert_used_count",
            GgufMetaValue::Uint32(config.num_experts_per_tok as u32),
        ),
        ("tokenizer.ggml.model", GgufMetaValue::String("gpt2".into())),
        (
            "tokenizer.ggml.tokens",
            GgufMetaValue::ArrayString(
                [
                    "old",
                    "<|im_end|>",
                    "<tool_call>",
                    "</tool_call>",
                    "<think>",
                    "</think>",
                ]
                .map(String::from)
                .to_vec(),
            ),
        ),
        (
            "tokenizer.ggml.token_type",
            GgufMetaValue::ArrayI32(token_types.to_vec()),
        ),
        (
            "tokenizer.ggml.merges",
            GgufMetaValue::ArrayString(Vec::new()),
        ),
    ] {
        if let Some((_, current)) = metadata.iter_mut().find(|(name, _)| name == key) {
            *current = value;
        } else {
            metadata.push((key.into(), value));
        }
    }
    let metadata: Vec<_> = metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value.clone()))
        .collect();
    let descriptors: Vec<_> = tensors
        .iter()
        .map(|(name, dims, ty, data)| (name.as_str(), dims.as_slice(), *ty, data.as_slice()))
        .collect();
    std::fs::write(path, build_minimal_gguf(&metadata, &descriptors)).unwrap();
    config
}

/// The prompt in `prefill_slice_size` chunks; the logits of the last one.
pub(super) fn prefill_all(decoder: &mut decoder::Decoder, prompt: &[u32]) -> MxArray {
    let mut start = 0;
    let mut logits = None;
    while start < prompt.len() {
        let end = (start + decoder.prefill_slice_size()).min(prompt.len());
        logits = Some(
            decoder
                .prefill_chunk(&prompt[start..end], None, end == prompt.len())
                .unwrap(),
        );
        start = end;
    }
    logits.expect("a non-empty prompt")
}

#[test]
fn split_gguf_extension_case_preserves_index_and_payloads() {
    for extensions in [["GGUF", "GGUF"], ["GgUf", "gGuF"]] {
        let dir = Temp::new();
        let paths: Vec<_> = extensions
            .iter()
            .enumerate()
            .map(|(i, ext)| dir.0.join(format!("model-{:05}-of-00002.{ext}", i + 1)))
            .collect();
        for (i, path) in paths.iter().enumerate() {
            let mut b = b"GGUF".to_vec();
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&4u64.to_le_bytes());
            gguf_string(&mut b, "general.architecture");
            b.extend_from_slice(&8u32.to_le_bytes());
            gguf_string(&mut b, "qwen4exp");
            for (key, value) in [
                ("split.no", i as u32),
                ("split.count", 2),
                ("split.tensors.count", 2),
            ] {
                gguf_string(&mut b, key);
                b.extend_from_slice(&4u32.to_le_bytes());
                b.extend_from_slice(&value.to_le_bytes());
            }
            gguf_string(&mut b, &format!("part{i}.weight"));
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&4u64.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            while !b.len().is_multiple_of(32) {
                b.push(0);
            }
            for _ in 0..4 {
                b.extend_from_slice(&(i as f32 + 1.).to_le_bytes());
            }
            std::fs::write(path, b).unwrap();
        }
        let mut store = weights::Store::open_fixture(&paths[0], None).unwrap();
        assert_eq!(store.bytes_read, 0, "indexing must stay metadata-only");
        for i in 0..2 {
            assert_eq!(
                store
                    .read(&format!("part{i}.weight"), 0, 1)
                    .unwrap()
                    .dense()
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .as_ref(),
                &[i as f32 + 1.; 4]
            );
        }
        assert!(weights::Store::open_fixture(&paths[1], None).is_err());
        std::fs::remove_file(&paths[1]).unwrap();
        assert!(weights::Store::open_fixture(&paths[0], None).is_err());
    }
}

#[test]
fn failed_exclusive_turns_release_empty_owners_and_preserve_live_history() {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, SchedulerOwnerContext};
    let mut inner = tiny_inner();
    let mut sequences = std::collections::HashMap::new();
    let mut states = std::collections::HashMap::new();
    let mut next = 1;
    for i in 0..8 {
        let (reply, mut rx) = tokio::sync::oneshot::channel();
        let mut message: mlx_core::tokenizer::ChatMessage =
            serde_json::from_value(serde_json::json!({"role":"user","content":"a"})).unwrap();
        message.images = Some(vec![napi::bindgen_prelude::Uint8Array::from(vec![0, 1, 2])]);
        let (stream_tx, mut stream_rx) = mlx_core::model_thread::stream_channel(16);
        let config = mlx_core::engine::types::ChatConfig {
            cache_owner_id: Some(format!("bad-{i}")),
            ..Default::default()
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let cmd = if i % 2 == 0 {
            ChatCmd::SessionStart {
                messages: vec![message],
                config,
                cancelled,
                reply,
            }
        } else {
            ChatCmd::StreamSessionStart {
                messages: vec![message],
                config,
                cancelled,
                stream_tx,
            }
        };
        inner.execute_chat_barrier(
            cmd,
            SchedulerOwnerContext {
                owner_sequences: &mut sequences,
                owner_states: &mut states,
                next_seq_id: &mut next,
            },
        );
        let reason = if i % 2 == 0 {
            rx.try_recv().unwrap().err().unwrap().reason
        } else {
            stream_rx.try_recv().unwrap().err().unwrap().reason
        };
        assert!(reason.to_lowercase().contains("image"), "{reason}");
        assert!(sequences.is_empty() && states.is_empty() && inner.rows.is_empty());
        assert!(inner.active_seq.is_none());
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .live_seq_ids()
                .is_empty()
        );
    }
    // Cancellation before prefill must not discard a previously usable owner.
    inner.activate_exclusive_seq(next).unwrap();
    inner.decoder.prefill_chunk(&[3, 4], None, false).unwrap();
    sequences.insert("live".into(), next);
    let (reply, mut rx) = tokio::sync::oneshot::channel();
    inner.execute_chat_barrier(
        ChatCmd::SessionContinue {
            messages: vec![],
            config: mlx_core::engine::types::ChatConfig {
                cache_owner_id: Some("live".into()),
                ..Default::default()
            },
            cancelled: Arc::new(AtomicBool::new(true)),
            reply,
        },
        SchedulerOwnerContext {
            owner_sequences: &mut sequences,
            owner_states: &mut states,
            next_seq_id: &mut next,
        },
    );
    assert_eq!(
        rx.try_recv().unwrap().err().unwrap().reason,
        "chat session cancelled"
    );
    assert_eq!(states["live"], vec![3, 4]);
    assert_eq!(sequences.len(), 1);
}

/// An ownerless MTP request that still reaches the exclusive lane, where
/// native MTP cannot run, must fail before prefill instead of decoding AR
/// under `enableMtp: true`, and must name MLX_SERVE_FORCE_SERIAL only when
/// that switch is what routed it there.
///
/// MUTATION: restore the silent decline (drop the ownerless check in
/// `run_paged_turn`); the MTP turns then complete as AR and the
/// `expect_err` below fails.
/// MUTATION: name MLX_SERVE_FORCE_SERIAL unconditionally in that refusal;
/// the `force_serial()` comparison below fails.
#[test]
fn ownerless_mtp_turn_errors_instead_of_decoding_autoregressive() {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, HybridSchedulerState, SchedulerOwnerContext,
    };
    let mut inner = tiny_inner();
    let mut sequences = std::collections::HashMap::new();
    let mut states = std::collections::HashMap::new();
    let mut next = 1;
    let mut turn = |inner: &mut Inner, enable_mtp: bool, streaming: bool| {
        let message: mlx_core::tokenizer::ChatMessage =
            serde_json::from_value(serde_json::json!({"role":"user","content":"a"})).unwrap();
        let config = mlx_core::engine::types::ChatConfig {
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            enable_mtp: Some(enable_mtp),
            ..Default::default()
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let (reply, mut rx) = tokio::sync::oneshot::channel();
        let (stream_tx, mut stream_rx) = mlx_core::model_thread::stream_channel(16);
        let cmd = if streaming {
            ChatCmd::StreamSessionStart {
                messages: vec![message],
                config,
                cancelled,
                stream_tx,
            }
        } else {
            ChatCmd::SessionStart {
                messages: vec![message],
                config,
                cancelled,
                reply,
            }
        };
        inner.execute_chat_barrier(
            cmd,
            SchedulerOwnerContext {
                owner_sequences: &mut sequences,
                owner_states: &mut states,
                next_seq_id: &mut next,
            },
        );
        let outcome = if streaming {
            let mut last = None;
            while let Ok(chunk) = stream_rx.try_recv() {
                let failed = chunk.is_err();
                last = Some(chunk.map(|_| ()));
                if failed {
                    break;
                }
            }
            last.unwrap()
        } else {
            rx.try_recv().unwrap().map(|_| ())
        };
        (outcome, sequences.clone(), states.clone())
    };
    for streaming in [false, true] {
        let (outcome, owners, _) = turn(&mut inner, true, streaming);
        let reason = outcome.expect_err("ownerless MTP must not decode").reason;
        assert!(
            reason.starts_with("qwen4_exp runs enableMtp only on its shared scheduler"),
            "{reason}"
        );
        assert_eq!(
            reason.contains("MLX_SERVE_FORCE_SERIAL"),
            HybridSchedulerState::<Inner>::force_serial(),
            "{reason}"
        );
        assert!(owners.is_empty(), "a refused turn leaves no owner");
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .live_seq_ids()
                .is_empty()
        );
    }
    // The same ownerless request without MTP completes, so the refusal above
    // is the MTP gate, not a fixture that cannot run a turn.
    let (outcome, _, live) = turn(&mut inner, false, false);
    outcome.unwrap();
    let history = live[""].clone();
    assert!(!history.is_empty());
    // A refusal happens before prefill and keeps the live legacy session.
    for streaming in [false, true] {
        let (outcome, _, after) = turn(&mut inner, true, streaming);
        assert!(outcome.is_err());
        assert_eq!(after[""], history);
    }
}

#[derive(Clone, Copy, Debug)]
enum TurnKind {
    Start,
    Continue,
    ContinueTool,
    StreamContinue,
    StreamContinueTool,
}

/// A page pool of 6 blocks (8,448 B each: K/V and the index plane). A
/// 120-token MTP start needs 4 blocks of
/// pages but 88,800 B of recurrent row and draft state, which the pool must
/// not be charged for: on the real model that charge refused every MTP
/// prompt above ~7.5k tokens ("max pool holds 1365").
/// MUTATION: charge draft state to the pool again (override
/// `scheduled_draft_state_bytes` in qwen4's scheduler impl with
/// `memory::draft_state_bytes`); the start is refused with "max pool holds 6"
/// and the `unwrap` of the turn fails.
#[test]
fn mtp_turn_near_the_context_limit_is_admitted_against_pages_only() {
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, HybridSchedulerState, reservation_fits_empty_pool,
    };
    let mut inner = tiny_inner();
    let c = inner.decoder.config.clone();
    inner.decoder.paged = Some(paged::create_with_blocks(&c, 6, 6).unwrap());
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let adapter = state.inner.decoder.paged.as_ref().unwrap();
    let (blocks, bytes_per_block) = (adapter.block_capacity(), adapter.bytes_per_block().unwrap());
    assert_eq!((blocks, bytes_per_block), (6, 8_448));
    let max_new_tokens = 120;
    let requested = mlx_core::engine::scheduler::scheduled_materialized_tokens(1, max_new_tokens);
    let pages = requested.div_ceil(adapter.block_size());
    let state_bytes =
        memory::row_state_bytes(&c) + memory::draft_state_bytes(&c, u64::from(requested));
    assert!(reservation_fits_empty_pool(
        pages,
        blocks,
        bytes_per_block,
        0
    ));
    assert!(
        !reservation_fits_empty_pool(pages, blocks, bytes_per_block, state_bytes),
        "{state_bytes} B of row and draft state beside {pages} pages must overflow the pool, or this test proves nothing"
    );
    let capacity = state.inner.scheduled_state_capacity().unwrap();
    assert!(capacity.held == 0 && state_bytes <= capacity.budget);
    let (_, cycles) = drive_turn(
        &mut state,
        TurnKind::Start,
        true,
        max_new_tokens as i32,
        Some("long"),
    )
    .unwrap();
    assert!(cycles.is_some_and(|n| n > 0), "{cycles:?}");
    assert_eq!(state.owner_sequences.len(), 1);
}

/// An AR turn grows the pool to its maximum, and the state budget charges
/// every block it holds. An MTP start after it takes the free extents back (Splash
/// `Cache::takeReclaim`) instead of refusing state the cut would cover: its
/// candidate is above the budget at the grown pool and within it at the
/// runway. MUTATION: return false from qwen4's
/// `reclaim_for_scheduled_state`; the MTP start fails with "qwen4_exp working
/// memory: this turn needs ...".
#[test]
fn mtp_start_after_a_long_ar_turn_takes_back_the_pool_growth() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    const RUNWAY: u32 = 1;
    const MAX: u32 = 4;
    let mut inner = tiny_inner();
    let c = inner.decoder.config.clone();
    let mut pool = paged::create_with_blocks(&c, RUNWAY, MAX).unwrap();
    pool.set_extent_growth(1);
    let physical = pool.bytes_per_block().unwrap();
    inner.decoder.paged = Some(pool);
    let chunk = inner.decoder.prefill_chunk_size;
    inner.decoder.prefill_window_pin = Some(chunk);
    let transient = memory::prefill_scratch(&c, chunk, inner.decoder.context_window);
    let mtp_new = 20;
    let requested = mlx_core::engine::scheduler::scheduled_materialized_tokens(1, mtp_new);
    let candidate =
        memory::row_state_bytes(&c) + memory::draft_state_bytes(&c, u64::from(requested));
    let charge = |total: u32| memory::PoolCharge {
        total_blocks: u64::from(total),
        max_blocks: u64::from(MAX),
        physical_block_bytes: physical,
        growth_copy_bytes: u64::from(total) * physical
            / (mlx_core::models::qwen4_exp::load_plan::full_attention_layers(&c) as u64).max(1),
    };
    let dynamic = candidate + transient + charge(MAX).bytes() - 1;
    let budget = |total: u32| memory::scheduled_state_budget(dynamic, transient, &charge(total));
    assert!(
        budget(MAX) < candidate && candidate <= budget(RUNWAY),
        "the MTP candidate {candidate} B must exceed the grown pool's budget {} B and fit the runway's {} B, or this test proves nothing",
        budget(MAX),
        budget(RUNWAY)
    );
    inner.memory_plan = mlx_core::engine::memory_plan::MemoryPlan::with_dynamic(dynamic);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    // On a load with the MTP head the AR prefill is charged its draft
    // history too: its turn stays within the runway's budget.
    drive_turn(&mut state, TurnKind::Start, false, 60, Some("ar")).unwrap();
    // The fixture stops long before its window; the rest of a long turn's
    // growth is taken directly.
    let pool = state.inner.decoder.paged.as_mut().unwrap();
    let grown = pool.block_capacity();
    assert!(grown > RUNWAY, "the AR turn must grow the pool");
    assert!(pool.try_grow_pool(MAX - grown));
    assert_eq!(pool.block_capacity(), MAX);
    let (_, cycles) = drive_turn(
        &mut state,
        TurnKind::Start,
        true,
        mtp_new as i32,
        Some("mtp"),
    )
    .unwrap();
    assert!(cycles.is_some_and(|n| n > 0), "{cycles:?}");
    assert!(state.inner.decoder.paged.as_ref().unwrap().block_capacity() < MAX);
}

/// `scheduled_state_budget_at_pool_blocks` uses Qwen4's exact `PoolCharge`
/// formula — including the below-ceiling growth-copy charge (`total * physical
/// / full_layers`) and dropping it to 0 at `max_blocks` — and matches the live
/// `scheduled_state_capacity().budget` both below and at the pool ceiling.
#[test]
fn scheduled_state_budget_at_pool_blocks_matches_live_budget_below_and_at_ceiling() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    const RUNWAY: u32 = 2;
    const MID: u32 = 4;
    const MAX: u32 = 6;
    let mut inner = tiny_inner();
    let c = inner.decoder.config.clone();
    let full_layers = mlx_core::models::qwen4_exp::load_plan::full_attention_layers(&c) as u64;
    assert!(full_layers >= 1);
    let mut pool = paged::create_with_blocks(&c, RUNWAY, MAX).unwrap();
    pool.set_extent_growth(1);
    pool.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let physical = pool.bytes_per_block().unwrap();
    inner.decoder.paged = Some(pool);
    let transient = memory::prefill_scratch(
        &c,
        inner.decoder.prefill_chunk_size,
        inner.decoder.context_window,
    );
    let dynamic = transient + u64::from(MAX) * physical * 4;
    inner.memory_plan = mlx_core::engine::memory_plan::MemoryPlan::with_dynamic(dynamic);

    let budget_at_runway = inner.scheduled_state_capacity().unwrap().budget;
    assert_eq!(
        inner.scheduled_state_budget_at_pool_blocks(RUNWAY),
        Some(budget_at_runway)
    );
    let projected_mid = inner
        .scheduled_state_budget_at_pool_blocks(MID)
        .expect("mid budget");
    let projected_max = inner
        .scheduled_state_budget_at_pool_blocks(MAX)
        .expect("max budget");

    // Below ceiling (RUNWAY -> MID): pool charge increases by BOTH physical
    // blocks AND the extra growth-copy charge.
    let copy_at = |total: u32| u64::from(total) * physical / full_layers;
    let expected_mid_drop = u64::from(MID - RUNWAY) * physical + (copy_at(MID) - copy_at(RUNWAY));
    assert!(copy_at(MID) > copy_at(RUNWAY));
    assert_eq!(budget_at_runway - projected_mid, expected_mid_drop);

    // At ceiling (MAX): growth-copy charge drops to 0.
    let expected_max_budget = dynamic - transient - u64::from(MAX) * physical;
    assert_eq!(projected_max, expected_max_budget);

    // Live pool growth to MID and then MAX matches both projections exactly.
    assert!(
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .try_grow_pool(MID - RUNWAY)
    );
    assert_eq!(inner.decoder.paged.as_ref().unwrap().block_capacity(), MID);
    assert_eq!(
        inner.scheduled_state_capacity().unwrap().budget,
        projected_mid
    );

    assert!(
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .try_grow_pool(MAX - MID)
    );
    assert_eq!(inner.decoder.paged.as_ref().unwrap().block_capacity(), MAX);
    assert_eq!(
        inner.scheduled_state_capacity().unwrap().budget,
        projected_max
    );
}

/// Held off-pool state counts every parked or active row, each owner's draft
/// K/V and the verify snapshots of an owner inside an MTP turn; a candidate
/// that already owns a row or a draft frontier is charged only for what it
/// adds.
/// MUTATION: count only `rows` (drop the active row) in
/// `scheduled_state_capacity`; the first `held == row` assertion fails.
#[test]
fn scheduled_state_accounting_counts_rows_and_tracked_drafts() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    let c = inner.decoder.config.clone();
    let row = memory::row_state_bytes(&c);
    let kv = memory::draft_kv_bytes_per_token(&c);
    assert!(row > 0 && kv > 0);
    let held = |inner: &Inner| inner.scheduled_state_capacity().unwrap().held;
    let window = inner.decoder.prefill_slice_size() as u64;
    let waiting = 100.min(window + 1);
    let ar = memory::draft_owner_bytes(&c, 100 - waiting, waiting, false)
        .max(memory::draft_owner_bytes(&c, 100, 0, false));
    assert_eq!(held(&inner), 0);
    assert_eq!(
        inner.scheduled_state_candidate_bytes(1, 100, false),
        row + ar
    );
    let index = memory::draft_index_bytes_per_token(&c);
    assert_eq!(
        inner.scheduled_state_candidate_bytes(1, 100, true),
        row + memory::draft_state_bytes(&c, 100) + 100 * index
    );
    inner.activate_paged_seq(1).unwrap();
    assert_eq!(held(&inner), row);
    assert_eq!(inner.scheduled_state_candidate_bytes(1, 100, false), ar);
    assert_eq!(
        inner.scheduled_state_candidate_bytes(2, 100, false),
        row + ar
    );
    inner.begin_mtp(1, 0).unwrap();
    let prompt = [3, 9, 5, 2, 7, 11, 12, 8];
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    let frontier = prompt.len() as u64;
    // Nothing is cached yet: the trusted rows and the seed wait as hidden rows.
    assert_eq!(inner.mtp.draft_rows(1), Some((0, prompt.len() - 1)));
    let tracked = memory::draft_owner_bytes(&c, 0, frontier, true);
    let parked = memory::draft_owner_bytes(&c, 0, frontier, false);
    assert_eq!(held(&inner), row + tracked);
    assert_eq!(
        inner.scheduled_state_candidate_bytes(1, 100, true),
        memory::draft_state_bytes(&c, 100 - frontier) + (100 - frontier) * index
    );
    inner.release_scheduled_speculation(1);
    assert_eq!(held(&inner), row + parked);
    inner.park_active_scheduled_recurrent().unwrap();
    assert_eq!(held(&inner), row + parked);
    inner.activate_paged_seq(2).unwrap();
    assert_eq!(held(&inner), 2 * row + parked);
    inner.release_scheduled_recurrent_for(1);
    assert_eq!(held(&inner), row);
}

/// Two MTP owners whose turns end right after a prefill that left width-1
/// trusted rows waiting (nothing proposed): the parked owners keep those BF16
/// hidden rows and the seed, nothing is flushed at parking, and the held
/// state charges the rows at their hidden size with no draft K/V for them,
/// so a third owner is admitted against what the rows really hold.
/// MUTATION: charge waiting rows as draft K/V in
/// `draft_owner_bytes`; the held assertions fail.
#[test]
fn parked_mtp_owners_charge_their_waiting_hidden_rows() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledStateCapacity, ScheduledStateFit, scheduled_state_fit,
    };
    let mut inner = tiny_inner();
    let c = inner.decoder.config.clone();
    let width = 8usize;
    inner.decoder.prefill_window_pin = Some(width);
    inner.decoder.prefill_chunk_size = width;
    let row = memory::row_state_bytes(&c);
    let hidden = memory::draft_hidden_row_bytes(&c);
    assert!(hidden > 0);
    let held = |inner: &Inner| inner.scheduled_state_capacity().unwrap().held;
    let prompt: Vec<u32> = (0..width as u32).map(|i| (i * 5 + 3) % 60).collect();
    for seq in [1u32, 2] {
        inner.activate_paged_seq(seq).unwrap();
        inner.begin_mtp(seq, 0).unwrap();
        let prefix = inner
            .prime_prefix_state(&prompt, false, 32, &[], 0)
            .unwrap();
        inner
            .paged_prefill(
                &prompt,
                &prefix,
                Stream::default(mlx_core::stream::DeviceType::Gpu),
            )
            .unwrap();
        assert_eq!(
            inner.mtp.draft_rows(seq),
            Some((0, width - 1)),
            "width - 1 trusted rows wait beside the seed; the draft cache is empty"
        );
        inner.release_scheduled_speculation(seq);
        assert_eq!(
            inner.mtp.draft_rows(seq),
            Some((0, width - 1)),
            "parking flushes nothing"
        );
        inner.park_active_scheduled_recurrent().unwrap();
    }
    let parked = width as u64 * hidden;
    assert_eq!(
        parked,
        memory::draft_owner_bytes(&c, 0, width as u64, false)
    );
    assert_eq!(held(&inner), 2 * (row + parked));
    let candidate = inner.scheduled_state_candidate_bytes(3, width as u32, true);
    let capacity = |budget: u64| {
        Some(ScheduledStateCapacity {
            budget,
            held: held(&inner),
        })
    };
    assert_eq!(
        scheduled_state_fit(capacity(2 * (row + parked) + candidate), 0, candidate),
        ScheduledStateFit::Fits
    );
    assert_eq!(
        scheduled_state_fit(capacity(2 * (row + parked) + candidate - 1), 0, candidate),
        ScheduledStateFit::AfterReclaim,
        "one byte under what the parked rows hold must wait for reclaim"
    );
}

/// Two MTP owners queued in one drive pass, before any scheduler step. The
/// first owner's draft state does not exist until its first prefill chunk, so
/// only the reservation kept on its waiting turn can make the second owner
/// defer. The budget is shrunk through the prefill window to the shape of two
/// Flash Next owners
/// (`crate::load_plan::tests::flash_next_scheduled_state_budget_holds_one_long_mtp_owner`):
/// two rows and one draft fit, two drafts do not.
/// MUTATION: drop `outstanding_bytes` from the sum in `scheduled_state_fit`;
/// both owners are admitted in the first pass and `live_turns() == 1` fails.
#[test]
fn queued_mtp_owner_keeps_its_draft_reservation_until_its_owner_exists() {
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
    use mlx_core::model_thread::LoopControl;
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let c = state.inner.decoder.config.clone();
    let max_new_tokens = 120;
    let requested = mlx_core::engine::scheduler::scheduled_materialized_tokens(1, max_new_tokens);
    let row = memory::row_state_bytes(&c);
    let draft = memory::draft_state_bytes(&c, u64::from(requested));
    let target = 4 * row + draft;
    let mut budget_at = |chunk: usize| {
        state.inner.decoder.prefill_chunk_size = chunk;
        state.inner.scheduled_state_capacity().unwrap().budget
    };
    let (mut lo, mut hi) = (1usize, 1usize << 31);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if budget_at(mid) <= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    // Every turn open re-derives the window from the plan; the pin keeps
    // the shrunk budget through both admissions.
    state.inner.decoder.prefill_window_pin = Some(lo);
    state.inner.decoder.prefill_chunk_size = lo;
    let capacity = state.inner.scheduled_state_capacity().unwrap();
    assert_eq!(capacity.held, 0);
    let budget = capacity.budget;
    assert!(
        2 * row + draft <= budget && budget < 2 * row + 2 * draft,
        "budget {budget} B must admit two rows and one draft ({} B) but not two drafts ({} B)",
        2 * row + draft,
        2 * row + 2 * draft
    );
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (first, mut first_reply) =
        turn_command(TurnKind::Start, true, max_new_tokens as i32, Some("first"));
    let (second, mut second_reply) =
        turn_command(TurnKind::Start, true, max_new_tokens as i32, Some("second"));
    assert!(sender.send(first).is_ok() && sender.send(second).is_ok());
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert_eq!(
        state.live_turns(),
        1,
        "the second owner must wait for the first owner's draft reservation"
    );
    assert!(state.has_prepared_waiting());
    assert!(second_reply.poll().is_none());
    let (first_text, first_cycles) =
        finish_turn(&mut state, &mut receiver, &mut first_reply).unwrap();
    assert!(first_cycles.is_some_and(|n| n > 0), "{first_cycles:?}");
    let (second_text, second_cycles) =
        finish_turn(&mut state, &mut receiver, &mut second_reply).unwrap();
    assert!(second_cycles.is_some_and(|n| n > 0), "{second_cycles:?}");
    assert_eq!(second_text, first_text);
    assert_eq!(state.owner_sequences.len(), 2);
}

/// A preempted MTP turn drops its row and draft owner and re-admits both on
/// resume. The resume sizes the draft state from the turn's token bound, not
/// from its block reservation: an on-demand block reservation covers the
/// prompt plus one growth block, and a turn re-admitted
/// at that size would grow its draft frontier beside owners the full bound
/// defers. The turn is admitted with the full-ISL reservation and shrunk to
/// the partial shape before the preemption.
/// MUTATION: size the resume candidate from
/// `block_reservation_total * block_size` again in `try_resume_preempted`;
/// the resumed turn carries `row + draft(64 tokens)` and the
/// `scheduled_state_bytes` assertion after the resume fails.
#[test]
fn resumed_mtp_turn_keeps_the_draft_reservation_of_its_token_bound() {
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
    use mlx_core::engine::scheduler::TurnStatus;
    use mlx_core::model_thread::LoopControl;
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let c = state.inner.decoder.config.clone();
    let max_new_tokens = 120;
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (command, mut reply) = turn_command(TurnKind::Start, true, max_new_tokens, Some("owner"));
    assert!(sender.send(command).is_ok());
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    let seq = state.owner_sequences["owner"];
    let turn = state.turn_mut(seq).unwrap();
    assert_eq!(turn.status, TurnStatus::Running);
    let prompt_tokens = turn.payload.prompt_tokens.len() as u32;
    let requested = mlx_core::engine::scheduler::scheduled_materialized_tokens(
        prompt_tokens,
        max_new_tokens as u32,
    );
    let reserved = memory::row_state_bytes(&c)
        + memory::draft_state_bytes(&c, u64::from(requested))
        + u64::from(requested) * memory::draft_index_bytes_per_token(&c);
    assert_eq!(turn.scheduled_state_bytes, reserved);
    turn.block_reservation_total = prompt_tokens.div_ceil(turn.block_size) + 1;
    let partial = turn.block_reservation_total * turn.block_size;
    assert!(
        partial < requested,
        "a {partial}-token block reservation must undercut the {requested}-token bound, or this test proves nothing"
    );
    assert!(state.preempt_running(seq));
    assert!(
        state.turn_mut(seq).unwrap().scheduled_state_bytes == reserved
            && state.inner.scheduled_state_capacity().unwrap().held == 0,
        "preemption releases the row and the draft owner"
    );
    state.resume_preempted();
    let turn = state.turn_mut(seq).unwrap();
    assert_eq!((turn.status, turn.preemptions), (TurnStatus::Waiting, 1));
    assert_eq!(turn.scheduled_state_bytes, reserved);
    let (text, cycles) = finish_turn(&mut state, &mut receiver, &mut reply).unwrap();
    assert!(cycles.is_some_and(|n| n > 0), "{cycles:?}");
    let (control, _) = drive_turn(
        &mut state,
        TurnKind::Start,
        true,
        max_new_tokens,
        Some("control"),
    )
    .unwrap();
    assert_eq!(text, control);
}

/// Splash `Engine::stop` on a lane that is not in flight: a stop that reaches
/// a preempted turn which generated tokens ends it as a completion ("stop"),
/// not as the cancelled error.
///
/// Mutation: `stop_vacates` returns false; the resume fails the turn with
/// the cancelled error.
#[test]
fn a_stop_on_a_preempted_turn_finishes_stop() {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;
    use mlx_core::model_thread::LoopControl;
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let (plumbing, mut rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
    let message: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": "a"})).unwrap();
    let config = mlx_core::engine::types::ChatConfig {
        max_new_tokens: Some(40),
        temperature: Some(0.0),
        enable_mtp: Some(false),
        max_consecutive_tokens: Some(0),
        max_ngram_repeats: Some(0),
        cache_owner_id: Some("owner".to_string()),
        ..Default::default()
    };
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let command = ChatCmd::StreamSessionStart {
        messages: vec![message],
        config,
        stream_tx: plumbing.stream_tx.clone(),
        cancelled: plumbing.cancelled.clone(),
    };
    assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    let mut seq = None;
    for _ in 0..64 {
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        seq = state.owner_sequences.get("owner").copied();
        if let Some(seq) = seq
            && state
                .turn_mut(seq)
                .is_some_and(|turn| turn.payload.generated_tokens.len() >= 2)
        {
            break;
        }
    }
    let seq = seq.unwrap();
    assert!(state.turn_mut(seq).unwrap().payload.generated_tokens.len() >= 2);
    assert!(state.preempt_running(seq));
    plumbing.handle.stop();
    state.resume_preempted();
    drop(plumbing);
    let mut done = None;
    while let Ok(chunk) = rx.try_recv() {
        let chunk = chunk.unwrap_or_else(|error| panic!("stopped turn failed: {}", error.reason));
        if chunk.done {
            done = Some(chunk);
        }
    }
    let done = done.expect("the stopped turn sent no done chunk");
    assert_eq!(done.finish_reason.as_deref(), Some("stop"));
    assert!(done.num_tokens.is_some_and(|tokens| tokens >= 2));
    assert!(!state.owner_sequences.contains_key("owner"));
}

/// Splash `Engine::stop` settles a lane with generated tokens as `Stop` in
/// any phase: a stop that lands after the step's cancel snapshot, while the
/// preempted turn replays its prefill, cancels the replay slice from the live
/// flag and still ends the turn "stop".
///
/// Mutation F1: the failed replay slice ignores the stop; the turn fails with
/// "prefill cancelled".
#[test]
fn a_stop_inside_a_replay_prefill_slice_finishes_stop() {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;
    use mlx_core::model_thread::LoopControl;
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let (plumbing, mut rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
    let message: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": "a"})).unwrap();
    let config = mlx_core::engine::types::ChatConfig {
        max_new_tokens: Some(40),
        temperature: Some(0.0),
        enable_mtp: Some(false),
        max_consecutive_tokens: Some(0),
        max_ngram_repeats: Some(0),
        cache_owner_id: Some("owner".to_string()),
        ..Default::default()
    };
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let command = ChatCmd::StreamSessionStart {
        messages: vec![message],
        config,
        stream_tx: plumbing.stream_tx.clone(),
        cancelled: plumbing.cancelled.clone(),
    };
    assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    let mut seq = None;
    for _ in 0..64 {
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        seq = state.owner_sequences.get("owner").copied();
        if let Some(seq) = seq
            && state
                .turn_mut(seq)
                .is_some_and(|turn| turn.payload.generated_tokens.len() >= 2)
        {
            break;
        }
    }
    let seq = seq.unwrap();
    assert!(state.turn_mut(seq).unwrap().payload.generated_tokens.len() >= 2);
    assert!(state.preempt_running(seq));
    state.resume_preempted();
    assert!(
        state
            .turn_mut(seq)
            .is_some_and(|turn| turn.payload.preemption_replay.is_some()),
        "the resumed turn does not replay"
    );
    let handle = &plumbing.handle;
    assert!(state.step_after_snapshot(|| handle.stop()));
    drop(plumbing);
    let mut done = None;
    while let Ok(chunk) = rx.try_recv() {
        let chunk = chunk.unwrap_or_else(|error| panic!("stopped turn failed: {}", error.reason));
        if chunk.done {
            done = Some(chunk);
        }
    }
    let done = done.expect("the stopped turn sent no done chunk");
    assert_eq!(done.finish_reason.as_deref(), Some("stop"));
    assert!(done.num_tokens.is_some_and(|tokens| tokens >= 2));
    assert!(!state.owner_sequences.contains_key("owner"));
}

/// Drives one turn without a `cacheOwnerId` through the scheduler and returns
/// its text and MTP cycle count.
fn drive_ownerless_turn(
    state: &mut mlx_core::engine::hybrid_scheduler::HybridSchedulerState<Inner>,
    kind: TurnKind,
    enable_mtp: bool,
) -> Result<(String, Option<u32>)> {
    drive_turn(state, kind, enable_mtp, 8, None)
}

/// Drives one turn through the scheduler and returns its text and MTP cycle
/// count.
fn drive_turn(
    state: &mut mlx_core::engine::hybrid_scheduler::HybridSchedulerState<Inner>,
    kind: TurnKind,
    enable_mtp: bool,
    max_new_tokens: i32,
    cache_owner_id: Option<&str>,
) -> Result<(String, Option<u32>)> {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (command, mut reply) = turn_command(kind, enable_mtp, max_new_tokens, cache_owner_id);
    assert!(sender.send(command).is_ok());
    finish_turn(state, &mut receiver, &mut reply)
}

type CommandReceiver = tokio::sync::mpsc::UnboundedReceiver<
    mlx_core::engine::model_command::ModelCommand<std::convert::Infallible>,
>;

/// Drives the scheduler until `reply` resolves.
fn finish_turn(
    state: &mut mlx_core::engine::hybrid_scheduler::HybridSchedulerState<Inner>,
    receiver: &mut CommandReceiver,
    reply: &mut TurnReply,
) -> Result<(String, Option<u32>)> {
    use mlx_core::model_thread::LoopControl;
    for _ in 0..1024 {
        if let Some(result) = reply.poll() {
            return result;
        }
        assert!(matches!(state.drive(receiver), LoopControl::Continue));
    }
    panic!("the {:?} turn did not finish", reply.kind);
}

struct TurnReply {
    kind: TurnKind,
    rx: tokio::sync::oneshot::Receiver<Result<mlx_core::engine::types::ChatResult>>,
    stream_rx: tokio::sync::mpsc::Receiver<Result<mlx_core::engine::types::ChatStreamChunk>>,
    streamed: String,
}

impl TurnReply {
    /// The turn's text and MTP cycle count once it has replied.
    fn poll(&mut self) -> Option<Result<(String, Option<u32>)>> {
        while let Ok(chunk) = self.stream_rx.try_recv() {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(error) => return Some(Err(error)),
            };
            self.streamed.push_str(&chunk.text);
            if chunk.done {
                return Some(Ok((
                    std::mem::take(&mut self.streamed),
                    chunk.performance.and_then(|p| p.mtp_cycles),
                )));
            }
        }
        match self.rx.try_recv() {
            Ok(Ok(result)) => Some(Ok((
                result.text,
                result.performance.and_then(|p| p.mtp_cycles),
            ))),
            Ok(Err(error)) => Some(Err(error)),
            Err(_) => None,
        }
    }
}

/// One chat command for the scheduler and the handle its reply arrives on.
fn turn_command(
    kind: TurnKind,
    enable_mtp: bool,
    max_new_tokens: i32,
    cache_owner_id: Option<&str>,
) -> (
    mlx_core::engine::model_command::ModelCommand<std::convert::Infallible>,
    TurnReply,
) {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::model_command::ModelCommand;
    let message = |role: &str| -> mlx_core::tokenizer::ChatMessage {
        serde_json::from_value(serde_json::json!({"role": role, "content": "a"})).unwrap()
    };
    let messages = match kind {
        TurnKind::Start => vec![message("user")],
        TurnKind::Continue | TurnKind::StreamContinue => {
            vec![message("user"), message("assistant"), message("user")]
        }
        TurnKind::ContinueTool | TurnKind::StreamContinueTool => {
            vec![message("user"), message("assistant"), message("tool")]
        }
    };
    let config = mlx_core::engine::types::ChatConfig {
        max_new_tokens: Some(max_new_tokens),
        temperature: Some(0.0),
        enable_mtp: Some(enable_mtp),
        mtp_depth: Some(2),
        mtp_adaptive_depth: Some(false),
        report_performance: Some(true),
        cache_owner_id: cache_owner_id.map(str::to_owned),
        ..Default::default()
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    let (reply, rx) = tokio::sync::oneshot::channel();
    let (stream_tx, stream_rx) = mlx_core::model_thread::stream_channel(256);
    let command = match kind {
        TurnKind::Start => ChatCmd::SessionStart {
            messages,
            config,
            reply,
            cancelled,
        },
        TurnKind::Continue => ChatCmd::SessionContinue {
            messages,
            config,
            reply,
            cancelled,
        },
        TurnKind::ContinueTool => ChatCmd::SessionContinueTool {
            messages,
            config,
            reply,
            cancelled,
        },
        TurnKind::StreamContinue => ChatCmd::StreamSessionContinue {
            messages,
            config,
            stream_tx,
            cancelled,
        },
        TurnKind::StreamContinueTool => ChatCmd::StreamSessionContinueTool {
            messages,
            config,
            stream_tx,
            cancelled,
        },
    };
    (
        ModelCommand::from_chat(command),
        TurnReply {
            kind,
            rx,
            stream_rx,
            streamed: String::new(),
        },
    )
}

/// An ownerless `enableMtp` start or continuation (sync, streaming, tool)
/// runs native MTP on the scheduler as the empty owner, the session ownerless
/// exclusive turns already keep: an ownerless AR turn in between reuses that
/// owner, and repeated requests never add an owner or a parked row.
///
/// MUTATION: drop `ownerless_speculation_is_scheduled` from the lane choice in
/// `HybridSchedulerState::drive`; the MTP start then takes the exclusive lane,
/// is refused, and the first `unwrap` below fails.
/// MUTATION: drop the empty-owner fallback from `owner_known` in
/// `chat_requires_barrier`; the first MTP continuation then takes the
/// exclusive lane, is refused, and its `unwrap` fails.
#[test]
fn ownerless_mtp_turn_runs_on_the_scheduler_as_the_ownerless_session() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let (text, cycles) = drive_ownerless_turn(&mut state, TurnKind::Start, true).unwrap();
    assert!(cycles.is_some_and(|n| n > 0), "{cycles:?}");
    assert_eq!(state.owner_sequences.len(), 1);
    let seq = state.owner_sequences[""];
    let (plain, cycles) = drive_ownerless_turn(&mut state, TurnKind::Start, false).unwrap();
    assert_eq!(cycles, None);
    assert_eq!(plain, text);
    let (again, cycles) = drive_ownerless_turn(&mut state, TurnKind::Start, true).unwrap();
    assert!(cycles.is_some_and(|n| n > 0), "{cycles:?}");
    assert_eq!(again, text);
    for kind in [
        TurnKind::Continue,
        TurnKind::StreamContinue,
        TurnKind::ContinueTool,
        TurnKind::StreamContinueTool,
    ] {
        let (_, cycles) = drive_ownerless_turn(&mut state, kind, true)
            .unwrap_or_else(|error| panic!("{kind:?}: {}", error.reason));
        assert!(cycles.is_some_and(|n| n > 0), "{kind:?}: {cycles:?}");
        assert_eq!(
            state.owner_sequences,
            std::collections::HashMap::from([(String::new(), seq)]),
            "{kind:?}"
        );
        assert_eq!(
            state.inner.rows.len() + usize::from(state.inner.active_seq.is_some()),
            1,
            "{kind:?}"
        );
    }
}

/// Under MLX_SERVE_FORCE_SERIAL every turn takes the exclusive lane, so an
/// ownerless `enableMtp` start or continuation is refused before prefill and
/// the refusal names the switch; an ownerless AR turn still runs.
///
/// MUTATION: never name MLX_SERVE_FORCE_SERIAL in the `run_paged_turn`
/// refusal; the child's `contains` assertions fail.
#[test]
fn forced_serial_refuses_ownerless_mtp_and_names_the_switch() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    const CHILD: &str = "MLX_QWEN4_FORCED_SERIAL_MTP_CHILD";
    const NAME: &str = "tests::forced_serial_refuses_ownerless_mtp_and_names_the_switch";
    if std::env::var_os(CHILD).is_none() {
        // The switch is read from the process environment on every command;
        // a child process keeps it away from concurrent scheduler tests.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME])
            .env(CHILD, "1")
            .env("MLX_SERVE_FORCE_SERIAL", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    assert!(HybridSchedulerState::<Inner>::force_serial());
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let refused = |result: Result<(String, Option<u32>)>| {
        let reason = result.expect_err("ownerless MTP must not decode").reason;
        assert!(reason.contains("MLX_SERVE_FORCE_SERIAL"), "{reason}");
    };
    refused(drive_ownerless_turn(&mut state, TurnKind::Start, true));
    let (_, cycles) = drive_ownerless_turn(&mut state, TurnKind::Start, false).unwrap();
    assert_eq!(cycles, None);
    for kind in [
        TurnKind::Continue,
        TurnKind::StreamContinue,
        TurnKind::ContinueTool,
        TurnKind::StreamContinueTool,
    ] {
        refused(drive_ownerless_turn(&mut state, kind, true));
    }
}

#[test]
fn media_prompt_planning_matches_bounded_processor_grids() {
    use mlx_core::vision::qwen::prompt::{
        IMAGE_TOKEN_ID, compute_image_token_counts_per_image, inject_image_placeholders,
        plan_expanded_image_prompt_len,
    };
    let processor = media::image_processor();
    let images: Vec<Vec<u8>> = [(32, 64), (768, 1024)]
        .into_iter()
        .map(|(w, h)| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(w, h)
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            bytes.into_inner()
        })
        .collect();
    media::IMAGE_LIMITS.validate(&images).unwrap();
    let tokens = [1, IMAGE_TOKEN_ID as u32, 2, IMAGE_TOKEN_ID as u32, 3];
    let planned = plan_expanded_image_prompt_len(&processor, 2, &tokens, &images).unwrap();
    let processed = processor
        .process_many(&images.iter().map(Vec::as_slice).collect::<Vec<_>>())
        .unwrap();
    let counts = compute_image_token_counts_per_image(&processed.grid_thw(), 2).unwrap();
    assert_eq!(
        planned,
        inject_image_placeholders(&tokens, &counts).unwrap().len()
    );
    assert!(planned > tokens.len());
    assert!(counts.iter().all(|&count| count <= 256));
}

#[test]
fn gguf_extension_case_preserves_checkpoint_loading() {
    let expected = weights::Store::open_fixture(&fixture().join("model.gguf"), None).unwrap();
    let mut expected = decoder::Decoder::new(gguf::config(&expected).unwrap(), expected).unwrap();
    let logits = expected.step(3).unwrap().to_float32().unwrap().to_vec();
    for extension in ["GGUF", "GgUf"] {
        let dir = Temp::new();
        let path = dir.0.join(format!("model.{extension}"));
        std::fs::copy(fixture().join("model.gguf"), &path).unwrap();
        let store = weights::Store::open_fixture(&path, None).unwrap();
        assert!(store.gguf);
        assert_eq!(store.bytes_read, 0);
        let mut model = decoder::Decoder::new(gguf::config(&store).unwrap(), store).unwrap();
        assert_eq!(
            model.step(3).unwrap().to_float32().unwrap().to_vec(),
            logits
        );
    }
}

#[test]
fn advertised_scheduler_capacity_respects_forced_serial() {
    const CHILD: &str = "MLX_QWEN4_CAPACITY_TEST_CHILD";
    if let Ok(expected) = std::env::var(CHILD) {
        assert_eq!(scheduler_capacity(), expected.parse::<u32>().unwrap());
        return;
    }
    // Each process reads the engine's real environment policy with a fresh
    // OnceLock, without mutating the environment of concurrent GPU tests.
    for (serial, configured, expected) in [
        ("1", "4", "1"),
        (" TRUE ", "3", "1"),
        ("yes", "4", "1"),
        ("on", "4", "1"),
        ("0", "3", "3"),
        ("false", "8", "4"),
        ("", "2", "2"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::advertised_scheduler_capacity_respects_forced_serial",
            ])
            .env(CHILD, expected)
            .env("MLX_SERVE_FORCE_SERIAL", serial)
            .env("MLX_SCHED_MAX_NUM_SEQS", configured)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "serial={serial:?}, capacity={configured}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn singleton_decoder_matches_mlx_vlm_across_sparse_attention_and_eos() {
    let path = fixture();
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let config = config::Config::parse(&raw).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("oracle.json")).unwrap()).unwrap();
    let store = weights::Store::open_fixture(&path, None).unwrap();
    assert_eq!(store.bytes_read, 0);
    let mut model = decoder::Decoder::new(config, store).unwrap();
    for (i, t) in oracle["tokens"].as_array().unwrap().iter().enumerate() {
        let actual = model
            .step(t.as_u64().unwrap() as u32)
            .unwrap()
            .to_float32()
            .unwrap();
        let expected = oracle["logits"][i].as_array().unwrap();
        let diff = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
            .fold(0f32, f32::max);
        assert!(diff < 0.0001, "token {i}: max absolute logit error {diff}");
    }
    assert!(model.weights.peak_cache_bytes <= weights::CACHE_BYTES);
    model.reset();
    assert!(model.history.is_empty());
    let first = model.step(3).unwrap().to_float32().unwrap();
    let expected = oracle["logits"][0].as_array().unwrap();
    assert!(
        first
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b.as_f64().unwrap() as f32).abs() < 0.0001)
    );
}

#[test]
fn interrupted_token_discards_partial_layer_state_and_can_restart() {
    let path = fixture();
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let mut model = decoder::Decoder::new(
        config::Config::parse(&raw).unwrap(),
        weights::Store::open_fixture(&path, None).unwrap(),
    )
    .unwrap();
    let expected = model.step(3).unwrap().to_float32().unwrap();
    // Fail after layer 0 has already advanced, with a populated prior prefix.
    let key = "layers.1.attn_hyper_connection.hc_norm.weight";
    let removed = model.weights.tensors.remove(key).expect("fixture norm");
    // A shape-independent missing descriptor still fails even if weights were cached.
    assert!(model.step(9).is_err());
    assert!(model.history.is_empty());
    model.weights.tensors.insert(key.into(), removed);
    let restarted = model.step(3).unwrap().to_float32().unwrap();
    assert_eq!(&*expected, &*restarted);

    // A cancel interrupts a prefill pass; a decode pass ends at its boundary.
    let flag = Arc::new(AtomicBool::new(true));
    model.cancelled = Some(flag.clone());
    assert!(model.prefill_chunk(&[9], None, false).is_err());
    assert!(model.history.is_empty());
    flag.store(false, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(&*model.step(3).unwrap().to_float32().unwrap(), &*expected);
}

#[test]
fn rejects_invalid_dimensions_before_model_construction() {
    let mut raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture().join("config.json")).unwrap()).unwrap();
    raw["text_config"]["num_experts_per_tok"] = serde_json::json!(100);
    assert!(config::Config::parse(&raw).is_err());
    raw["text_config"]["num_experts_per_tok"] = serde_json::json!(2);
    raw["text_config"]["linear_num_key_heads"] = serde_json::json!(0);
    assert!(config::Config::parse(&raw).is_err());
}

#[test]
fn rejects_out_of_range_ssd_reads() {
    let mut store = weights::Store::open_fixture(&fixture(), None).unwrap();
    assert!(store.read("embed_tokens.weight", 64, 1).is_err());
    assert!(store.read("embed_tokens.weight", usize::MAX, 2).is_err());
    assert_eq!(store.bytes_read, 0);
}

#[test]
fn gguf_layout_matches_safetensors_oracle() {
    let path = fixture();
    let store = weights::Store::open_fixture(&path.join("model.gguf"), None).unwrap();
    let config = gguf::config(&store).unwrap();
    let mut model = decoder::Decoder::new(config, store).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("oracle.json")).unwrap()).unwrap();
    for (i, t) in oracle["tokens"].as_array().unwrap().iter().enumerate() {
        let actual = model
            .step(t.as_u64().unwrap() as u32)
            .unwrap()
            .to_float32()
            .unwrap();
        let expected = oracle["logits"][i].as_array().unwrap();
        let diff = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
            .fold(0f32, f32::max);
        assert!(
            diff < 0.0001,
            "GGUF token {i}: max absolute logit error {diff}"
        );
    }
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("mlx-qwen4-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Production load, not the real-checkpoint memory oracle: the child gets a
/// fresh HOME and asset root, builds its small direct banks, and leaves no
/// derived weight-pack directory or file behind.
#[test]
fn flash_next_load_writes_no_derived_weight_pack() {
    const CHILD: &str = "MLX_QWEN4_NO_PACK_CHILD";
    const MODEL: &str = "MLX_QWEN4_NO_PACK_MODEL";
    if std::env::var_os(CHILD).is_some() {
        let model_path = std::env::var(MODEL).unwrap();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let model = Qwen4ExpModel::load(model_path, None).await.unwrap();
                let initial = model.residency_info();
                assert!(initial.direct);
                assert!(initial.direct_layers > 0);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    let current = model.residency_info();
                    if current.direct_filled_layers == current.direct_layers
                        && !current.direct_fill_in_progress
                    {
                        break;
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "direct fill did not finish"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                // A detached model thread still dropping its state when the
                // process exits races MLX's static destructors (SIGSEGV).
                model.thread.shutdown_and_join().unwrap();
            });
        return;
    }
    if !mlx_core::utils::gguf_gpu::gpu_repack_available() {
        return;
    }
    let temp = Temp::new();
    let model = temp.0.join("direct.gguf");
    write_direct_gguf_fixture(&model);
    let home = temp.0.join("fresh-research-home");
    let assets = home.join("native-gguf");
    let tmp = temp.0.join("tmp");
    std::fs::create_dir(&tmp).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tests::flash_next_load_writes_no_derived_weight_pack",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env(MODEL, &model)
        .env(memory::FIXTURE_HOST_ENV, "1")
        .env("HOME", &home)
        .env("TMPDIR", &tmp)
        .env("MLX_NATIVE_GGUF_CACHE_DIR", &assets)
        .env_remove("MLX_QWEN4_RESIDENCY")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child load failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        assets.exists(),
        "the small non-weight asset sidecar was not used"
    );
    assert!(!home.join("Library/Caches/mlx-node/qwen4-packed").exists());
    let mut observed = Vec::new();
    let mut pending = vec![home.clone()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy();
            assert!(
                !name.starts_with(".mlx-qwen4-mapped-") && !name.starts_with(".mlx-qwen4-packed-"),
                "derived weight pack written at {}",
                path.display()
            );
            if path.is_dir() {
                pending.push(path.clone());
            } else {
                observed.push(path.strip_prefix(&home).unwrap().display().to_string());
            }
        }
    }
    observed.sort();
    eprintln!("fresh Flash Next load wrote non-weight assets only: {observed:?}");
}

/// Production load of a checkpoint whose `<tool_call>` row is CONTROL: the
/// load fails at the tag check, naming the tag, before it plans memory.
/// MUTATION: the load skips `check_tokenizer_tags` → red.
#[test]
fn load_refuses_a_checkpoint_whose_tool_call_tag_is_control() {
    const CHILD: &str = "MLX_QWEN4_TAG_CHILD";
    const MODEL: &str = "MLX_QWEN4_TAG_MODEL";
    const REFUSED: &str = "qwen4 tag check refused the load: ";
    if std::env::var_os(CHILD).is_some() {
        let model_path = std::env::var(MODEL).unwrap();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                match Qwen4ExpModel::load(model_path, None).await {
                    Ok(model) => {
                        model.thread.shutdown_and_join().unwrap();
                        panic!("a CONTROL <tool_call> row loaded");
                    }
                    Err(error) => println!("{REFUSED}{}", error.reason),
                }
            });
        return;
    }
    let temp = Temp::new();
    let model = temp.0.join("control-tag.gguf");
    write_direct_gguf_fixture_typed(&model, [1, 3, 3, 4, 4, 4]);
    let home = temp.0.join("fresh-research-home");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tests::load_refuses_a_checkpoint_whose_tool_call_tag_is_control",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env(MODEL, &model)
        .env(memory::FIXTURE_HOST_ENV, "1")
        .env("HOME", &home)
        .env("MLX_NATIVE_GGUF_CACHE_DIR", home.join("native-gguf"))
        .env_remove("MLX_QWEN4_RESIDENCY")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let reason = stdout
        .lines()
        .find_map(|line| line.split_once(REFUSED).map(|(_, reason)| reason))
        .unwrap_or_else(|| {
            panic!(
                "the load was not refused:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    assert!(reason.contains("\"<tool_call>\""), "{reason}");
}

fn gguf_string(bytes: &mut Vec<u8>, s: &str) {
    bytes.extend_from_slice(&(s.len() as u64).to_le_bytes());
    bytes.extend_from_slice(s.as_bytes());
}
#[test]
fn q5_1_ssd_rows_preserve_high_bits_and_stored_minimum() {
    let dir = Temp::new();
    let path = dir.0.join("test.gguf");
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    gguf_string(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    gguf_string(&mut b, "qwen4exp");
    gguf_string(&mut b, "expert.weight");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&32u64.to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());
    b.extend_from_slice(&7u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    // Read the second row only; first row has a distinct scale/minimum.
    for (scale, min) in [(0.25f32, 1.0f32), (0.5, -2.0)] {
        b.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        b.extend_from_slice(&half::f16::from_f32(min).to_bits().to_le_bytes());
        b.extend_from_slice(&0xffff0000u32.to_le_bytes());
        for i in 0..16 {
            b.push(i | (i << 4));
        }
    }
    std::fs::write(&path, b).unwrap();
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    let w = store.read("expert.weight", 1, 1).unwrap();
    assert_eq!(&*w.values.shape().unwrap(), [1, 5]);
    let a = w.dense().unwrap().to_float32().unwrap();
    for i in 0..32 {
        assert_eq!(a[i], i as f32 * 0.5 - 2.0);
    }
    assert_eq!(store.bytes_read, 24);
    let x = MxArray::ones(&[1, 32], Some(mlx_core::array::DType::BFloat16)).unwrap();
    assert_eq!(w.linear(&x).unwrap().item_at_float32(0).unwrap(), 184.0);
    let descriptor = store.descriptor("expert.weight").unwrap().clone();
    store.tensors.insert("token_embd.weight".into(), descriptor);
    let row = store.read("token_embd.weight", 1, 1).unwrap();
    assert!(row.scales.is_none(), "retain the computed lookup row");
    assert_eq!(&*row.dense().unwrap().to_float32().unwrap(), &*a);
    let bytes = store.bytes_read;
    assert!(Arc::ptr_eq(
        &row,
        &store.read("token_embd.weight", 1, 1).unwrap()
    ));
    assert_eq!(store.bytes_read, bytes, "warm lookup must not read SSD");
}

/// One prefill-contract case: which fixture (`""` is the F32 root, `bf16`,
/// `bf16/paged`), whether to open its GGUF file (the GGUF layout transforms:
/// split gate/up experts, tiled GDN heads, combined PLE table) or the
/// safetensors directory, and the chunk width.
///
/// The prefill tests below used to run the full fixture x layout x width
/// cross product; each case builds two decoders and forwards the prompt
/// through both, so the grids are now the distinct mechanisms only. With the
/// fixtures' `indexer_budget` of 8 and `indexer_compress_ratio` of 4:
///
/// - width 2: windows shorter than one compressed index block, so the first
///   chunk forms no block and the tail carries across windows; every chunk
///   of the 36-token prompt below the budget takes the dense BF16
///   `attention_window`, the rest the sparse singleton path.
/// - width 7: the first chunk is a dense window (BF16) that splits an index
///   block (7 = 4 + 3); every later chunk is past the budget; a 36-token
///   prompt ends on a 1-token chunk, the singleton `layer` path
///   inside `prefill_chunk`.
/// - width 32: crosses the budget inside one chunk, leaves a 4-token tail;
///   `batched_prefill_*` prepares the fixed projection banks here, the
///   slotted-expert tier.
/// - width 64 / 128: the same banks over a 126-token prompt: two chunks, or
///   one.
struct PrefillCase {
    fixture: &'static str,
    gguf: bool,
    width: usize,
}

impl PrefillCase {
    const fn new(fixture: &'static str, gguf: bool, width: usize) -> Self {
        Self {
            fixture,
            gguf,
            width,
        }
    }

    fn source(&self) -> PathBuf {
        if self.fixture.is_empty() {
            fixture()
        } else {
            fixture().join(self.fixture)
        }
    }

    fn path(&self) -> PathBuf {
        let source = self.source();
        if self.gguf {
            source.join("model.gguf")
        } else {
            source
        }
    }

    fn config(&self) -> config::Config {
        let raw =
            serde_json::from_slice(&std::fs::read(self.source().join("config.json")).unwrap())
                .unwrap();
        config::Config::parse(&raw).unwrap()
    }

    /// One fresh decoder over the checkpoint.
    fn decoder(&self) -> decoder::Decoder {
        let config = self.config();
        let path = self.path();
        decoder::Decoder::new(config, weights::Store::open_fixture(&path, None).unwrap()).unwrap()
    }
}

struct SingletonTrace {
    logits: Vec<Vec<f32>>,
    hidden: Vec<Vec<f32>>,
    cont_36: Option<Vec<f32>>,
    cont_126: Option<Vec<f32>>,
}

/// Cached 1-token-at-a-time reference trace per `(fixture, gguf)`, shared
/// across `batched_prefill_matches_reference_*` and
/// `contiguous_prompt_windows_*`.
fn singleton_trace(case: &PrefillCase, need_126: bool) -> Arc<SingletonTrace> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(&'static str, bool), Arc<SingletonTrace>>>,
    > = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (case.fixture, case.gguf);
    if let Some(trace) = cache.lock().unwrap().get(&key)
        && (!need_126 || trace.cont_126.is_some())
    {
        return Arc::clone(trace);
    }
    let full = need_126
        || matches!(
            key,
            ("", true) | ("bf16", false) | ("bf16/paged", false) | ("bf16/paged", true)
        );
    let repeat = if full { 7 } else { 2 };
    let tokens = [3, 9, 4, 7, 1, 5, 8, 2, 3, 6, 9, 4, 7, 1, 3, 5, 6, 8].repeat(repeat);
    let mut single = case.decoder();
    let mut logits = Vec::with_capacity(tokens.len());
    let mut hidden = Vec::with_capacity(tokens.len());
    let mut cont_36 = None;
    for (i, &token) in tokens.iter().enumerate() {
        let out = single.step(token).unwrap();
        logits.push(out.to_float32().unwrap().to_vec());
        hidden.push(single.last_chunk_hidden[0].to_float32().unwrap().to_vec());
        if i + 1 == 36 && full {
            let saved = single.snapshot();
            cont_36 = Some(single.step(11).unwrap().to_float32().unwrap().to_vec());
            single.restore_state(saved);
        }
    }
    let cont_end = single.step(11).unwrap().to_float32().unwrap().to_vec();
    let cont_126 = if full {
        Some(cont_end)
    } else {
        cont_36 = Some(cont_end);
        None
    };
    let trace = Arc::new(SingletonTrace {
        logits,
        hidden,
        cont_36,
        cont_126,
    });
    let mut map = cache.lock().unwrap();
    Arc::clone(map.entry(key).or_insert(trace))
}

/// The window carry against `step` one token at a time, across the expert
/// tiers the width selects: demand-loaded experts (safetensors' combined
/// `gate_up_proj` and GGUF's split `ffn_gate/up_exps`), and fixed projection
/// banks with slotted experts at width 32, 64 and 128 (a 126-token prompt).
/// The F32 root fixture holds the exact tolerance; BF16 allows the TF32
/// window.
#[test]
fn batched_prefill_matches_reference_across_chunks_sparse_boundaries_and_continuation() {
    for case in [
        PrefillCase::new("", false, 7),
        PrefillCase::new("", true, 32),
        PrefillCase::new("", true, 64),
        PrefillCase::new("bf16", true, 2),
        PrefillCase::new("bf16", true, 7),
        PrefillCase::new("bf16", false, 32),
        PrefillCase::new("bf16/paged", true, 2),
        PrefillCase::new("bf16/paged", true, 32),
        PrefillCase::new("bf16/paged", false, 128),
    ] {
        let (path, width) = (case.path(), case.width);
        let need_126 = width >= 64;
        let trace = singleton_trace(&case, need_126);
        let mut batched = case.decoder();
        if width >= 32 {
            // Assembled fixed projections with demand-loaded experts
            // must preserve the same prompt/continuation contract.
            batched.weights.prepare_fixture_hot().unwrap();
        }
        let tokens = [3, 9, 4, 7, 1, 5, 8, 2, 3, 6, 9, 4, 7, 1, 3, 5, 6, 8].repeat(if need_126 {
            7
        } else {
            2
        });
        let tolerance = if case.fixture.is_empty() {
            0.0001
        } else {
            0.04
        };
        let mut offset = 0;
        for chunk in tokens.chunks(width) {
            offset += chunk.len();
            let got = batched.prefill_chunk(chunk, None, true).unwrap();
            let a = &trace.logits[offset - 1];
            let b = got.to_float32().unwrap();
            let error = a
                .iter()
                .zip(b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(error < tolerance, "{path:?}, width={width}, error={error}");
            assert_eq!(&tokens[..offset], batched.history.as_slice());
        }
        let a = if need_126 {
            trace.cont_126.as_ref().unwrap()
        } else {
            trace.cont_36.as_ref().unwrap()
        };
        let b = batched.step(11).unwrap().to_float32().unwrap();
        let error = a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            error < tolerance,
            "continuation {path:?}, width={width}, error={error}"
        );
    }
}

/// The window carry against `step` one token at a time over a 126-token
/// prompt: logits, history, every retained frontier row, and continuation.
/// A width that opens with a dense sub-budget window (7), one of 32-token
/// windows (32, 32, 32, 30) and the whole prompt as one window; F32 (no
/// dense window) and both BF16 fixtures, both layouts.
#[test]
fn contiguous_prompt_windows_preserve_rows_frontiers_and_continuation() {
    // Largest difference, relative to the reference's largest magnitude.
    let error = |a: &[f32], b: &MxArray| {
        let b = b.to_float32().unwrap();
        assert_eq!(a.len(), b.len());
        let scale = a.iter().fold(1f32, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale
    };
    for case in [
        PrefillCase::new("", true, 7),
        PrefillCase::new("bf16", false, 32),
        PrefillCase::new("bf16/paged", false, 7),
        PrefillCase::new("bf16/paged", true, 128),
    ] {
        let (path, width) = (case.path(), case.width);
        let trace = singleton_trace(&case, true);
        let mut window = case.decoder();
        let tolerance = if case.fixture.is_empty() {
            0.0001
        } else {
            0.04
        };
        let tokens = [3, 9, 4, 7, 1, 5, 8, 2, 3, 6, 9, 4, 7, 1, 3, 5, 6, 8].repeat(7);
        let mut offset = 0;
        for chunk in tokens.chunks(width) {
            let start = offset;
            offset += chunk.len();
            let got = window.prefill_chunk(chunk, None, true).unwrap();
            let e = error(&trace.logits[offset - 1], &got);
            assert!(e < tolerance, "{path:?}, width={width}, error={e}");
            assert_eq!(&tokens[..offset], window.history.as_slice());
            assert_eq!(chunk.len(), window.last_chunk_hidden.len());
            for (j, (a, b)) in trace.hidden[start..offset]
                .iter()
                .zip(&window.last_chunk_hidden)
                .enumerate()
            {
                let e = error(a, b);
                assert!(e < tolerance, "{path:?}, width={width}, row {j}: error={e}");
            }
        }
        let e = error(trace.cont_126.as_ref().unwrap(), &window.step(11).unwrap());
        assert!(
            e < tolerance,
            "continuation {path:?}, width={width}, error={e}"
        );
    }
}

/// The batched rotary tables rotate a window bit for bit like `rope` row by
/// row, over contiguous windows and strided index-block positions, and new
/// positions (another owner) never reuse the previous owner's tables.
#[test]
fn batched_rotary_matches_per_row_rope_across_owner_changes() {
    use mlx_core::array::DType;
    let path = fixture().join("bf16");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let config = config::Config::parse(&raw).unwrap();
    let head = config.head_dim as i64;
    let mut decoder =
        decoder::Decoder::new(config, weights::Store::open_fixture(&path, None).unwrap()).unwrap();
    let mut offset = 0;
    let mut windows: Vec<Vec<usize>> = [3, 7, 2, 17, 3, 4, 28, 32]
        .iter()
        .map(|&count| {
            let window = (offset..offset + count).collect();
            offset += count;
            window
        })
        .collect();
    windows.push((0..6).map(|b| 5 + 4 * b).collect());
    for owner in 0..2i64 {
        decoder.positions = (0..96)
            .map(|p| [p + owner * 100, p / 3 + owner * 10, p / 5 + 3])
            .collect();
        for offsets in &windows {
            let t = offsets.len() as i64;
            let values: Vec<f32> = (0..2 * t * head)
                .map(|i| (i as f32 * 0.37 + owner as f32).sin())
                .collect();
            let x = MxArray::from_float32(&values, &[1, 2, t, head])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let got = decoder.rope_positions(&x, offsets).unwrap();
            let rows = offsets
                .iter()
                .enumerate()
                .map(|(j, &pos)| {
                    decoder
                        .rope_row(&x.slice_axis(2, j as i64, j as i64 + 1).unwrap(), pos)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let want = MxArray::concatenate_many(rows.iter().collect(), Some(2)).unwrap();
            assert_eq!(
                &*got.to_float32().unwrap(),
                &*want.to_float32().unwrap(),
                "owner={owner}, offsets={offsets:?}"
            );
        }
    }
}

#[test]
fn fused_recurrence_matches_f32_reference_and_preserves_snapshot_input() {
    use mlx_core::array::DType;
    let make = |n: usize, shape: &[i64], phase: f32, scale: f32| {
        MxArray::from_float32(
            &(0..n)
                .map(|i| ((i as f32 + phase) * 0.13).sin() * scale)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
    };
    for kd in [32, 128] {
        let q = make(4 * kd, &[1, 4, 1, kd as i64], 0.0, 0.07);
        let k = make(4 * kd, &[1, 4, 1, kd as i64], 3.0, 0.07);
        let v = make(4 * 32, &[1, 4, 32], 5.0, 0.3);
        let decay =
            MxArray::full(&[1, 4, 1, 1], napi::Either::A(0.97), Some(DType::Float32)).unwrap();
        let beta = MxArray::full(&[1, 4, 1], napi::Either::A(0.4), Some(DType::Float32)).unwrap();
        let initial = make(4 * 32 * kd, &[1, 4, 32, kd as i64], 7.0, 0.1);
        let snapshot = initial.to_float32().unwrap().to_vec();
        let mut fused = initial.clone();
        let mut reference = initial.clone();
        for _ in 0..64 {
            let (y, next) = math::recurrent_step(&q, &k, &v, &decay, &beta, &fused).unwrap();
            let (want, next_ref) =
                math::recurrent_step_reference(&q, &k, &v, &decay, &beta, &reference).unwrap();
            for (a, b) in [(&y, &want), (&next, &next_ref)] {
                let a = a.to_float32().unwrap();
                let b = b.to_float32().unwrap();
                let max = a
                    .iter()
                    .zip(b.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(max < 1e-5, "Dk={kd}, recurrence error {max}");
            }
            fused = next;
            reference = next_ref;
        }
        assert_eq!(initial.to_float32().unwrap().as_ref(), snapshot.as_slice());
    }
}

#[test]
fn fused_recurrence_sequence_matches_varying_stepwise_inputs_and_continuation() {
    use mlx_core::array::DType;
    let make = |shape: &[i64], phase: f32, scale: f32| {
        MxArray::from_float32(
            &(0..shape.iter().product::<i64>())
                .map(|i| ((i as f32 + phase) * 0.17).sin() * scale)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
    };
    let mut reference = MxArray::zeros(&[1, 4, 32, 128], Some(DType::Float32)).unwrap();
    let mut fused = reference.clone();
    for round in 0..2 {
        let q = make(&[1, 32, 4, 128], round as f32, 0.05);
        let k = make(&[1, 32, 4, 128], 3.0 + round as f32, 0.06);
        let v = make(&[1, 32, 4, 32], 9.0, 0.2);
        let g = make(&[1, 32, 4], 2.0, 0.03).add_scalar(0.95).unwrap();
        let b = make(&[1, 32, 4], 5.0, 0.2).add_scalar(0.5).unwrap();
        let (out, next) = math::recurrent_sequence(&q, &k, &v, &g, &b, &fused).unwrap();
        for t in 0..32 {
            let (want, state) = math::recurrent_step_reference(
                &q.slice_axis(1, t, t + 1)
                    .unwrap()
                    .reshape(&[1, 4, 1, 128])
                    .unwrap(),
                &k.slice_axis(1, t, t + 1)
                    .unwrap()
                    .reshape(&[1, 4, 1, 128])
                    .unwrap(),
                &v.slice_axis(1, t, t + 1)
                    .unwrap()
                    .reshape(&[1, 4, 32])
                    .unwrap(),
                &g.slice_axis(1, t, t + 1)
                    .unwrap()
                    .reshape(&[1, 4, 1, 1])
                    .unwrap(),
                &b.slice_axis(1, t, t + 1)
                    .unwrap()
                    .reshape(&[1, 4, 1])
                    .unwrap(),
                &reference,
            )
            .unwrap();
            let a = out.slice_axis(1, t, t + 1).unwrap().to_float32().unwrap();
            let b = want.to_float32().unwrap();
            assert!(a.iter().zip(b.iter()).all(|(a, b)| (a - b).abs() < 1e-5));
            reference = state;
        }
        let a = next.to_float32().unwrap();
        let b = reference.to_float32().unwrap();
        assert!(a.iter().zip(b.iter()).all(|(a, b)| (a - b).abs() < 1e-5));
        fused = next;
    }
}

#[test]
fn batched_causal_convolution_matches_stepwise_history() {
    use mlx_core::array::DType;
    for dtype in [DType::Float32, DType::BFloat16] {
        let weight = MxArray::from_float32(
            &(0..64).map(|i| (i as f32 * 0.2).cos()).collect::<Vec<_>>(),
            &[16, 4],
        )
        .unwrap()
        .astype(dtype)
        .unwrap();
        let mut a = None;
        let mut b = None;
        for tokens in [3, 32, 1, 7] {
            let input = MxArray::from_float32(
                &(0..tokens * 16)
                    .map(|i| (i as f32 * 0.17).sin())
                    .collect::<Vec<_>>(),
                &[1, tokens, 16],
            )
            .unwrap()
            .astype(dtype)
            .unwrap();
            let actual = math::conv_sequence(&input, &weight, &mut a, 4).unwrap();
            for t in 0..tokens {
                let want = math::conv_with_completion(
                    &input.slice_axis(1, t, t + 1).unwrap(),
                    &weight,
                    &mut b,
                    4,
                    1,
                    false,
                )
                .unwrap()
                .to_float32()
                .unwrap();
                let got = actual
                    .slice_axis(1, t, t + 1)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                assert!(
                    got.iter()
                        .zip(want.iter())
                        .all(|(a, b)| (a - b).abs() < 1e-6)
                );
            }
            assert_eq!(
                a.as_ref().unwrap().to_float32().unwrap().as_ref(),
                b.as_ref().unwrap().to_float32().unwrap().as_ref()
            );
        }
    }
}

#[test]
fn dilated_ple_window_preserves_history_across_short_and_long_chunks() {
    use mlx_core::array::DType;
    for dtype in [DType::Float32, DType::BFloat16] {
        let weight = MxArray::from_float32(
            &(0..64).map(|i| (i as f32 * 0.2).cos()).collect::<Vec<_>>(),
            &[16, 4],
        )
        .unwrap()
        .astype(dtype)
        .unwrap();
        let mut batched = None;
        let mut scalar = None;
        for tokens in [2, 32, 1, 7, 3] {
            let x = MxArray::from_float32(
                &(0..tokens * 16)
                    .map(|i| (i as f32 * 0.17).sin())
                    .collect::<Vec<_>>(),
                &[1, tokens, 16],
            )
            .unwrap()
            .astype(dtype)
            .unwrap();
            let actual = math::conv_window(&x, &weight, &mut batched, 4, 3).unwrap();
            for t in 0..tokens {
                let want = math::conv_with_completion(
                    &x.slice_axis(1, t, t + 1).unwrap(),
                    &weight,
                    &mut scalar,
                    4,
                    3,
                    false,
                )
                .unwrap()
                .to_float32()
                .unwrap();
                let got = actual
                    .slice_axis(1, t, t + 1)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                assert_eq!(&*got, &*want);
            }
            assert_eq!(&*batched.as_ref().unwrap().shape().unwrap(), &[9, 16]);
            assert_eq!(
                &*batched.as_ref().unwrap().to_float32().unwrap(),
                &*scalar.as_ref().unwrap().to_float32().unwrap()
            );
        }
    }
}

#[test]
fn giant_sparse_file_is_indexed_without_materializing_and_reads_are_capped() {
    use std::io::Write;
    let dir = Temp::new();
    let path = dir.0.join("model.safetensors");
    let header=serde_json::to_vec(&serde_json::json!({"table.weight":{"dtype":"BF16","shape":[1_000_000_000u64,160],"data_offsets":[0,320_000_000_000u64]}})).unwrap();
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.set_len(8 + header.len() as u64 + 320_000_000_000)
        .unwrap();
    drop(file);
    let mut store = weights::Store::open_fixture(&dir.0, None).unwrap();
    assert_eq!(store.bytes_read, 0);
    assert!(store.read("table.weight", 0, 1_000_000_000).is_err());
    assert_eq!(store.bytes_read, 0);
    let row = store
        .read("table.weight", 999_999_999, 1)
        .unwrap()
        .dense()
        .unwrap();
    assert_eq!(row.size().unwrap(), 160);
    assert_eq!(store.bytes_read, 320);
}

#[test]
fn truncated_weight_file_is_rejected_during_descriptor_preflight() {
    use std::io::Write;
    let dir = Temp::new();
    let header = br#"{"table.weight":{"dtype":"BF16","shape":[16,32],"data_offsets":[0,1024]}}"#;
    let mut f = std::fs::File::create(dir.0.join("model.safetensors")).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header).unwrap();
    assert!(weights::Store::open_fixture(&dir.0, None).is_err());
}

#[test]
fn vision_merger_is_assembled_across_bounded_reads() {
    use std::io::{Seek, SeekFrom, Write};
    let dir = Temp::new();
    let width = 4608usize;
    let elements = width * width;
    let key = "visual.merger.linear_fc1.weight";
    let header = serde_json::to_vec(&serde_json::json!({
        key: {"dtype": "BF16", "shape": [width, width], "data_offsets": [0, elements * 2]}
    }))
    .unwrap();
    let mut file = std::fs::File::create(dir.0.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    let offset = 8 + header.len() as u64;
    file.set_len(offset + elements as u64 * 2).unwrap();
    let boundary =
        (mlx_core::models::qwen4_exp::weights::MAX_READ_BYTES as usize / 4 / width) * width;
    for (index, value) in [
        (0, 1.0),
        (boundary - 1, 2.0),
        (boundary, 3.0),
        (elements - 1, 4.0),
    ] {
        file.seek(SeekFrom::Start(offset + index as u64 * 2))
            .unwrap();
        file.write_all(&half::bf16::from_f32(value).to_bits().to_le_bytes())
            .unwrap();
    }
    drop(file);
    let mut store = weights::Store::open_fixture(&dir.0, None).unwrap();
    assert!(store.dense(key).is_err());
    assert_eq!(store.bytes_read, 0);
    let value = media::load_vision_tensor(&mut store, key).unwrap();
    assert_eq!(&*value.shape().unwrap(), &[width as i64, width as i64]);
    assert_eq!(value.dtype().unwrap(), mlx_core::array::DType::BFloat16);
    assert_eq!(store.bytes_read, (elements * 2) as u64);
    assert_eq!(store.cached_bytes(), 0);
    assert_eq!(store.protected_bytes(), 0);
    assert!(!store.lru_holds(key));
    assert!(!store.protected_holds(key));
    let value = value.reshape(&[-1]).unwrap();
    for (index, want) in [
        (0, 1.0),
        (boundary - 1, 2.0),
        (boundary, 3.0),
        (elements - 1, 4.0),
    ] {
        assert_eq!(value.item_at_float32(index).unwrap(), want);
    }
    assert_eq!(value.item_at_float32(boundary + 1).unwrap(), 0.0);
}

#[test]
fn bf16_decoder_matches_mlx_vlm() {
    let path = fixture().join("bf16");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("oracle.json")).unwrap()).unwrap();
    for source in [&path, path.join("model.gguf").as_path()] {
        let store = weights::Store::open_fixture(source, None).unwrap();
        let config = if store.gguf {
            gguf::config(&store).unwrap()
        } else {
            config::Config::parse(&raw).unwrap()
        };
        let mut model = decoder::Decoder::new(config, store).unwrap();
        let mut maximum = 0f32;
        for (i, t) in oracle["tokens"].as_array().unwrap().iter().enumerate() {
            let a = model
                .step(t.as_u64().unwrap() as u32)
                .unwrap()
                .to_float32()
                .unwrap();
            let expected = oracle["logits"][i].as_array().unwrap();
            let diff = a
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
                .fold(0f32, f32::max);
            maximum = maximum.max(diff);
            assert!(
                diff < 0.04,
                "BF16 {} token {i}: max absolute logit error {diff}",
                source.display()
            );
        }
        eprintln!(
            "BF16 oracle {} maximum absolute logit error {maximum}",
            source.display()
        );
    }
}

#[test]
fn paged_qsa_matches_flat_across_page_boundaries_sparse_selection_and_owner_switches() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let config = config::Config::parse(&raw).unwrap();
    let make = || {
        decoder::Decoder::new(
            config.clone(),
            weights::Store::open_fixture(&path, None).unwrap(),
        )
        .unwrap()
    };
    let mut flat_a = make();
    let mut flat_b = make();
    let mut paged = make();
    paged.paged = Some(mlx_core::models::qwen4_exp::paged::create_fixture(&config).unwrap());
    let mut states = [None, None];
    for round in 0..5 {
        for (owner, saved_state) in states.iter_mut().enumerate() {
            let seq = owner as u32 + 1;
            let adapter = paged.paged.as_mut().unwrap();
            if round == 0 {
                adapter.begin_request(seq).unwrap();
            } else {
                adapter.activate_request(seq).unwrap();
            }
            if let Some(state) = saved_state.take() {
                paged.restore_state(state);
            }
            let tokens: Vec<u32> = (0..9)
                .map(|i| ((round * 9 + i + owner * 7) % 19 + 3) as u32)
                .collect();
            let flat = if owner == 0 { &mut flat_a } else { &mut flat_b };
            let expected = flat
                .prefill_chunk(&tokens, None, true)
                .unwrap()
                .to_float32()
                .unwrap();
            let actual = paged
                .prefill_chunk(&tokens, None, true)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(&*expected, &*actual, "round {round}, owner {owner}");
            assert_eq!(paged.history, flat.history);
            assert_eq!(
                paged.paged.as_ref().unwrap().request_tokens(),
                paged.history
            );
            assert_eq!(
                paged
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table()
                    .unwrap()
                    .num_blocks(),
                paged.history.len().div_ceil(32)
            );
            *saved_state = Some(paged.take_state());
        }
    }
}

#[test]
fn mtp_draft_gathers_the_resident_q8_expert_bank() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    let bytes = decoder.weights.prepare_fixture_mtp_expert_banks().unwrap();
    assert!(bytes > 0);
    assert_eq!(
        decoder.weights.prepare_fixture_mtp_expert_banks().unwrap(),
        bytes
    );
    assert_eq!(decoder.weights.mtp_bank_bytes().unwrap(), bytes);
    let gate_up = decoder
        .weights
        .resident_bank("mtp.layers.0.mlp.experts.gate_up_proj")
        .unwrap();
    assert!(gate_up.scales.is_some());
    assert_eq!(
        (gate_up.bits, gate_up.group, gate_up.mode.as_str()),
        (8, 32, "affine")
    );
    assert_eq!(
        gate_up.scales.as_ref().unwrap().dtype().unwrap(),
        mlx_core::array::DType::Float16
    );
    assert!(
        decoder
            .weights
            .resident_bank("mtp.layers.0.mlp.experts.down_proj")
            .is_some()
    );
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mtp-oracle.json")).unwrap()).unwrap();
    let mut cache = decoder::LayerCache::default();
    let mut worst = 0f32;
    for row in oracle["rows"].as_array().unwrap() {
        let hidden: Vec<f32> = row["input_hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let hidden = MxArray::from_float32(&hidden, &[1, 1, (c.hc_count * c.hidden_size) as i64])
            .unwrap()
            .astype(mlx_core::array::DType::BFloat16)
            .unwrap();
        let (_, logits, next) = decoder
            .draft_step(
                &[hidden],
                &[row["token"].as_u64().unwrap() as u32],
                row["position"].as_u64().unwrap() as usize,
                &mut cache,
            )
            .unwrap();
        cache = next;
        let expected: Vec<f32> = row["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let actual = logits.to_float32().unwrap();
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(
            argmax(&actual),
            argmax(&expected),
            "position {}",
            row["position"]
        );
        let diff = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        worst = worst.max(diff);
    }
    assert!(worst < 0.04, "Q8 draft logits drift {worst}");
    for name in [
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
    ] {
        assert!(
            !decoder.weights.lru_holds(name),
            "{name} was read through the LRU"
        );
    }
}

#[test]
fn mtp_resident_bank_matches_the_dense_expert_sum() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    let (h, m) = (c.hidden_size, c.moe_intermediate_size);
    let x = MxArray::from_float32(
        &(0..h).map(|i| (i as f32 * 0.37).sin()).collect::<Vec<_>>(),
        &[1, 1, h as i64],
    )
    .unwrap()
    .astype(mlx_core::array::DType::BFloat16)
    .unwrap();
    let ids = [1u32, 3];
    let selected = MxArray::from_uint32(&ids, &[1, 1, 2]).unwrap();
    let scores = MxArray::from_float32(&[0.6, 0.4], &[1, 1, 2])
        .unwrap()
        .astype(mlx_core::array::DType::BFloat16)
        .unwrap();
    // The dense reference is the pre-bank draft path: row reads + linear.
    let mut reference: Option<MxArray> = None;
    for (j, &e) in ids.iter().enumerate() {
        let e = e as usize;
        let both = decoder
            .weights
            .read("mtp.layers.0.mlp.experts.gate_up_proj", e * 2 * m, 2 * m)
            .unwrap()
            .linear(&x)
            .unwrap();
        let hidden = math::swiglu(
            &both.slice_axis(2, 0, m as i64).unwrap(),
            &both.slice_axis(2, m as i64, 2 * m as i64).unwrap(),
        )
        .unwrap();
        let out = decoder
            .weights
            .read("mtp.layers.0.mlp.experts.down_proj", e * h, h)
            .unwrap()
            .linear(&hidden)
            .unwrap()
            .mul(&scores.slice_axis(2, j as i64, j as i64 + 1).unwrap())
            .unwrap();
        reference = Some(match reference {
            None => out,
            Some(acc) => acc.add(&out).unwrap(),
        });
    }
    let reference = reference.unwrap().to_float32().unwrap();
    assert!(
        decoder
            .mtp_resident_experts_for_test(&x, &selected, &scores)
            .unwrap()
            .is_none()
    );
    decoder.weights.prepare_fixture_mtp_expert_banks().unwrap();
    let actual = decoder
        .mtp_resident_experts_for_test(&x, &selected, &scores)
        .unwrap()
        .unwrap();
    assert_eq!(*actual.shape().unwrap(), [1, 1, h as i64]);
    let actual = actual.to_float32().unwrap();
    let scale = reference.iter().fold(0f32, |a, b| a.max(b.abs()));
    let diff = actual
        .iter()
        .zip(reference.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("mtp bank expert sum: max |diff| {diff} of scale {scale}");
    assert!(
        scale > 0.0 && diff <= 0.02 * scale,
        "diff {diff} scale {scale}"
    );
}

#[test]
fn mtp_head_matches_reference_hc_norm_and_shifted_history() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let store = weights::Store::open_fixture(&path, None).unwrap();
    assert!(auxiliary::validate_mtp(&store, &c).unwrap());
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mtp-oracle.json")).unwrap()).unwrap();
    let mut cache = decoder::LayerCache::default();
    for row in oracle["rows"].as_array().unwrap() {
        let hidden: Vec<f32> = row["input_hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let hidden = MxArray::from_float32(&hidden, &[1, 1, (c.hc_count * c.hidden_size) as i64])
            .unwrap()
            .astype(mlx_core::array::DType::BFloat16)
            .unwrap();
        let (h, logits, next) = decoder
            .draft_step(
                &[hidden],
                &[row["token"].as_u64().unwrap() as u32],
                row["position"].as_u64().unwrap() as usize,
                &mut cache,
            )
            .unwrap();
        cache = next;
        for (actual, key) in [(h, "hidden"), (logits, "logits")] {
            let diff = actual
                .to_float32()
                .unwrap()
                .iter()
                .zip(row[key].as_array().unwrap())
                .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
                .fold(0f32, f32::max);
            assert!(diff < 0.04, "position {} {key}: {diff}", row["position"]);
        }
    }
    assert!(
        decoder.history.is_empty(),
        "head must not mutate target history"
    );
}

#[test]
fn exclusive_owner_admission_bounds_state_and_preserves_existing_sessions() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    for seq in 1..=4 {
        inner.activate_exclusive_seq(seq).unwrap();
        inner
            .decoder
            .prefill_chunk(&[seq + 2], None, false)
            .unwrap();
    }
    // When all 4 slots are actively open in `open_turns`, admission refuses
    // without disturbing any active sequence.
    for seq in 1..=4 {
        inner.open_turns.insert(seq);
    }
    let before = inner.decoder.paged.as_ref().unwrap().live_seq_ids();
    let bytes = inner.decoder.weights.bytes_read;
    assert!(inner.activate_exclusive_seq(5).is_err());
    assert_eq!(inner.active_seq, Some(4));
    assert_eq!(inner.decoder.history, [6]);
    assert_eq!(inner.decoder.weights.bytes_read, bytes);
    assert_eq!(inner.decoder.paged.as_ref().unwrap().live_seq_ids(), before);

    // Once the 4 rows are idle (parked, not in `open_turns`), activating a 5th
    // exclusive sequence defers eviction until `evict_excess_idle_rows` /
    // `prime_prefix_state` so rejected barrier commands cannot destroy a live
    // victim before validation; once prefill admission runs, the LRU idle row
    // is evicted cleanly to stay within `LANES`.
    inner.open_turns.clear();
    inner.activate_exclusive_seq(2).unwrap();
    assert_eq!(inner.decoder.history, [4]);
    // Usage order is now 1 (oldest), 3, 4, 2 (newest): admitting 5 defers
    // eviction at activation time and evicts 1 when `evict_excess_idle_rows`
    // runs.
    inner.activate_exclusive_seq(5).unwrap();
    assert!(inner.decoder.history.is_empty());
    assert!(
        inner.has_scheduled_recurrent(1),
        "activation alone must not prematurely evict victim 1 before command validation"
    );
    inner.evict_excess_idle_rows(5).unwrap();
    assert!(
        !inner.has_scheduled_recurrent(1),
        "LRU idle row 1 must be evicted once prefill admission runs"
    );
    assert_eq!(inner.evicted_barrier_seqs, vec![1]);
    assert!(
        inner.rows.len() + usize::from(inner.active_seq.is_some())
            <= mlx_core::models::qwen4_exp::LANES,
        "retained rows must stay bounded by LANES"
    );
    for seq in 2..=4 {
        inner.activate_exclusive_seq(seq).unwrap();
        assert_eq!(inner.decoder.history, [seq + 2]);
    }
}

#[test]
fn media_mrope_matches_reference_including_compressed_indexer_block_positions() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mrope-oracle.json")).unwrap()).unwrap();
    for pages in [false, true] {
        let mut decoder = decoder::Decoder::new(
            c.clone(),
            weights::Store::open_fixture(&path, None).unwrap(),
        )
        .unwrap();
        if pages {
            let mut a = mlx_core::models::qwen4_exp::paged::create_fixture(&c).unwrap();
            a.begin_request(1).unwrap();
            decoder.paged = Some(a);
        }
        decoder.positions = oracle["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| std::array::from_fn(|i| v[i].as_i64().unwrap()))
            .collect();
        decoder.rope_delta = -4;
        for (i, t) in oracle["tokens"].as_array().unwrap().iter().enumerate() {
            let actual = decoder
                .step(t.as_u64().unwrap() as u32)
                .unwrap()
                .to_float32()
                .unwrap();
            let diff = actual
                .iter()
                .zip(oracle["logits"][i].as_array().unwrap())
                .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
                .fold(0f32, f32::max);
            assert!(diff < 0.04, "paged={pages}, token {i}, error {diff}");
        }
    }
}

fn tiny_inner() -> Inner {
    let (decoder, vision) = tiny_decoder();
    inner_over(decoder, vision, true)
}

/// The paged fixture with the MTP head, before the load's last step.
pub(super) fn tiny_decoder() -> (decoder::Decoder, media::Vision) {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    decoder.paged = Some(mlx_core::models::qwen4_exp::paged::create_fixture(&c).unwrap());
    (decoder, vision)
}

fn tiny_tokenizer() -> Arc<Qwen3Tokenizer> {
    static TOKENIZER: std::sync::OnceLock<Arc<Qwen3Tokenizer>> = std::sync::OnceLock::new();
    Arc::clone(TOKENIZER.get_or_init(|| {
        let tokenizer_dir = Temp::new();
        let tokenizer_path = tokenizer_dir.0.join("tokenizer.json");
        std::fs::write(
            tokenizer_dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"a"}"#,
        )
        .unwrap();
        std::fs::write(&tokenizer_path,r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<unk>":2},"unk_token":"<unk>"}}"#).unwrap();
        Arc::new(Qwen3Tokenizer::load_from_file_sync(tokenizer_path.to_str().unwrap()).unwrap())
    }))
}

/// The load's last step: the draft banks are built (fixture stores have no
/// pack stream).
fn inner_over(mut decoder: decoder::Decoder, vision: media::Vision, has_mtp: bool) -> Inner {
    if has_mtp {
        decoder.weights.finish_fixture_load().unwrap();
    }
    let tokenizer = tiny_tokenizer();
    Inner {
        decoder,
        tokenizer,
        defaults: Default::default(),
        saved_history: SavedHistory::default(),
        rows: Default::default(),
        row_access_seq: 0,
        row_last_used: Default::default(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp,
        vision,
        media_prefill: None,
        media_specs: std::collections::HashMap::new(),
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: mlx_core::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(Vec::new()),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
    }
}

#[test]
fn device_prefill_replay_restores_windows_and_page_boundaries() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    for paged in [false, true] {
        for (boundary, count) in [(15, 9), (31, 17)] {
            let mut candidate = tiny_inner();
            let mut reference = tiny_inner();
            if paged {
                candidate.activate_paged_seq(1).unwrap();
                reference.activate_paged_seq(1).unwrap();
            } else {
                candidate.decoder.paged = None;
                reference.decoder.paged = None;
            }
            let prefix: Vec<_> = (0..boundary).map(|i| 3 + (i % 10) as u32).collect();
            candidate
                .decoder
                .prefill_chunk(&prefix, None, false)
                .unwrap();
            reference
                .decoder
                .prefill_chunk(&prefix, None, false)
                .unwrap();
            let base = candidate.decoder.snapshot();
            candidate
                .decoder
                .prefill_chunk(&vec![11; count], None, true)
                .unwrap();
            let wanted: Vec<_> = (0..count).map(|i| 3 + (i % 7) as u32).collect();
            let actual = candidate
                .decoder
                .replay_device_prefill(base, &wanted, None, true)
                .unwrap();
            let expected = reference
                .decoder
                .prefill_chunk(&wanted, None, true)
                .unwrap();
            assert_eq!(
                &*actual.to_float32().unwrap(),
                &*expected.to_float32().unwrap(),
                "paged={paged} boundary={boundary} count={count}"
            );
            assert_eq!(candidate.decoder.history, reference.decoder.history);
            if paged {
                assert_eq!(
                    candidate.decoder.paged.as_ref().unwrap().request_tokens(),
                    reference.decoder.paged.as_ref().unwrap().request_tokens()
                );
            }
            for token in [9, 4, 12] {
                assert_eq!(
                    &*candidate.decoder.step(token).unwrap().to_float32().unwrap(),
                    &*reference.decoder.step(token).unwrap().to_float32().unwrap()
                );
            }
        }
    }
}

#[test]
fn completed_paged_turn_keeps_auxiliary_state_and_partial_page_for_continuation() {
    use mlx_core::engine::backend::{PagedBackend, PagedPrefix};
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    inner.activate_paged_seq(1).unwrap();
    let prompt = [3, 9, 5, 2, 7];
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    inner.decoder.step(11).unwrap();
    inner.finalize_paged_turn(true, 0);
    inner
        .save_paged_history(&prompt, &[11, 12], false, true)
        .unwrap();
    let state = inner.capture_owner_state(1);
    assert_eq!(state, [3, 9, 5, 2, 7, 11]);
    inner.park_active_scheduled_recurrent().unwrap();
    inner.activate_paged_seq(2).unwrap();
    inner.decoder.prefill_chunk(&[8, 4], None, false).unwrap();
    inner.install_owner_state(1, &state);
    let next = [3, 9, 5, 2, 7, 11, 12, 6];
    let prefix = inner.prime_prefix_state(&next, true, 32, &[], 0).unwrap();
    assert_eq!(prefix.effective_cached_prefix_len(), 6);
    let actual = inner
        .paged_prefill(
            &next[6..],
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    let mut reference = tiny_inner();
    reference.activate_paged_seq(1).unwrap();
    let expected = reference.decoder.prefill_chunk(&next, None, true).unwrap();
    assert_eq!(
        &*actual.to_float32().unwrap(),
        &*expected.to_float32().unwrap()
    );
    assert_eq!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table()
            .unwrap()
            .num_blocks(),
        1
    );
}

/// Splash `Engine::stop` ends a lane at its pass boundary: a cancel flag set
/// before a decode pass leaves that pass to finish (the step snapshot ends
/// the turn), while prefill still stops on it.
///
/// Mutation: `check_cancelled` ignores `decode_pass`; the step fails.
#[test]
fn a_cancel_during_decode_ends_at_the_pass_boundary() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    inner.activate_paged_seq(1).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    inner.set_turn_cancel_flag(Some(cancel.clone()));
    inner.decoder.prefill_chunk(&[3, 9], None, false).unwrap();
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    inner.run_paged_decode_step_batched(&[(1, 7)]).unwrap();
    inner.decoder.step(4).unwrap();
    assert_eq!(inner.decoder.history, [3, 9, 7, 4]);
    assert!(inner.decoder.prefill_chunk(&[8], None, false).is_err());
}

#[test]
fn scheduled_owner_switch_does_not_inherit_another_requests_cancellation() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    inner.activate_paged_seq(1).unwrap();
    inner.set_turn_cancel_flag(Some(Arc::new(AtomicBool::new(false))));
    inner.decoder.prefill_chunk(&[3, 9], None, false).unwrap();
    inner.activate_paged_seq(2).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    inner.set_turn_cancel_flag(Some(cancel.clone()));
    inner.decoder.prefill_chunk(&[8, 4], None, false).unwrap();
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    inner.run_paged_decode_step_batched(&[(1, 7)]).unwrap();
    assert_eq!(inner.decoder.history, [3, 9, 7]);
    inner.activate_paged_seq(2).unwrap();
    assert!(inner.decoder.check_cancelled().is_err());
}

/// Two owned turns admitted back to back overlap on the scheduler: both are
/// open at once, and the set is empty once both finished, so the close runs
/// on the normal finish path.
///
/// MUTATION: drop `scheduled_turn_closed` from the top of
/// `finish_completed`; the set still holds both turns at the end.
#[test]
fn scheduled_turns_open_at_admission_and_close_when_they_finish() {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;
    use mlx_core::model_thread::LoopControl;
    let mut state = HybridSchedulerState::new(tiny_inner()).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut replies = Vec::new();
    for owner in ["a", "b"] {
        let config = mlx_core::engine::types::ChatConfig {
            max_new_tokens: Some(8),
            temperature: Some(0.0),
            cache_owner_id: Some(owner.to_string()),
            ..Default::default()
        };
        let messages = vec![
            serde_json::from_value(serde_json::json!({"role": "user", "content": "a"})).unwrap(),
        ];
        let (reply, rx) = tokio::sync::oneshot::channel();
        assert!(
            sender
                .send(ModelCommand::from_chat(ChatCmd::SessionStart {
                    messages,
                    config,
                    reply,
                    cancelled: Arc::new(AtomicBool::new(false)),
                }))
                .is_ok()
        );
        replies.push(rx);
    }
    let mut most_open = 0;
    let mut done = 0;
    for _ in 0..2048 {
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        most_open = most_open.max(state.inner.open_turns.len());
        for rx in &mut replies {
            if let Ok(result) = rx.try_recv() {
                result.unwrap();
                done += 1;
            }
        }
        if done == 2 {
            break;
        }
    }
    assert_eq!(done, 2, "both turns finished");
    assert_eq!(most_open, 2, "the second admission joined the first turn");
    assert!(state.inner.open_turns.is_empty());
    assert!(!state.inner.exclusive_turn);
}

/// A store the host gate refused prefills each pass at the rows whose
/// scratch fits the gate's reservation at that pass's length: the first
/// passes keep the admitted window and the later, longer ones halve, in the
/// exclusive and the paged loops alike. Every other store keeps the window.
///
/// MUTATION: the paged loop reads `prefill_slice_size` instead of
/// `prefill_pass_window` → red (every pass keeps 32 rows).
#[test]
fn a_refused_gate_halves_only_the_passes_past_its_reservation() {
    let prompt: Vec<u32> = (0..96).map(|i| 3 + (i % 10) as u32).collect();
    for paged in [false, true] {
        let mut inner = tiny_inner();
        let rows = prefill_pass_rows(&mut inner, paged, &prompt, 32, 32);
        assert_eq!(rows, [32; 3]);

        let mut inner = tiny_inner();
        let config = Arc::clone(&inner.decoder.config);
        let reserved = memory::prefill_scratch(&config, 32, 64);
        inner.decoder.host_prefill_scratch = Some(reserved);
        let mut expected = Vec::new();
        let mut base = 0;
        while base < prompt.len() {
            let window = 32.min(memory::prefill_window(&config, Some(reserved), base + 32));
            let rows = window.min(prompt.len() - base);
            expected.push(rows);
            base += rows;
        }
        assert_eq!(&expected[..2], [32, 32]);
        assert!(expected[2] < 32, "{expected:?}");
        assert_eq!(
            prefill_pass_rows(&mut inner, paged, &prompt, 32, 32),
            expected,
            "paged {paged}"
        );
    }
}

/// Rows of every prefill pass over `prompt` when the admitted window is cut
/// from `wide` to `narrow` after the first pass, as a pass that leaves the
/// plan change does through `Decoder::residency_changed`.
fn prefill_pass_rows(
    inner: &mut Inner,
    paged: bool,
    prompt: &[u32],
    wide: usize,
    narrow: usize,
) -> Vec<usize> {
    use mlx_core::engine::backend::{ChatBackend, PagedBackend};
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use std::sync::{Arc, Mutex};
    let rows = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&rows);
    let mut done = 0usize;
    inner.decoder.prefill_chunk_size = wide;
    inner.decoder.after_pass = Some(Box::new(move |decoder: &mut decoder::Decoder| {
        seen.lock().unwrap().push(decoder.history.len() - done);
        done = decoder.history.len();
        decoder.prefill_chunk_size = narrow;
    }));
    let stream = Stream::default(mlx_core::stream::DeviceType::Gpu);
    let logits = if paged {
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(prompt, false, 32, &[], 0).unwrap();
        inner.paged_prefill(prompt, &prefix, stream).unwrap()
    } else {
        inner.decoder.paged = None;
        inner.prefill(prompt, stream).unwrap()
    };
    inner.decoder.after_pass = None;
    assert_eq!(
        &*logits.shape().unwrap(),
        [1, 64],
        "the last pass projects the logits"
    );
    assert_eq!(inner.decoder.history, prompt);
    Arc::into_inner(rows)
        .expect("the hook was dropped")
        .into_inner()
        .unwrap()
}

/// A prefill whose admitted plan narrows mid-prompt uses the smaller
/// window for every later pass
/// must take it: the whole-prompt loops read the admitted slice before each
/// pass instead of once before the loop.
///
/// MUTATION: `Inner::prefill` takes the slice size once before
/// its loop; the passes after the cut keep 32 rows.
#[test]
fn an_exclusive_prefill_reads_the_admitted_window_before_every_pass() {
    let prompt: Vec<u32> = (0..96).map(|i| 3 + (i % 10) as u32).collect();
    let mut inner = tiny_inner();
    let rows = prefill_pass_rows(&mut inner, false, &prompt, 32, 8);
    let mut expected = vec![32];
    expected.extend([8; 8]);
    assert_eq!(rows, expected);
}

/// MUTATION: `paged_prefill` takes the slice size once before
/// its loop; the passes after the cut keep 32 rows.
#[test]
fn an_exclusive_paged_prefill_reads_the_admitted_window_before_every_pass() {
    let prompt: Vec<u32> = (0..96).map(|i| 3 + (i % 10) as u32).collect();
    let mut inner = tiny_inner();
    let rows = prefill_pass_rows(&mut inner, true, &prompt, 32, 8);
    let mut expected = vec![32];
    expected.extend([8; 8]);
    assert_eq!(rows, expected);
}

#[test]
fn scheduled_decode_preserves_sampling_shape_and_owner_logits() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    let mut expected = Vec::new();
    for (seq, prompt, token) in [(1, vec![3, 9, 5], 7), (2, vec![8, 2, 4, 3], 11)] {
        inner.activate_paged_seq(seq).unwrap();
        inner.decoder.prefill_chunk(&prompt, None, false).unwrap();
        let mut reference = tiny_inner();
        reference.activate_paged_seq(seq).unwrap();
        reference
            .decoder
            .prefill_chunk(&prompt, None, false)
            .unwrap();
        expected.extend_from_slice(&reference.decoder.step(token).unwrap().to_float32().unwrap());
    }
    assert!(inner.run_paged_decode_step_batched(&[]).is_err());
    assert!(
        inner
            .run_paged_decode_step_batched(&[(1, 7), (1, 7)])
            .is_err()
    );
    let logits = inner
        .run_paged_decode_step_batched(&[(1, 7), (2, 11)])
        .unwrap();
    assert_eq!(&*logits.shape().unwrap(), [2, 1, 64]);
    assert_eq!(&*logits.to_float32().unwrap(), &expected);
    // Exercise the same singleton-axis removal used by the scheduler sampler.
    assert_eq!(
        &*logits.squeeze(Some(&[1])).unwrap().shape().unwrap(),
        [2, 64]
    );
}

#[test]
fn mtp_owner_starts_without_banks_when_the_load_cannot_stage_them() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use rand::SeedableRng;
    let (mut decoder, vision) = tiny_decoder();
    // 3 x MAX_READ_BYTES: the first bank's eviction target saturates to zero
    // and passes, the second bank's cannot once the first is pinned.
    decoder.weights.set_cache_limit(weights::MAX_READ_BYTES * 3);
    let before = decoder.weights.cached_bytes();
    let mut inner = inner_over(decoder, vision, true);
    assert_eq!(inner.decoder.weights.mtp_bank_bytes().unwrap(), 0);
    assert_eq!(inner.decoder.weights.cached_bytes(), before);
    inner.activate_paged_seq(1).unwrap();
    assert!(inner.begin_mtp(1, 0).unwrap());
    // Ordinary reads need the fixture's staging room; the decline is sticky.
    inner.decoder.weights.set_cache_limit(1 << 30);
    let params = inner.resolve_params(&mlx_core::engine::types::ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(2),
        ..Default::default()
    });
    let prompt = [3, 9, 5, 7];
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    let logits = inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    let anchor = logits.argmax(-1, None).unwrap().item_at_int32(0).unwrap() as u32;
    let mut rng = rand::rngs::StdRng::seed_from_u64(19);
    let proposal = inner
        .propose_mtp(1, anchor, 2, &params, &mut rng, true)
        .unwrap();
    assert_eq!(proposal.draft_ids.len(), 2);
    assert!(
        inner
            .decoder
            .weights
            .lru_holds("mtp.layers.0.mlp.experts.gate_up_proj"),
        "drafts must have streamed expert rows through the LRU"
    );
    assert_eq!(inner.decoder.weights.mtp_bank_bytes().unwrap(), 0);
}

#[test]
fn residency_info_sees_the_mtp_banks_built_at_load() {
    use std::sync::atomic::Ordering;
    let (decoder, vision) = tiny_decoder();
    // The model handle keeps a clone of the plan.
    let handle = decoder.weights.plan.clone();
    let before = handle.resident_bank_bytes.load(Ordering::Relaxed);
    let inner = inner_over(decoder, vision, true);
    let banks = inner.decoder.weights.mtp_bank_bytes().unwrap();
    assert!(banks > 0);
    assert_eq!(
        handle.resident_bank_bytes.load(Ordering::Relaxed),
        before + banks
    );
}

/// The load builds the draft banks whenever the MTP head is attached and
/// the first MTP turn builds nothing; a load without the head builds none.
/// MUTATION: the build moves back into `begin_mtp`
/// -> "the load built the draft banks" fails.
#[test]
fn the_load_builds_the_draft_banks_only_with_the_head() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use std::sync::atomic::Ordering;
    let (decoder, vision) = tiny_decoder();
    let handle = decoder.weights.plan.clone();
    let before = handle.resident_bank_bytes.load(Ordering::Relaxed);
    let mut inner = inner_over(decoder, vision, true);
    let weights = &inner.decoder.weights;
    let banks = weights.mtp_bank_bytes().unwrap();
    assert!(banks > 0, "the load built the draft banks");
    assert_eq!(
        handle.resident_bank_bytes.load(Ordering::Relaxed),
        before + banks
    );
    let held = |weights: &weights::Store| {
        [
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.down_proj",
        ]
        .map(|name| weights.resident_bank(name).unwrap())
    };
    let at_load = held(weights);
    let cached = weights.cached_bytes();
    inner.activate_paged_seq(1).unwrap();
    assert!(inner.begin_mtp(1, 0).unwrap());
    let weights = &inner.decoder.weights;
    for (before, after) in at_load.iter().zip(held(weights)) {
        assert!(Arc::ptr_eq(before, &after), "the turn rebuilt a draft bank");
    }
    assert_eq!(weights.mtp_bank_bytes().unwrap(), banks);
    assert_eq!(weights.cached_bytes(), cached, "the turn built nothing");

    let mut text_only = weights::Store::open_fixture(&fixture(), None).unwrap();
    let before = text_only.plan.resident_bank_bytes.load(Ordering::Relaxed);
    text_only.finish_fixture_load().unwrap();
    assert_eq!(text_only.mtp_bank_bytes().unwrap(), 0);
    assert_eq!(
        text_only.plan.resident_bank_bytes.load(Ordering::Relaxed),
        before
    );
}

#[test]
fn mtp_confidence_and_adaptive_policy_preserve_the_target_frontier() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use rand::SeedableRng;
    let mut inner = tiny_inner();
    let config = mlx_core::engine::types::ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(5),
        mtp_adaptive_depth: Some(true),
        ..Default::default()
    };
    let params = inner.resolve_params(&config);
    assert!(params.mtp_adaptive_depth);
    assert_eq!(params.mtp_depth, 3);
    let sampled = inner.resolve_params(&mlx_core::engine::types::ChatConfig {
        temperature: Some(0.7),
        ..config
    });
    assert!(sampled.enable_mtp);
    assert!(!sampled.mtp_adaptive_depth);
    inner.activate_paged_seq(1).unwrap();
    inner.begin_mtp(1, 0).unwrap();
    let prompt = [3, 9, 5, 7];
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    let logits = inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    let anchor = logits.argmax(-1, None).unwrap().item_at_int32(0).unwrap() as u32;
    let mut rng = rand::rngs::StdRng::seed_from_u64(19);
    let proposal = inner
        .propose_mtp(1, anchor, 3, &params, &mut rng, true)
        .unwrap();
    assert_eq!(proposal.draft_ids.len(), 3);
    let confidence = proposal.keep_probabilities.unwrap();
    assert_eq!(confidence.len(), 3);
    assert!(
        confidence
            .iter()
            .all(|p| p.is_finite() && *p > 0.0 && *p <= 1.0)
    );
    let stochastic = inner
        .propose_mtp(1, anchor, 3, &sampled, &mut rng, false)
        .unwrap();
    assert_eq!(stochastic.draft_dists.len(), 3);
    for distribution in stochastic.draft_dists {
        let sum: f32 = distribution.to_float32().unwrap().iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
    assert_eq!(inner.decoder.history, prompt);
    assert_eq!(
        inner.decoder.paged.as_ref().unwrap().request_tokens(),
        prompt
    );
    inner.release_scheduled_speculation(1);
    assert!(
        inner.begin_mtp(1, 0).unwrap(),
        "a cold restart replaces the previous head frontier"
    );
}

#[test]
fn mtp_warm_resume_and_ar_fallback_do_not_replay_untrusted_head_state() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    inner.activate_paged_seq(1).unwrap();
    inner.begin_mtp(1, 0).unwrap();
    let prompt = [3, 9, 5, 7];
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    inner.release_scheduled_speculation(1);
    assert!(
        inner.begin_mtp(1, 4).unwrap(),
        "matching completed head can resume"
    );
    inner.release_scheduled_speculation(1);
    // A target-only fallback must stop touching the head. A missing descriptor
    // makes any accidental head advance fail even when its arrays were cached.
    inner
        .decoder
        .weights
        .tensors
        .remove("mtp.pre_fc_norm_hidden.weight")
        .unwrap();
    inner.run_paged_decode_step_batched(&[(1, 11)]).unwrap();
    assert_eq!(inner.decoder.history, [3, 9, 5, 7, 11]);
    assert!(
        !inner.begin_mtp(1, 5).unwrap(),
        "AR advanced past the retained draft frontier"
    );
}

#[test]
fn mtp_transaction_restores_every_accepted_frontier_and_continues_exactly() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    let prompt = [3, 9, 5, 2, 7, 11, 12, 8, 10, 9, 13, 7, 4, 3, 11, 8, 6, 5];
    let verify = [4, 11, 7, 9];
    for keep in 0..=4 {
        let mut inner = tiny_inner();
        inner.activate_paged_seq(1).unwrap();
        inner.begin_mtp(1, 0).unwrap();
        let prefix = inner
            .prime_prefix_state(&prompt, false, 32, &[], 0)
            .unwrap();
        inner
            .paged_prefill(
                &prompt,
                &prefix,
                Stream::default(mlx_core::stream::DeviceType::Gpu),
            )
            .unwrap();
        let mut reference = tiny_inner();
        reference.activate_paged_seq(1).unwrap();
        reference
            .decoder
            .prefill_chunk(&prompt, None, false)
            .unwrap();
        let expected: Vec<_> = verify
            .iter()
            .map(|&t| {
                reference
                    .decoder
                    .step(t)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec()
            })
            .collect();
        let actual = inner
            .verify_mtp(&[ScheduledVerifyRow {
                seq_id: 1,
                first_position: prompt.len() as u32,
                tokens: verify.to_vec(),
                speculative: true,
            }])
            .unwrap();
        // Inspect readiness before any output is read: reading the logits
        // would complete every ancestor and hide a missing final completion.
        let ready = |a: &MxArray| unsafe { mlx_sys::mlx_array_is_available(a.as_raw_ptr()) };
        let c = inner.decoder.config.clone();
        let adapter = inner.decoder.paged.as_ref().unwrap();
        let attention_layers = (0..c.num_hidden_layers).filter(|&l| !c.linear(l)).count();
        assert!(attention_layers > 0);
        for layer in 0..attention_layers as u32 {
            assert!(
                ready(&adapter.key_pool_array(layer).unwrap())
                    && ready(&adapter.value_pool_array(layer).unwrap()),
                "keep {keep}: verification returned with a lazy page write in layer {layer}"
            );
        }
        assert!(
            inner.decoder.snapshot().arrays().all(ready),
            "keep {keep}: verification returned with a lazy frontier"
        );
        assert_eq!(&*actual.shape().unwrap(), [4, 1, 64]);
        let actual = actual
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(
            &*actual,
            expected.concat(),
            "layer-major verification must preserve singleton logits"
        );
        inner
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep }])
            .unwrap()
            .remove(0)
            .unwrap();
        assert!(
            inner.decoder.snapshot().arrays().all(ready),
            "keep {keep}: the restored frontier is lazy"
        );
        assert_eq!(
            inner.decoder.history,
            [&prompt[..], &verify[..keep]].concat()
        );
        assert_eq!(
            inner.decoder.paged.as_ref().unwrap().request_tokens(),
            inner.decoder.history
        );
        let mut clean = tiny_inner();
        clean.activate_paged_seq(1).unwrap();
        for &t in prompt.iter().chain(verify[..keep].iter()) {
            clean.decoder.step(t).unwrap();
        }
        assert_eq!(
            &*inner.decoder.step(15).unwrap().to_float32().unwrap(),
            &*clean.decoder.step(15).unwrap().to_float32().unwrap(),
            "keep {keep}"
        );
    }
}

/// The paged fixture with its attention heads (target and MTP) widened to
/// `head_dim` 128, where int8 pages serve, as a checkpoint in `dir`. The
/// rotary width stays 8.
fn write_wide_head_fixture(dir: &Path) -> config::Config {
    let source = fixture().join("bf16/paged");
    let mut raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    raw["text_config"]["head_dim"] = 128.into();
    raw["text_config"]["rope_parameters"]["partial_rotary_factor"] = 0.0625.into();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&raw).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    assert_eq!(c.rope_dims(), 8);
    let (h, hd) = (c.hidden_size, c.head_dim);
    let (nh, kh) = (c.num_attention_heads, c.num_key_value_heads);
    let bytes = std::fs::read(source.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let data = &bytes[8 + n..];
    let mut tensors: Vec<(String, serde_json::Value, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, meta) in &header {
        if name == "__metadata__" {
            continue;
        }
        let wide = [
            ("self_attn.q_proj.weight", vec![nh * 2 * hd, h], 0.25),
            ("self_attn.k_proj.weight", vec![kh * hd, h], 0.25),
            ("self_attn.v_proj.weight", vec![kh * hd, h], 0.25),
            ("self_attn.o_proj.weight", vec![h, nh * hd], 0.0625),
            ("self_attn.q_norm.weight", vec![hd], 0.0),
            ("self_attn.k_norm.weight", vec![hd], 0.0),
        ]
        .into_iter()
        .find(|(suffix, _, _)| name.ends_with(suffix));
        if let Some((_, shape, scale)) = wide {
            let count: usize = shape.iter().product();
            let seed = name
                .bytes()
                .fold(7u64, |a, b| a.wrapping_mul(31).wrapping_add(b.into()));
            let payload = (0..count as u64)
                .flat_map(|i| {
                    let x = (i.wrapping_add(seed)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                    let value = if scale == 0.0 {
                        1.0
                    } else {
                        ((x % 2001) as f32 / 1000.0 - 1.0) * scale
                    };
                    half::bf16::from_f32(value).to_bits().to_le_bytes()
                })
                .collect();
            tensors.push((name.clone(), "BF16".into(), shape, payload));
        } else {
            let offsets = meta["data_offsets"].as_array().unwrap();
            let (a, b) = (
                offsets[0].as_u64().unwrap() as usize,
                offsets[1].as_u64().unwrap() as usize,
            );
            let shape = meta["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            tensors.push((
                name.clone(),
                meta["dtype"].clone(),
                shape,
                data[a..b].to_vec(),
            ));
        }
    }
    let mut out_header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, payload) in &tensors {
        out_header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + payload.len()],
            }),
        );
        offset += payload.len();
    }
    let mut head = serde_json::to_vec(&out_header).unwrap();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    for (_, _, _, payload) in &tensors {
        file.extend(payload);
    }
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    c
}

/// Cached widened-head fixture shared across int8 page tests in this process.
pub(super) fn wide_head_fixture() -> (&'static Path, &'static config::Config) {
    static FIXTURE: std::sync::OnceLock<(Temp, config::Config)> = std::sync::OnceLock::new();
    let (dir, config) = FIXTURE.get_or_init(|| {
        let dir = Temp::new();
        let config = write_wide_head_fixture(&dir.0);
        (dir, config)
    });
    (&dir.0, config)
}

/// The widened fixture with the MTP head, its pool in `format`.
fn wide_head_inner(dir: &Path, format: mlx_core::transformer::KvFormat) -> Inner {
    let raw = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    let mut c = config::Config::parse(&raw).unwrap();
    c.kv_format = format;
    let store = weights::Store::open_fixture(dir, None).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    decoder.paged = Some(mlx_core::models::qwen4_exp::paged::create_fixture(&c).unwrap());
    inner_over(decoder, vision, true)
}

/// A verify row reads every row it attends to, its own and the earlier rows
/// of its window, from the pages, as the AR step at its position does
/// (Splash `PagedAttention::addVerify`, "Encode the store before
/// attention"): on an int8 pool at widths 2, 3 and 4 the verify logits carry
/// the AR bits, a rejected tail rolls back, and decode and the next verify
/// continue as AR. A bf16 pool holds too. Mutation V1: decode and verify
/// read the window's rows unquantized and write them after the layer → red
/// (int8 only).
#[test]
fn int8_verify_rows_read_their_window_like_decode() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    use mlx_core::transformer::KvFormat;
    let (wide, c) = wide_head_fixture();
    let prompt = [3, 9, 5, 2, 7, 11, 12, 8, 10, 9, 13, 7, 4, 3, 11, 8, 6, 5];
    let stream = [4, 11, 7, 9, 13, 6, 10, 3, 12, 5];
    let bits = |a: &MxArray| -> Vec<u32> {
        a.to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let poison = |t: u32| (t + 1) % c.vocab_size as u32;
    for format in [KvFormat::Bf16, KvFormat::Int8] {
        let mut reference = wide_head_inner(wide, format);
        reference.activate_paged_seq(1).unwrap();
        reference
            .decoder
            .prefill_chunk(&prompt, None, false)
            .unwrap();
        let ar: Vec<Vec<u32>> = stream
            .iter()
            .map(|&t| bits(&reference.decoder.step(t).unwrap()))
            .collect();
        for width in 2..=4usize {
            for keep in [width, 1] {
                let mut inner = wide_head_inner(wide, format);
                inner.activate_paged_seq(1).unwrap();
                inner.begin_mtp(1, 0).unwrap();
                let prefix = inner
                    .prime_prefix_state(&prompt, false, 32, &[], 0)
                    .unwrap();
                inner
                    .paged_prefill(
                        &prompt,
                        &prefix,
                        Stream::default(mlx_core::stream::DeviceType::Gpu),
                    )
                    .unwrap();
                let mut front = 0usize;
                for (round, keep) in [(0, keep), (1, width)] {
                    let mut tokens = stream[front..front + width].to_vec();
                    for t in &mut tokens[keep..] {
                        *t = poison(*t);
                    }
                    let verified = inner
                        .verify_mtp(&[ScheduledVerifyRow {
                            seq_id: 1,
                            first_position: (prompt.len() + front) as u32,
                            tokens,
                            speculative: true,
                        }])
                        .unwrap();
                    for j in 0..keep {
                        assert!(
                            bits(&verified.slice_axis(0, j as i64, j as i64 + 1).unwrap())
                                == ar[front + j],
                            "{format:?} width {width} round {round}: verify row {j} differs \
                             from AR step {}",
                            front + j
                        );
                    }
                    inner
                        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep }])
                        .unwrap()
                        .remove(0)
                        .unwrap();
                    front += keep;
                    assert!(
                        bits(&inner.decoder.step(stream[front]).unwrap()) == ar[front],
                        "{format:?} width {width} round {round} keep {keep}: decode after the \
                         commit differs from AR step {front}"
                    );
                    front += 1;
                }
            }
        }
    }
}

/// A prefill window runs the shared projections batched: no weight is
/// projected one row at a time (an 18-row window exceeds the row kernels'
/// four rows, so each row would otherwise dispatch its own projection). The
/// verification pass over the same decoder is row-exact, and this fixture's
/// weights are not Q8 banks, so there every row is projected alone.
#[test]
fn prefill_window_projections_stay_batched_outside_verification() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledVerifyRow};
    let prompt = [3, 9, 5, 2, 7, 11, 12, 8, 10, 9, 13, 7, 4, 3, 11, 8, 6, 5];
    let mut inner = tiny_inner();
    inner.activate_paged_seq(1).unwrap();
    inner.begin_mtp(1, 0).unwrap();
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    assert_eq!(
        inner.decoder.weights.single_row_projections, 0,
        "the prefill window projected weights one row at a time"
    );
    inner.decoder.weights.vector_windows.clear();
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: prompt.len() as u32,
            tokens: vec![4, 11, 7],
            speculative: true,
        }])
        .unwrap();
    // PLE key and value: one three-row window each per PLE layer.
    let windows = &inner.decoder.weights.vector_windows;
    assert_eq!(
        windows.len(),
        2 * inner.decoder.config.ple_layer_ids.len(),
        "{windows:?}"
    );
    assert!(windows.iter().all(|&(rows, _)| rows == 3), "{windows:?}");
    assert!(
        inner.decoder.weights.single_row_projections >= 3,
        "verification projects each of its rows alone: {}",
        inner.decoder.weights.single_row_projections
    );
}

#[test]
fn mtp_verification_keeps_ragged_owners_isolated() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    let mut inner = tiny_inner();
    let prompts = [vec![3, 9, 7, 8, 11], vec![12, 7, 3, 13, 9, 2, 6, 7, 8]];
    for (i, prompt) in prompts.iter().enumerate() {
        let seq = i as u32 + 1;
        inner.activate_paged_seq(seq).unwrap();
        inner.begin_mtp(seq, 0).unwrap();
        let prefix = inner.prime_prefix_state(prompt, false, 32, &[], 0).unwrap();
        inner
            .paged_prefill(
                prompt,
                &prefix,
                Stream::default(mlx_core::stream::DeviceType::Gpu),
            )
            .unwrap();
    }
    inner
        .verify_mtp(&[
            ScheduledVerifyRow {
                seq_id: 1,
                first_position: 5,
                tokens: vec![3, 4, 5, 6],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 2,
                first_position: 9,
                tokens: vec![11, 12],
                speculative: true,
            },
        ])
        .unwrap();
    for result in inner
        .commit_mtp(&[
            ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ScheduledVerifyCommit { seq_id: 1, keep: 2 },
        ])
        .unwrap()
    {
        result.unwrap();
    }
    for (i, prompt) in prompts.iter().enumerate() {
        let seq = i as u32 + 1;
        inner.activate_paged_seq(seq).unwrap();
        let mut clean = tiny_inner();
        clean.activate_paged_seq(1).unwrap();
        let kept: &[u32] = if seq == 1 { &[3, 4] } else { &[11] };
        for &token in prompt.iter().chain(kept) {
            clean.decoder.step(token).unwrap();
        }
        assert_eq!(
            &*inner.decoder.step(15).unwrap().to_float32().unwrap(),
            &*clean.decoder.step(15).unwrap().to_float32().unwrap()
        );
    }
}

#[test]
fn incomplete_mtp_companion_is_rejected_before_payload_reads() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.tensors.remove("mtp.fc_hidden.weight");
    assert!(auxiliary::validate_mtp(&store, &c).is_err());
    assert_eq!(store.bytes_read, 0);
}

/// The fused kernels against the ordinary projections, including mixed
/// quantization, changing routes, missing slots and shared experts.
#[test]
fn fused_routed_experts_preserve_mixed_formats_and_changing_inputs() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    use mlx_core::array::DType;
    use std::sync::Arc;
    let (e, h, m) = (3usize, 2560usize, 640usize);
    for (gb, db) in [(4, 5), (4, 8), (5, 5), (5, 8)] {
        for tokens in [1usize, 2, 8] {
            for mut seed in [71u32, 197] {
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed
                };
                let mut bank = |e: usize, n: usize, k: usize, bits: usize, affine: bool| {
                    let values: Vec<u32> = (0..e * n * k * bits / 32).map(|_| next()).collect();
                    let scales = if affine {
                        let values: Vec<u16> = (0..e * n * k / 32)
                            .map(|_| {
                                half::f16::from_f32((next() % 97 + 1) as f32 / 16384.).to_bits()
                            })
                            .collect();
                        MxArray::from_float16(&values, &[(e * n) as i64, (k / 32) as i64]).unwrap()
                    } else {
                        let values: Vec<u8> =
                            (0..e * n * k / 16).map(|_| (next() % 64) as u8).collect();
                        MxArray::from_uint8(&values, &[(e * n) as i64, (k / 16) as i64]).unwrap()
                    };
                    let side = if affine { k / 32 } else { k / 128 };
                    let biases: Vec<u16> = (0..e * n * side)
                        .map(|_| {
                            half::f16::from_f32(
                                (next() % 97 + 1) as f32 / 16384. * if affine { -1. } else { 1. },
                            )
                            .to_bits()
                        })
                        .collect();
                    Arc::new(weights::Weight {
                        dense_bf16: None,
                        values: MxArray::from_uint32(
                            &values,
                            &[(e * n) as i64, (k * bits / 32) as i64],
                        )
                        .unwrap(),
                        scales: Some(scales),
                        biases: Some(
                            MxArray::from_float16(&biases, &[(e * n) as i64, side as i64]).unwrap(),
                        ),
                        group: 32,
                        bits: bits as i32,
                        mode: if affine {
                            "affine"
                        } else if bits == 4 {
                            "q4k"
                        } else {
                            "q5k"
                        }
                        .into(),
                        q8_symmetric_128: false,
                        qlinear: None,
                    })
                };
                let banks = [
                    bank(e, m, h, gb, false),
                    bank(e, m, h, gb, false),
                    bank(e, h, m, db, true),
                ];
                let shared = if tokens == 1 {
                    Some([
                        bank(1, m, h, 8, true),
                        bank(1, m, h, 8, true),
                        bank(1, h, m, 8, true),
                    ])
                } else {
                    None
                };
                let input: Vec<f32> = (0..tokens * h)
                    .map(|_| (next() % 1024) as f32 / 256. - 2.)
                    .collect();
                let x = MxArray::from_float32(&input, &[1, tokens as i64, h as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let selected: Vec<u32> = (0..tokens * 10).map(|_| next() % e as u32).collect();
                let ids = MxArray::from_uint32(&selected, &[(tokens * 10) as i64]).unwrap();
                let scores: Vec<f32> = (0..tokens * 10)
                    .map(|_| (next() % 19 + 1) as f32 / 100.)
                    .collect();
                let scores = MxArray::from_float32(&scores, &[1, tokens as i64, 10]).unwrap();
                let rows: Vec<i32> = (0..tokens * 10).map(|i| (i / 10) as i32).collect();
                let expanded = x
                    .reshape(&[tokens as i64, h as i64])
                    .unwrap()
                    .take(
                        &MxArray::from_int32(&rows, &[(tokens * 10) as i64]).unwrap(),
                        0,
                    )
                    .unwrap()
                    .reshape(&[(tokens * 10) as i64, 1, h as i64])
                    .unwrap();
                let gate = banks[0].expert_rows(&expanded, &ids, e, false).unwrap();
                let up = banks[1].expert_rows(&expanded, &ids, e, false).unwrap();
                let hidden = mlx_core::nn::Activations::swiglu_compiled(&gate, &up).unwrap();
                let down = banks[2]
                    .expert_rows(&hidden, &ids, e, false)
                    .unwrap()
                    .reshape(&[(tokens * 10) as i64, h as i64])
                    .unwrap();
                for score_type in [DType::Float32, DType::BFloat16] {
                    let scores = scores.astype(score_type).unwrap();
                    let expected = math::combine_expert_rows(&down, &scores, None, 10)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    let output = math::routed_experts(&x, &ids, &scores, &banks)
                        .unwrap()
                        .expect("mixed-format fast path");
                    assert_eq!(output.dtype().unwrap(), score_type);
                    if let Some(shared) = &shared {
                        let shared_gate = MxArray::from_float32(
                            &[if seed == 71 { -6.84375 } else { -4. }],
                            &[1, 1, 1],
                        )
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                        let g = shared[0].linear(&x).unwrap();
                        let u = shared[1].linear(&x).unwrap();
                        let h = math::swiglu(&g, &u).unwrap();
                        let shared_value = shared[2].linear(&h).unwrap();
                        let shared_value = math::sigmoid_mul(&shared_gate, &shared_value).unwrap();
                        for miss in [false, true] {
                            let mut selected = selected.clone();
                            if miss {
                                selected[9] = e as u32;
                            }
                            let ids = MxArray::from_uint32(&selected, &[10]).unwrap();
                            let route = math::routed_experts(&x, &ids, &scores, &banks)
                                .unwrap()
                                .unwrap();
                            let expected = route
                                .astype(DType::BFloat16)
                                .unwrap()
                                .add(&shared_value)
                                .unwrap();
                            let merged = math::routed_shared_experts(
                                &x,
                                &ids,
                                &scores,
                                &banks,
                                shared,
                                &shared_gate,
                            )
                            .unwrap()
                            .expect("routed/shared fast path");
                            assert_eq!(merged.dtype().unwrap(), DType::BFloat16);
                            assert_eq!(
                                &*merged.to_float32().unwrap(),
                                &*expected.to_float32().unwrap(),
                                "shared gate={gb}, down={db}, scores={score_type:?}, sentinel={miss}"
                            );
                        }
                        assert!(
                            math::routed_shared_experts(
                                &x,
                                &ids,
                                &scores,
                                &banks,
                                shared,
                                &shared_gate.astype(DType::Float32).unwrap()
                            )
                            .unwrap()
                            .is_none()
                        );
                    }

                    assert_eq!(
                        &*expected,
                        &*output.to_float32().unwrap(),
                        "gate={gb}, down={db}, tokens={tokens}, scores={score_type:?}"
                    );
                }
                assert!(
                    math::routed_experts(&x.astype(DType::Float32).unwrap(), &ids, &scores, &banks)
                        .unwrap()
                        .is_none()
                );
                assert!(
                    math::routed_experts(&x, &ids, &scores.astype(DType::Float16).unwrap(), &banks)
                        .unwrap()
                        .is_none()
                );
            }
        }
    }
}

#[test]
fn kquant_nax_gathers_match_dequantized_experts_with_tail_tiles() {
    use mlx_core::array::DType;
    // More than four rows per expert reaches the sorted RHS matrix path;
    // an explicit 79-row matrix reaches the general gathered matrix path.
    // Neither M=79 nor N=96 fills the NAX 64x64 tile.
    for (mode, bits, group, ratio, mins) in [
        ("q4k", 4usize, 32usize, 8usize, true),
        ("q5k", 5, 32, 8, true),
        ("q6k", 6, 16, 16, false),
        ("q3k", 3, 16, 16, false),
        ("iq4nl", 4, 32, 1, false),
        ("iq4xs", 4, 32, 8, false),
        ("iq3s", 8, 32, 8, false),
    ] {
        let (experts, n, k, m) = (3usize, 96usize, 256usize, 79usize);
        let side = if mins { 2 } else { 1 };
        let values: Vec<u32> = (0..experts * n * k * bits / 32)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9).wrapping_add(0x12345678))
            .collect();
        let scales: Vec<u8> = (0..experts * n * k / group * side)
            .map(|i| (i % 3 + 1) as u8)
            .collect();
        let bias = vec![
            half::f16::from_f32(1.0 / 1024.0).to_bits();
            experts * n * k / group / ratio * side
        ];
        let weight = weights::Weight {
            dense_bf16: None,
            values: MxArray::from_uint32(&values, &[(experts * n) as i64, (k * bits / 32) as i64])
                .unwrap(),
            scales: Some(
                MxArray::from_uint8(&scales, &[(experts * n) as i64, (k / group * side) as i64])
                    .unwrap()
                    .astype(if mins { DType::Uint8 } else { DType::Int8 })
                    .unwrap(),
            ),
            biases: Some(
                MxArray::from_float16(
                    &bias,
                    &[(experts * n) as i64, (k / group / ratio * side) as i64],
                )
                .unwrap(),
            ),
            group: group as i32,
            bits: bits as i32,
            mode: mode.into(),
            q8_symmetric_128: false,
            qlinear: None,
        };
        let w = weight
            .values
            .reshape(&[experts as i64, n as i64, (k * bits / 32) as i64])
            .unwrap();
        let s = weight
            .scales
            .as_ref()
            .unwrap()
            .reshape(&[experts as i64, n as i64, (k / group * side) as i64])
            .unwrap();
        let b = weight
            .biases
            .as_ref()
            .unwrap()
            .reshape(&[experts as i64, n as i64, (k / group / ratio * side) as i64])
            .unwrap();
        let dense = weight.dense().unwrap().to_float32().unwrap();
        for factor in [1i64, 2] {
            let reshape = |a: &MxArray| {
                let shape = a.shape().unwrap();
                a.reshape(&[shape[0] / factor, shape[1] * factor]).unwrap()
            };
            let narrow = weights::Weight {
                dense_bf16: None,
                values: reshape(&weight.values),
                scales: weight.scales.as_ref().map(reshape),
                biases: weight.biases.as_ref().map(reshape),
                qlinear: None,
                ..weight.clone()
            };
            let ids = MxArray::from_uint32(&[2, 1, 0, 2, 1, 0, 2, 0, 0, 1], &[10]).unwrap();
            for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
                let data: Vec<f32> = (0..10 * k * factor as usize)
                    .map(|i| (i % 7) as f32 / 64. - 0.046875)
                    .collect();
                let input = MxArray::from_float32(&data, &[10, 1, k as i64 * factor])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let expected = narrow
                    .gather_rows(&input, &ids, experts, false)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec();
                let direct = narrow
                    .expert_rows(&input, &ids, experts, false)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                assert_eq!(
                    &*direct, &expected,
                    "direct GEMV {mode}, factor={factor}, dtype={dtype:?}"
                );
            }
        }
        for sorted in [false, true] {
            let batches = if sorted { m } else { 3 };
            let rows = if sorted { 1 } else { m };
            let input: Vec<f32> = (0..batches * rows * k)
                .map(|i| (i % 7) as f32 / 64.0 - 0.046875)
                .collect();
            let x = MxArray::from_float32(&input, &[batches as i64, rows as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let ids: Vec<u32> = (0..batches)
                .map(|i| {
                    if sorted {
                        (i * experts / batches) as u32
                    } else {
                        (2 - i) as u32
                    }
                })
                .collect();
            let indices = MxArray::from_uint32(&ids, &[batches as i64]).unwrap();
            let mode_c = std::ffi::CString::new(mode).unwrap();
            let out = unsafe {
                mlx_sys::mlx_gather_qmm(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    s.as_raw_ptr(),
                    b.as_raw_ptr(),
                    std::ptr::null_mut(),
                    indices.as_raw_ptr(),
                    true,
                    group as i32,
                    bits as i32,
                    mode_c.as_ptr(),
                    sorted,
                )
            };
            let out = MxArray::from_handle(out, "K-quant gathered matrix test")
                .unwrap()
                .to_float32()
                .unwrap();
            let mut error = 0f32;
            for batch in 0..batches {
                for row in 0..rows {
                    for col in 0..n {
                        let want: f64 = (0..k)
                            .map(|j| {
                                input[(batch * rows + row) * k + j] as f64
                                    * dense[(ids[batch] as usize * n + col) * k + j] as f64
                            })
                            .sum();
                        let got = out[(batch * rows + row) * n + col];
                        assert!(got.is_finite(), "{mode} sorted={sorted}: nonfinite result");
                        error = error.max((got - want as f32).abs());
                    }
                }
            }
            assert!(error < 0.003, "{mode} sorted={sorted}: error={error}");
        }
    }
}

#[test]
fn sorted_expert_combine_keeps_product_rounding_and_reduction_order() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let (tokens, top) = (17usize, 10usize);
    let rows = tokens * top;
    let inverse = MxArray::from_uint32(
        &(0..rows)
            .map(|i| ((i * 37) % rows) as u32)
            .collect::<Vec<_>>(),
        &[rows as i64],
    )
    .unwrap();
    for hidden in [128usize, 2560] {
        for (value_type, score_type) in [
            (DType::BFloat16, DType::BFloat16),
            (DType::BFloat16, DType::Float32),
            (DType::Float32, DType::Float32),
        ] {
            let values = MxArray::from_float32(
                &(0..rows * hidden)
                    .map(|i| {
                        ((i * 997 % 253) as f32 - 126.) * if i % 7 == 0 { 16.0 } else { 0.0013 }
                    })
                    .collect::<Vec<_>>(),
                &[rows as i64, hidden as i64],
            )
            .unwrap()
            .astype(value_type)
            .unwrap();
            let scores = MxArray::from_float32(
                &(0..rows)
                    .map(|i| (i % 11 + 1) as f32 * 0.0113)
                    .collect::<Vec<_>>(),
                &[1, tokens as i64, top as i64],
            )
            .unwrap()
            .astype(score_type)
            .unwrap();
            let reference = values
                .take(&inverse, 0)
                .unwrap()
                .reshape(&[1, tokens as i64, top as i64, hidden as i64])
                .unwrap()
                .mul(&scores.expand_dims(-1).unwrap())
                .unwrap()
                .sum(Some(&[2]), Some(false))
                .unwrap()
                .to_float32()
                .unwrap();
            let raw = unsafe {
                mlx_sys::mlx_qwen4_sorted_combine(
                    values.as_raw_ptr(),
                    scores.as_raw_ptr(),
                    inverse.as_raw_ptr(),
                    top as i32,
                )
            };
            let actual = MxArray::from_handle(raw, "sorted combine test")
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(
                &*actual, &*reference,
                "{hidden} {value_type:?} {score_type:?}"
            );
        }
    }
}

#[test]
fn expert_aligned_prefill_preserves_quantized_projections_and_tile_tails() {
    use mlx_core::array::DType;
    let counts = [0usize, 31, 32, 33, 63, 64, 65, 0, 19];
    let ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &n)| std::iter::repeat_n(e as u32, n))
        .collect();
    let rows = ids.len();
    let indices = MxArray::from_uint32(&ids, &[rows as i64]).unwrap();
    let Some(tiles) = math::expert_tiles(&indices, counts.len()).unwrap() else {
        return; // The specialized path is unavailable on pre-NAX hardware.
    };
    let spans = tiles.to_uint32().unwrap();
    let mut covered = Vec::new();
    for span in spans.as_chunks::<2>().0.iter().filter(|v| v[0] != v[1]) {
        let (a, b) = (span[0] as usize, span[1] as usize);
        assert!(a < b && b <= rows && b - a <= 64);
        assert!(ids[a..b].iter().all(|&id| id == ids[a]));
        covered.extend(a..b);
    }
    assert_eq!(covered, (0..rows).collect::<Vec<_>>());
    for (mode, bits) in [("q4k", 4usize), ("q5k", 5), ("affine", 5), ("affine", 8)] {
        let (e, n, k) = (counts.len(), 128usize, 256usize);
        let affine = mode == "affine";
        let w = weights::Weight {
            dense_bf16: None,
            values: MxArray::from_uint32(
                &(0..e * n * k * bits / 32)
                    .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
                    .collect::<Vec<_>>(),
                &[(e * n) as i64, (k * bits / 32) as i64],
            )
            .unwrap(),
            scales: Some(if affine {
                MxArray::from_float16(
                    &vec![half::f16::from_f32(0.0013).to_bits(); e * n * k / 32],
                    &[(e * n) as i64, (k / 32) as i64],
                )
                .unwrap()
            } else {
                MxArray::from_uint8(
                    &(0..e * n * k / 32 * 2)
                        .map(|i| (i % 17 + 1) as u8)
                        .collect::<Vec<_>>(),
                    &[(e * n) as i64, (k / 32 * 2) as i64],
                )
                .unwrap()
            }),
            biases: Some(
                MxArray::from_float16(
                    &(0..e * n * if affine { k / 32 } else { k / 256 * 2 })
                        .map(|i| {
                            half::f16::from_f32(if affine {
                                -0.02 + (i % 7) as f32 * 0.001
                            } else {
                                0.00013 + (i % 7) as f32 * 0.0001
                            })
                            .to_bits()
                        })
                        .collect::<Vec<_>>(),
                    &[
                        (e * n) as i64,
                        if affine {
                            (k / 32) as i64
                        } else {
                            (k / 256 * 2) as i64
                        },
                    ],
                )
                .unwrap(),
            ),
            group: 32,
            bits: bits as i32,
            mode: mode.into(),
            q8_symmetric_128: false,
            qlinear: None,
        };
        let x = MxArray::from_float32(
            &(0..rows * k)
                .map(|i| ((i * 13 % 251) as f32 - 125.) / 128.)
                .collect::<Vec<_>>(),
            &[rows as i64, 1, k as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let reference = w
            .expert_rows(&x, &indices, e, true)
            .unwrap()
            .to_float32()
            .unwrap();
        let tiled = w
            .tiled_expert_rows(&x, &indices, &tiles, e)
            .unwrap()
            .expect("supported prefill format");
        let actual = tiled.to_float32().unwrap();
        assert_eq!(&*actual, &*reference, "expert-aligned {mode}/{bits}");
    }
}

#[test]
fn stable_gpu_routing_preserves_duplicates_tails_and_inverse() {
    use mlx_core::array::MxArray;
    for (experts, rows) in [
        (7, 3),
        (7, 257),
        (256, 1024),
        (454, 49),
        (512, 1),
        (512, 200),
        (454, 257),
        (454, 10240),
        (511, 2049),
        (512, 257),
        (512, 10240),
        (513, 257),
        (1000, 2049),
    ] {
        let ids: Vec<u32> = (0..rows)
            .map(|i| ((i * 7919 + i / 11) % experts) as u32)
            .collect();
        let input = MxArray::from_uint32(&ids, &[rows as i64]).unwrap();
        let (order, inverse, sorted) = math::route_sort(&input, experts).unwrap().unwrap();
        let mut want: Vec<u32> = (0..rows as u32).collect();
        want.sort_by_key(|&i| ids[i as usize]);
        assert_eq!(&*order.to_uint32().unwrap(), &want);
        assert_eq!(
            &*sorted.to_uint32().unwrap(),
            &want.iter().map(|&i| ids[i as usize]).collect::<Vec<_>>()
        );
        let inverse = inverse.to_uint32().unwrap();
        for (rank, &row) in want.iter().enumerate() {
            assert_eq!(inverse[row as usize], rank as u32);
        }
    }
}

#[test]
fn compact_q8_decode_preserves_promoted_gemv_and_bf16_rounding() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::quantized_linear::QuantizedLinear;
    // Fast GEMV, the ordinary K tail, four-row injection, a paired
    // down/inject projection, and output row tails use distinct MLX walks.
    for (n, k) in [
        (64, 2560),
        (4, 2560),
        (324, 10240),
        (64, 320),
        (10240, 320),
        (20, 640),
        (64, 288),
        // Together with 288/320, cover each admitted tail length in the
        // ordinary 128-column walk, including a completely full final block.
        (64, 352),
        (64, 384),
    ] {
        let codes: Vec<u32> = (0..n * k / 4)
            .map(|i| (i as u32).wrapping_mul(2654435761).wrapping_add(0x89abcdef))
            .collect();
        let scales: Vec<f32> = (0..n * k / 32)
            .map(|i| ((i * 13 % 37) as f32 + 1.) / 4096.)
            .collect();
        let biases: Vec<f32> = scales
            .iter()
            .enumerate()
            .map(|(i, s)| -s * (64 + i % 129) as f32)
            .collect();
        let w = MxArray::from_uint32(&codes, &[n as i64, k as i64 / 4]).unwrap();
        let s = MxArray::from_float32(&scales, &[n as i64, k as i64 / 32])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let b = MxArray::from_float32(&biases, &[n as i64, k as i64 / 32])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let reference = QuantizedLinear::new(
            w.clone(),
            s.clone(),
            Some(b.clone()),
            None,
            32,
            8,
            "affine".into(),
        );
        for offset in [0, 17] {
            let values: Vec<f32> = (0..k)
                .map(|i| ((i * 19 + offset) % 257) as f32 / 128. - 1.)
                .collect();
            let x = MxArray::from_float32(&values, &[1, 1, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let expected = reference.forward(&x).unwrap().to_float32().unwrap();
            let raw = unsafe {
                mlx_sys::mlx_qwen4_dense_decode(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    s.as_raw_ptr(),
                    b.as_raw_ptr(),
                )
            };
            let actual = MxArray::from_handle(raw, "compact Q8 decode specialization must run")
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(
                &*actual, &*expected,
                "compact Q8 GEMV N={n} K={k} offset={offset}"
            );
            if n == 10240 && k == 320 {
                let values: Vec<_> = (0..n)
                    .map(|i| ((i * 31 + offset) % 511) as f32 / 128. - 2.)
                    .collect();
                let normed = MxArray::from_float32(&values, &[1, 1, n as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let up = reference.forward(&x).unwrap();
                let want = math::sigmoid_mul(&up, &normed)
                    .unwrap()
                    .reshape(&[1, 1, 4, 2560])
                    .unwrap()
                    .mean(Some(&[-2]), Some(false))
                    .unwrap();
                let raw = unsafe {
                    mlx_sys::mlx_qwen4_hyper_up(
                        x.as_raw_ptr(),
                        w.as_raw_ptr(),
                        s.as_raw_ptr(),
                        b.as_raw_ptr(),
                        normed.as_raw_ptr(),
                    )
                };
                let got = MxArray::from_handle(raw, "hyper up specialization must run").unwrap();
                assert_eq!(
                    &*got.to_float32().unwrap(),
                    &*want.to_float32().unwrap(),
                    "hyper up BF16 gate, product and mean offset={offset}"
                );
            }
            let wide = x.broadcast_to(&[1, 2, k as i64]).unwrap();
            assert!(
                unsafe {
                    mlx_sys::mlx_qwen4_dense_decode(
                        wide.as_raw_ptr(),
                        w.as_raw_ptr(),
                        s.as_raw_ptr(),
                        b.as_raw_ptr(),
                    )
                }
                .is_null()
            );
        }
    }
}

#[test]
fn hyper_up_preserves_native_sigmoid_halfway_rounding() {
    use mlx_core::array::DType;
    use mlx_core::models::quantized_linear::QuantizedLinear;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    // exp(6.84375) lies almost exactly halfway between adjacent BF16
    // values. The native sigmoid and precise::exp round it differently.
    // Four synthetic rows reproduce a captured full-model mixer failure
    // without retaining checkpoint weights in the regression fixture.
    let gates = [-3.71875, -5.3125, 193.0 / 512.0, -6.84375];
    let norms = [-0.03125, 0.3046875, -115.0 / 512.0, 1.375];
    let w = MxArray::zeros(&[10240, 80], Some(DType::Uint32)).unwrap();
    let s = MxArray::zeros(&[10240, 10], Some(DType::Float16)).unwrap();
    let mut biases = vec![0.; 10240 * 10];
    let mut normed = vec![0.; 10240];
    for i in 0..4 {
        biases[i * 2560 * 10] = gates[i];
        normed[i * 2560] = norms[i];
    }
    let b = MxArray::from_float32(&biases, &[10240, 10])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let n = MxArray::from_float32(&normed, &[1, 1, 10240])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut values = vec![0.; 320];
    values[0] = 1.;
    let x = MxArray::from_float32(&values, &[1, 1, 320])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let reference = QuantizedLinear::new(
        w.clone(),
        s.clone(),
        Some(b.clone()),
        None,
        32,
        8,
        "affine".into(),
    );
    let up = reference.forward(&x).unwrap();
    let expected = math::sigmoid_mul(&up, &n)
        .unwrap()
        .reshape(&[1, 1, 4, 2560])
        .unwrap()
        .mean(Some(&[-2]), Some(false))
        .unwrap()
        .to_float32()
        .unwrap();
    let actual = MxArray::from_handle(
        unsafe {
            mlx_sys::mlx_qwen4_hyper_up(
                x.as_raw_ptr(),
                w.as_raw_ptr(),
                s.as_raw_ptr(),
                b.as_raw_ptr(),
                n.as_raw_ptr(),
            )
        },
        "native sigmoid mixer regression",
    )
    .unwrap()
    .to_float32()
    .unwrap();
    assert_eq!(&*actual, &*expected);
}

/// The window is sized from checkpoint dimensions against the reserved
/// scratch alone: wider dimensions and a dominant PLE stage narrow it under
/// the same reservation, and a smaller reservation narrows it.
#[test]
fn prefill_window_uses_dimensions_against_the_reserved_scratch() {
    let raw =
        serde_json::from_slice(&std::fs::read(fixture().join("config.json")).unwrap()).unwrap();
    let mut config = config::Config::parse(&raw).unwrap();
    let context = config.max_position_embeddings;
    let transient = Some(memory::prefill_scratch(
        &memory::flash_next_config(),
        MAX_PREFILL_CHUNK,
        context,
    ));
    let small = memory::prefill_window(&config, transient, context);
    config.hidden_size = 8192;
    config.hc_count = 4;
    config.moe_intermediate_size = 4096;
    config.num_attention_heads = 32;
    config.head_dim = 256;
    config.num_experts_per_tok = 10;
    config.indexer_budget = 2048;
    let large = memory::prefill_window(&config, transient, context);
    assert!(large < small);
    let old_ple = config.ple_conv_kernel_size;
    config.ple_conv_kernel_size = 64;
    assert!(
        memory::prefill_window(&config, transient, context) < large,
        "A dominant PLE stage must reduce the admitted window"
    );
    config.ple_conv_kernel_size = old_ple;
    let smaller = transient.map(|bytes| bytes / 2);
    assert!(memory::prefill_window(&config, smaller, context) < large);
}

/// The MTP hidden norm is one RMS per hyper-connection stream: stretching a
/// single stream of every target hidden row leaves the head's residual and
/// logits where they were, where a norm over the joined streams moves them.
#[test]
fn mtp_hidden_norm_is_per_stream() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    assert!(c.hc_count >= 2, "the fixture must carry several streams");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mtp-oracle.json")).unwrap()).unwrap();
    let shape = [1, 1, (c.hc_count * c.hidden_size) as i64];
    let mut reference = decoder::Decoder::new(
        c.clone(),
        weights::Store::open_fixture(&path, None).unwrap(),
    )
    .unwrap();
    let mut stretched = decoder::Decoder::new(
        c.clone(),
        weights::Store::open_fixture(&path, None).unwrap(),
    )
    .unwrap();
    let (mut reference_cache, mut stretched_cache) = (
        decoder::LayerCache::default(),
        decoder::LayerCache::default(),
    );
    let mut worst = 0f32;
    for row in oracle["rows"].as_array().unwrap() {
        let values: Vec<f32> = row["input_hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let token = row["token"].as_u64().unwrap() as u32;
        let position = row["position"].as_u64().unwrap() as usize;
        // Sixteen times stream 0: exact in bf16, so only the norm's grouping
        // can tell the two rows apart.
        let mut scaled = values.clone();
        for v in &mut scaled[..c.hidden_size] {
            *v *= 16.0;
        }
        let hidden = MxArray::from_float32(&values, &shape)
            .unwrap()
            .astype(mlx_core::array::DType::BFloat16)
            .unwrap();
        let scaled = MxArray::from_float32(&scaled, &shape)
            .unwrap()
            .astype(mlx_core::array::DType::BFloat16)
            .unwrap();
        let (h, logits, next) = reference
            .draft_step(&[hidden], &[token], position, &mut reference_cache)
            .unwrap();
        reference_cache = next;
        let (h2, logits2, next) = stretched
            .draft_step(&[scaled], &[token], position, &mut stretched_cache)
            .unwrap();
        stretched_cache = next;
        for (a, b) in [(h, h2), (logits, logits2)] {
            let diff = a
                .to_float32()
                .unwrap()
                .iter()
                .zip(b.to_float32().unwrap().iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            worst = worst.max(diff);
        }
    }
    assert!(
        worst < 0.02,
        "a stretched stream moved the draft head by {worst}"
    );
}

#[test]
fn mtp_cache_only_prefill_matches_full_head_history_and_keeps_target_state() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mtp-oracle.json")).unwrap()).unwrap();
    let rows = oracle["rows"].as_array().unwrap();
    let tokens: Vec<u32> = rows
        .iter()
        .map(|r| r["token"].as_u64().unwrap() as u32)
        .collect();
    let hidden: Vec<MxArray> = rows
        .iter()
        .map(|r| {
            let values: Vec<f32> = r["input_hidden"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            MxArray::from_float32(&values, &[1, 1, (c.hc_count * c.hidden_size) as i64])
                .unwrap()
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap()
        })
        .collect();
    for width in [1, 3, 8, 16] {
        let mut reference = decoder::Decoder::new(
            c.clone(),
            weights::Store::open_fixture(&path, None).unwrap(),
        )
        .unwrap();
        let mut candidate = decoder::Decoder::new(
            c.clone(),
            weights::Store::open_fixture(&path, None).unwrap(),
        )
        .unwrap();
        candidate.history = vec![3, 9, 7];
        let mut full_cache = decoder::LayerCache::default();
        let mut fast_cache = decoder::LayerCache::default();
        for i in 0..16 {
            full_cache = reference
                .draft_step(&hidden[i..=i], &tokens[i..=i], i, &mut full_cache)
                .unwrap()
                .2;
        }
        for start in (0..16).step_by(width) {
            let end = (start + width).min(16);
            candidate
                .draft_prefill(
                    &hidden[start..end],
                    &tokens[start..end],
                    start,
                    &mut fast_cache,
                )
                .unwrap();
        }
        let (_, a, _) = reference
            .draft_step(&hidden[16..17], &tokens[16..17], 16, &mut full_cache)
            .unwrap();
        let (_, b, _) = candidate
            .draft_step(&hidden[16..17], &tokens[16..17], 16, &mut fast_cache)
            .unwrap();
        let a = a.to_float32().unwrap();
        let b = b.to_float32().unwrap();
        let error = a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 0.04, "MTP history width={width}, error={error}");
        assert_eq!(candidate.history, [3, 9, 7]);
    }
}

#[test]
fn mtp_first_draft_pass_extends_only_the_trusted_history() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mtp-oracle.json")).unwrap()).unwrap();
    let rows = oracle["rows"].as_array().unwrap();
    let tokens: Vec<u32> = rows
        .iter()
        .map(|r| r["token"].as_u64().unwrap() as u32)
        .collect();
    let hidden: Vec<MxArray> = rows
        .iter()
        .map(|r| {
            let values: Vec<f32> = r["input_hidden"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            MxArray::from_float32(&values, &[1, 1, (c.hc_count * c.hidden_size) as i64])
                .unwrap()
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap()
        })
        .collect();
    let decoder = || {
        decoder::Decoder::new(
            c.clone(),
            weights::Store::open_fixture(&path, None).unwrap(),
        )
        .unwrap()
    };
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    // Rows start..end - 1 are trusted history, row end - 1 runs the head.
    for (start, end) in [(0, 1), (0, 6), (5, 11), (3, 17)] {
        let head = end - 1;
        let mut reference = decoder();
        let mut candidate = decoder();
        let mut base = decoder::LayerCache::default();
        if start > 0 {
            reference
                .draft_prefill(&hidden[..start], &tokens[..start], 0, &mut base)
                .unwrap();
        }
        let mut separate = base.clone();
        if head > start {
            reference
                .draft_prefill(
                    &hidden[start..head],
                    &tokens[start..head],
                    start,
                    &mut separate,
                )
                .unwrap();
        }
        let (_, expected, _) = reference
            .draft_step(&hidden[head..end], &tokens[head..end], head, &mut separate)
            .unwrap();
        let mut merged = base.clone();
        let (_, actual, draft) = candidate
            .draft_step(&hidden[start..end], &tokens[start..end], start, &mut merged)
            .unwrap();
        assert_eq!(
            merged.history_shape(),
            separate.history_shape(),
            "rows {start}..{end}: the trusted cache must hold the history rows only"
        );
        assert_eq!(merged.history_shape().0, head);
        assert_eq!(draft.history_shape().0, end, "rows {start}..{end}");
        let expected = expected.to_float32().unwrap();
        let actual = actual.to_float32().unwrap();
        let oracle: Vec<f32> = rows[head]["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        for (name, other) in [("separate passes", &expected[..]), ("oracle", &oracle[..])] {
            let error = actual
                .iter()
                .zip(other)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(error < 0.04, "rows {start}..{end} vs {name}: {error}");
            assert_eq!(
                argmax(&actual),
                argmax(other),
                "rows {start}..{end} vs {name}"
            );
        }
        assert!(candidate.history.is_empty());
    }
}

#[test]
fn draft_pass_submits_its_input_rows_before_the_head() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("mtp-oracle.json")).unwrap()).unwrap();
    let rows = &oracle["rows"].as_array().unwrap()[..3];
    let tokens: Vec<u32> = rows
        .iter()
        .map(|r| r["token"].as_u64().unwrap() as u32)
        .collect();
    let hidden: Vec<MxArray> = rows
        .iter()
        .map(|r| {
            let values: Vec<f32> = r["input_hidden"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            MxArray::from_float32(&values, &[1, 1, (c.hc_count * c.hidden_size) as i64])
                .unwrap()
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap()
        })
        .collect();
    let mut decoder = decoder::Decoder::new(
        c.clone(),
        weights::Store::open_fixture(&path, None).unwrap(),
    )
    .unwrap();
    let (next, logits, _) = decoder
        .draft_step(&hidden, &tokens, 0, &mut decoder::LayerCache::default())
        .unwrap();
    MxArray::eval_arrays(&[&next, &logits]).unwrap();
    let log = decoder.submit_log.take();
    assert_eq!(
        log.iter()
            .filter(|c| *c == "qwen4::mtp::draft_input")
            .count(),
        1,
        "{log:?}"
    );
    assert_eq!(
        log[..2],
        ["qwen4::mtp::draft_input", "qwen4::decoder::kv"],
        "the input rows reach the GPU before the head's attention: {log:?}"
    );
    decoder
        .draft_prefill(
            &hidden[..2],
            &tokens[..2],
            0,
            &mut decoder::LayerCache::default(),
        )
        .unwrap();
    assert_eq!(
        decoder.submit_log.take(),
        ["qwen4::mtp::draft_input"],
        "a history window submits its input rows once"
    );
}

/// `[1, 2, n, 8]` BF16 draft K/V rows (finite bit patterns), laid out like the
/// transposed projections the draft path writes.
fn draft_kv_rows(seed: &mut u64, n: usize) -> MxArray {
    let bits: Vec<u16> = (0..n * 16)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 16) as u16 & 0xBFFF
        })
        .collect();
    MxArray::from_bfloat16(&bits, &[1, n as i64, 2, 8])
        .unwrap()
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap()
}

#[test]
fn draft_history_buffer_matches_its_concatenated_rows() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let extend = |reference: Option<&(MxArray, MxArray)>, k: &MxArray, v: &MxArray| match reference
    {
        Some((rk, rv)) => (
            MxArray::concatenate(rk, k, 2).unwrap(),
            MxArray::concatenate(rv, v, 2).unwrap(),
        ),
        None => (k.clone(), v.clone()),
    };
    let mut owner = decoder::LayerCache::default();
    let mut trusted: Option<(MxArray, MxArray)> = None;
    let mut step = 0;
    let mut prev_cap = 0i64;
    while trusted.as_ref().map_or(0, |r| r.0.shape_at(2).unwrap()) < 600 {
        let n = 1 + step % 4;
        let (k, v) = (draft_kv_rows(&mut seed, n), draft_kv_rows(&mut seed, n));
        let mut cache = owner.clone();
        cache.append_draft_kv(&k, &v).unwrap();
        let extended = extend(trusted.as_ref(), &k, &v);
        let next_rows = extended.0.shape_at(2).unwrap();
        let next_cap = cache.draft_kv().unwrap().1.shape_at(2).unwrap();
        let check_bits = next_cap != prev_cap || step % 16 == 0 || next_rows >= 600;
        prev_cap = next_cap;
        let mut heads = vec![(cache.clone(), extended.clone())];
        for _ in 0..2 {
            let (mut draft, reference) = heads.last().cloned().unwrap();
            let (k, v) = (draft_kv_rows(&mut seed, 1), draft_kv_rows(&mut seed, 1));
            draft.append_draft_kv(&k, &v).unwrap();
            heads.push((draft, extend(Some(&reference), &k, &v)));
        }
        let mut holders = vec![(&cache, &extended)];
        holders.extend(heads[1..].iter().map(|(c, r)| (c, r)));
        if let Some(reference) = &trusted {
            holders.push((&owner, reference));
        }
        for (holder, reference) in holders {
            let (rows, keys, values) = holder.draft_kv().unwrap();
            assert_eq!(rows as i64, reference.0.shape_at(2).unwrap(), "step {step}");
            if !check_bits {
                continue;
            }
            let random: Vec<i32> = (0..7)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed % rows as u64) as i32
                })
                .collect();
            let all: Vec<i32> = (0..rows as i32).collect();
            for indices in [all, random] {
                let indices = MxArray::from_int32(&indices, &[indices.len() as i64]).unwrap();
                for (buffer, expected) in [(keys, &reference.0), (values, &reference.1)] {
                    assert_eq!(
                        buffer
                            .take(&indices, 2)
                            .unwrap()
                            .to_uint16_native()
                            .unwrap(),
                        expected
                            .take(&indices, 2)
                            .unwrap()
                            .to_uint16_native()
                            .unwrap(),
                        "step {step}: {rows} rows"
                    );
                }
            }
        }
        owner = cache;
        trusted = Some(extended);
        step += 1;
    }
}

#[test]
fn draft_history_appends_in_place() {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    // An eval's command buffer holds its outputs' buffers until its completion
    // handler runs, after the eval returns; a write before that copies instead of
    // donating, so the next append waits for the GPU to retire it.
    let storage = |cache: &decoder::LayerCache| {
        let (_, keys, values) = cache.draft_kv().unwrap();
        MxArray::eval_arrays(&[keys, values]).unwrap();
        mlx_core::array::memory::synchronize();
        (keys.storage_ptr(), values.storage_ptr())
    };
    let mut owner = decoder::LayerCache::default();
    let (k, v) = (draft_kv_rows(&mut seed, 1), draft_kv_rows(&mut seed, 1));
    owner.append_draft_kv(&k, &v).unwrap();
    let start = storage(&owner);
    assert!(!start.0.is_null() && !start.1.is_null());
    let mut holder = owner.clone();
    for n in [3, 1, 1, 2, 1, 1, 4, 1] {
        let mut next = holder.clone();
        let (k, v) = (draft_kv_rows(&mut seed, n), draft_kv_rows(&mut seed, n));
        next.append_draft_kv(&k, &v).unwrap();
        holder = next;
    }
    assert_eq!(
        storage(&holder),
        start,
        "appends that fit write the buffer in place"
    );
    assert_eq!(owner.draft_kv().unwrap().0, 1);
    let mut grown = holder.clone();
    let (k, v) = (draft_kv_rows(&mut seed, 256), draft_kv_rows(&mut seed, 256));
    grown.append_draft_kv(&k, &v).unwrap();
    let after = storage(&grown);
    assert!(
        after.0 != start.0 && after.1 != start.1,
        "a growth moves the rows"
    );
    assert_eq!(
        storage(&holder),
        start,
        "the other holders keep their buffer"
    );
}

#[test]
fn mtp_accepted_rows_wait_for_the_next_first_draft_pass() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    use rand::SeedableRng;
    let mut inner = tiny_inner();
    let params = inner.resolve_params(&mlx_core::engine::types::ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        ..Default::default()
    });
    assert_eq!(
        params.mtp_depth, 2,
        "Flash Next drafts two tokens by default"
    );
    let prompt = [3, 9, 5, 2, 7, 11, 12, 8, 10];
    assert!(inner.decoder.prefill_chunk_size > prompt.len());
    inner.activate_paged_seq(1).unwrap();
    inner.begin_mtp(1, 0).unwrap();
    let prefix = inner
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    let logits = inner
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    assert_eq!(inner.mtp.draft_rows(1), Some((0, 8)));
    let anchor = logits.argmax(-1, None).unwrap().item_at_int32(0).unwrap() as u32;
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let proposal = inner
        .propose_mtp(1, anchor, 2, &params, &mut rng, false)
        .unwrap();
    assert_eq!(proposal.draft_ids.len(), 2);
    assert_eq!(
        inner.mtp.draft_rows(1),
        Some((8, 0)),
        "the anchor row stays out of the persistent draft cache"
    );
    let mut tokens = vec![anchor];
    tokens.extend(proposal.draft_ids.iter().map(|&t| t as u32));
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: prompt.len() as u32,
            tokens: tokens.clone(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(
        inner.mtp.draft_rows(1),
        Some((8, 2)),
        "commit leaves accepted rows for the next proposal"
    );
    let next = inner
        .propose_mtp(1, 13, 2, &params, &mut rng, false)
        .unwrap();
    assert_eq!(next.draft_ids.len(), 2);
    assert_eq!(inner.mtp.draft_rows(1), Some((10, 0)));
    // Whole windows are written as soon as they fill.
    let mut windowed = tiny_inner();
    windowed.decoder.prefill_chunk_size = 4;
    windowed.activate_paged_seq(1).unwrap();
    windowed.begin_mtp(1, 0).unwrap();
    let prompt = [3, 9, 5, 2, 7, 11, 12, 8, 10, 6];
    let prefix = windowed
        .prime_prefix_state(&prompt, false, 32, &[], 0)
        .unwrap();
    windowed
        .paged_prefill(
            &prompt,
            &prefix,
            Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    assert_eq!(windowed.mtp.draft_rows(1), Some((8, 1)));
}

struct CompleteGdnInputs {
    qkv: MxArray,
    z: MxArray,
    a: MxArray,
    b: MxArray,
    conv: MxArray,
    scale: MxArray,
    dt: MxArray,
    norm: MxArray,
    kernel: usize,
}

impl CompleteGdnInputs {
    fn new(kernel: usize, seed: u32) -> Self {
        use mlx_core::array::DType;
        let mut seed = seed;
        let mut make = |shape: &[i64], scale: f32, shift: f32, dtype| {
            let values: Vec<_> = (0..shape.iter().product::<i64>())
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed as f64 / u32::MAX as f64 * 2.0 - 1.0) as f32 * scale + shift
                })
                .collect();
            MxArray::from_float32(&values, shape)
                .unwrap()
                .astype(dtype)
                .unwrap()
        };
        let out = Self {
            qkv: make(&[1, 1, 10240], 2.0, 0., DType::BFloat16),
            z: make(&[1, 1, 48, 128], 4.0, 0., DType::BFloat16),
            a: make(&[1, 1, 48], 20., 0., DType::BFloat16)
                .astype(DType::Float32)
                .unwrap(),
            b: make(&[1, 1, 48], 20., 0., DType::BFloat16)
                .astype(DType::Float32)
                .unwrap(),
            conv: make(&[10240, kernel as i64], 0.25, 0., DType::Float32),
            scale: make(&[48], 0.49, -0.5, DType::Float32),
            dt: make(&[48], 1., 0., DType::Float32),
            norm: make(&[128], 0.5, 1., DType::BFloat16),
            kernel,
        };
        MxArray::eval_arrays(&[
            &out.qkv, &out.z, &out.a, &out.b, &out.conv, &out.scale, &out.dt, &out.norm,
        ])
        .unwrap();
        out
    }

    fn run(
        &self,
        compiled: bool,
        history: &MxArray,
        state: &MxArray,
    ) -> (MxArray, MxArray, MxArray) {
        use mlx_core::array::DType;
        if compiled {
            return math::complete_gdn(
                &self.qkv,
                &self.z,
                &self.a,
                &self.b,
                &self.conv,
                history,
                &self.scale,
                &self.dt,
                state,
                &self.norm,
                1e-6,
            )
            .unwrap();
        }
        let mut history = Some(history.clone());
        let qkv =
            math::conv_with_completion(&self.qkv, &self.conv, &mut history, self.kernel, 1, false)
                .unwrap();
        let q = math::l2(
            &qkv.slice_axis(2, 0, 2048)
                .unwrap()
                .reshape(&[1, 16, 128])
                .unwrap(),
        )
        .unwrap()
        .mul_scalar(128f64.powf(-0.5))
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .reshape(&[1, 16, 1, 128])
        .unwrap();
        let k = math::l2(
            &qkv.slice_axis(2, 2048, 4096)
                .unwrap()
                .reshape(&[1, 16, 128])
                .unwrap(),
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .reshape(&[1, 16, 1, 128])
        .unwrap();
        let v = qkv
            .slice_axis(2, 4096, 10240)
            .unwrap()
            .reshape(&[1, 48, 128])
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let (decay, beta) = math::gdn_gates(&self.a, &self.b, &self.scale, &self.dt).unwrap();
        let (out, next) = math::recurrent_step(
            &q,
            &k,
            &v,
            &decay.reshape(&[1, 48, 1, 1]).unwrap(),
            &beta.reshape(&[1, 48, 1]).unwrap(),
            state,
        )
        .unwrap();
        let out = math::norm(
            &out.astype(DType::BFloat16).unwrap(),
            &self.norm,
            128,
            1e-6,
            false,
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
        let out = math::sigmoid_mul(&self.z.astype(DType::Float32).unwrap(), &out)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[1, 1, 6144])
            .unwrap();
        (out, next, history.unwrap())
    }
}

#[test]
fn complete_gdn_replay_preserves_outputs_and_independent_histories() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    for kernel in [2, 4, 8] {
        let inputs = [
            CompleteGdnInputs::new(kernel, 71),
            CompleteGdnInputs::new(kernel, 197),
        ];
        let state = MxArray::zeros(&[1, 48, 128, 128], Some(DType::Float32)).unwrap();
        let history = MxArray::zeros(&[kernel as i64 - 1, 10240], Some(DType::BFloat16)).unwrap();
        let mut refs = [
            (history.clone(), state.clone()),
            (history.clone(), state.clone()),
        ];
        let mut compiled = refs.clone();
        let mut compact = refs.clone();
        // Interleave two owners through one compiled trace. Changing both weights
        // and inputs also detects accidental capture of a prior layer's arrays.
        for step in 0..24 {
            let owner = step % 2;
            let x = &inputs[(step / 2) % 2];
            let (a, sa, ha) = x.run(false, &refs[owner].0, &refs[owner].1);
            let (b, sb, hb) = x.run(true, &compiled[owner].0, &compiled[owner].1);
            let (d, sd, hd) = math::complete_gdn(
                &x.qkv,
                &x.z,
                &x.a.astype(DType::BFloat16).unwrap(),
                &x.b.astype(DType::BFloat16).unwrap(),
                &x.conv,
                &compact[owner].0,
                &x.scale,
                &x.dt,
                &compact[owner].1,
                &x.norm,
                1e-6,
            )
            .unwrap();
            for (name, a, b) in [
                ("output", &a, &b),
                ("state", &sa, &sb),
                ("history", &ha, &hb),
                ("compact output", &a, &d),
                ("compact state", &sa, &sd),
                ("compact history", &ha, &hd),
            ] {
                let a = a.to_float32().unwrap();
                let b = b.to_float32().unwrap();
                let error = a
                    .iter()
                    .zip(b.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let different = a.iter().zip(b.iter()).filter(|(a, b)| a != b).count();
                assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()));
                assert_eq!(
                    different, 0,
                    "kernel={kernel}, step={step}, {name}, max error={error}"
                );
            }
            refs[owner] = (ha, sa);
            compiled[owner] = (hb, sb);
            compact[owner] = (hd, sd);
        }
        // Published outputs did not mutate the input snapshot retained above.
        assert!(state.to_float32().unwrap().iter().all(|&v| v == 0.));
        assert!(history.to_float32().unwrap().iter().all(|&v| v == 0.));
    }
}

#[test]
fn wide_causal_windows_match_singleton_with_pages_media_and_retained_prefix() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let mut c = config::Config::parse(&raw).unwrap();
    c.indexer_budget = 2048;
    c.max_position_embeddings = 2048;
    let mut reference = decoder::Decoder::new(
        c.clone(),
        weights::Store::open_fixture(&path, None).unwrap(),
    )
    .unwrap();
    let mut candidate = decoder::Decoder::new(
        c.clone(),
        weights::Store::open_fixture(&path, None).unwrap(),
    )
    .unwrap();
    let mut pages = paged::create_fixture(&c).unwrap();
    pages.begin_request(1).unwrap();
    candidate.paged = Some(pages);
    let positions: Vec<_> = (0..256)
        .map(|i| [i as i64 / 3, i as i64 / 7, i as i64 % 11])
        .collect();
    reference.positions = positions.clone();
    candidate.positions = positions;
    reference.rope_delta = -4;
    candidate.rope_delta = -4;
    for count in [7, 65, 128, 3] {
        let tokens: Vec<u32> = (0..count).map(|i| (i % 11 + 1) as u32).collect();
        let mut a = None;
        for &token in &tokens {
            a = Some(reference.step(token).unwrap());
        }
        let a = a.unwrap().to_float32().unwrap();
        let b = candidate
            .prefill_chunk(&tokens, None, true)
            .unwrap()
            .to_float32()
            .unwrap();
        let error = a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            error < 0.04,
            "wide causal window={count}, max logit error={error}"
        );
        assert_eq!(
            candidate.paged.as_ref().unwrap().request_tokens(),
            reference.history
        );
    }
    let a = reference.step(9).unwrap().to_float32().unwrap();
    let b = candidate.step(9).unwrap().to_float32().unwrap();
    let error = a
        .iter()
        .zip(b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(error < 0.04, "wide-window continuation error={error}");
}

#[test]
#[cfg(target_os = "macos")]
fn paged_compiled_writes_retain_offset_projection_views() {
    assert_eq!(
        unsafe { mlx_sys::mlx_paged_kv_write_compile_offset_views_check() },
        1
    );
}

#[test]
fn paged_writes_accept_offset_projection_views() {
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let mut pages = paged::create_fixture(&c).unwrap();
    pages.begin_request(1).unwrap();
    let h = c.num_key_value_heads;
    let d = c.head_dim;
    for n in [1usize, 33] {
        let base = pages.request_tokens().len();
        pages.record_tokens(&vec![3; n]).unwrap();
        let backing = MxArray::from_float32(
            &(0..2 * n * h * d)
                .map(|i| (i % 127) as f32 / 16.)
                .collect::<Vec<_>>(),
            &[(2 * n) as i64, h as i64, d as i64],
        )
        .unwrap()
        .astype(mlx_core::array::DType::BFloat16)
        .unwrap();
        MxArray::eval_arrays(&[&backing]).unwrap();
        let view = backing.slice_axis(0, n as i64, (2 * n) as i64).unwrap();
        let expected = view
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        paged::write_rows(&mut pages, 0, &view, &view, base as u32, base as u32).unwrap();
        drop(view);
        drop(backing);
        pages.eval_pending_pool_writes().unwrap();
        let ids = (base..base + n).map(|i| i as i32).collect::<Vec<_>>();
        let (k, v) = paged::gather_selected(&pages, 0, &ids, h, d).unwrap();
        assert_eq!(&*k.to_float32().unwrap(), &*expected);
        assert_eq!(&*v.to_float32().unwrap(), &*expected);
    }
}

#[test]
fn gather_window_runtime_shapes_match_selected() {
    use mlx_core::array::DType;
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    let mut pages = paged::create_fixture(&c).unwrap();
    pages.begin_request(1).unwrap();
    let (h, d) = (c.num_key_value_heads, c.head_dim);
    let rows = |shape: &[i64], seed: usize| {
        let n = shape.iter().product::<i64>() as usize;
        MxArray::from_float32(
            &(0..n)
                .map(|i| ((i * 7 + seed) % 127) as f32 / 16. - 4.)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
    };
    for (written, fresh) in [(33usize, 5usize), (37, 9)] {
        let start = pages.request_tokens().len();
        pages.record_tokens(&vec![3; written]).unwrap();
        let shape = [written as i64, h as i64, d as i64];
        let k = rows(&shape, start);
        let v = rows(&shape, start + 61);
        paged::write_rows(&mut pages, 0, &k, &v, start as u32, start as u32).unwrap();
        pages.eval_pending_pool_writes().unwrap();
        let base = start + written;
        let fresh_shape = [1, h as i64, fresh as i64, d as i64];
        let fk = rows(&fresh_shape, base + 13);
        let fv = rows(&fresh_shape, base + 29);
        let mut prior = (0..base as i32).step_by(5).collect::<Vec<_>>();
        prior.push(base as i32 - 1);
        let offsets = [fresh as i32 - 1, 0, 2];
        let mut ids = prior.clone();
        ids.extend(offsets.iter().map(|&o| base as i32 + o));
        ids.extend([-1, (base + fresh) as i32]);
        let tokens = MxArray::from_int32(&ids, &[ids.len() as i64]).unwrap();
        let (k, v) = paged::gather_window(&pages, 0, &tokens, &fk, &fv, base).unwrap();
        assert_eq!(
            k.shape().unwrap().as_ref(),
            &[1, h as i64, ids.len() as i64, d as i64]
        );
        let (pk, pv) = paged::gather_selected(&pages, 0, &prior, h, d).unwrap();
        let picks = MxArray::from_int32(&offsets, &[offsets.len() as i64]).unwrap();
        let zeros = MxArray::zeros(&[1, h as i64, 2, d as i64], Some(DType::BFloat16)).unwrap();
        for (out, selected, source) in [(&k, &pk, &fk), (&v, &pv, &fv)] {
            let expected = MxArray::concatenate_many(
                vec![selected, &source.take(&picks, 2).unwrap(), &zeros],
                Some(2),
            )
            .unwrap();
            assert_eq!(
                &*out.to_float32().unwrap(),
                &*expected.to_float32().unwrap(),
                "base={base} fresh={fresh}"
            );
        }
    }
}

#[test]
fn convolution_history_releases_wide_prefill_storage() {
    // Live allocation ownership, not allocator cache size: a view would
    // retain the 2 MiB input on every attempt. The counter is process-wide
    // and the other tests of this binary allocate concurrently, so the
    // smallest delta over a few attempts is the one that belongs to the
    // convolution.
    let mut retained = f64::MAX;
    let mut history = None;
    for _ in 0..8 {
        history = None;
        mlx_core::array::memory::synchronize();
        let before = mlx_core::array::memory::get_active_memory();
        {
            let x = MxArray::ones(&[1, 512, 1024], Some(mlx_core::array::DType::Float32)).unwrap();
            let weights = MxArray::ones(&[1024, 4], Some(mlx_core::array::DType::Float32)).unwrap();
            let output = math::conv_sequence(&x, &weights, &mut history, 4).unwrap();
            MxArray::eval_arrays(&[&output]).unwrap();
        }
        mlx_core::array::memory::synchronize();
        retained = retained.min(mlx_core::array::memory::get_active_memory() - before);
        if retained < 256. * 1024. {
            break;
        }
    }
    assert!(
        retained < 256. * 1024.,
        "convolution history retained {retained} bytes"
    );
    assert_eq!(
        history.as_ref().unwrap().shape().unwrap().as_ref(),
        &[3, 1024]
    );
    assert!(
        history
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .all(|&x| x == 1.)
    );
}

fn quantized_expert_bank(
    e: usize,
    n: usize,
    k: usize,
    bits: usize,
    affine: bool,
    seed: u32,
) -> std::sync::Arc<weights::Weight> {
    std::sync::Arc::new(weights::Weight {
        values: MxArray::from_uint32(
            &(0..e * n * k * bits / 32)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9).wrapping_add(seed))
                .collect::<Vec<_>>(),
            &[(e * n) as i64, (k * bits / 32) as i64],
        )
        .unwrap(),
        scales: Some(if affine {
            MxArray::from_float16(
                &vec![half::f16::from_f32(0.0013).to_bits(); e * n * k / 32],
                &[(e * n) as i64, (k / 32) as i64],
            )
            .unwrap()
        } else {
            MxArray::from_uint8(
                &(0..e * n * k / 16)
                    .map(|i| ((i + seed as usize) % 63 + 1) as u8)
                    .collect::<Vec<_>>(),
                &[(e * n) as i64, (k / 16) as i64],
            )
            .unwrap()
        }),
        biases: Some(
            MxArray::from_float16(
                &(0..e * n * if affine { k / 32 } else { k / 128 })
                    .map(|i| {
                        half::f16::from_f32(if affine {
                            -0.02 + (i % 7) as f32 * 0.001
                        } else {
                            0.00013 + (i % 7) as f32 * 0.0001
                        })
                        .to_bits()
                    })
                    .collect::<Vec<_>>(),
                &[
                    (e * n) as i64,
                    if affine {
                        (k / 32) as i64
                    } else {
                        (k / 128) as i64
                    },
                ],
            )
            .unwrap(),
        ),
        dense_bf16: None,
        group: 32,
        bits: bits as i32,
        mode: if affine {
            "affine".into()
        } else {
            format!("q{bits}k")
        },
        q8_symmetric_128: false,
        qlinear: None,
    })
}

#[test]
fn indirect_prefill_preserves_mixed_formats_rows_and_tail_rounding() {
    use mlx_core::array::DType;
    let counts = [0usize, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    let e = counts.len();
    // This mode runs only in the isolated child above. The scalar-load path
    // is the oracle for an address-only BF16 prefetch change, not for the
    // separate BF16-vs-F32 arithmetic experiment.
    let (h, m, tokens) = (256usize, 128usize, 53usize);
    let ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(id, &n)| std::iter::repeat_n(id as u32, n))
        .collect();
    let rows = ids.len();
    let ids = MxArray::from_uint32(&ids, &[rows as i64]).unwrap();
    let Some(tiles) = math::expert_tiles(&ids, e).unwrap() else {
        return;
    };
    let source = MxArray::from_float32(
        &(0..tokens * h)
            .map(|i| ((i * 13 % 251) as f32 - 125.) / 128.)
            .collect::<Vec<_>>(),
        &[tokens as i64, h as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let token_rows = MxArray::from_uint32(
        &(0..rows)
            .map(|i| ((i * 37 + 11) % tokens) as u32)
            .collect::<Vec<_>>(),
        &[rows as i64],
    )
    .unwrap();
    let expanded = source
        .take(&token_rows, 0)
        .unwrap()
        .reshape(&[rows as i64, 1, h as i64])
        .unwrap();
    let bank = |n: usize, k: usize, bits: usize, affine: bool, seed: u32| {
        quantized_expert_bank(e, n, k, bits, affine, seed)
    };
    for gb in [4, 5] {
        for db in [5, 8] {
            let banks = [
                bank(m, h, gb, false, 71),
                bank(m, h, gb, false, 197),
                bank(h, m, db, true, 13),
            ];
            let gate = banks[0]
                .tiled_expert_rows(&expanded, &ids, &tiles, e)
                .unwrap()
                .unwrap();
            let up = banks[1]
                .tiled_expert_rows(&expanded, &ids, &tiles, e)
                .unwrap()
                .unwrap();
            let hidden = math::swiglu(&gate, &up).unwrap();
            let expected = banks[2]
                .tiled_expert_rows(&hidden, &ids, &tiles, e)
                .unwrap()
                .unwrap()
                .to_float32()
                .unwrap();
            let actual = math::prefill_indirect(&source, &ids, &token_rows, &banks, e)
                .unwrap()
                .expect("supported NAX format")
                .to_float32()
                .unwrap();
            assert_eq!(&*actual, &*expected, "indirect gate={gb} down={db}");
            // The one-bank routing path must preserve duplicate assignments,
            // inactive experts, offset views and the original reduction order.
            // These sizes exercise both indirect and ordinary sorted dispatch.
            for n in [9i64, 27, 53] {
                let top = 10usize;
                let assignments = n as usize * top;
                let routes = MxArray::from_uint32(
                    &(0..assignments * 2)
                        .map(|i| ((i * 7 + i / 13) % (e - 1) + 1) as u32)
                        .collect::<Vec<_>>(),
                    &[(assignments * 2) as i64],
                )
                .unwrap()
                .slice_axis(0, assignments as i64, (assignments * 2) as i64)
                .unwrap();
                let x = source
                    .slice_axis(0, 0, n)
                    .unwrap()
                    .reshape(&[1, n, h as i64])
                    .unwrap();
                let rows = MxArray::from_int32(
                    &(0..assignments)
                        .map(|i| (i / top) as i32)
                        .collect::<Vec<_>>(),
                    &[assignments as i64],
                )
                .unwrap();
                let expected_rows = decoder::Decoder::expert_assignment_rows(
                    &x.reshape(&[n, h as i64]).unwrap().take(&rows, 0).unwrap(),
                    &routes,
                    &banks,
                    e,
                )
                .unwrap();
                let scores = MxArray::from_float32(
                    &(0..assignments)
                        .map(|i| (i % 11 + 1) as f32 * 0.0113)
                        .collect::<Vec<_>>(),
                    &[1, assignments as i64, 1],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let (output, inverse) = decoder::Decoder::single_slot_group_rows(
                    &x,
                    &routes,
                    &banks,
                    e,
                    math::ExpertKernel::for_window(assignments, e),
                    top,
                )
                .unwrap();
                let expected = math::combine_expert_rows(&expected_rows, &scores, None, top)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let actual = math::combine_expert_rows(&output, &scores, inverse.as_ref(), top)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                assert_eq!(
                    &*actual, &*expected,
                    "one slot group tokens={n} gate={gb} down={db}"
                );
            }
            assert!(
                math::prefill_indirect(
                    &source.astype(DType::Float32).unwrap(),
                    &ids,
                    &token_rows,
                    &banks,
                    e,
                )
                .unwrap()
                .is_none()
            );
        }
    }
}

#[test]
fn expert_prefill_runtime_sizes_match_quantized_matmul() {
    use mlx_core::array::DType;
    // Group rows, window tokens and the combine size are read at run time.
    // Two of each go through the same kernels and must match the MLX
    // quantized matmul; the tile table is checked on the CPU.
    let e = 10usize;
    let (h, m, top) = (256usize, 128usize, 10usize);
    let probe = MxArray::from_uint32(&[0; 256], &[256]).unwrap();
    if math::expert_tiles(&probe, 1).unwrap().is_none() {
        return;
    }
    let groups: [(&[usize], usize); 2] = [
        (&[0, 15, 16, 17, 31, 32, 33, 63, 64, 65], 53),
        (&[64, 1, 0, 47, 32, 9, 96, 2, 31, 18], 41),
    ];
    for (gb, db) in [(4, 5), (5, 8)] {
        let banks = [
            quantized_expert_bank(e, m, h, gb, false, 71),
            quantized_expert_bank(e, m, h, gb, false, 197),
            quantized_expert_bank(e, h, m, db, true, 13),
        ];
        for (counts, tokens) in groups {
            let host: Vec<u32> = counts
                .iter()
                .enumerate()
                .flat_map(|(id, &n)| std::iter::repeat_n(id as u32, n))
                .collect();
            let rows = host.len();
            let ids = MxArray::from_uint32(&host, &[rows as i64]).unwrap();
            let tiles = math::expert_tiles(&ids, e).unwrap().unwrap();
            let mut table = Vec::new();
            let mut start = 0;
            for &n in counts {
                for row in (start..start + n).step_by(64) {
                    table.extend([row as u32, (row + 64).min(start + n) as u32]);
                }
                start += n;
            }
            table.resize(2 * (rows.div_ceil(64) + e), 0);
            assert_eq!(&*tiles.to_uint32().unwrap(), &table, "tiles rows={rows}");
            let source = MxArray::from_float32(
                &(0..tokens * h)
                    .map(|i| ((i * 13 % 251) as f32 - 125.) / 128. + tokens as f32 / 512.)
                    .collect::<Vec<_>>(),
                &[tokens as i64, h as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let token_rows = MxArray::from_uint32(
                &(0..rows)
                    .map(|i| ((i * 37 + 11) % tokens) as u32)
                    .collect::<Vec<_>>(),
                &[rows as i64],
            )
            .unwrap();
            let expanded = source
                .take(&token_rows, 0)
                .unwrap()
                .reshape(&[rows as i64, 1, h as i64])
                .unwrap();
            // Kernels run before the oracle, and each result stays alive: a
            // reused buffer holding the right bytes would hide skipped rows.
            let indirect = math::prefill_indirect(&source, &ids, &token_rows, &banks, e)
                .unwrap()
                .expect("supported NAX format");
            let actual = indirect.to_float32().unwrap();
            let tiled = |bank: &weights::Weight, x: &MxArray| {
                bank.tiled_expert_rows(x, &ids, &tiles, e).unwrap().unwrap()
            };
            let tiled_hidden =
                math::swiglu(&tiled(&banks[0], &expanded), &tiled(&banks[1], &expanded)).unwrap();
            let tiled_out = tiled(&banks[2], &tiled_hidden);
            let tiled = tiled_out.to_float32().unwrap();
            let project =
                |bank: &weights::Weight, x: &MxArray| bank.expert_rows(x, &ids, e, true).unwrap();
            let hidden = math::swiglu(
                &project(&banks[0], &expanded),
                &project(&banks[1], &expanded),
            )
            .unwrap();
            let expected = project(&banks[2], &hidden).to_float32().unwrap();
            assert_eq!(
                &*actual, &*expected,
                "rows={rows} tokens={tokens} gate={gb} down={db}"
            );
            assert_eq!(&*tiled, &*expected, "tiled rows={rows} gate={gb} down={db}");
            drop((indirect, tiled_out));
        }
    }
    for tokens in [17usize, 75] {
        let rows = tokens * top;
        let values = MxArray::from_float32(
            &(0..rows * h)
                .map(|i| ((i * 997 % 253) as f32 - 126.) * if i % 7 == 0 { 16.0 } else { 0.0013 })
                .collect::<Vec<_>>(),
            &[rows as i64, h as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let scores = MxArray::from_float32(
            &(0..rows)
                .map(|i| (i % 11 + 1) as f32 * 0.0113)
                .collect::<Vec<_>>(),
            &[1, tokens as i64, top as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let inverse = MxArray::from_uint32(
            &(0..rows)
                .map(|i| ((i * 37) % rows) as u32)
                .collect::<Vec<_>>(),
            &[rows as i64],
        )
        .unwrap();
        let raw = unsafe {
            mlx_sys::mlx_qwen4_sorted_combine(
                values.as_raw_ptr(),
                scores.as_raw_ptr(),
                inverse.as_raw_ptr(),
                top as i32,
            )
        };
        let actual = MxArray::from_handle(raw, "runtime combine test")
            .unwrap()
            .to_float32()
            .unwrap();
        let expected = values
            .take(&inverse, 0)
            .unwrap()
            .reshape(&[1, tokens as i64, top as i64, h as i64])
            .unwrap()
            .mul(&scores.expand_dims(-1).unwrap())
            .unwrap()
            .sum(Some(&[2]), Some(false))
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(&*actual, &*expected, "combine tokens={tokens}");
    }
}

/// The window's row count and the model's expert count decide the expert
/// kernel; a slot bank's row count and a group's size never enter.
#[test]
fn expert_kernel_follows_the_window_not_the_bank() {
    use math::ExpertKernel::{self, Gather, Rows, Tiles};
    let kernel = |rows| ExpertKernel::for_window(rows, 512);
    assert_eq!(kernel(10240), Tiles);
    assert_eq!(kernel(2048), Tiles);
    assert_eq!(kernel(2047), Gather);
    assert_eq!(kernel(750), Gather);
    assert_eq!(kernel(256), Gather);
    assert_eq!(kernel(81), Gather);
    assert_eq!(kernel(80), Rows);
    assert_eq!(kernel(1), Rows);
    assert_eq!(kernel(65537), Gather);
    assert_eq!(ExpertKernel::for_window(256, 10), Tiles);
    assert_eq!(ExpertKernel::for_window(255, 10), Gather);
    assert_eq!(ExpertKernel::for_window(40, 0), Rows);
}

/// A window split over slot banks gives the bits of the one-bank run for
/// every split. The capacities put the remainder group in each class the
/// old bank-keyed choice took on its own: under 80 rows (per-row GEMV),
/// under 256 (the host sort's floor), under four rows per slot (MLX's
/// gather-vector pick), at or above it (NAX), a 200-token window whose first
/// group crosses MLX's rows-per-expert line, and a 75-token tail.
/// The pieces a group's union lease hands a window are any subset of its
/// experts: every window (all three kernel classes) also runs random
/// subsets, a piece of one assignment and an empty piece, which takes no
/// lease. Every case runs twice: as the process is set, and with true f32
/// on the thread, where the NAX kernels refuse and MLX's sorted gather runs
/// a Tiles window's down projection.
/// MUTATION: a piece picks its kernel from its own size -> the one-assignment
/// piece of a Tiles or Gather window runs the per-row GEMV -> red.
/// MUTATION: an empty piece is leased like the others -> red.
/// MUTATION: a sorted gather of fewer rows than MLX's batched floor is not
/// padded -> a Tiles piece below four rows per slot runs MLX's per-row GEMV
/// under true f32 -> red.
#[test]
fn slot_groups_match_the_whole_window_bit_for_bit() {
    use decoder::GroupBanks;
    use mlx_core::array::DType;
    use std::collections::HashMap;
    const E: usize = 512;
    let (h, m, top) = (256usize, 128usize, 10usize);
    let probe = MxArray::from_uint32(&[0; 256], &[256]).unwrap();
    if math::expert_tiles(&probe, 1).unwrap().is_none() {
        return;
    }
    let banks = [
        quantized_expert_bank(E, m, h, 4, false, 71),
        quantized_expert_bank(E, m, h, 4, false, 197),
        quantized_expert_bank(E, h, m, 8, true, 13),
    ];
    // Slot banks of `capacity` rows per expert matrix, filled on each lease
    // by row copies from the full bank: the production shape without a store.
    struct SlotBanks<'a> {
        banks: &'a [std::sync::Arc<weights::Weight>; 3],
        capacity: usize,
        leases: usize,
    }
    impl GroupBanks for SlotBanks<'_> {
        fn lease(
            &mut self,
            experts: &[u32],
        ) -> Result<Option<([std::sync::Arc<weights::Weight>; 3], Vec<u32>, usize)>> {
            assert!(!experts.is_empty(), "an empty piece took a lease");
            let mut slot_of = HashMap::new();
            let mut occupants = Vec::new();
            for &expert in experts {
                slot_of.entry(expert).or_insert_with(|| {
                    occupants.push(expert);
                    occupants.len() as u32 - 1
                });
            }
            assert!(
                occupants.len() <= self.capacity,
                "{} experts for {} slots",
                occupants.len(),
                self.capacity
            );
            occupants.resize(self.capacity, occupants[0]);
            let rows = MxArray::from_uint32(&occupants, &[self.capacity as i64]).unwrap();
            let bank = |w: &weights::Weight| {
                let take = |a: &MxArray| {
                    let s = a.shape().unwrap();
                    a.reshape(&[E as i64, s[0] / E as i64, s[1]])
                        .unwrap()
                        .take(&rows, 0)
                        .unwrap()
                        .reshape(&[-1, s[1]])
                        .unwrap()
                };
                std::sync::Arc::new(weights::Weight {
                    values: take(&w.values),
                    scales: w.scales.as_ref().map(take),
                    biases: w.biases.as_ref().map(take),
                    qlinear: None,
                    ..w.clone()
                })
            };
            self.leases += 1;
            Ok(Some((
                [
                    bank(&self.banks[0]),
                    bank(&self.banks[1]),
                    bank(&self.banks[2]),
                ],
                experts.iter().map(|e| slot_of[e]).collect(),
                self.capacity,
            )))
        }
        fn release(&mut self, _: &MxArray) -> Result<()> {
            Ok(())
        }
    }
    let next = |state: &mut u64| {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as usize
    };
    let routes = |tokens: usize, pool: usize, mut state: u64| -> Vec<u32> {
        let mut ids = Vec::with_capacity(tokens * top);
        for _ in 0..tokens {
            let mut picked: Vec<u32> = Vec::with_capacity(top);
            while picked.len() < top {
                let expert = (next(&mut state) % pool) as u32;
                if !picked.contains(&expert) {
                    picked.push(expert);
                }
            }
            ids.extend(picked);
        }
        ids
    };
    // (tokens, expert pool, remainder-row targets beside 454 and 461 slots)
    let windows: [(usize, usize, &[usize]); 6] = [
        (1024, 470, &[40, 120, 600, 1400, 2000]),
        (2000, 470, &[40, 600]),
        (200, 470, &[]),
        (75, 300, &[40]),
        (20, 470, &[]),
        (8, 470, &[]),
    ];
    let combined = |out: &MxArray, inverse: Option<&MxArray>, scores: &MxArray| {
        math::combine_expert_rows(out, scores, inverse, top)
            .unwrap()
            .to_uint16_native()
            .unwrap()
    };
    let compare = |actual: &[u16], reference: &[u16]| {
        let differing = actual.iter().zip(reference).filter(|(a, b)| a != b).count();
        let first = actual.iter().zip(reference).position(|(a, b)| a != b);
        (differing, first)
    };
    let mut classes = Vec::new();
    let mut failures = Vec::new();
    for tf32 in [None, Some(false)] {
        mlx_core::array::set_thread_tf32(tf32);
        for (tokens, pool, targets) in windows {
            let ids = routes(tokens, pool, 0x5eed + tokens as u64);
            let rows = ids.len();
            let x = MxArray::from_float32(
                &(0..tokens * h)
                    .map(|i| ((i * 13 % 251) as f32 - 125.) / 128. + ((i / h) % 17) as f32 / 64.)
                    .collect::<Vec<_>>(),
                &[1, tokens as i64, h as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let scores = MxArray::from_float32(
                &(0..rows)
                    .map(|i| (i % 11 + 1) as f32 * 0.0113)
                    .collect::<Vec<_>>(),
                &[1, rows as i64, 1],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let kernel = math::ExpertKernel::for_window(rows, E);
            classes.push(kernel);
            let selected = MxArray::from_uint32(&ids, &[rows as i64]).unwrap();
            let (out, inverse) =
                decoder::Decoder::single_slot_group_rows(&x, &selected, &banks, E, kernel, top)
                    .unwrap();
            let reference = combined(&out, inverse.as_ref(), &scores);
            // The whole-bank bits, for comparison across trees.
            let digest = reference.iter().fold(0xcbf29ce484222325u64, |d, &v| {
                (d ^ u64::from(v)).wrapping_mul(0x100000001b3)
            });
            eprintln!("slot groups: whole-bank tokens {tokens} rows {rows} digest {digest:016x}");
            let order = route_plan::expert_order(&ids, E).unwrap();
            let mut counts = vec![0usize; E];
            for &e in &ids {
                counts[e as usize] += 1;
            }
            // Rows of the experts past slot `c` in last-use order: the remainder.
            let remainder = |c: usize| {
                order[c.min(order.len())..]
                    .iter()
                    .map(|&e| counts[e as usize])
                    .sum::<usize>()
            };
            let mut capacities = vec![454usize, 461];
            for &target in targets {
                capacities.push(
                    (top..order.len())
                        .min_by_key(|&c| remainder(c).abs_diff(target))
                        .unwrap(),
                );
            }
            if tokens == 1024 {
                let bands: Vec<_> = capacities[2..].iter().map(|&c| (c, remainder(c))).collect();
                assert!(
                    bands[0].1 <= 80
                        && (81..256).contains(&bands[1].1)
                        && (256..4 * bands[2].0).contains(&bands[2].1)
                        && (256..4 * bands[3].0).contains(&bands[3].1)
                        && bands[4].1 >= 4 * bands[4].0,
                    "remainder bands {bands:?}"
                );
            }
            if tokens == 200 {
                // One group whose bank has exactly the window's experts: four
                // rows per slot, the NAX line of the old bank-keyed choice.
                capacities.push(order.len());
            }
            if tokens == 75 {
                capacities.push(200);
            }
            if tokens == 20 {
                capacities.push(100);
            }
            for capacity in capacities {
                let mut slots = SlotBanks {
                    banks: &banks,
                    capacity,
                    leases: 0,
                };
                let (out, inverse, groups) = if order.len() <= capacity {
                    let (group_banks, local, count) = slots.lease(&ids).unwrap().unwrap();
                    let local = MxArray::from_uint32(&local, &[rows as i64]).unwrap();
                    let (out, inverse) = decoder::Decoder::single_slot_group_rows(
                        &x,
                        &local,
                        &group_banks,
                        count,
                        kernel,
                        top,
                    )
                    .unwrap();
                    (out, inverse, 1)
                } else {
                    let groups = route_plan::assignment_groups(&ids, &order, E, capacity).unwrap();
                    let (out, inverse) = decoder::Decoder::grouped_expert_rows(
                        &x, &ids, &groups, kernel, top, &mut slots,
                    )
                    .unwrap()
                    .unwrap();
                    (out, Some(inverse), groups.len())
                };
                assert_eq!(slots.leases, groups);
                let actual = combined(&out, inverse.as_ref(), &scores);
                let (differing, first) = compare(&actual, &reference);
                let line = format!(
                    "tf32 {tf32:?} tokens {tokens} rows {rows} distinct {} capacity {capacity} groups {groups} remainder {} {kernel:?}: {differing} of {} bf16 values differ, first {first:?}",
                    order.len(),
                    remainder(capacity),
                    reference.len()
                );
                eprintln!("slot groups: {line}");
                if differing > 0 {
                    failures.push(line);
                }
            }
            // One assignment moves to an expert no other row routes to, so one
            // piece holds a single assignment.
            let lone = (E - 1) as u32;
            let mut union_ids = ids.clone();
            union_ids[rows / 2] = lone;
            let union_selected = MxArray::from_uint32(&union_ids, &[rows as i64]).unwrap();
            let (out, inverse) = decoder::Decoder::single_slot_group_rows(
                &x,
                &union_selected,
                &banks,
                E,
                kernel,
                top,
            )
            .unwrap();
            let union_reference = combined(&out, inverse.as_ref(), &scores);
            let mut experts: Vec<u32> = route_plan::expert_order(&union_ids, E)
                .unwrap()
                .into_iter()
                .filter(|&e| e != lone)
                .collect();
            for split in [2usize, 5] {
                let mut state = 0x9e37 + (tokens * split) as u64;
                for k in (1..experts.len()).rev() {
                    experts.swap(k, next(&mut state) % (k + 1));
                }
                let mut cuts: Vec<usize> = (1..split)
                    .map(|_| 1 + next(&mut state) % (experts.len() - 1))
                    .collect();
                cuts.push(experts.len());
                cuts.sort_unstable();
                cuts.dedup();
                let mut pieces: Vec<Vec<u32>> = Vec::new();
                let mut start = 0;
                for cut in cuts {
                    pieces.push(experts[start..cut].to_vec());
                    start = cut;
                }
                pieces.insert(1, Vec::new());
                pieces.insert(pieces.len() - 1, vec![lone]);
                let mut piece_of = vec![usize::MAX; E];
                for (p, piece) in pieces.iter().enumerate() {
                    for &e in piece {
                        piece_of[e as usize] = p;
                    }
                }
                let mut groups = vec![Vec::new(); pieces.len()];
                for (assignment, &e) in union_ids.iter().enumerate() {
                    groups[piece_of[e as usize]].push(assignment);
                }
                let sizes: Vec<usize> = groups.iter().map(Vec::len).collect();
                assert!(sizes.contains(&0) && sizes.contains(&1), "pieces {sizes:?}");
                let mut slots = SlotBanks {
                    banks: &banks,
                    capacity: pieces.iter().map(Vec::len).max().unwrap(),
                    leases: 0,
                };
                let (out, inverse) = decoder::Decoder::grouped_expert_rows(
                    &x, &union_ids, &groups, kernel, top, &mut slots,
                )
                .unwrap()
                .unwrap();
                assert_eq!(
                    slots.leases,
                    pieces.len() - 1,
                    "the empty piece takes no lease"
                );
                let actual = combined(&out, Some(&inverse), &scores);
                let (differing, first) = compare(&actual, &union_reference);
                let line = format!(
                    "tf32 {tf32:?} union tokens {tokens} rows {rows} {kernel:?} pieces of {sizes:?} assignments: {differing} of {} bf16 values differ, first {first:?}",
                    union_reference.len()
                );
                eprintln!("slot groups: {line}");
                if differing > 0 {
                    failures.push(line);
                }
            }
        }
    }
    mlx_core::array::set_thread_tf32(None);
    for class in [
        math::ExpertKernel::Tiles,
        math::ExpertKernel::Gather,
        math::ExpertKernel::Rows,
    ] {
        assert!(classes.contains(&class), "no {class:?} window: {classes:?}");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn compact_dense_prefill_preserves_affine_rounding_views_and_fallbacks() {
    use mlx_core::array::DType;
    use mlx_core::models::quantized_linear::QuantizedLinear;
    if !mlx_core::models::qwen4_exp::tf32_enabled() {
        return;
    }
    let ids = MxArray::from_uint32(&vec![0; 256], &[256]).unwrap();
    if math::expert_tiles(&ids, 1).unwrap().is_none() {
        return; // This primitive requires the NAX backend.
    }
    let (n, k) = (2048usize, 320usize);
    let w = MxArray::from_uint32(
        &(0..n * k / 4)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
            .collect::<Vec<_>>(),
        &[n as i64, (k / 4) as i64],
    )
    .unwrap();
    let scales = MxArray::from_float32(
        &(0..n * k / 32)
            .map(|i| ((i * 13 % 61) as f32 + 1.) / 65536.)
            .collect::<Vec<_>>(),
        &[n as i64, (k / 32) as i64],
    )
    .unwrap()
    .astype(DType::Float16)
    .unwrap();
    let biases = scales
        .mul_scalar(-128.)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let reference = QuantizedLinear::new(
        w.clone(),
        scales.clone(),
        Some(biases.clone()),
        None,
        32,
        8,
        "affine".into(),
    );
    for rows in [256usize, 257, 692, 1024] {
        let full = MxArray::from_float32(
            &(0..(rows + 1) * k)
                .map(|i| ((i * 17 % 251) as f32 - 125.) / 128.)
                .collect::<Vec<_>>(),
            &[(rows + 1) as i64, k as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        // Nonzero-offset view and a 3D caller exercise the real projection layouts.
        let x = full
            .slice_axis(0, 1, (rows + 1) as i64)
            .unwrap()
            .reshape(&[1, rows as i64, k as i64])
            .unwrap();
        let run = |input: &MxArray| unsafe {
            mlx_sys::mlx_qwen4_dense_prefill(
                input.as_raw_ptr(),
                w.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
            )
        };
        let y = MxArray::from_handle(run(&x), "compact dense test").unwrap();
        assert_eq!(&*y.shape().unwrap(), &[1, rows as i64, n as i64]);
        assert_eq!(y.dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            &*y.to_float32().unwrap(),
            &*reference.forward(&x).unwrap().to_float32().unwrap(),
            "rows={rows}"
        );
        // A cached graph must bind the next layer's companions, even when
        // its dimensions and input are identical to the previous call.
        let changed_biases = biases
            .add_scalar(0.03125)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let changed_reference = QuantizedLinear::new(
            w.clone(),
            scales.clone(),
            Some(changed_biases.clone()),
            None,
            32,
            8,
            "affine".into(),
        );
        let changed = MxArray::from_handle(
            unsafe {
                mlx_sys::mlx_qwen4_dense_prefill(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    changed_biases.as_raw_ptr(),
                )
            },
            "changed compact dense companions",
        )
        .unwrap();
        assert_eq!(
            &*changed.to_float32().unwrap(),
            &*changed_reference.forward(&x).unwrap().to_float32().unwrap(),
            "changed companions rows={rows}"
        );
        assert!(run(&x.astype(DType::Float32).unwrap()).is_null());
        assert!(run(&x.slice_axis(1, 0, 1).unwrap()).is_null());
    }
    // Existing split-K and smaller shared projections must keep their dispatch.
    let small_w = w.slice_axis(0, 0, 320).unwrap();
    let small_s = scales.slice_axis(0, 0, 320).unwrap();
    let small_b = biases.slice_axis(0, 0, 320).unwrap();
    let x = MxArray::zeros(&[256, k as i64], Some(DType::BFloat16)).unwrap();
    assert!(
        unsafe {
            mlx_sys::mlx_qwen4_dense_prefill(
                x.as_raw_ptr(),
                small_w.as_raw_ptr(),
                small_s.as_raw_ptr(),
                small_b.as_raw_ptr(),
            )
        }
        .is_null()
    );
    let x = MxArray::zeros(&[1024, 8192], Some(DType::BFloat16)).unwrap();
    let w = MxArray::zeros(&[256, 2048], Some(DType::Uint32)).unwrap();
    let sides = MxArray::zeros(&[256, 256], Some(DType::Float16)).unwrap();
    assert!(
        unsafe {
            mlx_sys::mlx_qwen4_dense_prefill(
                x.as_raw_ptr(),
                w.as_raw_ptr(),
                sides.as_raw_ptr(),
                sides.as_raw_ptr(),
            )
        }
        .is_null(),
        "two-partition accumulation must retain the existing fallback"
    );
}

#[test]
fn singleton_router_preserves_probability_rounding_ties_and_normalization() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::nn::Activations;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    for dtype in [DType::BFloat16, DType::Float32] {
        for case in 0..100 {
            let values: Vec<_> = (0..512)
                .map(|i| match case {
                    0 => 0.,
                    1 => (i % 4) as f32,
                    2 => f32::NEG_INFINITY,
                    3 => f32::INFINITY,
                    4 if i == 7 => f32::NAN,
                    5 if i == 511 => f32::INFINITY,
                    _ => ((i * 131 + case * 53) as f32 * 0.017).sin() * case as f32 * 0.3,
                })
                .collect();
            let x = MxArray::from_float32(&values, &[1, 1, 512])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let probs = Activations::softmax_precise(&x, Some(-1)).unwrap();
            let want_ids = probs
                .argpartition(-10, Some(-1))
                .unwrap()
                .slice_axis(2, 502, 512)
                .unwrap();
            let scores = probs.take_along_axis(&want_ids, -1).unwrap();
            let want_scores = scores
                .div(&scores.sum(Some(&[-1]), Some(true)).unwrap())
                .unwrap();
            let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(unsafe {
                mlx_sys::mlx_qwen4_singleton_routes(x.as_raw_ptr(), &mut ids, &mut scores)
            });
            let ids = MxArray::from_handle(ids, "test route IDs").unwrap();
            let scores = MxArray::from_handle(scores, "test route scores").unwrap();
            assert_eq!(
                &*ids.to_uint32().unwrap(),
                &*want_ids.to_uint32().unwrap(),
                "IDs: {dtype:?} case {case}"
            );
            let actual = scores.to_float32().unwrap();
            let expected = want_scores.to_float32().unwrap();
            for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    a == b || (a.is_nan() && b.is_nan()),
                    "score {i}: {dtype:?} case {case}, {a} vs {b}"
                );
            }
        }
    }
    let wide = MxArray::zeros(&[1, 2, 512], Some(DType::BFloat16)).unwrap();
    let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(!unsafe {
        mlx_sys::mlx_qwen4_singleton_routes(wide.as_raw_ptr(), &mut ids, &mut scores)
    });
    assert!(ids.is_null() && scores.is_null());
}

#[test]
fn reference_prefill_hc_mix_preserves_bf16_boundaries_and_views() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    for rows in [9usize, 33, 1024] {
        let values: Vec<f32> = (0..(rows + 1) * 10240)
            .map(|i| ((i * 31 % 1021) as f32 - 510.) / 32.)
            .collect();
        let storage = MxArray::from_float32(&values, &[1, (rows + 1) as i64, 10240])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let up = storage.slice_axis(1, 1, rows as i64 + 1).unwrap();
        for factor in [0.03125, -0.125] {
            let normed = up.mul_scalar(factor).unwrap();
            let expected = math::sigmoid_mul(&up, &normed)
                .unwrap()
                .reshape(&[1, rows as i64, 4, 2560])
                .unwrap()
                .mean(Some(&[-2]), Some(false))
                .unwrap();
            let actual = MxArray::from_handle(
                unsafe { mlx_sys::mlx_qwen4_prefill_hc_mix(up.as_raw_ptr(), normed.as_raw_ptr()) },
                "reference prefill mixer must run",
            )
            .unwrap();
            assert_eq!(
                &*actual.to_float32().unwrap(),
                &*expected.to_float32().unwrap(),
                "mixer rows={rows} factor={factor}"
            );
        }
    }
    let short = MxArray::zeros(&[1, 8, 10240], Some(DType::BFloat16)).unwrap();
    assert!(
        unsafe { mlx_sys::mlx_qwen4_prefill_hc_mix(short.as_raw_ptr(), short.as_raw_ptr()) }
            .is_null()
    );
}

/// Invoke MLX's single-pass `qmm_nax` on F32-promoted operands by passing a
/// `B = 2` batch (`[2, M, K]` x `[2, N, K_packed]`) and slicing batch 0.
/// Upstream `dispatch_qmm_t` only calls `qmm_splitk` (and `#4682`'s
/// `qmm_splitk_nax`) when `out.size() / M / N == 1`, so `B = 2` bypasses
/// split-K and exercises plain single-pass `qmm_nax`.
fn single_pass_qmm_nax_reference(
    x: &MxArray,
    w: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    group_size: i32,
    bits: i32,
) -> MxArray {
    use mlx_core::array::DType;
    let x32 = x.astype(DType::Float32).unwrap();
    let x_b = MxArray::concatenate(&x32, &x32, 0).unwrap();
    let s32 = scales.astype(DType::Float32).unwrap();
    let b32 = biases.astype(DType::Float32).unwrap();
    let w_b = MxArray::stack(vec![w, w], Some(0)).unwrap();
    let s_b = MxArray::stack(vec![&s32, &s32], Some(0)).unwrap();
    let b_b = MxArray::stack(vec![&b32, &b32], Some(0)).unwrap();
    let handle = unsafe {
        mlx_sys::mlx_quantized_matmul(
            x_b.as_raw_ptr(),
            w_b.as_raw_ptr(),
            s_b.as_raw_ptr(),
            b_b.as_raw_ptr(),
            true,
            group_size,
            bits,
            c"affine".as_ptr(),
        )
    };
    MxArray::from_handle(handle, "single-pass qmm_nax reference")
        .unwrap()
        .slice_axis(0, 0, 1)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

/// Check that single-pass `qmm_nax` output stays within BF16 rounding
/// tolerance of `QuantizedLinear::forward` (which upstream `#4682` may route
/// through `qmm_splitk_nax` with `split_k = 2`).
fn assert_within_bf16_rounding(actual: &[f32], reference: &[f32], label: &str) {
    assert_eq!(actual.len(), reference.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut worst_tol = 0.0f32;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        let diff = (a - r).abs();
        // 1 BF16 ULP at magnitude `max(|a|, |r|)` is at most `mag / 128`,
        // with a small floor for near-zero cancellation.
        let tol = (a.abs().max(r.abs()) / 128.0).max(1e-3);
        if diff > max_abs {
            max_abs = diff;
            worst_tol = tol;
        }
        assert!(
            diff <= tol,
            "{label}: actual={a} reference={r} diff={diff:e} > tol={tol:e}"
        );
    }
    eprintln!("{label}: max |actual - splitk_ref| = {max_abs:.3e} (tol {worst_tol:.3e})");
}

#[test]
fn reference_prefill_mixer_tile_preserves_affine8_projection() {
    use mlx_core::array::DType;
    use mlx_core::models::quantized_linear::QuantizedLinear;
    if !mlx_core::models::qwen4_exp::tf32_enabled() {
        return;
    }
    let ids = MxArray::from_uint32(&vec![0; 256], &[256]).unwrap();
    if math::expert_tiles(&ids, 1).unwrap().is_none() {
        return;
    }
    let (n, k) = (320usize, 10240usize);
    let w = MxArray::from_uint32(
        &(0..n * k / 4)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
            .collect::<Vec<_>>(),
        &[n as i64, (k / 4) as i64],
    )
    .unwrap();
    let scales = MxArray::from_float32(
        &(0..n * k / 32)
            .map(|i| ((i * 13 % 61) as f32 + 1.) / 65536.)
            .collect::<Vec<_>>(),
        &[n as i64, (k / 32) as i64],
    )
    .unwrap()
    .astype(DType::Float16)
    .unwrap();
    let biases = scales
        .mul_scalar(-128.)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let reference = QuantizedLinear::new(
        w.clone(),
        scales.clone(),
        Some(biases.clone()),
        None,
        32,
        8,
        "affine".into(),
    );
    for rows in [1usize, 1024, 1025] {
        let full = MxArray::from_float32(
            &(0..(rows + 1) * k)
                .map(|i| ((i * 17 % 251) as f32 - 125.) / 128.)
                .collect::<Vec<_>>(),
            &[(rows + 1) as i64, k as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let x = full
            .slice_axis(0, 1, (rows + 1) as i64)
            .unwrap()
            .reshape(&[1, rows as i64, k as i64])
            .unwrap();
        let y = MxArray::from_handle(
            unsafe {
                let project = if rows == 1 {
                    mlx_sys::mlx_qwen4_dense_decode
                } else {
                    mlx_sys::mlx_qwen4_dense_prefill
                };
                project(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                )
            },
            "reference 32-row mixer must run",
        )
        .unwrap();
        let expected_act = mlx_core::nn::Activations::silu(&y.div_scalar(4.).unwrap()).unwrap();
        let actual_act = MxArray::from_handle(
            unsafe {
                let activate = if rows == 1 {
                    mlx_sys::mlx_qwen4_decode_mixer_act
                } else {
                    mlx_sys::mlx_qwen4_prefill_mixer_act
                };
                activate(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                )
            },
            "reference fused mixer activation must run",
        )
        .unwrap();
        assert_eq!(
            &*actual_act.to_float32().unwrap(),
            &*expected_act.to_float32().unwrap(),
            "mixer epilogue rows={rows}"
        );
        let y_vals = y.to_float32().unwrap();
        let ref_vals = reference.forward(&x).unwrap().to_float32().unwrap();
        if rows == 1 {
            assert_eq!(&*y_vals, &*ref_vals, "mixer projection rows={rows}");
        } else {
            let single_pass = single_pass_qmm_nax_reference(&x, &w, &scales, &biases, 32, 8);
            assert_eq!(
                &*y_vals,
                &*single_pass.to_float32().unwrap(),
                "mixer projection single-pass qmm_nax rows={rows}"
            );
            assert_within_bf16_rounding(
                &y_vals,
                &ref_vals,
                &format!("mixer projection rows={rows}"),
            );
        }
    }
}

#[test]
fn reference_prefill_router_preserves_probability_order_and_scores() {
    use mlx_core::array::DType;
    use mlx_core::nn::Activations;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    for rows in [9usize, 33, 128, 1023, 1024] {
        for dtype in [DType::BFloat16, DType::Float32] {
            let values: Vec<_> = (0..(rows + 1) * 512)
                .map(|i| match i / 512 % 8 {
                    0 => 0.,
                    1 => (i % 4) as f32,
                    2 => f32::NEG_INFINITY,
                    3 => f32::INFINITY,
                    4 if i % 512 == 7 => f32::NAN,
                    5 if i % 512 == 511 => f32::INFINITY,
                    _ => ((i * 131) as f32 * 0.017).sin() * 13.3,
                })
                .collect();
            let x = MxArray::from_float32(&values, &[1, (rows + 1) as i64, 512])
                .unwrap()
                .astype(dtype)
                .unwrap()
                .slice_axis(1, 1, (rows + 1) as i64)
                .unwrap();
            let probs = Activations::softmax_precise(&x, Some(-1)).unwrap();
            let expected_ids = probs
                .argpartition(-10, Some(-1))
                .unwrap()
                .slice_axis(2, 502, 512)
                .unwrap();
            let scores = probs.take_along_axis(&expected_ids, -1).unwrap();
            let expected_scores = scores
                .div(&scores.sum(Some(&[-1]), Some(true)).unwrap())
                .unwrap();
            let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(unsafe {
                mlx_sys::mlx_qwen4_prefill_routes(x.as_raw_ptr(), &mut ids, &mut scores)
            });
            let ids = MxArray::from_handle(ids, "prefill route test IDs").unwrap();
            let scores = MxArray::from_handle(scores, "prefill route test scores").unwrap();
            assert_eq!(
                &*ids.to_uint32().unwrap(),
                &*expected_ids.to_uint32().unwrap(),
                "rows={rows}, dtype={dtype:?}"
            );
            for (&a, &b) in scores
                .to_float32()
                .unwrap()
                .iter()
                .zip(expected_scores.to_float32().unwrap().iter())
            {
                assert!(
                    a == b || (a.is_nan() && b.is_nan()),
                    "rows={rows}, dtype={dtype:?}: {a} != {b}"
                );
            }
        }
    }
    let x = MxArray::zeros(&[1, 4097, 512], Some(DType::BFloat16)).unwrap();
    let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(!unsafe { mlx_sys::mlx_qwen4_prefill_routes(x.as_raw_ptr(), &mut ids, &mut scores) });
    assert!(ids.is_null() && scores.is_null());
}

#[test]
fn reference_prefill_ple_convolution_preserves_f32_taps_and_bf16_output() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let width = 10240i64;
    let weights = MxArray::from_float32(
        &(0..width * 4)
            .map(|i| ((i * 13) as f32 * 0.013).cos() * 0.91)
            .collect::<Vec<_>>(),
        &[width, 4],
    )
    .unwrap();
    for rows in [9i64, 33, 512, 1024] {
        let full = MxArray::from_float32(
            &(0..(rows + 10) * width)
                .map(|i| ((i * 7) as f32 * 0.019).sin() * 3.7)
                .collect::<Vec<_>>(),
            &[rows + 10, width],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
        .slice_axis(0, 1, rows + 10)
        .unwrap();
        let indices = (0..rows)
            .flat_map(|t| (0..4).map(move |j| (t + j * 3) as i32))
            .collect::<Vec<_>>();
        let expected = full
            .take(&MxArray::from_int32(&indices, &[rows * 4]).unwrap(), 0)
            .unwrap()
            .reshape(&[rows, 4, width])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .mul(&weights.transpose(None).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let raw =
            unsafe { mlx_sys::mlx_qwen4_prefill_ple_conv(full.as_raw_ptr(), weights.as_raw_ptr()) };
        assert!(!raw.is_null());
        let actual = MxArray::from_handle(raw, "reference PLE convolution test").unwrap();
        assert_eq!(
            &*actual.to_float32().unwrap(),
            &*expected.to_float32().unwrap(),
            "rows={rows}"
        );
    }
}

#[test]
fn reference_hyper_norm_preserves_mean_boundaries_and_offset_views() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let width = 10240i64;
    let weight = MxArray::arange(0., width as f64, None, Some(DType::Float32))
        .unwrap()
        .mul_scalar(0.023)
        .unwrap()
        .sin()
        .unwrap()
        .mul_scalar(0.13)
        .unwrap()
        .add_scalar(1.01)
        .unwrap();
    for rows in [1i64, 8, 9, 33, 512, 1024] {
        let input = MxArray::arange(0., ((rows + 1) * width) as f64, None, Some(DType::Float32))
            .unwrap()
            .mul_scalar(0.019)
            .unwrap()
            .sin()
            .unwrap()
            .mul_scalar(3.7)
            .unwrap()
            .reshape(&[1, rows + 1, width])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .slice_axis(1, 1, rows + 1)
            .unwrap();
        // Independent array-op graph, including both F32 rounding boundaries
        // around mean and epsilon; no dispatch back through the ported norm.
        let grouped = input
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[-1, 4, 2560])
            .unwrap();
        let scale = weight.reshape(&[4, 2560]).unwrap();
        for eps in [1e-6, 1e-5] {
            let denom = grouped
                .square()
                .unwrap()
                .mean(Some(&[-1]), Some(true))
                .unwrap()
                .add_scalar(eps)
                .unwrap()
                .sqrt()
                .unwrap();
            let expected = grouped
                .div(&denom)
                .unwrap()
                .mul(&scale)
                .unwrap()
                .reshape(&[1, rows, width])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let raw = unsafe {
                if rows <= 8 {
                    mlx_sys::mlx_qwen4_decode_norm(input.as_raw_ptr(), weight.as_raw_ptr(), eps)
                } else {
                    mlx_sys::mlx_qwen4_prefill_norm(input.as_raw_ptr(), weight.as_raw_ptr(), eps)
                }
            };
            assert!(!raw.is_null());
            let actual = MxArray::from_handle(raw, "reference prefill norm test").unwrap();
            assert_eq!(
                &*actual.to_float32().unwrap(),
                &*expected.to_float32().unwrap(),
                "rows={rows} eps={eps}"
            );
        }
    }
    let short = MxArray::zeros(&[1, 8, width], Some(DType::BFloat16)).unwrap();
    assert!(
        unsafe { mlx_sys::mlx_qwen4_prefill_norm(short.as_raw_ptr(), weight.as_raw_ptr(), 1e-6) }
            .is_null()
    );
}

#[test]
fn shared_prefill_preserves_q8_values_companions_and_row_tails() {
    use mlx_core::array::DType;
    use mlx_core::models::quantized_linear::QuantizedLinear;
    if !mlx_core::models::qwen4_exp::tf32_enabled() {
        return;
    }
    let ids = MxArray::from_uint32(&vec![0; 256], &[256]).unwrap();
    if math::expert_tiles(&ids, 1).unwrap().is_none() {
        return;
    }
    let k = 2560;
    for n in [640, 1280] {
        let w = MxArray::from_uint32(
            &(0..n * k / 4)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
                .collect::<Vec<_>>(),
            &[n as i64, (k / 4) as i64],
        )
        .unwrap();
        let scales = MxArray::from_float32(
            &(0..n * k / 32)
                .map(|i| ((i * 13 % 61) as f32 + 1.) / 65536.)
                .collect::<Vec<_>>(),
            &[n as i64, (k / 32) as i64],
        )
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
        let biases = scales
            .mul_scalar(-128.)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        for rows in [512, 513, 1024] {
            let x = MxArray::from_float32(
                &(0..(rows + 1) * k)
                    .map(|i| ((i * 17 % 251) as f32 - 125.) / 128.)
                    .collect::<Vec<_>>(),
                &[1, (rows + 1) as i64, k as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .slice_axis(1, 1, (rows + 1) as i64)
            .unwrap();
            for offset in [0., 0.03125] {
                let b = biases
                    .add_scalar(offset)
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap();
                let reference = QuantizedLinear::new(
                    w.clone(),
                    scales.clone(),
                    Some(b.clone()),
                    None,
                    32,
                    8,
                    "affine".into(),
                );
                let raw = unsafe {
                    mlx_sys::mlx_qwen4_dense_prefill(
                        x.as_raw_ptr(),
                        w.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        b.as_raw_ptr(),
                    )
                };
                let actual = MxArray::from_handle(raw, "shared prefill test").unwrap();
                let actual_vals = actual.to_float32().unwrap();
                let single_pass = single_pass_qmm_nax_reference(&x, &w, &scales, &b, 32, 8);
                assert_eq!(
                    &*actual_vals,
                    &*single_pass.to_float32().unwrap(),
                    "shared prefill single-pass qmm_nax rows={rows} n={n} bias={offset}"
                );
                let ref_vals = reference.forward(&x).unwrap().to_float32().unwrap();
                assert_within_bf16_rounding(
                    &actual_vals,
                    &ref_vals,
                    &format!("shared prefill rows={rows} n={n} bias={offset}"),
                );
            }
            let short = x.slice_axis(1, 0, 511).unwrap();
            assert!(
                unsafe {
                    mlx_sys::mlx_qwen4_dense_prefill(
                        short.as_raw_ptr(),
                        w.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        biases.as_raw_ptr(),
                    )
                }
                .is_null()
            );
        }
    }
}

#[test]
fn fused_injection_norm_preserves_stream_values_and_group_reduction() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let values = |n: i64, scale: f64| {
        MxArray::arange(0., n as f64, None, Some(DType::Float32))
            .unwrap()
            .mul_scalar(scale)
            .unwrap()
            .sin()
            .unwrap()
    };
    let weight = values(10240, 0.023)
        .mul_scalar(0.13)
        .unwrap()
        .add_scalar(1.01)
        .unwrap();
    for rows in [1, 8, 9, 33, 512, 1024] {
        let x = values((rows + 1) * 10240, 0.019)
            .mul_scalar(3.7)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[1, rows + 1, 10240])
            .unwrap()
            .slice_axis(1, 1, rows + 1)
            .unwrap();
        let y = values(rows * 2560, 0.039)
            .mul_scalar(1.7)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[1, rows, 2560])
            .unwrap();
        let gate = values(rows * 4, 0.19)
            .mul_scalar(0.7)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[1, rows, 4])
            .unwrap();
        let stream = x
            .reshape(&[1, rows, 4, 2560])
            .unwrap()
            .add(
                &y.expand_dims(-2)
                    .unwrap()
                    .mul(&gate.expand_dims(-1).unwrap())
                    .unwrap(),
            )
            .unwrap()
            .reshape(&[1, rows, 10240])
            .unwrap();
        let grouped = stream
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[-1, 4, 2560])
            .unwrap();
        for eps in [1e-6, 1e-5] {
            let denom = grouped
                .square()
                .unwrap()
                .mean(Some(&[-1]), Some(true))
                .unwrap()
                .add_scalar(eps)
                .unwrap()
                .sqrt()
                .unwrap();
            let expected = grouped
                .div(&denom)
                .unwrap()
                .mul(&weight.reshape(&[4, 2560]).unwrap())
                .unwrap()
                .reshape(&[1, rows, 10240])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let (mut s, mut n) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(unsafe {
                mlx_sys::mlx_qwen4_inject_norm(
                    x.as_raw_ptr(),
                    y.as_raw_ptr(),
                    gate.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    eps,
                    &mut s,
                    &mut n,
                )
            });
            let s = MxArray::from_handle(s, "injection stream test").unwrap();
            let n = MxArray::from_handle(n, "injection norm test").unwrap();
            assert_eq!(
                &*s.to_float32().unwrap(),
                &*stream.to_float32().unwrap(),
                "stream rows={rows}"
            );
            assert_eq!(
                &*n.to_float32().unwrap(),
                &*expected.to_float32().unwrap(),
                "norm rows={rows} eps={eps}"
            );
        }
    }
}

#[test]
fn ple_window_history_stays_lazy_and_matches_the_singleton_convolution() {
    use mlx_core::array::DType;
    for dtype in [DType::Float32, DType::BFloat16] {
        let weight = MxArray::arange(0., 64., None, Some(DType::Float32))
            .unwrap()
            .mul_scalar(0.13)
            .unwrap()
            .sin()
            .unwrap()
            .reshape(&[16, 4])
            .unwrap();
        let (mut window, mut singleton) = (None, None);
        let mut pending = Vec::new();
        for rows in [1i64, 17, 1, 1, 33, 9, 1, 11, 1] {
            let x = MxArray::arange(0., (rows * 16) as f64, None, Some(DType::Float32))
                .unwrap()
                .mul_scalar(0.17)
                .unwrap()
                .cos()
                .unwrap()
                .reshape(&[1, rows, 16])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let actual = math::conv_window(&x, &weight, &mut window, 4, 3).unwrap();
            // Value parity alone would miss an eager wait. Inspect readiness
            // before the reference or any output is evaluated.
            assert!(
                !unsafe { mlx_sys::mlx_array_is_available(window.as_ref().unwrap().as_raw_ptr()) },
                "PLE history was eagerly completed for {rows} rows"
            );
            let expected = (0..rows)
                .map(|t| {
                    math::conv_with_completion(
                        &x.slice_axis(1, t, t + 1).unwrap(),
                        &weight,
                        &mut singleton,
                        4,
                        3,
                        false,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            assert!(unsafe {
                mlx_sys::mlx_array_is_available(singleton.as_ref().unwrap().as_raw_ptr())
            });
            pending.push((
                actual,
                MxArray::concatenate_many(expected.iter().collect(), Some(1)).unwrap(),
                window.clone().unwrap(),
                singleton.clone().unwrap(),
            ));
        }
        for (actual, expected, tail, wanted_tail) in pending {
            assert_eq!(
                &*actual.to_float32().unwrap(),
                &*expected.to_float32().unwrap()
            );
            assert_eq!(
                &*tail.to_float32().unwrap(),
                &*wanted_tail.to_float32().unwrap()
            );
        }
    }
}

/// A prefill window hands the reader threads the embedding and PLE rows of
/// the window after it: with the readers stopped once window 1's requests
/// are done, window 2 imports every one of its rows ready (none read on the
/// model thread), with logits identical to the decoder that reads every row
/// itself.
/// MUTATION: `prefetch_window_rows` requests the
/// current window's rows in place of `next`'s -> window 2 requests its rows
/// with no reader left to fetch them, reads them late, and "window 2 found
/// every row ready" fails.
#[test]
fn the_next_windows_rows_are_requested_while_this_window_runs() {
    let path = fixture().join("bf16/model.gguf");
    let open = |readers: bool| {
        let mut store = weights::Store::open_fixture(&path, None).unwrap();
        store.row_readers = readers;
        let config = gguf::config(&store).unwrap();
        decoder::Decoder::new(config, store).unwrap()
    };
    let tokens: Vec<u32> = (0..48)
        .map(|i| ((i * 13 + i / 4) % 61 + 2) as u32)
        .collect();
    let (first, second) = tokens.split_at(24);
    let (mut direct, mut fetched) = (open(false), open(true));
    let want = direct
        .prefill_chunk(first, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let got = fetched
        .prefill_chunk_ahead(first, second, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got, &*want, "window 1");
    fetched.weights.pause_rows();
    let stats = std::sync::Arc::clone(&fetched.weights.lookup);
    let (prefetched, late, misses) = (stats.prefetched(), stats.late(), stats.misses());
    let want = direct
        .prefill_chunk(second, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    let got = fetched
        .prefill_chunk(second, None, true)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(&*got, &*want, "window 2");
    assert_eq!(stats.late(), late, "window 2 found every row ready");
    let imported = stats.misses() - misses;
    assert!(imported > 0, "window 2 imported rows");
    assert_eq!(
        stats.prefetched() - prefetched,
        imported,
        "every row window 2 imported came from the request made during window 1"
    );
    assert_eq!(
        (
            direct.weights.lookup.prefetched(),
            direct.weights.lookup.late()
        ),
        (0, 0)
    );
}

/// PLE rows requested of the reader threads at the token start against the
/// same decoder reading them on its own thread: identical logits over a
/// decode run, and every PLE row the prefetching decoder imported came from
/// a request (a wrong hash id leaves rows unconsumed, a wrong row changes
/// the logits).
#[test]
fn prefetched_ple_rows_match_this_thread_reads_and_are_consumed() {
    let path = fixture().join("bf16/model.gguf");
    let open = |readers: bool| {
        let mut store = weights::Store::open_fixture(&path, None).unwrap();
        store.row_readers = readers;
        let config = gguf::config(&store).unwrap();
        decoder::Decoder::new(config, store).unwrap()
    };
    let tokens: Vec<u32> = (0..24)
        .map(|i| ((i * 11 + i / 3) % 61 + 2) as u32)
        .collect();
    let (mut direct, mut fetched) = (open(false), open(true));
    // Distinct PLE rows the run imports: the hash ids of every token over
    // the growing history, each row once (the fixture LRU never evicts).
    let c = fetched.config.clone();
    let constants = |name: &str| {
        gguf::integers(&fetched.weights.metadata, &format!("qwen4exp.ple.{name}")).unwrap()
    };
    let (multipliers, sizes, offsets) = (
        constants("layer_multipliers"),
        constants("head_vocab_sizes"),
        constants("head_offsets"),
    );
    let mut ple_rows = std::collections::HashSet::new();
    for (i, &token) in tokens.iter().enumerate() {
        ple_rows.extend(
            math::hash_ids(
                token,
                &tokens[..i],
                c.eos_token_id,
                c.ngram_size,
                c.heads_per_ngram,
                &multipliers,
                &sizes,
                &offsets,
            )
            .unwrap(),
        );
    }
    for &token in &tokens {
        let want = direct.step(token).unwrap().to_float32().unwrap();
        let got = fetched.step(token).unwrap().to_float32().unwrap();
        assert_eq!(&*got, &*want, "token {token}");
    }
    let stats = &fetched.weights.lookup;
    assert_eq!(
        (
            direct.weights.lookup.prefetched(),
            direct.weights.lookup.late()
        ),
        (0, 0)
    );
    assert!(ple_rows.len() > 8 && (ple_rows.len() as u64) < stats.misses());
    assert_eq!(
        stats.prefetched() + stats.late(),
        ple_rows.len() as u64,
        "every imported PLE row must have been requested ahead"
    );
}

/// A paged sequence keeps its complete blocks' pooled index keys in the
/// pool's index plane (Splash `PageStorage::indexOffset`), none beside the
/// cache, and reads back the keys a cache without pages holds, bit for bit,
/// across windows, single tokens and pages. Mutation I1: the plane row
/// drops the block's place in its page → red.
#[test]
fn paged_index_keys_live_in_the_pool_plane() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let path = fixture().join("bf16/paged");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let mut config = config::Config::parse(&raw).unwrap();
    config.indexer_budget = 8;
    let tokens: Vec<u32> = (0..90).map(|i| ((i * 5 + i / 3) % 17 + 3) as u32).collect();
    let make = |paged: bool| {
        let mut d = decoder::Decoder::new(
            config.clone(),
            weights::Store::open_fixture(&path, None).unwrap(),
        )
        .unwrap();
        if paged {
            d.paged = Some(paged::create_fixture(&config).unwrap());
            d.paged.as_mut().unwrap().begin_request(1).unwrap();
        }
        d
    };
    let (mut flat, mut paged) = (make(false), make(true));
    let mut offset = 0;
    for count in [37, 1, 1, 22, 1, 28] {
        let chunk = &tokens[offset..offset + count];
        offset += count;
        flat.prefill_chunk(chunk, None, true).unwrap().eval();
        paged.prefill_chunk(chunk, None, true).unwrap().eval();
    }
    assert_eq!(offset, tokens.len());
    let mut checked = 0;
    for layer in 0..config.num_hidden_layers {
        if config.linear(layer) {
            continue;
        }
        assert!(paged.off_pool_index_keys(layer).is_none());
        let want = flat.index_keys(layer).unwrap();
        let got = paged.index_keys(layer).unwrap();
        assert_eq!(
            got.shape().unwrap().as_ref(),
            &[22, config.indexer_head_dim as i64]
        );
        assert_eq!(
            &*got
                .astype(mlx_core::array::DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap(),
            &*want
                .astype(mlx_core::array::DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap(),
            "layer {layer} index blocks"
        );
        checked += 1;
    }
    assert!(checked > 0);
}

/// The batched QSA window (selection + indexed kernel) against the per-token
/// sparse path: one decoder takes the tokens as multi-token chunks, the other
/// one token at a time (a width-1 `prefill_chunk` runs the per-token path).
/// Budgets 8/16/32 put the sparse cut-off inside, before and after mixed
/// windows; the only attention layer's index blocks come from identical inputs
/// on both paths, so they must match bit for bit.
#[test]
fn batched_qsa_matches_per_token_flat_and_paged() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let max_error = |a: &MxArray, b: &MxArray| {
        let (a, b) = (a.to_float32().unwrap(), b.to_float32().unwrap());
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    };
    let path = fixture().join("bf16/paged");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    // Crosses page block 32 and exceeds the largest indexer budget (32).
    let tokens: Vec<u32> = (0..57).map(|i| ((i * 7 + i / 5) % 19 + 3) as u32).collect();
    let chunks = [7, 9, 13, 3, 1, 5, 17, 2];
    assert_eq!(chunks.iter().sum::<usize>(), tokens.len());
    for (budget, paged) in [(8, false), (8, true), (16, true), (32, false), (32, true)] {
        let mut config = config::Config::parse(&raw).unwrap();
        config.indexer_budget = budget;
        let layers = config.num_hidden_layers;
        let make = || {
            let mut d = decoder::Decoder::new(
                config.clone(),
                weights::Store::open_fixture(&path, None).unwrap(),
            )
            .unwrap();
            if paged {
                d.paged = Some(paged::create_fixture(&config).unwrap());
                d.paged.as_mut().unwrap().begin_request(1).unwrap();
            }
            d
        };
        let (mut per_token, mut batched) = (make(), make());
        let (mut offset, mut sparse_windows) = (0, 0);
        for count in chunks {
            let chunk = &tokens[offset..offset + count];
            offset += count;
            if count > 1 && offset > budget {
                sparse_windows += 1;
            }
            let label = format!("budget={budget} paged={paged} end={offset}");
            let mut want = None;
            for &token in chunk {
                let logits = per_token.prefill_chunk(&[token], None, true).unwrap();
                logits.eval();
                want = Some(logits);
            }
            let want = want.unwrap();
            let got = batched.prefill_chunk(chunk, None, true).unwrap();
            got.eval();
            let error = max_error(&want, &got);
            assert!(error < 0.04, "{label}: logits error {error}");
            assert_eq!(per_token.history, batched.history, "{label}");
            assert_eq!(batched.last_chunk_hidden.len(), count, "{label}");
            let error = max_error(
                per_token.last_chunk_hidden.last().unwrap(),
                batched.last_chunk_hidden.last().unwrap(),
            );
            assert!(error < 0.04, "{label}: last hidden row error {error}");
            if paged {
                assert_eq!(
                    batched.paged.as_ref().unwrap().request_tokens(),
                    batched.history,
                    "{label}"
                );
                assert_eq!(
                    per_token.paged.as_ref().unwrap().request_tokens(),
                    batched.history,
                    "{label}"
                );
            }
            for layer in 0..layers {
                match (per_token.index_keys(layer), batched.index_keys(layer)) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert_eq!(
                            a.shape().unwrap().as_ref(),
                            b.shape().unwrap().as_ref(),
                            "{label}"
                        );
                        assert_eq!(
                            &*a.to_float32().unwrap(),
                            &*b.to_float32().unwrap(),
                            "{label}: layer {layer} index blocks"
                        );
                    }
                    _ => panic!("{label}: layer {layer} index blocks differ in presence"),
                }
            }
        }
        assert!(sparse_windows > 0);
        for token in [11, 4, 9] {
            let want = per_token.step(token).unwrap();
            want.eval();
            let got = batched.step(token).unwrap();
            got.eval();
            let error = max_error(&want, &got);
            assert!(
                error < 0.04,
                "budget={budget} paged={paged} decode {token}: error {error}"
            );
        }
    }
}

/// Exactly representable scores (multiples of 1/8 against bf16 keys) with
/// repeated and all-zero blocks, so the only freedom left is which tied block
/// fills the cut-off. Covers rows before the budget (all complete blocks plus
/// -1), padding when the window has fewer blocks than top-k, and sparse rows.
#[test]
fn qsa_select_matches_reference_transcription() {
    use mlx_core::array::DType;
    let (heads, dim, ratio) = (2usize, 16usize, 4usize);
    for (base, t, topk) in [
        (0usize, 7usize, 2usize),
        (20, 9, 8),
        (5, 30, 2),
        (40, 25, 8),
    ] {
        let blocks = (base + t) / ratio;
        let key_data: Vec<f32> = (0..blocks * dim)
            .map(|i| {
                let (b, d) = (i / dim, i % dim);
                match b % 5 {
                    // All-zero blocks tie at exactly zero after the ReLU.
                    0 => 0.0,
                    // Repeated blocks tie at the same positive score.
                    1 | 3 => ((d * 3 + 1) % 7) as f32 / 8.0 - 0.25,
                    _ => (((b * 11 + d * 5) % 13) as f32 - 6.0) / 8.0,
                }
            })
            .collect();
        let query_data: Vec<f32> = (0..heads * t * dim)
            .map(|i| (((i * 7 + i / 5) % 9) as f32 - 4.0) / 8.0)
            .collect();
        let index_keys = MxArray::from_float32(&key_data, &[blocks as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let query =
            MxArray::from_float32(&query_data, &[1, heads as i64, t as i64, dim as i64]).unwrap();
        let (selected, query_ends) =
            math::qsa_select(&query, &index_keys, base, ratio, topk).unwrap();
        assert_eq!(
            selected.shape().unwrap().as_ref(),
            &[1, t as i64, topk as i64]
        );
        let selected = selected.to_int32().unwrap().to_vec();
        let ends = query_ends.to_int32().unwrap().to_vec();
        for j in 0..t {
            let label = format!("base={base} t={t} topk={topk} row={j}");
            assert_eq!(ends[j], (base + j + 1) as i32, "{label}");
            let complete = (base + j + 1) / ratio;
            // language.py: summed ReLU head scores, -inf past `complete`,
            // padded to top-k, the top-k picks, -1 for invalid, sorted.
            let score = |b: usize| -> f64 {
                if b >= complete || b >= blocks {
                    return f64::NEG_INFINITY;
                }
                (0..heads)
                    .map(|h| {
                        (0..dim)
                            .map(|d| {
                                query_data[(h * t + j) * dim + d] as f64
                                    * key_data[b * dim + d] as f64
                            })
                            .sum::<f64>()
                            .max(0.0)
                    })
                    .sum::<f64>()
                    / (dim as f64).sqrt()
            };
            let mut order: Vec<usize> = (0..blocks.max(topk)).collect();
            order.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap().then(a.cmp(&b)));
            let mut want: Vec<i32> = order[..topk]
                .iter()
                .map(|&b| if b < complete { b as i32 } else { -1 })
                .collect();
            want.sort();
            let got = &selected[j * topk..(j + 1) * topk];
            assert!(
                got.windows(2).all(|w| w[0] <= w[1]),
                "{label}: unsorted {got:?}"
            );
            let invalid = |row: &[i32]| row.iter().filter(|&&b| b < 0).count();
            assert_eq!(invalid(got), invalid(&want), "{label}: {got:?} vs {want:?}");
            if complete <= topk {
                assert_eq!(got, &want[..], "{label}");
                continue;
            }
            let cutoff = want
                .iter()
                .map(|&b| score(b as usize))
                .fold(f64::INFINITY, f64::min);
            for &b in got.iter().filter(|b| !want.contains(b)) {
                assert!(b >= 0 && (b as usize) < complete, "{label}: {got:?}");
                assert_eq!(score(b as usize), cutoff, "{label}: {got:?} vs {want:?}");
            }
            for &b in want.iter().filter(|b| !got.contains(b)) {
                assert_eq!(score(b as usize), cutoff, "{label}: {got:?} vs {want:?}");
            }
        }
    }
}

/// |a - b| in units of the BF16 spacing at the larger magnitude of the two
/// (0 when both are 0), so near-zero sign flips do not count as thousands.
pub(super) fn bf16_ulp_distance(a: f32, b: f32) -> u32 {
    let magnitude = a.abs().max(b.abs());
    if magnitude == 0.0 || !magnitude.is_finite() {
        return if a == b { 0 } else { u32::MAX };
    }
    let exponent = magnitude.log2().floor() as i32;
    let ulp = 2f32.powi(exponent - 7);
    ((a - b).abs() / ulp).round() as u32
}

/// `[0 ULP, 1, 2, 3-4, 5+]` counts and the largest distance over two arrays.
pub(super) fn bf16_ulp_histogram(a: &[f32], b: &[f32]) -> ([usize; 5], u32) {
    assert_eq!(a.len(), b.len());
    let mut hist = [0usize; 5];
    let mut max = 0;
    for (&x, &y) in a.iter().zip(b) {
        let d = bf16_ulp_distance(x, y);
        max = max.max(d);
        hist[match d {
            0 => 0,
            1 => 1,
            2 => 2,
            3..=4 => 3,
            _ => 4,
        }] += 1;
    }
    (hist, max)
}

/// The kernel against SDPA with a boolean mask built from the same
/// picks (mlx-vlm's `build_mask`): selected blocks below each row's end, plus
/// its incomplete tail block. -1 picks contribute nothing. Includes the
/// released checkpoint's geometry (24/2 heads, D 256, ratio 4, top-k 512) and
/// a ratio-33 case whose tail block fills all 32 SIMD groups; ratio 34 is
/// refused (the window falls back to the per-token path).
#[test]
fn qsa_kernel_matches_masked_sdpa() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let values = |shape: &[i64], seed: usize, dtype: DType| {
        let n = shape.iter().product::<i64>() as usize;
        MxArray::from_float32(
            &(0..n)
                .map(|i| (((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0) * 0.8)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
        .astype(dtype)
        .unwrap()
    };
    for dtype in [DType::BFloat16, DType::Float16] {
        for (heads, kv_heads, dim, base, t, topk, ratio) in [
            (4i64, 2i64, 32i64, 29usize, 13usize, 8usize, 4usize),
            (8, 2, 128, 61, 40, 16, 4),
            (4, 4, 64, 0, 37, 2, 4),
            (4, 2, 32, 20, 60, 1, 33),
            (24, 2, 256, 4096, 48, 512, 4),
        ] {
            let label = format!(
                "{dtype:?} heads={heads}/{kv_heads} dim={dim} base={base} t={t} ratio={ratio}"
            );
            let length = (base + t) as i64;
            let q = values(&[1, heads, t as i64, dim], 1, dtype);
            let k = values(&[1, kv_heads, length, dim], 2, dtype);
            let v = values(&[1, kv_heads, length, dim], 3, dtype);
            let blocks = (base + t) / ratio;
            let index_keys = values(&[blocks as i64, 16], 4, DType::BFloat16);
            let query = values(&[1, 2, t as i64, 16], 5, DType::Float32);
            let (selected, query_ends) =
                math::qsa_select(&query, &index_keys, base, ratio, topk).unwrap();
            let picks = selected.to_int32().unwrap().to_vec();
            assert!(blocks > topk, "{label}: expected sparse rows");
            assert_eq!(
                picks.contains(&-1),
                base < ratio * topk,
                "{label}: causal rows exist exactly below the budget"
            );
            let mut mask = vec![0i32; t * length as usize];
            for j in 0..t {
                let end = base + j + 1;
                let row = &mut mask[j * length as usize..(j + 1) * length as usize];
                for &b in &picks[j * topk..(j + 1) * topk] {
                    if b < 0 {
                        continue;
                    }
                    let start = b as usize * ratio;
                    for cell in &mut row[start.min(end)..(start + ratio).min(end)] {
                        *cell = 1;
                    }
                }
                for cell in &mut row[end / ratio * ratio..end] {
                    *cell = 1;
                }
            }
            let mask = MxArray::from_int32(&mask, &[1, 1, t as i64, length])
                .unwrap()
                .greater(&MxArray::scalar_int(0).unwrap())
                .unwrap();
            let scale = (dim as f64).powf(-0.5);
            let want =
                mlx_core::array::scaled_dot_product_attention(&q, &k, &v, scale, Some(&mask))
                    .unwrap();
            let got = math::qsa_attention(
                &q,
                &k,
                &v,
                &selected,
                &query_ends,
                scale,
                ratio,
                math::QsaKernel::ByCapability,
            )
            .unwrap();
            assert_eq!(
                got.shape().unwrap().as_ref(),
                want.shape().unwrap().as_ref(),
                "{label}"
            );
            let (a, b) = (want.to_float32().unwrap(), got.to_float32().unwrap());
            let error = a
                .iter()
                .zip(b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let (hist, max_ulp) = bf16_ulp_histogram(&a, &b);
            eprintln!("{label}: max abs {error:.5} ULP hist {hist:?} max {max_ulp}");
            assert!(error < 0.04, "{label}: error {error}");
        }
    }
    let q = values(&[1, 2, 1, 32], 1, DType::BFloat16);
    let k = values(&[1, 2, 67, 32], 2, DType::BFloat16);
    let v = values(&[1, 2, 67, 32], 3, DType::BFloat16);
    let selected = MxArray::from_int32(&[0], &[1, 1, 1]).unwrap();
    let ends = MxArray::from_int32(&[67], &[1, 1]).unwrap();
    for (block, ok) in [(33, true), (34, false)] {
        assert_eq!(
            math::qsa_attention(
                &q,
                &k,
                &v,
                &selected,
                &ends,
                0.2,
                block,
                math::QsaKernel::ByCapability
            )
            .is_ok(),
            ok,
            "block_size={block}"
        );
    }
}

/// The paired kernel against the single-head kernel it replaces, raw output
/// bits over every batch, head, query row and dim: GQA factors 1, 3, 5 and 12
/// (odd factors leave the last head unpaired), batches above 1, -1 picks,
/// exact and incomplete tail blocks, query ends below the key length, D 256
/// and D 64, block sizes 4, 8 and 33. The capability pick must match both and
/// must run the paired kernel wherever the kv group has two heads and the
/// paired pipeline holds the threadgroup.
#[test]
fn qsa_paired_kernel_matches_single_head_bit_for_bit() {
    use math::QsaKernel;
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let values = |shape: &[i64], seed: usize, dtype: DType| {
        let n = shape.iter().product::<i64>() as usize;
        MxArray::from_float32(
            &(0..n)
                .map(|i| (((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0) * 0.8)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
        .astype(dtype)
        .unwrap()
    };
    let bits = |a: &MxArray| {
        a.to_float32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let (mut paired_cases, mut pairable_cases, mut capability_paired) = (0, 0, 0);
    for (heads, kv_heads, dim, length, t, topk, block, batch) in [
        (2i64, 2i64, 64i64, 70usize, 9usize, 3usize, 4usize, 2i64),
        (6, 2, 256, 300, 11, 6, 4, 2),
        (5, 1, 64, 130, 7, 4, 8, 2),
        (10, 2, 64, 200, 10, 2, 33, 2),
        (24, 2, 256, 4144, 48, 512, 4, 1),
        (24, 2, 256, 600, 16, 512, 4, 2),
    ] {
        for dtype in [DType::BFloat16, DType::Float16] {
            let label = format!(
                "{dtype:?} heads={heads}/{kv_heads} dim={dim} length={length} t={t} topk={topk} block={block} batch={batch}"
            );
            let rows = batch as usize * t;
            let q = values(&[batch, heads, t as i64, dim], 1, dtype);
            let k = values(&[batch, kv_heads, length as i64, dim], 2, dtype);
            let v = values(&[batch, kv_heads, length as i64, dim], 3, dtype);
            // Per row: a query end (the key length, one below it, an exact
            // block multiple, half a block past one, inside the first block,
            // anywhere) and sorted picks among its complete blocks, -1 first;
            // sparse rows drop up to two picks so -1 appears there too.
            let mut ends = Vec::with_capacity(rows);
            let mut picks = Vec::with_capacity(rows * topk);
            let (mut exact_tails, mut partial_tails, mut below_length, mut unused) = (0, 0, 0, 0);
            for row in 0..rows {
                let end = match row % 6 {
                    0 => length,
                    1 => length - 1,
                    2 => ((row * 7 + 3) % (length / block) + 1) * block,
                    3 => ((row * 11) % length / block * block + block / 2 + 1).min(length),
                    4 => row % block + 1,
                    _ => (row * 13 + 5) % length + 1,
                };
                let complete = end / block;
                let keep = complete.min(topk - row % 3);
                let stride = complete.checked_div(keep).unwrap_or(1).max(1);
                let mut chosen: Vec<i32> = (0..keep)
                    .map(|i| ((row + i * stride) % complete) as i32)
                    .collect();
                chosen.sort_unstable();
                chosen.dedup();
                if end % block == 0 {
                    exact_tails += 1;
                } else {
                    partial_tails += 1;
                }
                if end < length {
                    below_length += 1;
                }
                unused += topk - chosen.len();
                ends.push(end as i32);
                picks.extend(std::iter::repeat_n(-1, topk - chosen.len()));
                picks.extend(chosen);
            }
            assert!(
                exact_tails > 0 && partial_tails > 0 && below_length > 0 && unused > 0,
                "{label}: exact tails {exact_tails} partial {partial_tails} below length {below_length} unused picks {unused}"
            );
            let selected = MxArray::from_int32(&picks, &[batch, t as i64, topk as i64]).unwrap();
            let query_ends = MxArray::from_int32(&ends, &[batch, t as i64]).unwrap();
            let scale = (dim as f64).powf(-0.5);
            let run = |kernel: QsaKernel| {
                math::qsa_dispatch(&q, &k, &v, &selected, &query_ends, scale, block, kernel)
                    .unwrap()
            };
            let threads = |kernel: QsaKernel| {
                math::qsa_pipeline_threads(&q, &k, &v, &selected, &query_ends, block, kernel)
            };
            let single_threads = threads(QsaKernel::SingleHead);
            let paired_threads = threads(QsaKernel::PairedHeads);
            eprintln!(
                "{label}: maxTotalThreadsPerThreadgroup single-head {single_threads} paired {paired_threads}"
            );
            assert!(
                single_threads >= 1024,
                "{label}: the single-head pipeline holds {single_threads} threads"
            );
            assert!(
                paired_threads > 0,
                "{label}: the paired pipeline did not build"
            );
            let (single, single_heads) = run(QsaKernel::SingleHead);
            assert_eq!(single_heads, 1, "{label}: the single-head kernel");
            let want = bits(&single);
            assert!(
                want.iter().any(|&b| f32::from_bits(b) != 0.0),
                "{label}: all-zero output"
            );
            let compare = |name: &str, got: &MxArray| {
                let got = bits(got);
                assert_eq!(got.len(), want.len(), "{label}: {name}");
                let differing = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                if differing > 0 {
                    let first = want.iter().zip(&got).position(|(a, b)| a != b).unwrap();
                    let per_batch = (heads * t as i64 * dim) as usize;
                    let per_head = (t as i64 * dim) as usize;
                    panic!(
                        "{label}: {name} differs from the single-head kernel in {differing} of {} outputs; first at batch {} head {} row {} dim {}: {} vs {}",
                        want.len(),
                        first / per_batch,
                        first % per_batch / per_head,
                        first % per_head / dim as usize,
                        first % dim as usize,
                        f32::from_bits(want[first]),
                        f32::from_bits(got[first])
                    );
                }
            };
            // A kv group of one head has no second head to pair, and a GPU whose
            // paired pipeline holds fewer than 1024 threads runs single-head.
            let pairable = heads / kv_heads >= 2 && paired_threads >= 1024;
            if pairable {
                pairable_cases += 1;
            }
            let want_heads = if pairable { 2 } else { 1 };
            let (capability, capability_heads) = run(QsaKernel::ByCapability);
            assert_eq!(
                capability_heads, want_heads,
                "{label}: the capability pick ran the {capability_heads}-head kernel; the paired pipeline holds {paired_threads} threads"
            );
            if capability_heads == 2 {
                capability_paired += 1;
            }
            compare("the capability pick", &capability);
            if paired_threads >= 1024 {
                let (paired, paired_heads) = run(QsaKernel::PairedHeads);
                assert_eq!(paired_heads, 2, "{label}: the paired kernel");
                compare("the paired kernel", &paired);
                paired_cases += 1;
            }
        }
    }
    eprintln!(
        "paired kernel compared bit for bit on {paired_cases} geometry/dtype cases; the capability pick ran it on {capability_paired} of {pairable_cases} pairable"
    );
    if pairable_cases == 0 {
        eprintln!(
            "note: no paired pipeline holds 1024 threads on this GPU, so the capability pick was checked single-head only"
        );
    } else {
        assert_eq!(
            capability_paired, pairable_cases,
            "the capability pick ran the paired kernel on {capability_paired} of {pairable_cases} pairable cases"
        );
    }
}

/// A pipeline probe that throws (a failed Metal compile) is not remembered:
/// that call falls back to the single-head kernel, the next call probes again
/// and runs the paired kernel, writing the same bits.
#[test]
fn qsa_failed_pipeline_probe_is_retried() {
    use math::QsaKernel;
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    // A geometry no other test builds, so neither pipeline is cached yet.
    let (heads, kv_heads, dim, length, t, topk, block) = (4i64, 2i64, 64i64, 90i64, 5i64, 7i64, 4);
    let values = |shape: &[i64], seed: usize| {
        let n = shape.iter().product::<i64>() as usize;
        MxArray::from_float32(
            &(0..n)
                .map(|i| (((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0) * 0.8)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
    };
    let q = values(&[1, heads, t, dim], 1);
    let k = values(&[1, kv_heads, length, dim], 2);
    let v = values(&[1, kv_heads, length, dim], 3);
    let picks: Vec<i32> = (0..t * topk).map(|i| (i % topk * 2) as i32).collect();
    let ends = vec![length as i32 - 1; t as usize];
    let selected = MxArray::from_int32(&picks, &[1, t, topk]).unwrap();
    let query_ends = MxArray::from_int32(&ends, &[1, t]).unwrap();
    let run = || {
        math::qsa_dispatch(
            &q,
            &k,
            &v,
            &selected,
            &query_ends,
            0.125,
            block,
            QsaKernel::ByCapability,
        )
        .unwrap()
    };
    let bits = |a: &MxArray| {
        a.to_float32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(math::qsa_fail_pipeline_probes(1), 0);
    let (first, first_heads) = run();
    assert_eq!(
        math::qsa_fail_pipeline_probes(0),
        0,
        "the injected failure was not consumed: the paired pipeline was already cached"
    );
    assert_eq!(
        first_heads, 1,
        "the call whose paired probe failed ran the {first_heads}-head kernel"
    );
    let (second, second_heads) = run();
    let paired_threads = math::qsa_pipeline_threads(
        &q,
        &k,
        &v,
        &selected,
        &query_ends,
        block,
        QsaKernel::PairedHeads,
    );
    assert_eq!(
        second_heads, 2,
        "the call after the failed probe ran the {second_heads}-head kernel (the paired pipeline holds {paired_threads} threads)"
    );
    assert_eq!(bits(&first), bits(&second), "single-head vs paired bits");
}

/// The per-token path partitions a row as long as its own block count; the
/// batched path partitions a chunk-wide row whose later blocks are -inf, inside
/// a `[t, blocks]` batch. With exact ties at the top-512 cut-off, all three
/// must choose the same blocks.
#[test]
fn qsa_argpartition_ties_padded_rows() {
    let topk = 512usize;
    for n in [600usize, 8192] {
        // Half exact zeros; the rest a few repeated positive values, so a tie
        // group straddles the cut-off.
        let row: Vec<f32> = (0..n)
            .map(|i| {
                if (i * 7919) % n < n / 2 {
                    0.0
                } else {
                    ((i % 3) + 1) as f32 * 0.25
                }
            })
            .collect();
        let pick = |scores: &MxArray, width: usize| -> Vec<Vec<i32>> {
            let picks = scores
                .argpartition(-(topk as i32), Some(-1))
                .unwrap()
                .slice_axis(2, (width - topk) as i64, width as i64)
                .unwrap()
                .astype(mlx_core::array::DType::Int32)
                .unwrap()
                .sort(Some(-1))
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            picks.chunks(topk).map(|c| c.to_vec()).collect()
        };
        let truncated = pick(&MxArray::from_float32(&row, &[1, 1, n as i64]).unwrap(), n);
        let width = n + 389;
        let mut padded = row.clone();
        padded.resize(width, f32::NEG_INFINITY);
        let padded_picks = pick(
            &MxArray::from_float32(&padded, &[1, 1, width as i64]).unwrap(),
            width,
        );
        assert_eq!(padded_picks, truncated, "n={n}: padded row");
        let rows = 5;
        let mut batch = Vec::with_capacity(rows * width);
        for r in 0..rows {
            if r == 2 {
                batch.extend_from_slice(&padded);
            } else {
                batch.extend((0..width).map(|i| ((i * (r + 3)) % 17) as f32 * 0.5));
            }
        }
        let batch_picks = pick(
            &MxArray::from_float32(&batch, &[1, rows as i64, width as i64]).unwrap(),
            width,
        );
        assert_eq!(batch_picks[2], truncated[0], "n={n}: batched row");
        // The tie group really reaches the cut-off.
        let threshold = truncated[0]
            .iter()
            .map(|&b| row[b as usize])
            .fold(f32::INFINITY, f32::min);
        let above = row.iter().filter(|&&s| s > threshold).count();
        let tied = row.iter().filter(|&&s| s == threshold).count();
        assert!(
            above < topk && above + tied > topk,
            "n={n}: no tie at the cut-off"
        );
    }
}

/// The bf16/paged mlx-vlm oracle (one token at a time) reached through
/// `prefill_chunk` windows that end at every prompt position: one window, and
/// a 5-token prefix then one window, so ends past the budget run the batched
/// QSA path, flat and paged. The oracle comes from the safetensors layout; the
/// GGUF layout is held to its own singleton decoder, which already differs
/// from the oracle by up to ~0.09 with no window involved.
#[test]
fn bf16_paged_oracle_through_prefill_chunk() {
    let path = fixture().join("bf16/paged");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("oracle.json")).unwrap()).unwrap();
    let tokens: Vec<u32> = oracle["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let open = |source: &std::path::Path| {
        let store = weights::Store::open_fixture(source, None).unwrap();
        let config = if store.gguf {
            gguf::config(&store).unwrap()
        } else {
            config::Config::parse(&raw).unwrap()
        };
        decoder::Decoder::new(config, store).unwrap()
    };
    for source in [path.clone(), path.join("model.gguf")] {
        let expected: Vec<Vec<f32>> = if source.is_dir() {
            oracle["logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect()
                })
                .collect()
        } else {
            let mut singleton = open(&source);
            tokens
                .iter()
                .map(|&t| singleton.step(t).unwrap().to_float32().unwrap().to_vec())
                .collect()
        };
        assert_eq!(expected.len(), tokens.len());
        for paged in [false, true] {
            let mut model = open(&source);
            let budget = model.config.indexer_budget;
            assert!(budget < tokens.len());
            if paged {
                model.paged = Some(paged::create_fixture(&model.config).unwrap());
            }
            let mut seq = 0;
            let mut maximum = 0f32;
            for end in [1, 2, 4, 5, 6, 8, 9, 12, 16, 17, 18] {
                for split in [0, 5] {
                    if split >= end && split > 0 {
                        continue;
                    }
                    model.reset();
                    if let Some(adapter) = &mut model.paged {
                        adapter.release_request().unwrap();
                        seq += 1;
                        adapter.begin_request(seq).unwrap();
                    }
                    if split > 0 {
                        model.prefill_chunk(&tokens[..split], None, false).unwrap();
                    }
                    let logits = model
                        .prefill_chunk(&tokens[split..end], None, true)
                        .unwrap()
                        .to_float32()
                        .unwrap();
                    let want = &expected[end - 1];
                    assert_eq!(logits.len(), want.len());
                    let error = logits
                        .iter()
                        .zip(want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    maximum = maximum.max(error);
                    assert!(
                        error < 0.04,
                        "{} paged={paged} split={split} end={end} (budget {budget}): error {error}",
                        source.display()
                    );
                }
            }
            eprintln!(
                "bf16/paged prefill_chunk {} paged={paged}: maximum error {maximum}",
                source.display()
            );
        }
    }
}

/// Deterministic Q8 affine bank for the row-batched kernel gates.
fn q8_bank(n: usize, k: usize, next: &mut impl FnMut() -> u32) -> weights::Weight {
    use mlx_core::array::DType;
    let codes: Vec<u32> = (0..n * k / 4).map(|_| next()).collect();
    let scales: Vec<f32> = (0..n * k / 32)
        .map(|_| ((next() % 97) as f32 + 1.) / 16384.)
        .collect();
    let biases: Vec<f32> = scales
        .iter()
        .map(|s| -s * (64 + next() % 129) as f32)
        .collect();
    weights::Weight {
        values: MxArray::from_uint32(&codes, &[n as i64, k as i64 / 4]).unwrap(),
        dense_bf16: None,
        scales: Some(
            MxArray::from_float32(&scales, &[n as i64, k as i64 / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap(),
        ),
        biases: Some(
            MxArray::from_float32(&biases, &[n as i64, k as i64 / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap(),
        ),
        group: 32,
        bits: 8,
        mode: "affine".into(),
        q8_symmetric_128: false,
        qlinear: None,
    }
}

/// Mixed-format routed banks (gate/up K-quant, down affine) plus Q8 shared banks.
fn expert_banks(
    experts: usize,
    gate_bits: usize,
    down_bits: usize,
    next: &mut impl FnMut() -> u32,
) -> (
    [std::sync::Arc<weights::Weight>; 3],
    [std::sync::Arc<weights::Weight>; 3],
) {
    use std::sync::Arc;
    let (h, m) = (2560usize, 640usize);
    let mut bank = |e: usize, n: usize, k: usize, bits: usize, affine: bool| {
        let values: Vec<u32> = (0..e * n * k * bits / 32).map(|_| next()).collect();
        let scales = if affine {
            let values: Vec<u16> = (0..e * n * k / 32)
                .map(|_| half::f16::from_f32((next() % 97 + 1) as f32 / 16384.).to_bits())
                .collect();
            MxArray::from_float16(&values, &[(e * n) as i64, (k / 32) as i64]).unwrap()
        } else {
            let values: Vec<u8> = (0..e * n * k / 16).map(|_| (next() % 64) as u8).collect();
            MxArray::from_uint8(&values, &[(e * n) as i64, (k / 16) as i64]).unwrap()
        };
        let side = if affine { k / 32 } else { k / 128 };
        let biases: Vec<u16> = (0..e * n * side)
            .map(|_| {
                half::f16::from_f32(
                    (next() % 97 + 1) as f32 / 16384. * if affine { -1. } else { 1. },
                )
                .to_bits()
            })
            .collect();
        Arc::new(weights::Weight {
            dense_bf16: None,
            values: MxArray::from_uint32(&values, &[(e * n) as i64, (k * bits / 32) as i64])
                .unwrap(),
            scales: Some(scales),
            biases: Some(MxArray::from_float16(&biases, &[(e * n) as i64, side as i64]).unwrap()),
            group: 32,
            bits: bits as i32,
            mode: if affine {
                "affine"
            } else if bits == 4 {
                "q4k"
            } else {
                "q5k"
            }
            .into(),
            q8_symmetric_128: false,
            qlinear: None,
        })
    };
    (
        [
            bank(experts, m, h, gate_bits, false),
            bank(experts, m, h, gate_bits, false),
            bank(experts, h, m, down_bits, true),
        ],
        [
            bank(1, m, h, 8, true),
            bank(1, m, h, 8, true),
            bank(1, h, m, 8, true),
        ],
    )
}

fn bf16_rows(
    rows: i64,
    width: i64,
    scale: f32,
    shift: f32,
    next: &mut impl FnMut() -> u32,
) -> MxArray {
    use mlx_core::array::DType;
    let values: Vec<f32> = (0..rows * width)
        .map(|_| (next() % 1024) as f32 * scale - shift)
        .collect();
    MxArray::from_float32(&values, &[1, rows, width])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn f32_bits(a: &MxArray) -> Vec<u32> {
    a.to_float32()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Bit equality with a readable failure: the first differing index and both bit patterns.
fn assert_same_bits(actual: &MxArray, expected: &MxArray, what: &str) {
    let (a, e) = (f32_bits(actual), f32_bits(expected));
    assert_eq!(a.len(), e.len(), "{what}: length");
    let diffs: Vec<usize> = (0..a.len()).filter(|&i| a[i] != e[i]).collect();
    assert!(
        diffs.is_empty(),
        "{what}: {} of {} values differ, first at {} ({:#010x} vs {:#010x})",
        diffs.len(),
        a.len(),
        diffs[0],
        a[diffs[0]],
        e[diffs[0]]
    );
}

fn row(a: &MxArray, j: i64) -> MxArray {
    a.slice_axis(1, j, j + 1).unwrap()
}

/// A copied one-element row. MLX binds an input under eight elements in the
/// constant address space, whose buffer offset must be 4-byte aligned; a BF16
/// row view at an odd element offset would read the element before it.
fn gate_row(a: &MxArray, j: i64) -> MxArray {
    use mlx_core::array::DType;
    row(a, j)
        .astype(DType::Float32)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn stack_rows(parts: &[MxArray]) -> MxArray {
    MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap()
}

#[test]
fn row_batched_decode_kernels_match_single_row_calls_bit_for_bit() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    // Dense Q8 projections: the fast walk (K % 512 == 0, N % 8 == 0), partial
    // tails, a four-row output and the two mixer geometries.
    for (n, k) in [
        (64usize, 2560usize),
        (4, 2560),
        (320, 2560),
        (64, 288),
        (20, 640),
    ] {
        let w = q8_bank(n, k, &mut next);
        let (s, b) = (w.scales.as_ref().unwrap(), w.biases.as_ref().unwrap());
        for rows in 1..=4 {
            let x = bf16_rows(rows, k as i64, 1. / 256., 2., &mut next);
            let singles: Vec<MxArray> = (0..rows)
                .map(|j| {
                    MxArray::from_handle(
                        unsafe {
                            mlx_sys::mlx_qwen4_dense_decode(
                                row(&x, j).as_raw_ptr(),
                                w.values.as_raw_ptr(),
                                s.as_raw_ptr(),
                                b.as_raw_ptr(),
                            )
                        },
                        "single-row dense decode",
                    )
                    .unwrap()
                })
                .collect();
            let batched = math::rows::dense_decode(&w, &x)
                .unwrap()
                .expect("row-batched dense decode admits [1, R, K]");
            assert_eq!(*batched.shape().unwrap(), [1, rows, n as i64]);
            assert_same_bits(
                &batched,
                &stack_rows(&singles),
                &format!("dense decode N={n} K={k} rows={rows}"),
            );
        }
        let too_many = bf16_rows(math::rows::MAX_ROWS + 1, k as i64, 1. / 256., 2., &mut next);
        assert!(math::rows::dense_decode(&w, &too_many).unwrap().is_none());
    }
    // Mixer activation (10240 -> 320 with SiLU), hyper up (320 -> 10240 with
    // the four-stream sigmoid mean) and hyper up with the injection gate.
    let down = q8_bank(320, 10240, &mut next);
    let up = q8_bank(10240, 320, &mut next);
    let (ds, db) = (down.scales.as_ref().unwrap(), down.biases.as_ref().unwrap());
    let (us, ub) = (up.scales.as_ref().unwrap(), up.biases.as_ref().unwrap());
    for rows in 1..=4 {
        let mixer_in = bf16_rows(rows, 10240, 1. / 256., 2., &mut next);
        let singles: Vec<MxArray> = (0..rows)
            .map(|j| {
                MxArray::from_handle(
                    unsafe {
                        mlx_sys::mlx_qwen4_decode_mixer_act(
                            row(&mixer_in, j).as_raw_ptr(),
                            down.values.as_raw_ptr(),
                            ds.as_raw_ptr(),
                            db.as_raw_ptr(),
                        )
                    },
                    "single-row mixer activation",
                )
                .unwrap()
            })
            .collect();
        let batched = math::rows::mixer_act(&down, &mixer_in)
            .unwrap()
            .expect("row-batched mixer activation admits [1, R, 10240]");
        assert_same_bits(
            &batched,
            &stack_rows(&singles),
            &format!("mixer activation rows={rows}"),
        );
        // The split mixer kernel against the one-simdgroup chain it replaced.
        assert_same_bits(
            &mixer_sums(&down, &mixer_in, true),
            &mixer_sums(&down, &mixer_in, false),
            &format!("mixer F32 sums rows={rows}"),
        );
        let dense = math::rows::dense_decode(&down, &mixer_in).unwrap().unwrap();
        assert_same_bits(
            &batched,
            &mlx_core::nn::Activations::silu(&dense.div_scalar(4.).unwrap()).unwrap(),
            &format!("mixer activation vs chain rows={rows}"),
        );

        let x = bf16_rows(rows, 320, 1. / 64., 8., &mut next);
        let normed = bf16_rows(rows, 10240, 1. / 128., 4., &mut next);
        let singles: Vec<MxArray> = (0..rows)
            .map(|j| {
                MxArray::from_handle(
                    unsafe {
                        mlx_sys::mlx_qwen4_hyper_up(
                            row(&x, j).as_raw_ptr(),
                            up.values.as_raw_ptr(),
                            us.as_raw_ptr(),
                            ub.as_raw_ptr(),
                            row(&normed, j).as_raw_ptr(),
                        )
                    },
                    "single-row hyper up",
                )
                .unwrap()
            })
            .collect();
        let batched = math::rows::hyper_up(&up, &x, &normed)
            .unwrap()
            .expect("row-batched hyper up admits [1, R, 320]");
        assert_same_bits(
            &batched,
            &stack_rows(&singles),
            &format!("hyper up rows={rows}"),
        );
    }
    // Routed experts (already row-indexed) and routed + shared experts over
    // the four admitted bank formats, both score dtypes and a missing slot.
    let experts = 3usize;
    for (gate_bits, down_bits) in [(4usize, 5usize), (4, 8), (5, 5), (5, 8)] {
        let (banks, shared) = expert_banks(experts, gate_bits, down_bits, &mut next);
        for rows in 1..=4 {
            let x = bf16_rows(rows, 2560, 1. / 256., 2., &mut next);
            let mut selected: Vec<u32> = (0..rows * 10).map(|_| next() % experts as u32).collect();
            if rows > 1 {
                selected[19] = experts as u32;
            }
            let ids = MxArray::from_uint32(&selected, &[rows * 10]).unwrap();
            let gates: Vec<f32> = (0..rows)
                .map(|j| {
                    if j == 0 {
                        -6.84375
                    } else {
                        (next() % 256) as f32 / 16. - 8.
                    }
                })
                .collect();
            let shared_gate = MxArray::from_float32(&gates, &[1, rows, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            for score_type in [DType::Float32, DType::BFloat16] {
                let scores: Vec<f32> = (0..rows * 10)
                    .map(|_| (next() % 19 + 1) as f32 / 100.)
                    .collect();
                let scores = MxArray::from_float32(&scores, &[1, rows, 10])
                    .unwrap()
                    .astype(score_type)
                    .unwrap();
                let singles: Vec<MxArray> = (0..rows)
                    .map(|j| {
                        math::routed_experts(
                            &row(&x, j),
                            &ids.slice_axis(0, j * 10, j * 10 + 10).unwrap(),
                            &row(&scores, j),
                            &banks,
                        )
                        .unwrap()
                        .unwrap()
                    })
                    .collect();
                let batched = math::routed_experts(&x, &ids, &scores, &banks)
                    .unwrap()
                    .unwrap();
                assert_same_bits(
                    &batched,
                    &stack_rows(&singles),
                    &format!(
                        "routed experts gate={gate_bits} down={down_bits} scores={score_type:?} rows={rows}"
                    ),
                );
                let singles: Vec<MxArray> = (0..rows)
                    .map(|j| {
                        math::routed_shared_experts(
                            &row(&x, j),
                            &ids.slice_axis(0, j * 10, j * 10 + 10).unwrap(),
                            &row(&scores, j),
                            &banks,
                            &shared,
                            &gate_row(&shared_gate, j),
                        )
                        .unwrap()
                        .expect("single-row routed/shared fast path")
                    })
                    .collect();
                let batched = math::rows::routed_shared_experts(
                    &x,
                    &ids,
                    &scores,
                    &banks,
                    &shared,
                    &shared_gate,
                )
                .unwrap()
                .expect("row-batched routed/shared experts admit [1, R, 2560]");
                assert_eq!(batched.dtype().unwrap(), DType::BFloat16);
                assert_same_bits(
                    &batched,
                    &stack_rows(&singles),
                    &format!(
                        "routed/shared experts gate={gate_bits} down={down_bits} scores={score_type:?} rows={rows}"
                    ),
                );
            }
        }
    }
    // Cross-row expert reuse in the R-row routed/shared kernels: an expert's
    // weights stream once per threadgroup set and every assignment on it is
    // written. The same routes in every row, one row's routes rotated per row
    // and routes distinct across rows must each carry the single-row bits.
    let experts = 40usize;
    let (banks, shared) = expert_banks(experts, 4, 5, &mut next);
    let base: Vec<u32> = (0..10).map(|s| (s * 3 + 1) as u32).collect();
    for rows in [2, 4] {
        let x = bf16_rows(rows, 2560, 1. / 256., 2., &mut next);
        let shared_gate = bf16_rows(rows, 1, 1. / 64., 8., &mut next);
        let count = rows as usize * 10;
        let patterns: [(&str, Vec<u32>); 3] = [
            ("same", (0..count).map(|i| base[i % 10]).collect()),
            (
                "rotated",
                (0..count)
                    .map(|i| base[(i % 10 + i / 10 * 3) % 10])
                    .collect(),
            ),
            (
                "distinct",
                (0..count).map(|i| (i * 7 % experts) as u32).collect(),
            ),
        ];
        for (pattern, routes) in patterns {
            let ids = MxArray::from_uint32(&routes, &[rows * 10]).unwrap();
            let score_type = DType::BFloat16;
            let scores: Vec<f32> = (0..count)
                .map(|_| (next() % 19 + 1) as f32 / 100.)
                .collect();
            let scores = MxArray::from_float32(&scores, &[1, rows, 10])
                .unwrap()
                .astype(score_type)
                .unwrap();
            let singles: Vec<MxArray> = (0..rows)
                .map(|j| {
                    math::routed_shared_experts(
                        &row(&x, j),
                        &ids.slice_axis(0, j * 10, j * 10 + 10).unwrap(),
                        &row(&scores, j),
                        &banks,
                        &shared,
                        &gate_row(&shared_gate, j),
                    )
                    .unwrap()
                    .expect("single-row routed/shared fast path")
                })
                .collect();
            let batched =
                math::rows::routed_shared_experts(&x, &ids, &scores, &banks, &shared, &shared_gate)
                    .unwrap()
                    .expect("row-batched routed/shared experts admit [1, R, 2560]");
            assert_same_bits(
                &batched,
                &stack_rows(&singles),
                &format!(
                    "routed/shared experts {pattern} routes scores={score_type:?} rows={rows}"
                ),
            );
        }
    }
    // Routing: probability rounding, ties, NaN and infinite rows side by side.
    for dtype in [DType::BFloat16, DType::Float32] {
        for rows in 1..=4 {
            let values: Vec<f32> = (0..rows as usize * 512)
                .map(|i| {
                    let (case, e) = (i / 512 + rows as usize, i % 512);
                    match case {
                        1 => (e % 4) as f32,
                        2 => f32::NEG_INFINITY,
                        3 if e == 7 => f32::NAN,
                        4 if e == 511 => f32::INFINITY,
                        _ => ((e * 131 + case * 53) as f32 * 0.017).sin() * case as f32 * 0.3,
                    }
                })
                .collect();
            let logits = MxArray::from_float32(&values, &[1, rows, 512])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let (mut id_singles, mut score_singles) = (Vec::new(), Vec::new());
            for j in 0..rows {
                let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
                assert!(unsafe {
                    mlx_sys::mlx_qwen4_singleton_routes(
                        row(&logits, j).as_raw_ptr(),
                        &mut ids,
                        &mut scores,
                    )
                });
                id_singles.push(MxArray::from_handle(ids, "single-row route IDs").unwrap());
                score_singles
                    .push(MxArray::from_handle(scores, "single-row route scores").unwrap());
            }
            let (ids, scores) = math::rows::singleton_routes(&logits, 10)
                .unwrap()
                .expect("row-batched routing admits [1, R, 512]");
            assert_eq!(
                &*ids.to_uint32().unwrap(),
                &*stack_rows(&id_singles).to_uint32().unwrap(),
                "route IDs {dtype:?} rows={rows}"
            );
            assert_same_bits(
                &scores,
                &stack_rows(&score_singles),
                &format!("route scores {dtype:?} rows={rows}"),
            );
        }
    }
    // Injection + hyper norm (already row-indexed): stream and normed rows.
    let weight = MxArray::from_float32(
        &(0..10240)
            .map(|i| 1.01 + ((i * 7) % 97) as f32 / 400.)
            .collect::<Vec<_>>(),
        &[10240],
    )
    .unwrap();
    for rows in 1..=4 {
        let x = bf16_rows(rows, 10240, 1. / 64., 8., &mut next);
        let y = bf16_rows(rows, 2560, 1. / 128., 4., &mut next);
        let gate = bf16_rows(rows, 4, 1. / 256., 2., &mut next);
        let (mut stream_singles, mut normed_singles) = (Vec::new(), Vec::new());
        for j in 0..rows {
            let (mut s, mut n) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(unsafe {
                mlx_sys::mlx_qwen4_inject_norm(
                    row(&x, j).as_raw_ptr(),
                    row(&y, j).as_raw_ptr(),
                    row(&gate, j).as_raw_ptr(),
                    weight.as_raw_ptr(),
                    1e-6,
                    &mut s,
                    &mut n,
                )
            });
            stream_singles.push(MxArray::from_handle(s, "single-row stream").unwrap());
            normed_singles.push(MxArray::from_handle(n, "single-row normed").unwrap());
        }
        let (mut s, mut n) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert!(unsafe {
            mlx_sys::mlx_qwen4_inject_norm(
                x.as_raw_ptr(),
                y.as_raw_ptr(),
                gate.as_raw_ptr(),
                weight.as_raw_ptr(),
                1e-6,
                &mut s,
                &mut n,
            )
        });
        let s = MxArray::from_handle(s, "row-batched stream").unwrap();
        let n = MxArray::from_handle(n, "row-batched normed").unwrap();
        assert_same_bits(
            &s,
            &stack_rows(&stream_singles),
            &format!("inject stream rows={rows}"),
        );
        assert_same_bits(
            &n,
            &stack_rows(&normed_singles),
            &format!("inject norm rows={rows}"),
        );
    }
}

/// Greedy decode of `QWEN4_EXP_REAL_STEPS` tokens (default 256) per
/// `QWEN4_EXP_REAL_CASES` case with direct GGUF residency. Each argmax must
/// equal `QWEN4_EXP_REAL_EXPECTED` (the `QWEN4_EXP_REAL_OUT` of an earlier
/// run); this run writes its own `QWEN4_EXP_REAL_OUT`. `QWEN4_EXP_REAL_INPUTS`
/// points to a JSON list of `{name, tokenIds}` prompt cases.
#[test]
#[ignore = "real checkpoint: QWEN4_EXP_REAL_MODEL, QWEN4_EXP_REAL_INPUTS; --test-threads=1"]
fn real_model_greedy_argmax_matches_expected() {
    let model = std::env::var("QWEN4_EXP_REAL_MODEL").expect("QWEN4_EXP_REAL_MODEL");
    let inputs = std::env::var("QWEN4_EXP_REAL_INPUTS").expect("QWEN4_EXP_REAL_INPUTS");
    let steps: usize = std::env::var("QWEN4_EXP_REAL_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let expected: Option<serde_json::Value> = std::env::var("QWEN4_EXP_REAL_EXPECTED")
        .ok()
        .map(|p| serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap());

    let store = weights::Store::open(Path::new(&model)).unwrap();
    let config = gguf::config(&store).unwrap();
    let mut decoder = decoder::Decoder::new(config, store).unwrap();
    go_live(&mut decoder, 0);
    eprintln!(
        "greedy residency: direct={} slots={} budget={:.1} GiB window={}",
        decoder.weights.plan.direct,
        decoder.weights.plan.partial_expert_slots,
        decoder.weights.plan.budget as f64 / (1u64 << 30) as f64,
        decoder.prefill_chunk_size
    );

    let mut failed = false;
    let mut out = serde_json::Map::new();
    out.insert(
        "residency".into(),
        serde_json::json!({
            "direct": decoder.weights.plan.direct,
            "directBytes": decoder.weights.plan.direct_bytes,
            "directLayers": decoder.weights.plan.direct_layers,
            "directFilledLayers": decoder.weights.live.direct_filled_layers.load(Ordering::Acquire),
            "slots": decoder.weights.plan.partial_expert_slots,
        }),
    );
    let mut case_results = serde_json::Map::new();
    for case in real_cases() {
        let prompt = real_prompt(Path::new(&inputs), &case);
        decoder.reset();
        decoder.weights.begin_turn().unwrap();
        let group = decoder
            .group_limit(decoder.history.len(), prompt.len())
            .is_some();
        let mut logits = decoder.prefill_prompt(&prompt).unwrap();
        let mut tokens = Vec::with_capacity(steps);
        for i in 0..steps {
            let id = argmax(&logits);
            tokens.push(id);
            if i + 1 < steps {
                logits = decoder.step(id).unwrap();
            }
        }
        eprintln!(
            "greedy {case}: prompt={} as {} direct={} slots={} tokens={:?}",
            prompt.len(),
            if group {
                "one layer-major group"
            } else {
                "windows"
            },
            decoder.weights.plan.direct,
            decoder.weights.plan.partial_expert_slots,
            &tokens[..16.min(tokens.len())]
        );
        if let Some(expected) = &expected {
            let want: Vec<u32> = expected["cases"][case.as_str()]["reference"]["argmax"]
                .as_array()
                .unwrap_or_else(|| {
                    panic!("QWEN4_EXP_REAL_EXPECTED has no reference argmax for {case}")
                })
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let mismatches: Vec<usize> = want
                .iter()
                .zip(&tokens)
                .enumerate()
                .filter(|(_, (w, g))| w != g)
                .map(|(p, _)| p)
                .collect();
            if want.len() != tokens.len() || !mismatches.is_empty() {
                failed = true;
                eprintln!(
                    "greedy {case} EXPECTED MISMATCH: {} positions differ from QWEN4_EXP_REAL_EXPECTED (first: {:?}), lengths {} vs {}",
                    mismatches.len(),
                    mismatches.first(),
                    want.len(),
                    tokens.len()
                );
            } else {
                eprintln!(
                    "greedy {case} EXPECTED OK: {} positions match QWEN4_EXP_REAL_EXPECTED",
                    want.len()
                );
            }
        }
        case_results.insert(
            case.clone(),
            serde_json::json!({ "reference": { "argmax": tokens, "tokens": tokens } }),
        );
        out.insert(
            "cases".into(),
            serde_json::Value::Object(case_results.clone()),
        );
        if let Ok(path) = std::env::var("QWEN4_EXP_REAL_OUT") {
            std::fs::write(&path, serde_json::to_vec_pretty(&out).unwrap()).unwrap();
            eprintln!("greedy wrote {path}");
        }
    }
    assert!(
        !failed,
        "the greedy argmax differs from QWEN4_EXP_REAL_EXPECTED (see EXPECTED MISMATCH lines)"
    );
}

/// Teacher-forced KL of an int8 page pool against a bf16 one on a real
/// checkpoint, paged as served: per `QWEN4_EXP_REAL_CASES` case the prompt
/// less its last `QWEN4_EXP_KL_POSITIONS` tokens (default 256) prefills,
/// then those tokens decode one at a time, every row reading the pool. Per
/// row: full-vocab KL(bf16 || int8) and argmax agreement, written to
/// `QWEN4_EXP_REAL_OUT`; nothing is asserted (the bands are the gate).
#[test]
#[ignore = "real checkpoint: QWEN4_EXP_REAL_MODEL, QWEN4_EXP_REAL_INPUTS; --test-threads=1"]
fn real_model_int8_pool_teacher_forced_kl() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::transformer::KvFormat;
    let model = std::env::var("QWEN4_EXP_REAL_MODEL").expect("QWEN4_EXP_REAL_MODEL");
    let inputs = std::env::var("QWEN4_EXP_REAL_INPUTS").expect("QWEN4_EXP_REAL_INPUTS");
    let positions: usize = std::env::var("QWEN4_EXP_KL_POSITIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let store = weights::Store::open(Path::new(&model)).unwrap();
    let config = gguf::config(&store).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &config).unwrap();
    let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
    let adapter = mlx_core::models::qwen4_exp::paged::create_fixture(&config).unwrap();
    let pool_bytes = adapter.bytes_per_block().unwrap() * u64::from(adapter.block_capacity());
    decoder.paged = Some(adapter);
    go_live(&mut decoder, pool_bytes);
    let mut inner = inner_over(decoder, vision, false);
    let log_softmax = |logits: &MxArray| -> Vec<f64> {
        let row: Vec<f64> = logits
            .to_float32()
            .unwrap()
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        assert_eq!(row.len(), config.vocab_size, "one row of logits");
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row.iter().map(|v| (v - max).exp()).sum();
        let log_sum = max + sum.ln();
        row.iter().map(|v| v - log_sum).collect()
    };
    let top = |row: &[f64]| {
        row.iter()
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 { (i, v) } else { best }
            })
            .0
    };
    let mut out = serde_json::Map::new();
    let mut seq = 0u32;
    for case in real_cases() {
        let prompt = real_prompt(Path::new(&inputs), &case);
        assert!(
            prompt.len() > positions,
            "{case}: prompt shorter than the positions"
        );
        let split = prompt.len() - positions;
        let mut reference: Vec<Vec<f64>> = Vec::with_capacity(positions);
        let (mut kl, mut agree) = (0.0f64, 0usize);
        for format in [KvFormat::Bf16, KvFormat::Int8] {
            std::sync::Arc::make_mut(&mut inner.decoder.config).kv_format = format;
            inner.decoder.paged = None;
            inner.decoder.paged = Some(
                mlx_core::models::qwen4_exp::paged::create_fixture(&inner.decoder.config).unwrap(),
            );
            inner.decoder.reset();
            inner.rows.clear();
            inner.active_seq = None;
            seq += 1;
            inner.activate_paged_seq(seq).unwrap();
            let mut logits = prefill_all(&mut inner.decoder, &prompt[..split]);
            for i in 0..positions {
                let row = log_softmax(&logits);
                if format == KvFormat::Bf16 {
                    reference.push(row);
                } else {
                    let want = &reference[i];
                    kl += want
                        .iter()
                        .zip(&row)
                        .map(|(p, q)| p.exp() * (p - q))
                        .sum::<f64>();
                    agree += usize::from(top(want) == top(&row));
                }
                if i + 1 < positions {
                    logits = inner.decoder.step(prompt[split + i]).unwrap();
                }
            }
        }
        let result = serde_json::json!({
            "meanKl": kl / positions as f64,
            "top1Agreement": agree as f64 / positions as f64,
            "positions": positions,
            "kvFormats": ["bf16", "int8"],
        });
        eprintln!("int8 pool KL {case}: {result}");
        out.insert(case, result);
        if let Ok(path) = std::env::var("QWEN4_EXP_REAL_OUT") {
            std::fs::write(&path, serde_json::to_vec_pretty(&out).unwrap()).unwrap();
        }
    }
}

/// Real-model verify against AR with full direct banks, paged as served:
/// owner 1 decodes greedy AR steps; owner 2 runs teacher-forced verifies of
/// three tokens beside owner 3's one- and two-row verifies, including
/// poisoned-draft rejection. Accepted rows carry the AR logits bits, no layer
/// reads routes back, and both owners continue AR exactly.
#[test]
#[ignore = "real checkpoint: QWEN4_EXP_REAL_MODEL, QWEN4_EXP_REAL_INPUTS; --test-threads=1"]
fn real_model_verify_rows_match_ar_steps() {
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    let model = std::env::var("QWEN4_EXP_REAL_MODEL").expect("QWEN4_EXP_REAL_MODEL");
    let inputs = std::env::var("QWEN4_EXP_REAL_INPUTS").expect("QWEN4_EXP_REAL_INPUTS");
    const VERIFIES: usize = 32;
    let prompt = real_prompt(Path::new(&inputs), "6k");
    let store = weights::Store::open(Path::new(&model)).unwrap();
    let config = gguf::config(&store).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &config).unwrap();
    let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
    let adapter = mlx_core::models::qwen4_exp::paged::create_fixture(&config).unwrap();
    let pool_bytes = adapter.bytes_per_block().unwrap() * u64::from(adapter.block_capacity());
    decoder.paged = Some(adapter);
    go_live(&mut decoder, pool_bytes);
    assert!(
        decoder.weights.plan.direct,
        "the live host refused full direct banks"
    );
    let mut inner = inner_over(decoder, vision, false);
    let layers = config.num_hidden_layers;
    let top = config.num_experts_per_tok;

    let bits = |a: &MxArray| -> Vec<u32> {
        a.to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let prefill = |inner: &mut Inner, seq: u32| -> MxArray {
        inner.activate_paged_seq(seq).unwrap();
        prefill_all(&mut inner.decoder, &prompt)
    };

    // `ar[k]` holds the logits after `tokens[k]`; `tokens[k + 1]` is their argmax.
    let mut logits = prefill(&mut inner, 1);
    let mut tokens = vec![argmax(&logits)];
    let mut ar = Vec::new();
    for k in 0..3 * VERIFIES + 7 {
        logits = inner.decoder.step(tokens[k]).unwrap();
        ar.push(bits(&logits));
        tokens.push(argmax(&logits));
    }
    prefill(&mut inner, 2);
    prefill(&mut inner, 3);

    let ready = |a: &MxArray| unsafe { mlx_sys::mlx_array_is_available(a.as_raw_ptr()) };
    let poison = |t: u32| (t + 1) % config.vocab_size as u32;
    let readbacks = inner.decoder.route_readbacks;
    let hits = inner.decoder.weights.slot_hits;
    let (mut front2, mut front3) = (0usize, 0usize);
    for k in 0..VERIFIES {
        // Owner 3: two rows kept, two rows with the second rejected, one row.
        let (width3, keep3) = [(2, 2), (2, 1), (1, 1)][k % 3];
        let mut rows3 = tokens[front3..front3 + width3].to_vec();
        for t in &mut rows3[keep3..] {
            *t = poison(*t);
        }
        let verified = inner
            .verify_mtp(&[
                ScheduledVerifyRow {
                    seq_id: 2,
                    first_position: (prompt.len() + front2) as u32,
                    tokens: tokens[front2..front2 + 3].to_vec(),
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 3,
                    first_position: (prompt.len() + front3) as u32,
                    tokens: rows3,
                    speculative: true,
                },
            ])
            .unwrap();
        // Direct-mode Metal verify submits pool writes & state asynchronously
        // so Verify + KV writes + Acceptance join in ONE sync when logits are read.
        let width = 3 + width3 as i64;
        assert_eq!(&*verified.shape().unwrap(), [width, 1, ar[0].len() as i64]);
        let rows: Vec<Vec<u32>> = (0..width)
            .map(|r| bits(&verified.slice_axis(0, r, r + 1).unwrap()))
            .collect();
        let adapter = inner.decoder.paged.as_ref().unwrap();
        for layer in 0..(0..layers).filter(|&l| !config.linear(l)).count() as u32 {
            assert!(
                ready(&adapter.key_pool_array(layer).unwrap())
                    && ready(&adapter.value_pool_array(layer).unwrap()),
                "verify {k}: a page write of layer {layer} is still lazy after reading logits"
            );
        }
        assert!(
            inner.decoder.snapshot().arrays().all(ready)
                && inner.rows.values().all(|state| state.arrays().all(ready)),
            "verify {k}: a frontier is still lazy after reading logits"
        );
        for j in 0..3 {
            assert!(
                rows[j] == ar[front2 + j],
                "verify {k}: owner 2 row {j} differs from AR step {}",
                front2 + j
            );
        }
        for j in 0..keep3 {
            assert!(
                rows[3 + j] == ar[front3 + j],
                "verify {k}: owner 3 row {j} differs from AR step {}",
                front3 + j
            );
        }
        for result in inner
            .commit_mtp(&[
                ScheduledVerifyCommit {
                    seq_id: 3,
                    keep: keep3,
                },
                ScheduledVerifyCommit { seq_id: 2, keep: 3 },
            ])
            .unwrap()
        {
            result.unwrap();
        }
        front2 += 3;
        front3 += keep3;
    }
    assert_eq!(
        inner.decoder.route_readbacks - readbacks,
        0,
        "a full-direct verify read its routes back through read_routes"
    );
    let _ = (hits, top);
    for (seq, front) in [(2, front2), (3, front3)] {
        inner.activate_paged_seq(seq).unwrap();
        assert_eq!(inner.decoder.history.len(), prompt.len() + front);
        let step = inner.decoder.step(tokens[front]).unwrap();
        assert!(
            bits(&step) == ar[front],
            "owner {seq} does not continue AR exactly after its verifies"
        );
    }
}

fn xorshift(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    }
}

/// Today's PLE vector path before the row kernel: one M=1 gather GEMV per vector.
fn gather_vectors(w: &weights::Weight, x: &MxArray) -> MxArray {
    use mlx_core::array::DType;
    let count = x.shape_at(1).unwrap();
    let width = x.shape_at(2).unwrap();
    w.gather_rows(
        &x.reshape(&[count, 1, width]).unwrap(),
        &MxArray::zeros(&[count], Some(DType::Uint32)).unwrap(),
        1,
        false,
    )
    .unwrap()
    .reshape(&[1, count, w.values.shape_at(0).unwrap()])
    .unwrap()
}

/// The PLE key (10240 x 2560) and value (2560 x 2560) Q8 shapes: the gather
/// GEMV per vector, the single-row projection per row and the row kernel
/// write the same bits for R = 1, 3 and 4.
#[test]
fn ple_projection_row_kernel_matches_gather_and_single_rows_bit_for_bit() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    for seed in 0..4u32 {
        let mut next = xorshift(0x9e37_79b9 ^ seed.wrapping_mul(0x0100_0193));
        for (n, k) in [(10240usize, 2560usize), (2560, 2560)] {
            let w = q8_bank(n, k, &mut next);
            for rows in [1i64, 3, 4] {
                let x = bf16_rows(rows, k as i64, 1. / 256., 2., &mut next);
                let dense = math::rows::dense_decode(&w, &x)
                    .unwrap()
                    .expect("the row kernel admits the PLE shape");
                let singles: Vec<MxArray> =
                    (0..rows).map(|j| w.linear(&row(&x, j)).unwrap()).collect();
                let what = format!("seed={seed} N={n} K={k} rows={rows}");
                assert_same_bits(&gather_vectors(&w, &x), &dense, &format!("gather {what}"));
                assert_same_bits(&stack_rows(&singles), &dense, &format!("single {what}"));
            }
        }
    }
}

/// A Q8_0 GGUF of `(name, rows, width)` tensors with random F16 scales and int8 codes.
fn write_q8_gguf(
    path: &std::path::Path,
    tensors: &[(&str, usize, usize)],
    next: &mut impl FnMut() -> u32,
) {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    gguf_string(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    gguf_string(&mut b, "qwen4exp");
    let mut offset = 0u64;
    for &(name, n, k) in tensors {
        gguf_string(&mut b, name);
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&(k as u64).to_le_bytes());
        b.extend_from_slice(&(n as u64).to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&offset.to_le_bytes());
        offset += (n * k / 32 * 34) as u64;
        assert!(offset.is_multiple_of(32));
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    for &(_, n, k) in tensors {
        for _ in 0..n * k / 32 {
            let scale = half::f16::from_f32((next() % 97 + 1) as f32 / 16384.);
            b.extend_from_slice(&scale.to_bits().to_le_bytes());
            for _ in 0..8 {
                b.extend_from_slice(&next().to_le_bytes());
            }
        }
    }
    std::fs::write(path, b).unwrap();
}

/// `linear_ple_window` through the real GGUF loader, from a resident bank
/// and from staged read chunks: every window of R > 1 vectors runs four rows
/// per row-kernel call (256 calls for 1024 rows, per weight chunk) and keeps
/// the bits of the gather GEMV per vector and of the single-row projection.
#[test]
fn ple_window_runs_four_rows_per_row_kernel_call_bit_for_bit() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let width = 2560usize;
    let names = [
        ("blk.1.ple_key.weight", 10240usize),
        ("blk.1.ple_value.weight", 2560usize),
    ];
    let chunk = (weights::MAX_READ_BYTES as usize / (width * 4)).clamp(1, 4096);
    for seed in 0..2u32 {
        let mut next = xorshift(0x5bd1_e995 ^ seed.wrapping_mul(0x0100_0193));
        let dir = Temp::new();
        let path = dir.0.join("ple.gguf");
        write_q8_gguf(
            &path,
            &[
                (names[0].0, names[0].1, width),
                (names[1].0, names[1].1, width),
            ],
            &mut next,
        );
        for banked in [true, false] {
            let mut store = weights::Store::open_fixture(&path, None).unwrap();
            if banked {
                store.prepare_fixture_hot().unwrap();
            }
            for (name, n) in names {
                assert_eq!(store.resident_bank(name).is_some(), banked, "{name}");
                let w = weights::Weight::concatenate_rows(
                    &(0..n)
                        .step_by(chunk)
                        .map(|s| store.read(name, s, (n - s).min(chunk)).unwrap())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let chunks = if banked { 1 } else { n.div_ceil(chunk) as u64 };
                let row_counts: &[i64] = if seed == 0 {
                    &[1, 3, 4, 5, 63, 64]
                } else {
                    &[1, 3, 4, 5]
                };
                for &rows in row_counts {
                    let x = bf16_rows(rows, width as i64, 1. / 256., 2., &mut next);
                    store.vector_windows.clear();
                    let window = store.linear_ple_window(name, &x).unwrap();
                    let calls = if rows == 1 {
                        0
                    } else {
                        chunks * (rows as u64).div_ceil(math::rows::MAX_ROWS as u64)
                    };
                    let what = format!("seed={seed} banked={banked} {name} rows={rows}");
                    assert_eq!(store.vector_windows, [(rows, calls)], "{what}");
                    assert_same_bits(&window, &gather_vectors(&w, &x), &format!("gather {what}"));
                    if rows <= 5 {
                        let singles: Vec<MxArray> =
                            (0..rows).map(|j| w.linear(&row(&x, j)).unwrap()).collect();
                        assert_same_bits(&window, &stack_rows(&singles), &format!("single {what}"));
                    }
                }
            }
        }
    }
}

fn mixer_sums(w: &weights::Weight, x: &MxArray, split: bool) -> MxArray {
    let (s, b) = (w.scales.as_ref().unwrap(), w.biases.as_ref().unwrap());
    MxArray::from_handle(
        unsafe {
            mlx_sys::mlx_qwen4_mixer_sums(
                x.as_raw_ptr(),
                w.values.as_raw_ptr(),
                s.as_raw_ptr(),
                b.as_raw_ptr(),
                split,
            )
        },
        "mixer sums",
    )
    .unwrap()
}

/// The split mixer kernel (eight simdgroups per output, every block's term
/// stored, added in block order) against the one-simdgroup chain: the raw
/// F32 sums before any BF16 rounding, and the BF16 SiLU outputs against
/// `silu(dense / 4)` over the shared dense kernel's chain.
#[test]
fn mixer_act_split_keeps_the_one_simdgroup_chain_bit_for_bit() {
    use mlx_core::array::DType;
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    for seed in 0..8u32 {
        let mut next = xorshift(0x2545_f491 ^ seed.wrapping_mul(0x9e37_79b9));
        let down = q8_bank(320, 10240, &mut next);
        for rows in 1..=4i64 {
            let x = bf16_rows(rows, 10240, 1. / 256., 2., &mut next);
            let what = format!("seed={seed} rows={rows}");
            let chain = mixer_sums(&down, &x, false);
            assert_eq!(chain.dtype().unwrap(), DType::Float32);
            assert_same_bits(
                &mixer_sums(&down, &x, true),
                &chain,
                &format!("F32 sums {what}"),
            );
            let dense = math::rows::dense_decode(&down, &x).unwrap().unwrap();
            assert_same_bits(
                &chain.astype(DType::BFloat16).unwrap(),
                &dense,
                &format!("chain vs dense kernel {what}"),
            );
            let act = math::rows::mixer_act(&down, &x).unwrap().unwrap();
            assert_eq!(act.dtype().unwrap(), DType::BFloat16);
            assert_same_bits(
                &act,
                &mlx_core::nn::Activations::silu(&dense.div_scalar(4.).unwrap()).unwrap(),
                &format!("BF16 activation {what}"),
            );
        }
    }
}

// ---- layer-major prefill groups ----------------------------------------------
// The fixture fails the tentative gate (hidden 32, BF16 experts), so these
// run the plain path; `real_model_group_matches_window_at_a_time_during_direct_fill`
// proves the tentative/direct group on the real checkpoint.

/// A paged GGUF fixture decoder whose admitted window is `width` tokens.
fn group_fixture_decoder(width: usize, seq: u32) -> decoder::Decoder {
    let path = fixture().join("bf16/paged/model.gguf");
    let store = weights::Store::open_fixture(&path, None).unwrap();
    let config = gguf::config(&store).unwrap();
    let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
    decoder.prefill_window_pin = Some(width);
    decoder.prefill_chunk_size = width;
    let mut adapter = paged::create_fixture(&config).unwrap();
    adapter.begin_request(seq).unwrap();
    adapter.allocate_suffix_blocks(53).unwrap();
    decoder.paged = Some(adapter);
    decoder
}

/// 53 tokens: three windows of 16 and a 5-token tail at width 16.
fn group_prompt() -> Vec<u32> {
    (0..53)
        .map(|i| ((i * 13 + i / 4) % 61 + 2) as u32)
        .collect()
}

#[test]
fn direct_fill_progress_enables_the_layer_major_group_gate() {
    let mut decoder = group_fixture_decoder(256, 1);
    decoder.weights.plan.direct = true;
    decoder.weights.set_direct_fill_pass_for_test(true);
    assert!(decoder.group_limit(0, 600).is_some());
    decoder.weights.set_direct_fill_pass_for_test(false);
    assert!(decoder.group_limit(0, 600).is_none());
    decoder.weights.set_direct_fill_pass_for_test(true);
    decoder.weights.plan.direct = false;
    assert!(decoder.group_limit(0, 600).is_none());
}

fn f32s(a: &MxArray) -> Vec<f32> {
    a.astype(mlx_core::array::DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

/// Every cache array and every pool K/V position of a decoder's frontier.
fn frontier_bytes(d: &decoder::Decoder) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = d.caches.iter().flat_map(|c| c.arrays().map(f32s)).collect();
    let adapter = d.paged.as_ref().unwrap();
    let positions: Vec<i32> = (0..d.history.len() as i32).collect();
    let full = (0..d.config.num_hidden_layers).filter(|&i| !d.config.linear(i));
    for (layer, _) in full.enumerate() {
        let (k, v) = paged::gather_selected(
            adapter,
            layer as u32,
            &positions,
            d.config.num_key_value_heads,
            d.config.head_dim,
        )
        .unwrap();
        out.push(f32s(&k));
        out.push(f32s(&v));
    }
    out
}

/// One group of three windows plus the tail pass gives the bytes of four
/// one-window passes: logits, every cache array, every pool K/V position,
/// every hidden view and the history.
/// MUTATION: the inner loop walks windows in reverse ->
/// window 2's GDN state comes from window 3's; "caches and pool K/V" fails.
/// MUTATION: `set_cursor` keeps the group base for every window
/// -> rope positions, PLE context and page base are wrong; "logits" fails.
#[test]
fn a_group_of_windows_matches_one_window_at_a_time_bit_for_bit() {
    let prompt = group_prompt();
    let mut grouped = group_fixture_decoder(16, 1);
    let mut windowed = group_fixture_decoder(16, 2);
    let (windows, tail) = grouped.group_windows(&prompt);
    assert_eq!(
        windows.iter().map(|w| w.len()).collect::<Vec<_>>(),
        [16, 16, 16]
    );
    assert_eq!(tail.len(), 5);
    let (logits, views) = grouped.prefill_group(&windows, tail, true, true).unwrap();
    let mut group_hidden: Vec<Vec<f32>> = views.iter().flatten().map(f32s).collect();
    group_hidden.extend(grouped.last_chunk_hidden.iter().map(f32s));
    let mut window_hidden = Vec::new();
    let mut expected = None;
    for (k, chunk) in windows
        .iter()
        .copied()
        .chain(std::iter::once(tail))
        .enumerate()
    {
        expected = Some(windowed.prefill_chunk(chunk, None, k == 3).unwrap());
        window_hidden.extend(windowed.last_chunk_hidden.iter().map(f32s));
    }
    assert_eq!(f32s(&logits), f32s(&expected.unwrap()), "logits");
    assert_eq!(group_hidden.len(), prompt.len());
    assert_eq!(group_hidden, window_hidden, "hidden views");
    assert_eq!(grouped.history, windowed.history);
    assert_eq!(
        frontier_bytes(&grouped),
        frontier_bytes(&windowed),
        "caches and pool K/V"
    );
    assert!(
        grouped.tentative_commits.is_empty(),
        "the fixture runs the plain path"
    );
    assert!(
        grouped
            .submit_log
            .borrow()
            .iter()
            .any(|e| e == "qwen4::group::end")
    );
}

/// The group asks the reader threads for every window's rows and the
/// tail's before layer 0: every row it imports was requested, and once the
/// readers are paused after sweep 0 nothing waits for a row.
/// MUTATION: `prefetch_group_rows` requests window
/// 1's rows only -> windows 2 and 3 import inline; "every row ... requested"
/// fails.
#[test]
fn a_group_requests_every_windows_rows_before_layer_0() {
    use std::sync::atomic::AtomicU64;
    let path = fixture().join("bf16/model.gguf");
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.row_readers = true;
    let config = gguf::config(&store).unwrap();
    let mut decoder = decoder::Decoder::new(config, store).unwrap();
    decoder.prefill_chunk_size = 16;
    let prompt = group_prompt();
    let stats = Arc::clone(&decoder.weights.lookup);
    let (prefetched, late, misses) = (stats.prefetched(), stats.late(), stats.misses());
    let late_after_sweep_0 = Arc::new(AtomicU64::new(u64::MAX));
    decoder.after_sweep = Some(Box::new({
        let stats = Arc::clone(&stats);
        let cell = Arc::clone(&late_after_sweep_0);
        move |d, layer| {
            if layer == 0 {
                d.weights.pause_rows();
                cell.store(stats.late(), Ordering::Release);
            }
        }
    }));
    let (windows, tail) = decoder.group_windows(&prompt);
    decoder.prefill_group(&windows, tail, true, false).unwrap();
    let imported = stats.misses() - misses;
    assert!(imported > 0, "the group imported rows");
    assert_eq!(
        (stats.prefetched() - prefetched) + (stats.late() - late),
        imported,
        "every row the group and its tail imported was requested up front"
    );
    assert_eq!(
        stats.late(),
        late_after_sweep_0.load(Ordering::Acquire),
        "after sweep 0 no row waited: every window's PLE rows and the tail's were ready"
    );
}

/// The group records its windows before any layer runs and never the
/// tail, which records itself; the cursor leaves `history` at the prefix
/// between sweeps.
#[test]
fn a_group_records_its_windows_up_front_and_the_tail_records_itself() {
    let prompt = group_prompt();
    let mut decoder = group_fixture_decoder(16, 1);
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    decoder.after_sweep = Some(Box::new({
        let seen = Arc::clone(&seen);
        move |d, layer| {
            seen.lock().unwrap().push((
                layer,
                d.paged.as_ref().unwrap().request_tokens().to_vec(),
                d.history.clone(),
            ));
        }
    }));
    let (windows, tail) = decoder.group_windows(&prompt);
    decoder.prefill_group(&windows, tail, true, false).unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4, "one hook call per sweep");
    for (layer, recorded, history) in seen.iter() {
        assert_eq!(
            recorded,
            &prompt[..48],
            "sweep {layer}: the three windows are recorded, the tail is not"
        );
        assert!(
            history.is_empty(),
            "sweep {layer}: the cursor rests at the prefix"
        );
    }
    assert_eq!(
        decoder.paged.as_ref().unwrap().request_tokens(),
        &prompt[..]
    );
    assert_eq!(decoder.history, prompt);
}

/// The whole-prompt step follows group mode: never on the plain
/// fixture store, and with group mode pinned on only for a suffix of more
/// than one window.
/// MUTATION: the `paged.rs` hook returns true -> "the
/// fixture has no direct fill" fails.
#[test]
fn the_whole_prompt_hook_follows_group_mode() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    inner.decoder.prefill_chunk_size = 16;
    assert!(
        !inner.scheduler_whole_prompt_prefill(53, 0),
        "the fixture has no direct fill"
    );
    inner.decoder.group_pin = Some(true);
    assert!(inner.scheduler_whole_prompt_prefill(53, 0));
    assert!(
        !inner.scheduler_whole_prompt_prefill(53, 40),
        "13 new tokens are one window"
    );
    assert!(
        !inner.scheduler_whole_prompt_prefill(20, 0),
        "16 + 4 is one window and a tail"
    );
    assert!(
        inner.scheduler_whole_prompt_prefill(32, 0),
        "two full windows"
    );
    inner.decoder.group_pin = Some(false);
    assert!(!inner.scheduler_whole_prompt_prefill(53, 0));
}

/// The pass log sees one sample per window (the group's time shared by
/// rows) and the tail pass its own, after the group.
/// MUTATION: `group_windows` keeps the short final
/// window in the group -> no tail pass; "the tail runs after the group" fails.
#[test]
fn a_group_records_one_pass_sample_per_window_and_the_tail() {
    let prompt = group_prompt();
    let mut decoder = group_fixture_decoder(16, 1);
    let (windows, tail) = decoder.group_windows(&prompt);
    decoder.prefill_group(&windows, tail, true, false).unwrap();
    let samples = decoder.pass_samples.clone();
    assert_eq!(
        samples.iter().map(|(rows, _)| *rows).collect::<Vec<_>>(),
        [16, 16, 16, 5]
    );
    assert_eq!(samples[0].1, samples[1].1);
    assert_eq!(samples[1].1, samples[2].1);
    assert!(samples[0].1 > std::time::Duration::ZERO);
    let log = decoder.submit_log.borrow();
    let group_end = log.iter().position(|e| e == "qwen4::group::end").unwrap();
    let tail_start = log
        .iter()
        .position(|e| e == "qwen4::tail::start")
        .expect("the tail runs after the group");
    assert!(group_end < tail_start);
    assert_eq!(log.iter().filter(|e| *e == "qwen4::group::end").count(), 1);
}

/// A cancel between two sweeps fails the group and resets the decoder:
/// no history, no caches, no tentative transaction, no group flag or touch.
#[test]
fn cancel_between_two_sweeps_resets_the_decoder() {
    let prompt = group_prompt();
    let mut decoder = group_fixture_decoder(16, 1);
    let flag = Arc::new(AtomicBool::new(false));
    decoder.cancelled = Some(Arc::clone(&flag));
    decoder.after_sweep = Some(Box::new(move |_, layer| {
        if layer == 2 {
            flag.store(true, Ordering::Release);
        }
    }));
    let (windows, tail) = decoder.group_windows(&prompt);
    let error = decoder
        .prefill_group(&windows, tail, true, false)
        .err()
        .expect("the cancel fails the group");
    assert!(error.reason.contains("cancelled"), "{}", error.reason);
    assert!(decoder.history.is_empty());
    assert!(decoder.caches.iter().all(|c| c.arrays().count() == 0));
    assert!(decoder.last_chunk_hidden.is_empty());
    assert!(!decoder.deferred_state_submission());
}

/// The `paged_prefill` dispatch. With group mode pinned on, the paged
/// lane runs the prompt's whole windows as a group and its tail as a pass of
/// its own, observing the MTP owner per window; the owner's draft cache,
/// waiting rows and frontier are those of the window-at-a-time lane (pinned
/// off), and so are the logits.
#[test]
fn observe_mtp_after_a_group_gives_the_same_draft_cache() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let prompt = group_prompt();
    let run = |pin: bool| {
        let mut inner = tiny_inner();
        inner.decoder.prefill_window_pin = Some(16);
        inner.decoder.prefill_chunk_size = 16;
        inner.decoder.group_pin = Some(pin);
        inner.activate_paged_seq(1).unwrap();
        assert!(inner.begin_mtp(1, 0).unwrap());
        let prefix = inner
            .prime_prefix_state(&prompt, false, 32, &[], 0)
            .unwrap();
        let logits = inner
            .paged_prefill(
                &prompt,
                &prefix,
                Stream::default(mlx_core::stream::DeviceType::Gpu),
            )
            .unwrap();
        let (cache, rows, frontier) = inner.mtp.draft_state(1).unwrap();
        let log = inner.decoder.submit_log.borrow().clone();
        (
            cache.iter().map(f32s).collect::<Vec<_>>(),
            rows.iter().map(|(h, t)| (f32s(h), *t)).collect::<Vec<_>>(),
            frontier,
            log,
            f32s(&logits),
        )
    };
    let grouped = run(true);
    let windowed = run(false);
    assert_eq!(
        grouped
            .3
            .iter()
            .filter(|e| *e == "qwen4::group::end")
            .count(),
        1
    );
    assert!(!windowed.3.iter().any(|e| e == "qwen4::group::end"));
    assert!(
        !grouped.0.is_empty(),
        "two windows flushed into the draft cache"
    );
    assert_eq!(grouped.0, windowed.0, "draft cache");
    assert_eq!(grouped.1, windowed.1, "waiting rows");
    assert_eq!(grouped.2, windowed.2, "frontier");
    assert_eq!(grouped.4, windowed.4, "logits");
}

/// A full-direct layer-major group and a window-at-a-time run produce the
/// same logits, cache arrays, pool K/V positions and hidden views. The fill
/// gate selects the group for the first run; the second uses plain windows.
#[test]
#[ignore = "real checkpoint: QWEN4_EXP_REAL_MODEL, QWEN4_EXP_REAL_INPUTS; --test-threads=1"]
fn real_model_group_matches_window_at_a_time_during_direct_fill() {
    let model = std::env::var("QWEN4_EXP_REAL_MODEL").expect("QWEN4_EXP_REAL_MODEL");
    let inputs = std::env::var("QWEN4_EXP_REAL_INPUTS").expect("QWEN4_EXP_REAL_INPUTS");
    let case = real_cases()
        .into_iter()
        .next()
        .unwrap_or_else(|| "6k".into());
    let prompt = real_prompt(Path::new(&inputs), &case);
    let store = weights::Store::open(Path::new(&model)).unwrap();
    let config = gguf::config(&store).unwrap();
    let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
    let adapter = mlx_core::models::qwen4_exp::paged::create_fixture(&config).unwrap();
    let pool_bytes = adapter.bytes_per_block().unwrap() * u64::from(adapter.block_capacity());
    decoder.paged = Some(adapter);
    go_live(&mut decoder, pool_bytes);
    assert!(
        decoder.weights.plan.direct,
        "the live host refused full direct banks"
    );
    let full = (0..config.num_hidden_layers)
        .filter(|&i| !config.linear(i))
        .count();
    let capture = |d: &decoder::Decoder, logits: &MxArray| -> Vec<Vec<f32>> {
        let mut out = vec![f32s(logits)];
        out.extend(d.caches.iter().flat_map(|c| c.arrays().map(f32s)));
        out.extend(d.last_chunk_hidden.iter().map(f32s));
        let adapter = d.paged.as_ref().unwrap();
        let positions: Vec<i32> = (0..d.history.len() as i32).collect();
        for layer in 0..full {
            let (k, v) = paged::gather_selected(
                adapter,
                layer as u32,
                &positions,
                config.num_key_value_heads,
                config.head_dim,
            )
            .unwrap();
            out.push(f32s(&k));
            out.push(f32s(&v));
        }
        out
    };
    let mut runs = Vec::new();
    for (run, seq) in ["group", "windows"].into_iter().zip(1u32..) {
        decoder.reset();
        {
            let adapter = decoder.paged.as_mut().unwrap();
            if seq > 1 {
                adapter.release_request().unwrap();
            }
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks(prompt.len() as u32).unwrap();
        }
        decoder.weights.begin_turn().unwrap();
        decoder
            .weights
            .set_direct_fill_pass_for_test(run == "group");
        let group = decoder
            .group_limit(decoder.history.len(), prompt.len())
            .is_some();
        assert_eq!(group, run == "group", "{run}: direct-fill group gate");
        decoder.tentative_commits.clear();
        let started = std::time::Instant::now();
        let logits = decoder.prefill_prompt(&prompt).unwrap();
        let elapsed = started.elapsed();
        let (windows, tail) = decoder.group_windows(&prompt);
        let commits = decoder.tentative_commits.clone();
        if group {
            assert_eq!(
                commits,
                vec![windows.len()],
                "{run}: one tentative commit over every window"
            );
        } else {
            assert_eq!(
                commits,
                vec![1; windows.len()],
                "{run}: one tentative commit per full window"
            );
        }
        eprintln!(
            "group vs windows {case} {run}: {} tokens = {} windows + {} tail in {elapsed:.2?}, commits {commits:?}",
            prompt.len(),
            windows.len(),
            tail.len(),
        );
        assert!(decoder.weights.plan.direct);
        runs.push(capture(&decoder, &logits));
    }
    assert_eq!(runs[0].len(), runs[1].len());
    for (i, (a, b)) in runs[0].iter().zip(&runs[1]).enumerate() {
        assert!(
            a == b,
            "group vs windows {case}: array {i} of {} differs",
            runs[0].len()
        );
    }
    eprintln!(
        "group vs windows {case}: {} arrays byte-equal between the group and the window-at-a-time run",
        runs[0].len()
    );
}

#[test]
fn exclusive_activation_failure_finishes_stream_progress() {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, SchedulerOwnerContext};
    let mut inner = tiny_inner();
    for seq in 1..=4 {
        inner.activate_exclusive_seq(seq).unwrap();
        inner
            .decoder
            .prefill_chunk(&[seq + 2], None, false)
            .unwrap();
        inner.open_turns.insert(seq);
    }
    let mut sequences = std::collections::HashMap::new();
    let mut states = std::collections::HashMap::new();
    let mut next = 5;
    let progress = Arc::new(mlx_core::engine::progress::TurnProgress::new());
    let (stream_tx, mut stream_rx) =
        mlx_core::model_thread::stream_channel_with_progress(16, Arc::clone(&progress));
    let message: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({"role":"user","content":"a"})).unwrap();
    inner.execute_chat_barrier(
        ChatCmd::StreamSessionStart {
            messages: vec![message],
            config: mlx_core::engine::types::ChatConfig {
                cache_owner_id: Some("over-capacity".into()),
                ..Default::default()
            },
            cancelled: Arc::new(AtomicBool::new(false)),
            stream_tx,
        },
        SchedulerOwnerContext {
            owner_sequences: &mut sequences,
            owner_states: &mut states,
            next_seq_id: &mut next,
        },
    );
    let reason = stream_rx.try_recv().unwrap().err().unwrap().reason;
    assert!(reason.contains("capacity reached"), "{reason}");
    assert_eq!(progress.snapshot().phase, "done");
}

/// A scheduled Flash Next turn's output budget is the rest of its window: a
/// 48-token prompt asking 100 of a 64-token window gets 16. Mutation: drop
/// the `scheduler_output_budget_is_rest_of_window` override in `paged.rs` →
/// red (17).
#[test]
fn qwen4_exp_clamp_is_rest_of_window() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::engine::scheduler::clamp_scheduled_output_tokens;
    let inner = tiny_inner();
    let rest_of_window = inner.scheduler_output_budget_is_rest_of_window();
    assert_eq!(
        clamp_scheduled_output_tokens(48, 100, 64, rest_of_window),
        Ok(16)
    );
    assert!(
        clamp_scheduled_output_tokens(64, 1, 64, rest_of_window).is_err(),
        "a prompt that fills the window leaves no output"
    );
}

/// Flash Next books its pages as a turn writes them, from the pool's
/// runway. Mutation: drop the `scheduler_books_on_demand` override in
/// `paged.rs` → red (the whole turn is booked at admission).
#[test]
fn qwen4_exp_books_on_demand() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    assert!(tiny_inner().scheduler_books_on_demand());
}

/// A planned load: the fixture's engine plan on an 8 GiB working set.
fn tiny_planned_inner() -> Inner {
    let mut inner = tiny_inner();
    let live = mlx_core::engine::memory_plan::LiveMemory {
        working_set_bytes: 8 << 30,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    inner.memory_plan = load_plan::plan_engine(
        "Qwen4Exp",
        &inner.decoder.config,
        live,
        0,
        None,
        false,
        false,
        load_plan::DraftPrice::default(),
        0,
    )
    .unwrap();
    inner
}

/// Every scheduled turn (AR or MTP) clamps on the plan's one window, the
/// published one: on the Flash Next int8 plan with MTP weights, 65,536.
/// Mutation O2: the speculative arm takes the draft state from the pool
/// bytes again → red (below 65,536).
#[test]
fn qwen4_exp_turn_window_is_the_plan_window() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    let mut inner = tiny_inner();
    let c = crate::load_plan::tests::int8_config();
    let (_, plan) = crate::load_plan::tests::load_with(&c, true, 30_150_672_384);
    let pool = plan.pool.unwrap();
    let limits = Qwen4ExpContextLimits::from_plan(&c, &plan, c.served_context_tokens()).unwrap();
    inner.decoder.config = c.into();
    inner.memory_plan = plan;
    inner.max_context = None;
    inner.has_mtp = true;
    assert_eq!(pool.lane.window.maximum(), 65_536);
    assert_eq!(
        inner.planned_turn_window(false),
        Some(pool.lane.window.maximum())
    );
    assert_eq!(
        inner.planned_turn_window(true),
        inner.planned_turn_window(false)
    );
    assert_eq!(
        inner.planned_turn_window(true),
        Some(limits.effective_window_tokens)
    );
}

/// The model's wired lease is the store's budget and the plan's dynamic
/// budget; the pool's pages are inside the dynamic budget. Mutation: add the
/// pool's bytes and the 4 GiB working allowance → red.
#[test]
fn qwen4_exp_wired_bytes_follow_the_plan() {
    let inner = tiny_planned_inner();
    assert_eq!(
        inner.wired_bytes(),
        (inner.decoder.weights.cache_budget() + inner.memory_plan.dynamic_budget_bytes) as usize
    );
}

/// A prompt longer than the memory plan's window is refused before any
/// forward, naming the window; a prompt of the window prefills. Mutation:
/// check the prompt against the trained window in `Inner::prefill` → red
/// (the decoder refuses it later, without naming the window).
#[test]
fn prompt_over_the_plan_window_is_refused() {
    use mlx_core::engine::backend::ChatBackend;
    let mut inner = tiny_inner();
    inner.decoder.paged = None;
    inner.decoder.context_window = 16;
    assert!(inner.decoder.config.max_position_embeddings > 17);
    let stream = Stream::default(mlx_core::stream::DeviceType::Gpu);
    let over: Vec<u32> = (0..17).map(|i| i % 3).collect();
    let Err(error) = inner.prefill(&over, stream) else {
        panic!("a prompt over the window prefilled");
    };
    assert!(error.reason.contains("16-token window"), "{error}");
    assert!(inner.decoder.history.is_empty());
    let stream = Stream::default(mlx_core::stream::DeviceType::Gpu);
    inner.prefill(&over[..16], stream).unwrap();
    assert_eq!(inner.decoder.history.len(), 16);
}

/// An SSD read beside a 262K turn's transient (5,746,196,480 B) passes
/// under the memory plan's ceiling less the KV pools, where the weight
/// budget plus 4 GiB refused it. Mutation: `Store::active_limit` gives the
/// weight budget plus 4 GiB → red (limit 25,769,803,776).
#[test]
fn active_budget_follows_the_plan_ceiling() {
    let mut store = weights::Store::open_fixture(&fixture().join("bf16/paged"), None).unwrap();
    store.set_cache_limit(20 << 30);
    assert_eq!(store.active_limit(0), None);
    let ceiling = 115_749_368_627 - (768 << 20);
    store.set_active_ceiling(ceiling);
    let pools = 10u64 << 30;
    let limit = store.active_limit(pools).unwrap();
    assert_eq!(limit, ceiling - pools);
    let active = (20u64 << 30) + 5_746_196_480 + (3 << 30);
    memory::check_active_memory_budget(limit, || active as f64, || {}, |_| {}).unwrap();
}

/// Both qwen4 page gathers read the Flash Next page (K and V token-major,
/// Splash `splash_kv_key_element`) as the rows the store took: an int8 page
/// as the BF16 rows of the flat quantize-then-dequantize, a bf16 page as
/// the rows themselves, bit for bit: every row, a sparse pick, and a window
/// that mixes pool rows with fresh ones; also before the write that stored
/// them is evaluated (the scale planes ride the write). The dense gather
/// refuses a token-major page. Mutations: V1, the gathers read V
/// dimension-major → red; K1, the store writes the vLLM page → red.
#[cfg(target_os = "macos")]
#[test]
fn token_major_page_gathers_read_the_stored_rows() {
    use crate::paged_int8::{adapter_with_layout, bits, heads_major, shaped_rows};
    use mlx_core::array::DType;
    use mlx_core::array::kv_int8::Int8KvRows;
    use mlx_paged_attn::metal::MetalDtype;
    const H: usize = 2;
    const D: usize = 256;
    const N: usize = 101;
    let config = mlx_paged_attn::PagedAttentionConfig {
        block_size: 32,
        gpu_memory_mb: 256,
        head_size: D as u32,
        num_kv_heads: H as u32,
        num_layers: 2,
        max_seq_len: Some(1024),
        max_batch_size: Some(4),
    };
    let layout = mlx_paged_attn::PageLayout {
        values_token_major: true,
        index_rows: 8,
        index_dimension: 128,
        ..mlx_paged_attn::PageLayout::default()
    };
    for dtype in [MetalDtype::Int8, MetalDtype::BFloat16] {
        let Some((mut adapter, _)) = adapter_with_layout(config.clone(), 6, 6, dtype, layout)
        else {
            return;
        };
        adapter.begin_request(1).unwrap();
        let same = |what: &str, got: &MxArray, want: &MxArray| {
            assert_eq!(
                got.shape().unwrap().as_ref(),
                want.shape().unwrap().as_ref(),
                "{dtype:?} {what} shape"
            );
            let (got, want) = (bits(got), bits(want));
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "{dtype:?} {what}: {differing} bf16 values differ"
            );
        };
        let mut written: Vec<(Vec<MxArray>, Vec<MxArray>)> = vec![(vec![], vec![]); 2];
        let mut base = 0usize;
        for (chunk, n) in [19usize, 82].into_iter().enumerate() {
            adapter.record_tokens(&vec![3; n]).unwrap();
            for layer in 0..2u32 {
                let gain = Some(if layer == 0 { 1.0 } else { 4.0 });
                let seed = 10 * layer + chunk as u32;
                let (k, _) = shaped_rows(n, H, D, 20 + seed, gain);
                let (v, _) = shaped_rows(n, H, D, 40 + seed, gain);
                paged::write_rows(&mut adapter, layer, &k, &v, base as u32, base as u32).unwrap();
                written[layer as usize].0.push(k);
                written[layer as usize].1.push(v);
            }
            if chunk == 0 {
                adapter.eval_pending_pool_writes().unwrap();
            }
            base += n;
        }
        let flat: Vec<(MxArray, MxArray)> = written
            .iter()
            .map(|(k, v)| {
                let k = MxArray::concatenate_many(k.iter().collect(), Some(0)).unwrap();
                let v = MxArray::concatenate_many(v.iter().collect(), Some(0)).unwrap();
                let (k, v) = (heads_major(&k, N, H, D), heads_major(&v, N, H, D));
                if dtype == MetalDtype::Int8 {
                    Int8KvRows::quantize(&k, &v).unwrap().dequantize().unwrap()
                } else {
                    (
                        k.astype(DType::BFloat16).unwrap(),
                        v.astype(DType::BFloat16).unwrap(),
                    )
                }
            })
            .collect();
        let all: Vec<i32> = (0..N as i32).collect();
        for layer in 0..2u32 {
            let (k, v) = paged::gather_selected(&adapter, layer, &all, H, D).unwrap();
            let (fk, fv) = &flat[layer as usize];
            same(&format!("layer {layer} unevaluated K"), &k, fk);
            same(&format!("layer {layer} unevaluated V"), &v, fv);
        }
        adapter.eval_pending_pool_writes().unwrap();
        for layer in 0..2u32 {
            let (fk, fv) = &flat[layer as usize];
            let (k, v) = paged::gather_selected(&adapter, layer, &all, H, D).unwrap();
            assert_eq!(k.dtype().unwrap(), DType::BFloat16);
            same(&format!("layer {layer} K"), &k, fk);
            same(&format!("layer {layer} V"), &v, fv);
            assert!(adapter.gather_kv_for_prefill_sdpa(layer, N as u32).is_err());
            let mut picks: Vec<i32> = (0..N as i32).step_by(7).collect();
            picks.push(N as i32 - 1);
            let index = MxArray::from_int32(&picks, &[picks.len() as i64]).unwrap();
            let (k, v) = paged::gather_selected(&adapter, layer, &picks, H, D).unwrap();
            same(
                &format!("layer {layer} picked K"),
                &k,
                &fk.take(&index, 2).unwrap(),
            );
            same(
                &format!("layer {layer} picked V"),
                &v,
                &fv.take(&index, 2).unwrap(),
            );

            const FRESH: usize = 5;
            let (rk, _) = shaped_rows(FRESH, H, D, 60 + layer, None);
            let (rv, _) = shaped_rows(FRESH, H, D, 70 + layer, None);
            let (rk, rv) = (heads_major(&rk, FRESH, H, D), heads_major(&rv, FRESH, H, D));
            let offsets = [FRESH as i32 - 1, 0, 2];
            let mut ids = picks.clone();
            ids.extend(offsets.iter().map(|&o| N as i32 + o));
            ids.extend([-1, (N + FRESH) as i32]);
            let tokens = MxArray::from_int32(&ids, &[ids.len() as i64]).unwrap();
            let (k, v) = paged::gather_window(&adapter, layer, &tokens, &rk, &rv, N).unwrap();
            let p = picks.len() as i64;
            let fresh = MxArray::from_int32(&offsets, &[offsets.len() as i64]).unwrap();
            let zeros =
                MxArray::zeros(&[1, H as i64, 2, D as i64], Some(rk.dtype().unwrap())).unwrap();
            for (side, got, pool, rows) in [("K", &k, fk, &rk), ("V", &v, fv, &rv)] {
                let want = MxArray::concatenate_many(
                    vec![
                        &pool
                            .take(&index, 2)
                            .unwrap()
                            .astype(rows.dtype().unwrap())
                            .unwrap(),
                        &rows.take(&fresh, 2).unwrap(),
                        &zeros,
                    ],
                    Some(2),
                )
                .unwrap();
                same(
                    &format!("layer {layer} window {side} (pool rows 0..{p})"),
                    got,
                    &want,
                );
            }
        }
    }
}

fn tag_tokenizer(overrides: &[(&str, i32)]) -> Qwen3Tokenizer {
    let metadata = mlx_core::utils::gguf_test_fixtures::qwen_tag_tokenizer_metadata(overrides);
    let json = mlx_core::utils::gguf::embedded_gpt2_tokenizer_json(&metadata)
        .unwrap()
        .unwrap();
    let tokenizer = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    Qwen3Tokenizer::from_tokenizer(tokenizer, None).unwrap()
}

/// The load refuses a tokenizer whose reasoning or tool-call tag a
/// skip-special decode drops, or that splits a tag or the turn end.
#[test]
fn load_refuses_tokenizers_that_lose_the_tags() {
    check_tokenizer_tags(&tag_tokenizer(&[])).unwrap();
    for (tag, kind) in [
        ("<tool_call>", 3),
        ("</think>", 3),
        ("</tool_call>", 5),
        ("<think>", 3),
    ] {
        let error = check_tokenizer_tags(&tag_tokenizer(&[(tag, kind)])).unwrap_err();
        assert!(
            error.reason.contains(&format!("{tag:?}")),
            "{tag} type {kind}: {}",
            error.reason
        );
    }
    let error = check_tokenizer_tags(&tag_tokenizer(&[("<|im_end|>", 5)])).unwrap_err();
    assert!(error.reason.contains("<|im_end|>"), "{}", error.reason);
}

#[test]
fn cuda_phase0_memory_planning_and_direct_residency_on_102gib_host() {
    use mlx_core::engine::memory_plan::{LiveMemory, Margin, StreamedPart};
    use mlx_core::models::qwen4_exp::load_plan::{
        DraftPrice, LoadInventory, host_margin, plan_engine_with_margin, plan_store_with_margin,
        resolve_kv_format, row_cache_share,
    };
    use mlx_core::transformer::KvFormat;

    let mut c = memory::flash_next_config();

    if mlx_core::accelerator::host_has_cuda() {
        let live = memory::live_memory().expect("CUDA live_memory must succeed");
        assert!(live.working_set_bytes > 0, "working_set_bytes must be > 0");
        let host = memory::host_memory().expect("host_memory must succeed on Windows CUDA");
        assert!(host.physical > 0);
        assert!(host.available() > 0 && host.available() <= host.physical);
        assert_eq!(
            mlx_core::utils::host::physical_memory().unwrap(),
            host.physical
        );
        if mlx_core::accelerator::caps().is_unified_memory {
            assert_eq!(host_margin(), Margin::Ledger);
        }
    }

    if !mlx_core::accelerator::host_has_metal() {
        assert_eq!(
            resolve_kv_format("Qwen4Exp", None, &c).unwrap(),
            KvFormat::Bf16
        );
        assert!(resolve_kv_format("Qwen4Exp", Some("int8"), &c).is_err());
    }

    // Simulated RTX Spark N1X: 102.03 GiB unified CUDA working set with
    // Flash-Next 78.03 GiB routed experts (48 layers x 512 experts) + 4.74 GiB fixed.
    const MIB: u64 = 1 << 20;
    const N1X_WORKING_SET: u64 = 109_553_909_760;
    const FLASH_NEXT_ROUTED_78G: u64 = 83_784_073_216;
    const FLASH_NEXT_FIXED_4_74G: u64 = 5_089_536_000;

    c.kv_format = KvFormat::Bf16;
    let inventory = LoadInventory {
        store_fixed_bytes: FLASH_NEXT_FIXED_4_74G,
        vision_bytes: 0,
        experts: StreamedPart {
            all: FLASH_NEXT_ROUTED_78G,
            minimum: 10 * (FLASH_NEXT_ROUTED_78G + FLASH_NEXT_ROUTED_78G / 48) / 512,
        },
        rows: row_cache_share(&c, 6 * 64 * MIB),
    };
    let live = LiveMemory {
        working_set_bytes: N1X_WORKING_SET,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let decision = plan_store_with_margin(
        "Qwen4Exp",
        &c,
        &inventory,
        live,
        None,
        None,
        false,
        false,
        DraftPrice::default(),
        Margin::Ledger,
    )
    .expect("102 GiB N1X must admit Flash-Next store plan");
    assert!(
        decision.store.whole,
        "102 GiB N1X must admit whole direct store (got cap={} vs all={})",
        decision.store.expert_cap_bytes, FLASH_NEXT_ROUTED_78G
    );
    assert_eq!(
        decision.store.expert_cap_bytes, FLASH_NEXT_ROUTED_78G,
        "102 GiB N1X must admit 100% direct expert residency (got {} vs {})",
        decision.store.expert_cap_bytes, FLASH_NEXT_ROUTED_78G
    );
    let held_back = decision.store.expert_cap_bytes + decision.store.row_cache_bytes;
    let plan = plan_engine_with_margin(
        "Qwen4Exp",
        &c,
        LiveMemory {
            active_bytes: FLASH_NEXT_FIXED_4_74G,
            ..live
        },
        held_back,
        None,
        false,
        false,
        DraftPrice::default(),
        decision.states,
        Margin::Ledger,
    )
    .expect("102 GiB N1X must admit engine plan with BF16 KV");
    assert!(plan.pool.unwrap().lane.window.maximum() >= 16_384);

    // Real direct GGUF residency check using the Q5_1 routed-expert fixture.
    if mlx_core::accelerator::host_has_cuda() || mlx_core::accelerator::host_has_metal() {
        let _host = memory::scoped_fixture_host();
        let dir = Temp::new();
        let gguf = dir.0.join("model.gguf");
        let config = write_direct_gguf_fixture(&gguf);
        let store = weights::Store::open_fixture(&gguf, None).unwrap();
        let mut decoder = decoder::Decoder::new(config, store).unwrap();
        go_live(&mut decoder, 0);
        assert!(
            decoder.weights.plan.direct,
            "direct residency must be active on GPU host"
        );
    }
}

#[test]
fn cuda_phase0_flat_kv_end_to_end_prefill_decode_sparse_qsa_and_rollback() {
    let _host = memory::scoped_fixture_host();
    let dir = Temp::new();
    let gguf = dir.0.join("model.gguf");
    let mut config = write_direct_gguf_fixture(&gguf);
    // Lower indexer_budget so a 20-token prompt crosses both dense (<=8) and
    // sparse (>8) QSA paths through `attention_window` -> `qsa_attention_flat`.
    config.indexer_budget = 8;
    config.indexer_compress_ratio = 4;

    let make_decoder = |direct: bool| {
        let store = weights::Store::open_fixture(&gguf, None).unwrap();
        let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
        assert!(decoder.paged.is_none(), "flat-KV path must have paged=None");
        if direct {
            go_live(&mut decoder, 0);
        } else {
            decoder.weights.prepare_fixture_hot().unwrap();
        }
        decoder
    };

    let mut fast = make_decoder(true);
    let mut reference = make_decoder(false);
    if mlx_core::accelerator::host_has_cuda() || mlx_core::accelerator::host_has_metal() {
        assert!(fast.weights.plan.direct);
    }

    let prompt: Vec<u32> = (0..20)
        .map(|i| (i * 5 + 3) % config.vocab_size as u32)
        .collect();

    // Windowed flat-KV prefill (dense + sparse QSA + GDN + mHC + direct MoE + PLE).
    let fast_prefill = fast.prefill_chunk(&prompt, None, true).unwrap();
    let mut ref_prefill = None;
    for &tok in &prompt {
        ref_prefill = Some(reference.step(tok).unwrap());
    }
    let ref_prefill = ref_prefill.unwrap();
    let fp = fast_prefill.to_float32().unwrap();
    let rp = ref_prefill.to_float32().unwrap();
    assert_eq!(fp.len(), config.vocab_size);
    assert!(
        fp.iter().all(|v| v.is_finite()),
        "prefill logits must be finite"
    );
    let prefill_diff = fp
        .iter()
        .zip(rp.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        prefill_diff < 5e-2,
        "flat-KV prefill (dense+sparse QSA) diverged from token-by-token ref: max diff {prefill_diff}"
    );
    assert_eq!(argmax(&fast_prefill), argmax(&ref_prefill));

    // Multi-step flat-KV decode (exercises preallocated growable K/V + index_keys + sparse QSA).
    let mut next_tok = argmax(&fast_prefill);
    for step_idx in 0..4 {
        let f_logits = fast.step(next_tok).unwrap();
        let r_logits = reference.step(next_tok).unwrap();
        let fl = f_logits.to_float32().unwrap();
        let rl = r_logits.to_float32().unwrap();
        assert!(fl.iter().all(|v| v.is_finite()));
        let diff = fl
            .iter()
            .zip(rl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            diff < 5e-2,
            "decode step {step_idx} diverged from token-by-token ref: max diff {diff}"
        );
        assert_eq!(
            argmax(&f_logits),
            argmax(&r_logits),
            "decode step {step_idx} argmax mismatch"
        );
        next_tok = argmax(&f_logits);
    }

    // Speculative verify_chunk + flat-KV rollback via restore_state.
    let saved_len = fast.history.len();
    let snap = fast.snapshot();
    let spec_tokens = [
        next_tok,
        (next_tok + 1) % config.vocab_size as u32,
        (next_tok + 2) % config.vocab_size as u32,
        (next_tok + 3) % config.vocab_size as u32,
    ];
    let (verify_logits, verify_states) = fast.verify_chunk(&spec_tokens).unwrap();
    assert_eq!(verify_states.len(), spec_tokens.len());
    assert!(
        verify_logits
            .to_float32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    assert_eq!(fast.history.len(), saved_len + spec_tokens.len());

    fast.restore_state(snap);
    assert_eq!(fast.history.len(), saved_len);
    let mut checked_full_attn = 0usize;
    for cache in &fast.caches {
        let rows = cache.flat_kv_len().unwrap();
        if rows > 0 {
            assert_eq!(
                rows, saved_len,
                "flat KV rows must roll back on restore_state"
            );
            checked_full_attn += 1;
        }
    }
    assert!(
        checked_full_attn > 0,
        "at least one full-attention layer must hold flat KV"
    );

    // Continuing after rollback must match the untouched reference decoder.
    let after_fast = fast.step(next_tok).unwrap();
    let after_ref = reference.step(next_tok).unwrap();
    let diff = after_fast
        .to_float32()
        .unwrap()
        .iter()
        .zip(after_ref.to_float32().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        diff < 5e-2,
        "post-rollback decode diverged from reference: max diff {diff}"
    );
    assert_eq!(argmax(&after_fast), argmax(&after_ref));
}

fn build_cuda_full_geometry_fixture() -> (Temp, std::path::PathBuf) {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    // Deterministic xorshift64 helper producing small well-conditioned values.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32(&mut self, scale: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
    }
    let mut rng = Rng(0x2026_022B_CAFE_BABEu64);

    let f32_bytes = |rng: &mut Rng, n: usize, scale: f32, bias: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&(bias + rng.f32(scale)).to_le_bytes());
        }
        out
    };
    let bf16_bytes = |rng: &mut Rng, n: usize, scale: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&half::bf16::from_f32(rng.f32(scale)).to_bits().to_le_bytes());
        }
        out
    };
    let q8_0_bytes = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 34);
        for _ in 0..blocks {
            let d = half::f16::from_f32((rng.f32(0.5).abs() + 0.1) * scale);
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            for _ in 0..32 {
                let q = ((rng.next_u64() % 21) as i8) - 10;
                out.push(q as u8);
            }
        }
        out
    };
    let q5_1_bytes = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 24);
        for _ in 0..blocks {
            let d = half::f16::from_f32((rng.f32(0.5).abs() + 0.1) * scale);
            let m = half::f16::from_f32(-16.0 * d.to_f32());
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            out.extend_from_slice(&m.to_bits().to_le_bytes());
            out.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
            for _ in 0..16 {
                out.push(rng.next_u64() as u8);
            }
        }
        out
    };
    let q4_k_bytes = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let blocks = rows * (cols / 256);
        let mut out = Vec::with_capacity(blocks * 144);
        for _ in 0..blocks {
            let d_val = (rng.f32(0.5).abs() + 0.1) * scale;
            let d = half::f16::from_f32(d_val);
            let dmin = half::f16::from_f32(7.5 * d_val);
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            out.extend_from_slice(&dmin.to_bits().to_le_bytes());
            for _ in 0..12 {
                out.push((rng.next_u64() & 0x3F) as u8);
            }
            for _ in 0..128 {
                out.push(rng.next_u64() as u8);
            }
        }
        out
    };
    let q5_k_bytes = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let blocks = rows * (cols / 256);
        let mut out = Vec::with_capacity(blocks * 176);
        for _ in 0..blocks {
            let d_val = (rng.f32(0.5).abs() + 0.1) * scale;
            let d = half::f16::from_f32(d_val);
            let dmin = half::f16::from_f32(15.5 * d_val);
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            out.extend_from_slice(&dmin.to_bits().to_le_bytes());
            for _ in 0..12 {
                out.push((rng.next_u64() & 0x3F) as u8);
            }
            for _ in 0..32 {
                out.push(rng.next_u64() as u8);
            }
            for _ in 0..128 {
                out.push(rng.next_u64() as u8);
            }
        }
        out
    };

    const H: usize = 2560;
    const HC: usize = 4;
    const W: usize = H * HC; // 10240
    const RANK: usize = 320;
    const D_FF: usize = 640;
    const EXPERTS: usize = 16;
    const TOP_K: usize = 10;
    const VOCAB: usize = 64;
    const PLE_HEAD_DIM: usize = 32;
    const PLE_DIM: usize = PLE_HEAD_DIM * 2; // ngram=3, heads_per_ngram=1 -> 2 heads

    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    // Embeddings + output head + final mixer
    let mut tok_embd = Vec::with_capacity(VOCAB * H * 2);
    for v_idx in 0..VOCAB {
        for col in 0..H {
            let mut val = rng.f32(0.2);
            if col < 32 {
                val += 0.15 + 0.01 * ((v_idx % 4) as f32);
            }
            tok_embd.extend_from_slice(&half::bf16::from_f32(val).to_bits().to_le_bytes());
        }
    }
    tensors.push((
        "token_embd.weight".into(),
        vec![H as u64, VOCAB as u64],
        GgufTensorType::BF16,
        tok_embd,
    ));
    tensors.push((
        "output.weight".into(),
        vec![H as u64, VOCAB as u64],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, VOCAB * H, 0.05),
    ));
    tensors.push((
        "per_layer_token_embd.weight".into(),
        vec![PLE_HEAD_DIM as u64, 32],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, 32 * PLE_HEAD_DIM, 0.2),
    ));
    tensors.push((
        "output_hc_norm.weight".into(),
        vec![W as u64],
        GgufTensorType::F32,
        f32_bytes(&mut rng, W, 0.05, 1.0),
    ));
    tensors.push((
        "output_hc_down.weight".into(),
        vec![W as u64, RANK as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, RANK, W, 0.001),
    ));
    tensors.push((
        "output_hc_up.weight".into(),
        vec![RANK as u64, W as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, W, RANK, 0.002),
    ));

    // Layer 0: PLE + GDN-Sigmoid + MoE (Q4_K gate/up + Q5_1 down + Q8_0 shared)
    tensors.push((
        "blk.0.ple_key.weight".into(),
        vec![PLE_DIM as u64, W as u64],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, W * PLE_DIM, 0.05),
    ));
    tensors.push((
        "blk.0.ple_value.weight".into(),
        vec![PLE_DIM as u64, H as u64],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, H * PLE_DIM, 0.05),
    ));
    for name in [
        "blk.0.ple_norm_key.weight",
        "blk.0.ple_norm_query.weight",
        "blk.0.ple_norm_conv.weight",
    ] {
        tensors.push((
            name.into(),
            vec![W as u64],
            GgufTensorType::F32,
            f32_bytes(&mut rng, W, 0.05, 1.0),
        ));
    }
    tensors.push((
        "blk.0.ple_conv1d.weight".into(),
        vec![4, W as u64],
        GgufTensorType::F32,
        f32_bytes(&mut rng, W * 4, 0.05, 0.0),
    ));
    tensors.push((
        "blk.0.attn_qkv.weight".into(),
        vec![H as u64, W as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, W, H, 0.002),
    ));
    tensors.push((
        "blk.0.attn_gate.weight".into(),
        vec![H as u64, 6144],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, 6144, H, 0.002),
    ));
    tensors.push((
        "blk.0.ssm_alpha.weight".into(),
        vec![H as u64, 48],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, 48 * H, 0.02),
    ));
    tensors.push((
        "blk.0.ssm_beta.weight".into(),
        vec![H as u64, 48],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, 48 * H, 0.02),
    ));
    tensors.push((
        "blk.0.ssm_out.weight".into(),
        vec![6144, H as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, H, 6144, 0.001),
    ));
    tensors.push((
        "blk.0.ssm_conv1d.weight".into(),
        vec![4, W as u64],
        GgufTensorType::F32,
        f32_bytes(&mut rng, W * 4, 0.05, 0.0),
    ));
    tensors.push((
        "blk.0.ssm_a".into(),
        vec![48],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 48, 0.2, -0.5),
    ));
    tensors.push((
        "blk.0.ssm_dt.bias".into(),
        vec![48],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 48, 0.2, -0.2),
    ));
    tensors.push((
        "blk.0.ssm_norm.weight".into(),
        vec![128],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 128, 0.05, 1.0),
    ));

    // Layer 1: FullAttn (24/2/256 + QSA 4/128) + MoE (Q5_K gate/up + Q8_0 down + Q8_0 shared)
    tensors.push((
        "blk.1.attn_q.weight".into(),
        vec![H as u64, 12288],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, 12288, H, 0.002),
    ));
    tensors.push((
        "blk.1.attn_k.weight".into(),
        vec![H as u64, 512],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, 512, H, 0.002),
    ));
    tensors.push((
        "blk.1.attn_v.weight".into(),
        vec![H as u64, 512],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, 512, H, 0.002),
    ));
    tensors.push((
        "blk.1.attn_output.weight".into(),
        vec![6144, H as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, H, 6144, 0.001),
    ));
    tensors.push((
        "blk.1.attn_q_norm.weight".into(),
        vec![256],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 256, 0.05, 1.0),
    ));
    tensors.push((
        "blk.1.attn_k_norm.weight".into(),
        vec![256],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 256, 0.05, 1.0),
    ));
    tensors.push((
        "blk.1.indexer.q_proj.weight".into(),
        vec![H as u64, 512],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, 512 * H, 0.02),
    ));
    tensors.push((
        "blk.1.indexer.k_proj.weight".into(),
        vec![H as u64, 128],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, 128 * H, 0.02),
    ));
    tensors.push((
        "blk.1.indexer.q_norm.weight".into(),
        vec![128],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 128, 0.05, 1.0),
    ));
    tensors.push((
        "blk.1.indexer.k_norm.weight".into(),
        vec![128],
        GgufTensorType::F32,
        f32_bytes(&mut rng, 128, 0.05, 1.0),
    ));

    // Per-layer mHC mixers + MoE banks (Layer 0: Q4_K+Q5_1, Layer 1: Q5_K+Q8_0)
    for layer in 0..2usize {
        for kind in ["hc_attn", "hc_ffn"] {
            tensors.push((
                format!("blk.{layer}.{kind}_norm.weight"),
                vec![W as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, W, 0.05, 1.0),
            ));
            tensors.push((
                format!("blk.{layer}.{kind}_down.weight"),
                vec![W as u64, RANK as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, RANK, W, 0.001),
            ));
            tensors.push((
                format!("blk.{layer}.{kind}_up.weight"),
                vec![RANK as u64, W as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, W, RANK, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.{kind}_inject.weight"),
                vec![W as u64, HC as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, HC * W, 0.01, 0.0),
            ));
        }
        // Realistic router weights (scale 0.02) with clear top-10 separation so 1-ULP BF16
        // input differences don't trigger discontinuous top-10 tie-flips on random weights.
        let mut router = Vec::with_capacity(EXPERTS * H * 2);
        for e in 0..EXPERTS {
            for col in 0..H {
                let mut v = rng.f32(0.02);
                if col < 32 {
                    v += if (e + layer * 3) % EXPERTS < TOP_K {
                        0.08
                    } else {
                        -0.08
                    };
                }
                router.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        tensors.push((
            format!("blk.{layer}.ffn_gate_inp.weight"),
            vec![H as u64, EXPERTS as u64],
            GgufTensorType::BF16,
            router,
        ));
        if layer == 0 {
            tensors.push((
                "blk.0.ffn_gate_exps.weight".into(),
                vec![H as u64, D_FF as u64, EXPERTS as u64],
                GgufTensorType::Q4K,
                q4_k_bytes(&mut rng, EXPERTS * D_FF, H, 0.001),
            ));
            tensors.push((
                "blk.0.ffn_up_exps.weight".into(),
                vec![H as u64, D_FF as u64, EXPERTS as u64],
                GgufTensorType::Q4K,
                q4_k_bytes(&mut rng, EXPERTS * D_FF, H, 0.001),
            ));
            tensors.push((
                "blk.0.ffn_down_exps.weight".into(),
                vec![D_FF as u64, H as u64, EXPERTS as u64],
                GgufTensorType::Q5_1,
                q5_1_bytes(&mut rng, EXPERTS * H, D_FF, 0.001),
            ));
        } else {
            tensors.push((
                "blk.1.ffn_gate_exps.weight".into(),
                vec![H as u64, D_FF as u64, EXPERTS as u64],
                GgufTensorType::Q5K,
                q5_k_bytes(&mut rng, EXPERTS * D_FF, H, 0.001),
            ));
            tensors.push((
                "blk.1.ffn_up_exps.weight".into(),
                vec![H as u64, D_FF as u64, EXPERTS as u64],
                GgufTensorType::Q5K,
                q5_k_bytes(&mut rng, EXPERTS * D_FF, H, 0.001),
            ));
            tensors.push((
                "blk.1.ffn_down_exps.weight".into(),
                vec![D_FF as u64, H as u64, EXPERTS as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, EXPERTS * H, D_FF, 0.001),
            ));
        }
        tensors.push((
            format!("blk.{layer}.ffn_gate_shexp.weight"),
            vec![H as u64, D_FF as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, D_FF, H, 0.001),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_up_shexp.weight"),
            vec![H as u64, D_FF as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, D_FF, H, 0.001),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_down_shexp.weight"),
            vec![D_FF as u64, H as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, H, D_FF, 0.001),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
            vec![H as u64],
            GgufTensorType::BF16,
            bf16_bytes(&mut rng, H, 0.02),
        ));
    }

    let metadata: Vec<(String, GgufMetaValue)> = vec![
        (
            "general.architecture".into(),
            GgufMetaValue::String("qwen4exp".into()),
        ),
        (
            "qwen4exp.embedding_length".into(),
            GgufMetaValue::Uint32(H as u32),
        ),
        ("qwen4exp.block_count".into(), GgufMetaValue::Uint32(2)),
        (
            "qwen4exp.attention.head_count".into(),
            GgufMetaValue::Uint32(24),
        ),
        (
            "qwen4exp.attention.head_count_kv".into(),
            GgufMetaValue::Uint32(2),
        ),
        (
            "qwen4exp.attention.key_length".into(),
            GgufMetaValue::Uint32(256),
        ),
        (
            "qwen4exp.expert_count".into(),
            GgufMetaValue::Uint32(EXPERTS as u32),
        ),
        (
            "qwen4exp.expert_used_count".into(),
            GgufMetaValue::Uint32(TOP_K as u32),
        ),
        (
            "qwen4exp.expert_feed_forward_length".into(),
            GgufMetaValue::Uint32(D_FF as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            GgufMetaValue::Uint32(D_FF as u32),
        ),
        ("qwen4exp.ssm.group_count".into(), GgufMetaValue::Uint32(16)),
        (
            "qwen4exp.ssm.time_step_rank".into(),
            GgufMetaValue::Uint32(48),
        ),
        ("qwen4exp.ssm.state_size".into(), GgufMetaValue::Uint32(128)),
        (
            "qwen4exp.ssm.inner_size".into(),
            GgufMetaValue::Uint32(48 * 128),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), GgufMetaValue::Uint32(4)),
        (
            "qwen4exp.hyper_connection.count".into(),
            GgufMetaValue::Uint32(HC as u32),
        ),
        (
            "qwen4exp.hyper_connection.low_rank".into(),
            GgufMetaValue::Uint32(RANK as u32),
        ),
        (
            "qwen4exp.context_length".into(),
            GgufMetaValue::Uint32(4096),
        ),
        (
            "qwen4exp.full_attention_interval".into(),
            GgufMetaValue::Uint32(2),
        ),
        (
            "qwen4exp.attention.indexer.head_count".into(),
            GgufMetaValue::Uint32(4),
        ),
        (
            "qwen4exp.attention.indexer.key_length".into(),
            GgufMetaValue::Uint32(128),
        ),
        (
            "qwen4exp.attention.indexer.top_k".into(),
            GgufMetaValue::Uint32(2048),
        ),
        (
            "qwen4exp.attention.compress_ratios".into(),
            GgufMetaValue::ArrayU32(vec![0, 4]),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            GgufMetaValue::Float32(1e-6),
        ),
        (
            "qwen4exp.rope.dimension_count".into(),
            GgufMetaValue::Uint32(64),
        ),
        (
            "qwen4exp.rope.freq_base".into(),
            GgufMetaValue::Float32(1_000_000.0),
        ),
        ("qwen4exp.ple.conv_kernel".into(), GgufMetaValue::Uint32(4)),
        ("qwen4exp.ple.ngram_size".into(), GgufMetaValue::Uint32(3)),
        (
            "qwen4exp.ple.heads_per_ngram".into(),
            GgufMetaValue::Uint32(1),
        ),
        ("qwen4exp.ple.eos_token_id".into(), GgufMetaValue::Uint32(1)),
        (
            "qwen4exp.ple.layers".into(),
            GgufMetaValue::ArrayU32(vec![0]),
        ),
        (
            "qwen4exp.ple.layer_multipliers".into(),
            GgufMetaValue::ArrayU64(vec![1, 7, 13]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes".into(),
            GgufMetaValue::ArrayU64(vec![16, 16]),
        ),
        (
            "qwen4exp.ple.head_offsets".into(),
            GgufMetaValue::ArrayU64(vec![0, 16]),
        ),
    ];

    let dir = Temp::new();
    let gguf_path = dir.0.join("full_geom.gguf");
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    std::fs::write(&gguf_path, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();
    (dir, gguf_path)
}

#[test]
fn cuda_phase2b_full_geometry_fast_vs_ref_parity() {
    use mlx_core::array::DType;
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const VOCAB: usize = 64;
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32(&mut self, scale: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
            (u * 2.0 - 1.0) * scale
        }
    }
    let mut rng = Rng(0x2B00_2026_1121_55AA);
    let (_dir, gguf_path) = build_cuda_full_geometry_fixture();

    let open_decoder = || {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let config = gguf::config(&store).unwrap();
        let mut decoder = decoder::Decoder::new(config, store).unwrap();
        go_live(&mut decoder, 0);
        assert!(
            decoder.weights.plan.direct,
            "full-geometry CUDA fixture must activate direct GGUF residency"
        );
        decoder
    };

    let mut fast = open_decoder();
    let mut reference = open_decoder();

    let assert_logits_close = |label: &str, got: &MxArray, want: &MxArray, rel_tol: f32| {
        let g = got.to_float32().unwrap();
        let w = want.to_float32().unwrap();
        assert_eq!(g.len(), w.len(), "{label}: len mismatch");
        assert!(g.iter().all(|v| v.is_finite()), "{label}: non-finite fast");
        assert!(w.iter().all(|v| v.is_finite()), "{label}: non-finite ref");
        let mut max_diff = 0.0f32;
        let mut max_ref = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in g.iter().zip(w.iter()) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
            if b.abs() > max_ref {
                max_ref = b.abs();
            }
            diff_sq += f64::from(d) * f64::from(d);
            ref_sq += f64::from(b) * f64::from(b);
        }
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt() as f32;
        let norm_max = max_diff / max_ref.max(1.0);
        eprintln!(
            "[phase2b-parity] {label}: max_diff={max_diff:.5}, max_ref={max_ref:.3}, norm_max={norm_max:.5}, rel={rel:.5}, argmax=({},{})",
            argmax(got),
            argmax(want)
        );
        assert!(
            rel <= rel_tol && norm_max <= rel_tol * 2.0,
            "{label}: max_diff={max_diff:.5}, max_ref={max_ref:.3}, norm_max={norm_max:.5}, rel={rel:.5} > tol={rel_tol}"
        );
        assert_eq!(argmax(got), argmax(want), "{label}: argmax mismatch");
    };

    // 1. Dense prefill (M = 20 >= 17): exercises ple_gate_conv_cuda, inject_norm_cuda,
    //    hc_up_mix_cuda, gdn::prepare + prefill_chain_gated_with_gate, qk_norm_rope_kv_store,
    //    sdpa_prefill_d256, and moe_prefill_cuda (Q4_K+Q5_1 and Q5_K+Q8_0Bias).
    let prompt: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let fast_pf = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&prompt, None, true)).unwrap();
    let ref_pf =
        with_cuda_qwen4_fast(false, || reference.prefill_chunk(&prompt, None, true)).unwrap();
    assert_logits_close("dense prefill (M=20)", &fast_pf, &ref_pf, 0.02);

    // 2. Multi-step AR decode (M = 1, 4 steps): exercises fused inter-layer inject_norm_cuda,
    //    hc_down_act_cuda, hc_up_mix_cuda, gdn::fused_step_with_gate, sdpa_causal_few_q1_to_16,
    //    moe_routed_shared_few_cuda, and ple_gate_conv_cuda.
    let mut tok = argmax(&ref_pf);
    for step_idx in 0..4 {
        let fl = with_cuda_qwen4_fast(true, || fast.step(tok)).unwrap();
        let rl = with_cuda_qwen4_fast(false, || reference.step(tok)).unwrap();
        assert_logits_close(&format!("dense decode step {step_idx}"), &fl, &rl, 0.02);
        tok = argmax(&rl);
    }

    // 3. Speculative verify_chunk (M = 4) + partial rollback to row 1 + continued decode.
    let spec = [
        tok,
        (tok + 3) % VOCAB as u32,
        (tok + 7) % VOCAB as u32,
        (tok + 11) % VOCAB as u32,
    ];
    let (fv_logits, fv_states) = with_cuda_qwen4_fast(true, || fast.verify_chunk(&spec)).unwrap();
    let (rv_logits, rv_states) =
        with_cuda_qwen4_fast(false, || reference.verify_chunk(&spec)).unwrap();
    assert_logits_close("dense verify_chunk (M=4)", &fv_logits, &rv_logits, 0.02);
    fast.restore_state(fv_states[1].clone());
    reference.restore_state(rv_states[1].clone());
    let follow = (tok + 17) % VOCAB as u32;
    let fl_post = with_cuda_qwen4_fast(true, || fast.step(follow)).unwrap();
    let rl_post = with_cuda_qwen4_fast(false, || reference.step(follow)).unwrap();
    assert_logits_close("post-rollback decode", &fl_post, &rl_post, 0.02);

    // 4. Sparse QSA (kv_len > 2048): prefill 2068 tokens (1024 + 1024 + 20) into both decoders,
    //    then test sparse prefill (M=20), sparse AR decode (M=1), and sparse verify (M=4)+rollback!
    fast.reset();
    reference.reset();
    let long_a: Vec<u32> = (0..1024).map(|i| ((i * 11 + 5) % VOCAB) as u32).collect();
    let long_b: Vec<u32> = (0..1024).map(|i| ((i * 13 + 2) % VOCAB) as u32).collect();
    let long_c: Vec<u32> = (0..20).map(|i| ((i * 17 + 1) % VOCAB) as u32).collect();
    let _ = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&long_a, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&long_b, None, false)).unwrap();
    let fast_sp_pf =
        with_cuda_qwen4_fast(true, || fast.prefill_chunk(&long_c, None, true)).unwrap();
    let _ = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&long_a, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&long_b, None, false)).unwrap();
    let ref_sp_pf =
        with_cuda_qwen4_fast(false, || reference.prefill_chunk(&long_c, None, true)).unwrap();
    assert_logits_close(
        "sparse QSA prefill (kv=2068)",
        &fast_sp_pf,
        &ref_sp_pf,
        0.035,
    );

    let sp_tok = argmax(&ref_sp_pf);
    let fl_sp = with_cuda_qwen4_fast(true, || fast.step(sp_tok)).unwrap();
    let rl_sp = with_cuda_qwen4_fast(false, || reference.step(sp_tok)).unwrap();
    assert_logits_close("sparse QSA decode (M=1)", &fl_sp, &rl_sp, 0.035);

    let sp_spec = [
        argmax(&rl_sp),
        (sp_tok + 1) % VOCAB as u32,
        (sp_tok + 2) % VOCAB as u32,
        (sp_tok + 3) % VOCAB as u32,
    ];
    let (fsv_logits, fsv_states) =
        with_cuda_qwen4_fast(true, || fast.verify_chunk(&sp_spec)).unwrap();
    let (rsv_logits, rsv_states) =
        with_cuda_qwen4_fast(false, || reference.verify_chunk(&sp_spec)).unwrap();
    assert_logits_close(
        "sparse QSA verify_chunk (M=4)",
        &fsv_logits,
        &rsv_logits,
        0.035,
    );
    fast.restore_state(fsv_states[2].clone());
    reference.restore_state(rsv_states[2].clone());
    let fl_sp_post = with_cuda_qwen4_fast(true, || fast.step(follow)).unwrap();
    let rl_sp_post = with_cuda_qwen4_fast(false, || reference.step(follow)).unwrap();
    assert_logits_close(
        "sparse QSA post-rollback decode",
        &fl_sp_post,
        &rl_sp_post,
        0.035,
    );

    // 5. Verify kernels::gdn::replay with FP32 beta and tiled_heads = true matches stepwise ref.
    let s0 = MxArray::from_float32(
        &(0..48 * 128 * 128)
            .map(|_| rng.f32(0.05))
            .collect::<Vec<_>>(),
        &[1, 48, 128, 128],
    )
    .unwrap();
    let k_bf = MxArray::from_float32(
        &(0..4 * 16 * 128).map(|_| rng.f32(0.1)).collect::<Vec<_>>(),
        &[1, 4, 16, 128],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let v_bf = MxArray::from_float32(
        &(0..4 * 48 * 128).map(|_| rng.f32(0.1)).collect::<Vec<_>>(),
        &[1, 4, 48, 128],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let g_f32 = MxArray::from_float32(
        &(0..4 * 48)
            .map(|_| 0.7 + rng.f32(0.2).abs())
            .collect::<Vec<_>>(),
        &[1, 4, 48],
    )
    .unwrap();
    let beta_f32 = MxArray::from_float32(
        &(0..4 * 48)
            .map(|_| 0.3 + rng.f32(0.2).abs())
            .collect::<Vec<_>>(),
        &[1, 4, 48],
    )
    .unwrap();
    for accepted in 1..=4i32 {
        let replayed =
            mlx_core::kernels::gdn::replay(&k_bf, &v_bf, &g_f32, &beta_f32, &s0, accepted, true)
                .unwrap()
                .expect("CUDA gdn::replay with FP32 beta and tiled_heads=true must admit");
        let q_zero = MxArray::zeros(&[1, accepted as i64, 16, 128], Some(DType::Float32)).unwrap();
        let (_, expected) = math::recurrent_sequence(
            &q_zero,
            &k_bf
                .slice_axis(1, 0, accepted as i64)
                .unwrap()
                .astype(DType::Float32)
                .unwrap(),
            &v_bf
                .slice_axis(1, 0, accepted as i64)
                .unwrap()
                .astype(DType::Float32)
                .unwrap(),
            &g_f32.slice_axis(1, 0, accepted as i64).unwrap(),
            &beta_f32.slice_axis(1, 0, accepted as i64).unwrap(),
            &s0,
        )
        .unwrap();
        let got = replayed.to_float32().unwrap();
        let want = expected.to_float32().unwrap();
        let max_diff = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "gdn::replay(FP32 beta, accepted={accepted}) max_diff={max_diff}"
        );
    }
}

#[test]
fn cuda_phase3a_deferred_gdn_settle_rollback_parity() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const VOCAB: usize = 64;
    let (_dir, gguf_path) = build_cuda_full_geometry_fixture();
    let open_decoder = || {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let config = gguf::config(&store).unwrap();
        let mut decoder = decoder::Decoder::new(config, store).unwrap();
        go_live(&mut decoder, 0);
        assert!(decoder.weights.plan.direct);
        decoder
    };
    let mut fast = open_decoder();
    let mut reference = open_decoder();

    let assert_rows_close = |label: &str, got: &MxArray, want: &MxArray, rel_tol: f32| {
        let g = got.to_float32().unwrap();
        let w = want.to_float32().unwrap();
        assert_eq!(g.len(), w.len(), "{label}: len mismatch");
        assert!(g.iter().all(|v| v.is_finite()), "{label}: non-finite fast");
        let mut max_diff = 0.0f32;
        let mut max_ref = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in g.iter().zip(w.iter()) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            max_ref = max_ref.max(b.abs());
            diff_sq += f64::from(d) * f64::from(d);
            ref_sq += f64::from(b) * f64::from(b);
        }
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt() as f32;
        let norm_max = max_diff / max_ref.max(1.0);
        let rows = g.len() / VOCAB;
        eprintln!(
            "[phase3a-deferred] {label}: rows={rows} max_diff={max_diff:.5} max_ref={max_ref:.3} norm_max={norm_max:.5} rel={rel:.5}"
        );
        assert!(
            rel <= rel_tol && norm_max <= rel_tol * 2.0,
            "{label}: max_diff={max_diff:.5} norm_max={norm_max:.5} rel={rel:.5} > {rel_tol}"
        );
        for r in 0..rows {
            let ga = g[r * VOCAB..(r + 1) * VOCAB]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let wa = w[r * VOCAB..(r + 1) * VOCAB]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if ga != wa {
                let g_val_wa = g[r * VOCAB + wa];
                let g_val_ga = g[r * VOCAB + ga];
                let w_val_wa = w[r * VOCAB + wa];
                let w_val_ga = w[r * VOCAB + ga];
                let gap = (w_val_wa - w_val_ga).abs();
                eprintln!(
                    "  [row {r} near-tie?] got={ga}({g_val_ga:.4} vs ref {w_val_ga:.4}) want={wa}({g_val_wa:.4} vs ref {w_val_wa:.4}) ref_gap={gap:.5}"
                );
                assert!(
                    gap <= max_diff * 2.0,
                    "{label} row {r}: real argmax mismatch ({ga} vs {wa}), ref_gap={gap:.5}, max_diff={max_diff:.5}"
                );
            }
        }
    };

    // 1. Seed both decoders with identical prompt prefill (M = 24).
    let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 1) % VOCAB) as u32).collect();
    let fp = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&prompt, None, true)).unwrap();
    let rp = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&prompt, None, true)).unwrap();
    assert_rows_close("prefill", &fp, &rp, 0.025);

    // 2. Run 4 consecutive deferred verify cycles exercising EVERY rollback case:
    //    keep = 1 (< conv_hist=3), keep = 2 (< conv_hist=3), keep = 4 (== R), keep = 3 (== conv_hist).
    let mut tok = argmax(&rp);
    for (cyc, keep) in [1usize, 2, 4, 3].into_iter().enumerate() {
        let verify_ids = [
            tok,
            (tok + 3 + cyc as u32) % VOCAB as u32,
            (tok + 7 + cyc as u32) % VOCAB as u32,
            (tok + 11 + cyc as u32) % VOCAB as u32,
        ];
        let (fl, ticket) =
            with_cuda_qwen4_fast(true, || fast.verify_chunk_deferred(&verify_ids)).unwrap();
        let (rl, r_states) =
            with_cuda_qwen4_fast(false, || reference.verify_chunk(&verify_ids)).unwrap();
        assert_rows_close(
            &format!("deferred cycle {cyc} (keep={keep})"),
            &fl,
            &rl,
            0.025,
        );
        with_cuda_qwen4_fast(true, || fast.commit_deferred_verify(ticket, keep, 4)).unwrap();
        reference.restore_state(r_states[keep - 1].clone());
        assert_eq!(fast.history, reference.history, "cycle {cyc} history");
        tok = (tok + 13 + cyc as u32) % VOCAB as u32;
    }

    // 3. Explicit settle + verify GDN conv & recurrent state match reference,
    //    then continue with lazy AR decode steps (`cuda_ar_lazy_logits` + `flush_cuda_ar_step`).
    with_cuda_qwen4_fast(true, || fast.settle_cuda_pending_gdn()).unwrap();
    for layer in 0..fast.config.num_hidden_layers {
        if fast.config.linear(layer) {
            let (f_conv, f_rec) = fast.caches[layer].gdn_state();
            let (r_conv, r_rec) = reference.caches[layer].gdn_state();
            let fc = f_conv.unwrap().to_float32().unwrap();
            let rc = r_conv.unwrap().to_float32().unwrap();
            let c_diff = fc
                .iter()
                .zip(rc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(c_diff < 0.05, "layer {layer} conv max_diff={c_diff}");
            let fs = f_rec.unwrap().to_float32().unwrap();
            let rs = r_rec.unwrap().to_float32().unwrap();
            let s_diff = fs
                .iter()
                .zip(rs.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(s_diff < 0.05, "layer {layer} recurrent max_diff={s_diff}");
        }
    }
    for step_idx in 0..2 {
        let fl = with_cuda_qwen4_fast(true, || {
            fast.cuda_ar_lazy_logits = true;
            let out = fast.step(tok)?;
            fast.cuda_ar_lazy_logits = false;
            let next_tok = out.squeeze(Some(&[1]))?.argmax(-1, None)?;
            fast.flush_cuda_ar_step(&next_tok, &out, false);
            next_tok.eval();
            Ok::<_, Error>(out)
        })
        .unwrap();
        let rl = with_cuda_qwen4_fast(false, || reference.step(tok)).unwrap();
        assert_rows_close(&format!("post-settle lazy AR {step_idx}"), &fl, &rl, 0.025);
        tok = argmax(&rl);
    }
    with_cuda_qwen4_fast(true, || fast.sync_cuda_pending_states()).unwrap();

    // 4. Unwind without explicit finish: commit deferred verify -> take_state() must settle implicitly!
    let tail_ids = [
        tok,
        (tok + 1) % VOCAB as u32,
        (tok + 2) % VOCAB as u32,
        (tok + 3) % VOCAB as u32,
    ];
    let (fl_t, ticket_t) =
        with_cuda_qwen4_fast(true, || fast.verify_chunk_deferred(&tail_ids)).unwrap();
    let (rl_t, r_states_t) =
        with_cuda_qwen4_fast(false, || reference.verify_chunk(&tail_ids)).unwrap();
    assert_rows_close("pre-take_state deferred verify", &fl_t, &rl_t, 0.025);
    with_cuda_qwen4_fast(true, || fast.commit_deferred_verify(ticket_t, 2, 4)).unwrap();
    reference.restore_state(r_states_t[1].clone());
    let snap = with_cuda_qwen4_fast(true, || fast.take_state());
    let mut restored = open_decoder();
    restored.restore_state(snap);
    let follow = (tok + 19) % VOCAB as u32;
    let fl_r = with_cuda_qwen4_fast(true, || restored.step(follow)).unwrap();
    let rl_r = with_cuda_qwen4_fast(false, || reference.step(follow)).unwrap();
    assert_rows_close(
        "post-take_state implicit settle decode",
        &fl_r,
        &rl_r,
        0.025,
    );

    // 5. Batched CUDA lookup_rows vs reference lookup_rows (cold + warm + duplicate rows).
    let rows_query = [3usize, 17, 3, 0, 63, 17, 42, 3];
    let fast_cold = with_cuda_qwen4_fast(true, || {
        fast.weights.lookup_rows("token_embd.weight", &rows_query)
    })
    .unwrap();
    let fast_warm = with_cuda_qwen4_fast(true, || {
        fast.weights.lookup_rows("token_embd.weight", &rows_query)
    })
    .unwrap();
    let ref_rows = with_cuda_qwen4_fast(false, || {
        reference
            .weights
            .lookup_rows("token_embd.weight", &rows_query)
    })
    .unwrap();
    assert_eq!(
        fast_cold.to_uint16_native().unwrap(),
        ref_rows.to_uint16_native().unwrap(),
        "batched CUDA lookup_rows cold must match reference bit-for-bit"
    );
    assert_eq!(
        fast_warm.to_uint16_native().unwrap(),
        ref_rows.to_uint16_native().unwrap(),
        "batched CUDA lookup_rows warm must match reference bit-for-bit"
    );
}

#[test]
fn cuda_phase3a_new_kernels_parity() {
    use mlx_core::array::DType;
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const W: i64 = 10240;
    const H: i64 = 2560;
    // 1. prefill_hc_mix_cuda & stream_mean_cuda
    for m in [1i64, 4, 17, 64] {
        let up = MxArray::random_normal(&[1, m, W], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        let normed = MxArray::random_normal(&[1, m, W], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        let got_mix = mlx_core::kernels::qwen4::prefill_hc_mix_cuda(&up, &normed)
            .unwrap()
            .expect("prefill_hc_mix_cuda must admit");
        let want_mix = math::sigmoid_mul(&up, &normed)
            .unwrap()
            .reshape(&[1, m, 4, H])
            .unwrap()
            .mean(Some(&[-2]), Some(false))
            .unwrap();
        let gm = got_mix.to_float32().unwrap();
        let wm = want_mix.to_float32().unwrap();
        let max_d = gm
            .iter()
            .zip(wm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 0.02, "prefill_hc_mix_cuda m={m} max_d={max_d}");

        let got_mean = mlx_core::kernels::qwen4::stream_mean_cuda(&up)
            .unwrap()
            .expect("stream_mean_cuda must admit");
        let want_mean = up
            .reshape(&[1, m, 4, H])
            .unwrap()
            .mean(Some(&[-2]), Some(false))
            .unwrap();
        let gs = got_mean.to_float32().unwrap();
        let ws = want_mean.to_float32().unwrap();
        let mean_d = gs
            .iter()
            .zip(ws.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mean_d < 0.02, "stream_mean_cuda m={m} mean_d={mean_d}");
    }

    // 2. dequant_q8_bf16_cuda across all 3 sidecar dtypes (F16, BF16, F32).
    let (n, k) = (128i64, 2560i64);
    let packed_w = MxArray::from_uint32(
        &(0..(n * (k / 4)) as usize)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9).wrapping_add(17))
            .collect::<Vec<_>>(),
        &[n, k / 4],
    )
    .unwrap();
    let scales_f32 = MxArray::random_normal(&[n, k / 32], 0.0, 0.01, Some(DType::Float32)).unwrap();
    let biases_f32 = MxArray::random_normal(&[n, k / 32], 0.0, 0.5, Some(DType::Float32)).unwrap();
    for sb_dtype in [DType::Float16, DType::BFloat16, DType::Float32] {
        let sc = scales_f32.astype(sb_dtype).unwrap();
        let bi = biases_f32.astype(sb_dtype).unwrap();
        let got = mlx_core::kernels::linear::dequant_q8_bf16_cuda(&packed_w, &sc, Some(&bi))
            .unwrap()
            .expect("dequant_q8_bf16_cuda must admit");
        let mode = std::ffi::CString::new("affine").unwrap();
        let raw_ref = unsafe {
            mlx_sys::mlx_dequantize(
                packed_w.as_raw_ptr(),
                sc.as_raw_ptr(),
                bi.as_raw_ptr(),
                32,
                8,
                DType::BFloat16 as i32,
                mode.as_ptr(),
            )
        };
        let want = MxArray::from_handle(raw_ref, "dequant ref").unwrap();
        let g = got.to_float32().unwrap();
        let w = want.to_float32().unwrap();
        let max_d = g
            .iter()
            .zip(w.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_rel = g
            .iter()
            .zip(w.iter())
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel < 0.01,
            "dequant_q8_bf16_cuda dtype={sb_dtype:?} max_d={max_d} max_rel={max_rel}"
        );
    }
}

#[test]
fn cuda_phase3b_tree_verify_noncontig_and_sparse_parity() {
    use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const VOCAB: usize = 64;
    let (_dir, gguf_path) = build_cuda_full_geometry_fixture();
    let open_decoder = || {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let config = gguf::config(&store).unwrap();
        let mut decoder = decoder::Decoder::new(config, store).unwrap();
        go_live(&mut decoder, 0);
        assert!(decoder.weights.plan.direct);
        decoder
    };
    let mut fast = open_decoder();
    let mut fast_ar = open_decoder();
    let mut reference = open_decoder();

    let make_tree = |tokens: Vec<u32>, parent: Vec<i32>| -> VerifyTree {
        let n = tokens.len();
        let mut depth = vec![0i32; n];
        let mut mask = vec![1u32; n];
        let mut conv_taps = Vec::with_capacity(n);
        let step_back = |idx: i32| -> i32 {
            if idx >= 0 {
                parent[idx as usize]
            } else {
                idx - 1
            }
        };
        for i in 0..n {
            if i > 0 {
                let p = parent[i] as usize;
                depth[i] = depth[p] + 1;
                mask[i] = mask[p] | (1u32 << i);
            }
            let t3 = i as i32;
            let t2 = step_back(t3);
            let t1 = step_back(t2);
            let t0 = step_back(t1);
            conv_taps.push([t0, t1, t2, t3]);
        }
        VerifyTree {
            tokens,
            parent,
            depth,
            ancestors_mask: mask,
            conv_taps,
            draft_probs: vec![1.0; n],
            estimates: vec![1.0; n],
            caps: vec![1.0; n],
            on_chain: vec![false; n],
        }
    };

    let assert_row_close = |label: &str, got: &[f32], want: &[f32], rel_tol: f32| {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite");
        let mut max_diff = 0.0f32;
        let mut max_ref = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in got.iter().zip(want.iter()) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            max_ref = max_ref.max(b.abs());
            diff_sq += f64::from(d) * f64::from(d);
            ref_sq += f64::from(b) * f64::from(b);
        }
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt() as f32;
        let norm_max = max_diff / max_ref.max(1.0);
        assert!(
            rel <= rel_tol && norm_max <= rel_tol * 2.0,
            "{label}: max_diff={max_diff:.5} norm_max={norm_max:.5} rel={rel:.5} > {rel_tol}"
        );
    };

    // Helper: run `dec` along every root-to-node path of `tree`, restoring
    // `base_snap` between paths, returning expected `[T * VOCAB]` f32 logits.
    let step_tree_logits = |dec: &mut decoder::Decoder,
                            tree: &VerifyTree,
                            use_fast: bool|
     -> Vec<f32> {
        let base_snap = dec.snapshot();
        let mut out = vec![0.0f32; tree.len() * VOCAB];
        for node in 0..tree.len() {
            dec.restore_state(base_snap.clone());
            let mut path = Vec::new();
            let mut cur = node as i32;
            while cur >= 0 {
                path.push(cur as usize);
                cur = tree.parent[cur as usize];
            }
            path.reverse();
            let mut last = None;
            for &idx in &path {
                last = Some(with_cuda_qwen4_fast(use_fast, || dec.step(tree.tokens[idx])).unwrap());
            }
            let row = last.unwrap().to_float32().unwrap();
            out[node * VOCAB..(node + 1) * VOCAB].copy_from_slice(&row);
        }
        dec.restore_state(base_snap);
        out
    };

    // 1. Dense prompt prefill (M = 20).
    let prompt: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % VOCAB) as u32).collect();
    let _ = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&prompt, None, true)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast_ar.prefill_chunk(&prompt, None, true)).unwrap();
    let _ = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&prompt, None, true)).unwrap();

    // 2. Cycle 1: 12-node branching tree -> verify EVERY node vs both fast AR and FP32 ref -> commit
    //    NON-CONTIGUOUS branch `[0, 5, 6, 7]` (tests kv_compact_rows, PLE conv
    //    history rebuild, GDN conv rebuild, prev_indices arming, QSA index block!).
    //    Tree: 0 -> 1 -> 2 -> 3 -> 4; 0 -> 5 -> 6 -> 7 -> 8; 1 -> 9 -> 10; 5 -> 11
    let tree1 = make_tree(
        vec![5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59],
        vec![-1, 0, 1, 2, 3, 0, 5, 6, 7, 1, 9, 5],
    );
    let views1 = tree1.to_device_views().unwrap();
    let (fl1, ticket1) =
        with_cuda_qwen4_fast(true, || fast.verify_tree_deferred(&tree1, &views1)).unwrap();
    let got1 = fl1.to_float32().unwrap();
    let fast_want1 = step_tree_logits(&mut fast_ar, &tree1, true);
    let want1 = step_tree_logits(&mut reference, &tree1, false);
    for node in 0..tree1.len() {
        assert_row_close(
            &format!("dense tree1 vs fast_ar node {node}"),
            &got1[node * VOCAB..(node + 1) * VOCAB],
            &fast_want1[node * VOCAB..(node + 1) * VOCAB],
            0.015,
        );
        assert_row_close(
            &format!("dense tree1 vs ref node {node}"),
            &got1[node * VOCAB..(node + 1) * VOCAB],
            &want1[node * VOCAB..(node + 1) * VOCAB],
            0.035,
        );
    }
    let branch1 = [0usize, 5, 6, 7];
    with_cuda_qwen4_fast(true, || {
        fast.commit_tree_deferred(ticket1, &branch1, false, false)
    })
    .unwrap();
    for &idx in &branch1 {
        let _ = with_cuda_qwen4_fast(true, || fast_ar.step(tree1.tokens[idx])).unwrap();
        let _ = with_cuda_qwen4_fast(false, || reference.step(tree1.tokens[idx])).unwrap();
    }
    assert_eq!(fast.history, reference.history, "after branch1 commit");

    // 3. Cycle 2: 10-node branching tree folding NON-CONTIGUOUS `prev_indices` from
    //    cycle 1 in-register -> verify EVERY node -> commit CONTIGUOUS prefix `[0, 1, 2]`.
    let tree2 = make_tree(
        vec![2, 8, 14, 20, 26, 32, 38, 44, 50, 56],
        vec![-1, 0, 1, 2, 3, 0, 5, 6, 1, 8],
    );
    let views2 = tree2.to_device_views().unwrap();
    let (fl2, ticket2) =
        with_cuda_qwen4_fast(true, || fast.verify_tree_deferred(&tree2, &views2)).unwrap();
    let got2 = fl2.to_float32().unwrap();
    let fast_want2 = step_tree_logits(&mut fast_ar, &tree2, true);
    let want2 = step_tree_logits(&mut reference, &tree2, false);
    for node in 0..tree2.len() {
        assert_row_close(
            &format!("dense tree2 vs fast_ar node {node}"),
            &got2[node * VOCAB..(node + 1) * VOCAB],
            &fast_want2[node * VOCAB..(node + 1) * VOCAB],
            0.015,
        );
        assert_row_close(
            &format!("dense tree2 (post noncontig fold) vs ref node {node}"),
            &got2[node * VOCAB..(node + 1) * VOCAB],
            &want2[node * VOCAB..(node + 1) * VOCAB],
            0.035,
        );
    }
    let branch2 = [0usize, 1, 2];
    with_cuda_qwen4_fast(true, || {
        fast.commit_tree_deferred(ticket2, &branch2, true, false)
    })
    .unwrap();
    for &idx in &branch2 {
        let _ = with_cuda_qwen4_fast(true, || fast_ar.step(tree2.tokens[idx])).unwrap();
        let _ = with_cuda_qwen4_fast(false, || reference.step(tree2.tokens[idx])).unwrap();
    }
    assert_eq!(fast.history, reference.history, "after branch2 commit");

    // 4. Cycle 3: 16-node branching tree with a depth-10 branch -> commit long
    //    NON-CONTIGUOUS branch of length 10 (`>= ple_keep = 9`!) -> transition
    //    directly into linear `verify_chunk_deferred(&[anchor])` (tests
    //    remaining==1 end-of-turn fold of `prev_indices`) -> settle + AR steps!
    let tree3 = make_tree(
        (0..16u32).map(|i| (i * 3 + 1) % VOCAB as u32).collect(),
        vec![-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    );
    let views3 = tree3.to_device_views().unwrap();
    let (fl3, ticket3) =
        with_cuda_qwen4_fast(true, || fast.verify_tree_deferred(&tree3, &views3)).unwrap();
    let got3 = fl3.to_float32().unwrap();
    let fast_want3 = step_tree_logits(&mut fast_ar, &tree3, true);
    let want3 = step_tree_logits(&mut reference, &tree3, false);
    for node in 0..tree3.len() {
        assert_row_close(
            &format!("dense tree3 (T=16) vs fast_ar node {node}"),
            &got3[node * VOCAB..(node + 1) * VOCAB],
            &fast_want3[node * VOCAB..(node + 1) * VOCAB],
            0.015,
        );
        assert_row_close(
            &format!("dense tree3 (T=16) vs ref node {node}"),
            &got3[node * VOCAB..(node + 1) * VOCAB],
            &want3[node * VOCAB..(node + 1) * VOCAB],
            0.035,
        );
    }
    let branch3 = [0usize, 6, 7, 8, 9, 10, 11, 12, 13, 14];
    with_cuda_qwen4_fast(true, || {
        fast.commit_tree_deferred(ticket3, &branch3, false, false)
    })
    .unwrap();
    for &idx in &branch3 {
        let _ = with_cuda_qwen4_fast(true, || fast_ar.step(tree3.tokens[idx])).unwrap();
        let _ = with_cuda_qwen4_fast(false, || reference.step(tree3.tokens[idx])).unwrap();
    }
    assert_eq!(fast.history, reference.history, "after branch3 commit");

    // Linear 1-row verify directly after non-contiguous tree commit!
    let tail_tok = 27u32;
    let (fl_lin, lin_ticket) =
        with_cuda_qwen4_fast(true, || fast.verify_chunk_deferred(&[tail_tok])).unwrap();
    let fa_lin = with_cuda_qwen4_fast(true, || fast_ar.step(tail_tok)).unwrap();
    let rl_lin = with_cuda_qwen4_fast(false, || reference.step(tail_tok)).unwrap();
    assert_row_close(
        "linear verify after noncontig tree commit vs fast_ar",
        &fl_lin.to_float32().unwrap(),
        &fa_lin.to_float32().unwrap(),
        0.015,
    );
    assert_row_close(
        "linear verify after noncontig tree commit vs ref",
        &fl_lin.to_float32().unwrap(),
        &rl_lin.to_float32().unwrap(),
        0.035,
    );
    with_cuda_qwen4_fast(true, || fast.commit_deferred_verify(lin_ticket, 1, 1)).unwrap();

    // Settle + AR step parity!
    with_cuda_qwen4_fast(true, || fast.settle_cuda_pending_gdn()).unwrap();
    for step_tok in [19u32, 42u32] {
        let fl_ar = with_cuda_qwen4_fast(true, || fast.step(step_tok)).unwrap();
        let fa_ar = with_cuda_qwen4_fast(true, || fast_ar.step(step_tok)).unwrap();
        let rl_ar = with_cuda_qwen4_fast(false, || reference.step(step_tok)).unwrap();
        assert_row_close(
            &format!("post-tree settle AR vs fast_ar tok={step_tok}"),
            &fl_ar.to_float32().unwrap(),
            &fa_ar.to_float32().unwrap(),
            0.015,
        );
        assert_row_close(
            &format!("post-tree settle AR vs ref tok={step_tok}"),
            &fl_ar.to_float32().unwrap(),
            &rl_ar.to_float32().unwrap(),
            0.035,
        );
    }

    // 5. Sparse QSA tree verify (`pre_kv_len = 2068 > indexer_budget = 2048`):
    //    exercises `qsa_sparse_sdpa_cuda(mask_mode=1)` + tree-depth RoPE'd `iq` +
    //    non-contiguous branch commit + post-commit sparse AR step!
    fast.reset();
    fast_ar.reset();
    reference.reset();
    let long_a: Vec<u32> = (0..1024).map(|i| ((i * 11 + 5) % VOCAB) as u32).collect();
    let long_b: Vec<u32> = (0..1024).map(|i| ((i * 13 + 2) % VOCAB) as u32).collect();
    let long_c: Vec<u32> = (0..20).map(|i| ((i * 17 + 1) % VOCAB) as u32).collect();
    let _ = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&long_a, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&long_b, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast.prefill_chunk(&long_c, None, true)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast_ar.prefill_chunk(&long_a, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast_ar.prefill_chunk(&long_b, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(true, || fast_ar.prefill_chunk(&long_c, None, true)).unwrap();
    let _ = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&long_a, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&long_b, None, false)).unwrap();
    let _ = with_cuda_qwen4_fast(false, || reference.prefill_chunk(&long_c, None, true)).unwrap();

    // Depth <= 2 tree (`pre_kv_len = 2068`, `2068 % 4 == 0`), so ALL nodes have
    // identical `complete = 517` blocks to AR (100% exact sparse QSA equivalence!).
    let sp_tree = make_tree(
        vec![4, 9, 15, 21, 27, 33, 39, 45],
        vec![-1, 0, 1, 0, 3, 0, 5, 3],
    );
    let sp_views = sp_tree.to_device_views().unwrap();
    let (fl_sp, ticket_sp) =
        with_cuda_qwen4_fast(true, || fast.verify_tree_deferred(&sp_tree, &sp_views)).unwrap();
    let got_sp = fl_sp.to_float32().unwrap();
    let fast_want_sp = step_tree_logits(&mut fast_ar, &sp_tree, true);
    let want_sp = step_tree_logits(&mut reference, &sp_tree, false);
    for node in 0..sp_tree.len() {
        assert_row_close(
            &format!("sparse QSA tree vs fast_ar (kv=2068) node {node}"),
            &got_sp[node * VOCAB..(node + 1) * VOCAB],
            &fast_want_sp[node * VOCAB..(node + 1) * VOCAB],
            0.015,
        );
        assert_row_close(
            &format!("sparse QSA tree vs ref (kv=2068) node {node}"),
            &got_sp[node * VOCAB..(node + 1) * VOCAB],
            &want_sp[node * VOCAB..(node + 1) * VOCAB],
            0.035,
        );
    }
    // Commit non-contiguous branch `[0, 3, 7]` across sparse QSA, settle (with
    // non-contiguous `prev_indices`!), and verify 2 sparse AR steps match exact!
    let sp_branch = [0usize, 3, 7];
    with_cuda_qwen4_fast(true, || {
        fast.commit_tree_deferred(ticket_sp, &sp_branch, false, false)
    })
    .unwrap();
    for &idx in &sp_branch {
        let _ = with_cuda_qwen4_fast(true, || fast_ar.step(sp_tree.tokens[idx])).unwrap();
        let _ = with_cuda_qwen4_fast(false, || reference.step(sp_tree.tokens[idx])).unwrap();
    }
    with_cuda_qwen4_fast(true, || fast.settle_cuda_pending_gdn()).unwrap();
    for step_tok in [11u32, 55u32] {
        let fl_ar = with_cuda_qwen4_fast(true, || fast.step(step_tok)).unwrap();
        let fa_ar = with_cuda_qwen4_fast(true, || fast_ar.step(step_tok)).unwrap();
        let rl_ar = with_cuda_qwen4_fast(false, || reference.step(step_tok)).unwrap();
        assert_row_close(
            &format!("post-sparse-tree AR vs fast_ar tok={step_tok}"),
            &fl_ar.to_float32().unwrap(),
            &fa_ar.to_float32().unwrap(),
            0.015,
        );
        assert_row_close(
            &format!("post-sparse-tree AR vs ref tok={step_tok}"),
            &fl_ar.to_float32().unwrap(),
            &rl_ar.to_float32().unwrap(),
            0.035,
        );
    }
}

/// Codex #1 regression: paged BF16 CUDA sparse QSA VerifyTree block-boundary
/// parity across BOTH:
/// - Case A (`base = topk * 4 + 3 = 2051`, `pre_index_blocks = 512 == topk`,
///   `tail = 3`): root completes block `513 = topk + 1` (sparse) and depth-4
///   children complete block `514 = topk + 2`.
/// - Case B (`base = topk * 4 + 2 = 2050`, `pre_index_blocks = 512 == topk`,
///   `tail = 2`): root is dense (`512 <= topk`), depth-1 children complete
///   block `513 > topk` (mixed dense + sparse rows in the SAME tree!), and
///   depth-5 children complete block `514`. Also commits a non-contiguous
///   branch across both boundaries and verifies 2 follow-up sparse AR steps.
#[test]
fn cuda_sparse_qsa_paged_verify_tree_block_boundary_parity() {
    use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const VOCAB: usize = 64;
    let (_dir, gguf_path) = build_cuda_full_geometry_fixture();
    let open_paged_decoder = || {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let config = gguf::config(&store).unwrap();
        assert_eq!(config.kv_format, mlx_core::transformer::KvFormat::Bf16);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.indexer_compress_ratio, 4);
        assert_eq!(config.indexer_n_heads, 4);
        assert_eq!(config.indexer_head_dim, 128);
        assert_eq!(config.indexer_budget, 2048);
        let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
        go_live(&mut decoder, 0);
        assert!(decoder.weights.plan.direct);
        let mut adapter = paged::create_with_blocks(&config, 96, 96).unwrap();
        adapter.begin_request(1).unwrap();
        decoder.paged = Some(adapter);
        decoder
    };

    let make_tree = |tokens: Vec<u32>, parent: Vec<i32>| -> VerifyTree {
        let n = tokens.len();
        let mut depth = vec![0i32; n];
        let mut mask = vec![1u32; n];
        let mut conv_taps = Vec::with_capacity(n);
        let step_back = |idx: i32| -> i32 {
            if idx >= 0 {
                parent[idx as usize]
            } else {
                idx - 1
            }
        };
        for i in 0..n {
            if i > 0 {
                let p = parent[i] as usize;
                depth[i] = depth[p] + 1;
                mask[i] = mask[p] | (1u32 << i);
            }
            let t3 = i as i32;
            let t2 = step_back(t3);
            let t1 = step_back(t2);
            let t0 = step_back(t1);
            conv_taps.push([t0, t1, t2, t3]);
        }
        VerifyTree {
            tokens,
            parent,
            depth,
            ancestors_mask: mask,
            conv_taps,
            draft_probs: vec![1.0; n],
            estimates: vec![1.0; n],
            caps: vec![1.0; n],
            on_chain: vec![false; n],
        }
    };

    let argmax_row = |row: &[f32]| -> usize {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i)
    };

    let assert_row_close = |label: &str, got: &[f32], want: &[f32], rel_tol: f32| {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite");
        let mut max_diff = 0.0f32;
        let mut max_ref = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in got.iter().zip(want.iter()) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            max_ref = max_ref.max(b.abs());
            diff_sq += f64::from(d) * f64::from(d);
            ref_sq += f64::from(b) * f64::from(b);
        }
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt() as f32;
        let norm_max = max_diff / max_ref.max(1.0);
        assert!(
            rel <= rel_tol && norm_max <= rel_tol * 2.0,
            "{label}: max_diff={max_diff:.5} norm_max={norm_max:.5} rel={rel:.5} > {rel_tol}"
        );
        let ga = argmax_row(got);
        let wa = argmax_row(want);
        let tie_margin = (want[wa] - want[ga]).abs();
        assert!(
            ga == wa || tie_margin <= 2.0 * max_diff,
            "{label}: argmax mismatch (got={ga} want={wa}, want[wa]={}, want[ga]={}, max_diff={max_diff:.5})",
            want[wa],
            want[ga],
        );
    };

    let step_paged_tree_logits = |dec: &mut decoder::Decoder, tree: &VerifyTree| -> Vec<f32> {
        let base_snap = dec.snapshot();
        let mut out = vec![0.0f32; tree.len() * VOCAB];
        for node in 0..tree.len() {
            let mut path = Vec::new();
            let mut cur = node as i32;
            while cur >= 0 {
                path.push(cur as usize);
                cur = tree.parent[cur as usize];
            }
            path.reverse();
            let mut last = None;
            for &idx in &path {
                last = Some(with_cuda_qwen4_fast(true, || dec.step(tree.tokens[idx])).unwrap());
            }
            let row = last.unwrap().to_float32().unwrap();
            out[node * VOCAB..(node + 1) * VOCAB].copy_from_slice(&row);
            dec.paged
                .as_mut()
                .unwrap()
                .rollback_last_tokens(path.len() as u32)
                .unwrap();
            dec.restore_state(base_snap.clone());
        }
        out
    };

    let prefill_to = |dec: &mut decoder::Decoder, len: usize| {
        let prompt: Vec<u32> = (0..len).map(|i| ((i * 11 + 5) % VOCAB) as u32).collect();
        let mut start = 0usize;
        while start < len {
            let end = (start + 1024).min(len);
            let _ = with_cuda_qwen4_fast(true, || {
                dec.prefill_chunk(&prompt[start..end], None, end == len)
            })
            .unwrap();
            start = end;
        }
        assert_eq!(dec.history.len(), len);
    };

    // --- Case A: base = 2051 = topk(512) * 4 + 3 (root completes block 513 = topk + 1) ---
    {
        let mut fast = open_paged_decoder();
        let mut fast_ar = open_paged_decoder();
        prefill_to(&mut fast, 2051);
        prefill_to(&mut fast_ar, 2051);
        // Tree: 0 -> 1 -> 2 -> 3 -> 4 (depth 4 completes block 514);
        //       0 -> 5 -> 6 -> 7 -> 8 (second branch also completes block 514 with different keys);
        //       5 -> 9
        let tree_a = make_tree(
            vec![3, 11, 19, 27, 35, 7, 15, 23, 31, 47],
            vec![-1, 0, 1, 2, 3, 0, 5, 6, 7, 5],
        );
        let views_a = tree_a.to_device_views().unwrap();
        let (fl_a, ticket_a) =
            with_cuda_qwen4_fast(true, || fast.verify_tree_deferred(&tree_a, &views_a)).unwrap();
        let got_a = fl_a.to_float32().unwrap();
        let want_a = step_paged_tree_logits(&mut fast_ar, &tree_a);
        for node in 0..tree_a.len() {
            assert_row_close(
                &format!(
                    "paged sparse tree base=2051 node {node} (depth={})",
                    tree_a.depth[node]
                ),
                &got_a[node * VOCAB..(node + 1) * VOCAB],
                &want_a[node * VOCAB..(node + 1) * VOCAB],
                0.015,
            );
        }
        fast.abort_tree_deferred(ticket_a);
    }

    // --- Case B: base = 2050 = topk(512) * 4 + 2 (root dense 512, depth-1+ sparse 513, depth-5 sparse 514) ---
    {
        let mut fast = open_paged_decoder();
        let mut fast_ar = open_paged_decoder();
        prefill_to(&mut fast, 2050);
        prefill_to(&mut fast_ar, 2050);
        // Tree: 0 -> 1 -> 2 -> 3 -> 4 -> 5;
        //       0 -> 6 -> 7 -> 8 -> 9 -> 10;
        //       6 -> 11
        let tree_b = make_tree(
            vec![4, 10, 16, 22, 28, 34, 9, 17, 25, 33, 41, 53],
            vec![-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 6],
        );
        let views_b = tree_b.to_device_views().unwrap();
        let (fl_b, ticket_b) =
            with_cuda_qwen4_fast(true, || fast.verify_tree_deferred(&tree_b, &views_b)).unwrap();
        let got_b = fl_b.to_float32().unwrap();
        let want_b = step_paged_tree_logits(&mut fast_ar, &tree_b);
        for node in 0..tree_b.len() {
            assert_row_close(
                &format!(
                    "paged mixed dense+sparse tree base=2050 node {node} (depth={})",
                    tree_b.depth[node]
                ),
                &got_b[node * VOCAB..(node + 1) * VOCAB],
                &want_b[node * VOCAB..(node + 1) * VOCAB],
                0.015,
            );
        }
        // Commit non-contiguous branch crossing BOTH block 513 and block 514!
        let branch = [0usize, 6, 7, 8, 9, 10];
        with_cuda_qwen4_fast(true, || {
            fast.commit_tree_deferred(ticket_b, &branch, false, false)
        })
        .unwrap();
        for &idx in &branch {
            let _ = with_cuda_qwen4_fast(true, || fast_ar.step(tree_b.tokens[idx])).unwrap();
        }
        with_cuda_qwen4_fast(true, || fast.settle_cuda_pending_gdn()).unwrap();
        assert_eq!(fast.history, fast_ar.history);
        assert_eq!(
            fast.paged.as_ref().unwrap().request_tokens(),
            fast_ar.paged.as_ref().unwrap().request_tokens()
        );
        for step_tok in [13u32, 49u32] {
            let fl_ar = with_cuda_qwen4_fast(true, || fast.step(step_tok)).unwrap();
            let fa_ar = with_cuda_qwen4_fast(true, || fast_ar.step(step_tok)).unwrap();
            assert_row_close(
                &format!("post-paged-sparse-tree AR tok={step_tok}"),
                &fl_ar.to_float32().unwrap(),
                &fa_ar.to_float32().unwrap(),
                0.015,
            );
        }
    }
}

/// Round-2 Medium #3 regression: BF16 paged CUDA QSA kernels reject
/// `top_k_blocks > 512` even in dense mode. A valid full-geometry BF16
/// checkpoint with `indexer_budget = 4096, ratio = 4` (`top_k = 1024 > 512`)
/// must be rejected up front by `can_use_cuda_paged_qsa` and
/// `can_use_paged_qsa_batch`, falling back cleanly before any fused KV pool
/// write so both short dense prefill and single-token AR decode succeed and
/// match the generic reference logits.
#[test]
fn cuda_paged_qsa_topk_over_512_falls_back_cleanly_for_dense_prefill_and_decode() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let (_dir, gguf_path) = build_cuda_full_geometry_fixture();
    let open_overbudget_paged = || {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut config = gguf::config(&store).unwrap();
        assert_eq!(config.kv_format, mlx_core::transformer::KvFormat::Bf16);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.indexer_compress_ratio, 4);
        config.indexer_budget = 4096; // topk = 1024 > 512
        let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
        go_live(&mut decoder, 0);
        let mut adapter = paged::create_with_blocks(&config, 8, 8).unwrap();
        adapter.begin_request(1).unwrap();
        decoder.paged = Some(adapter);
        decoder
    };

    let mut fast = open_overbudget_paged();
    let mut reference = open_overbudget_paged();

    with_cuda_qwen4_fast(true, || {
        assert!(
            !fast.can_use_cuda_paged_qsa(mlx_core::array::DType::BFloat16),
            "can_use_cuda_paged_qsa must reject topk = 1024 > 512 up front"
        );
        assert!(
            !fast.can_use_paged_qsa_batch(mlx_core::array::DType::BFloat16),
            "can_use_paged_qsa_batch CUDA arm must reject topk = 1024 > 512 up front"
        );
    });

    let assert_close = |label: &str, got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite");
        let mut max_diff = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in got.iter().zip(want.iter()) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            diff_sq += f64::from(d) * f64::from(d);
            ref_sq += f64::from(b) * f64::from(b);
        }
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt() as f32;
        assert!(
            rel <= 0.015,
            "{label}: rel={rel:.5} max_diff={max_diff:.5} > 0.015"
        );
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i)
        };
        let ga = argmax(got);
        let wa = argmax(want);
        assert!(
            ga == wa || (want[wa] - want[ga]).abs() <= 2.0 * max_diff,
            "{label}: argmax mismatch got={ga} want={wa}"
        );
    };

    // 1. Short dense prefill (16 tokens << 4096) must fall back cleanly.
    let prompt: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % 64) as u32).collect();
    let fast_prefill = with_cuda_qwen4_fast(true, || fast.prefill_prompt(&prompt))
        .expect("dense prefill with topk=1024 must fall back cleanly without error");
    let ref_prefill = with_cuda_qwen4_fast(false, || reference.prefill_prompt(&prompt)).unwrap();
    assert_close(
        "topk=1024 dense prefill",
        &fast_prefill.to_float32().unwrap(),
        &ref_prefill.to_float32().unwrap(),
    );

    // 2. Two single-token AR decode steps must also fall back cleanly.
    for tok in [11u32, 29u32] {
        let fl = with_cuda_qwen4_fast(true, || fast.step(tok))
            .expect("single-token decode with topk=1024 must fall back cleanly without error");
        let rl = with_cuda_qwen4_fast(false, || reference.step(tok)).unwrap();
        assert_close(
            &format!("topk=1024 single-token AR tok={tok}"),
            &fl.to_float32().unwrap(),
            &rl.to_float32().unwrap(),
        );
    }

    // 3. Round-4 #1: exclusive & scheduled shared `cuda_tree_capable` MUST
    //    reject `indexer_budget = 4096` (`topk = 1024 > 512`) so exclusive
    //    DFlash2 turns fall back to the linear verifier instead of hitting the
    //    tree kernel.
    assert!(
        !with_cuda_qwen4_fast(true, || decoder::cuda_tree_capable(&fast)),
        "exclusive CUDA VerifyTree eligibility must decline indexer_budget=4096 (topk=1024 > 512)"
    );
}

/// Round-3 #2 regression: default CUDA paged `gather_window` must support
/// FP32 and FP16 activations cleanly against the BF16 paged KV pool without
/// falling through to the Metal stub.
#[test]
fn cuda_paged_gather_window_supports_fp32_and_fp16_activations() {
    use mlx_core::array::DType;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let path = fixture().join("bf16/paged");
    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let mut c = config::Config::parse(&raw).unwrap();
    c.kv_format = mlx_core::transformer::KvFormat::Bf16;
    let kh = c.num_key_value_heads;
    let hd = c.head_dim;
    let mut adapter = paged::create_fixture(&c).unwrap();
    adapter.begin_request(1).unwrap();
    let prefix_len = 40usize;
    let dummy_toks: Vec<u32> = (0..prefix_len as u32).collect();
    adapter.record_tokens(&dummy_toks).unwrap();
    let k_pre = MxArray::from_float32(
        &(0..kh * prefix_len * hd)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.0625)
            .collect::<Vec<_>>(),
        &[1, kh as i64, prefix_len as i64, hd as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let v_pre = MxArray::from_float32(
        &(0..kh * prefix_len * hd)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0625)
            .collect::<Vec<_>>(),
        &[1, kh as i64, prefix_len as i64, hd as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let k_store = k_pre
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap()
        .reshape(&[prefix_len as i64, kh as i64, hd as i64])
        .unwrap();
    let v_store = v_pre
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap()
        .reshape(&[prefix_len as i64, kh as i64, hd as i64])
        .unwrap();
    paged::write_rows(&mut adapter, 0, &k_store, &v_store, 0, 0).unwrap();
    adapter.eval_pending_pool_writes().unwrap();

    let fresh_len = 4usize;
    let selected = MxArray::from_int32(&[0, 31, 32, 39, 40, 43], &[6]).unwrap();
    for dtype in [DType::Float32, DType::Float16] {
        let fk = MxArray::from_float32(
            &(0..kh * fresh_len * hd)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
                .collect::<Vec<_>>(),
            &[1, kh as i64, fresh_len as i64, hd as i64],
        )
        .unwrap()
        .astype(dtype)
        .unwrap();
        let fv = MxArray::from_float32(
            &(0..kh * fresh_len * hd)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
                .collect::<Vec<_>>(),
            &[1, kh as i64, fresh_len as i64, hd as i64],
        )
        .unwrap()
        .astype(dtype)
        .unwrap();
        let (gk, gv) = paged::gather_window(&adapter, 0, &selected, &fk, &fv, prefix_len)
            .expect("CUDA paged gather_window must succeed for FP32/FP16 activations");
        assert_eq!(gk.dtype().unwrap(), dtype);
        assert_eq!(gv.dtype().unwrap(), dtype);
        assert_eq!(gk.shape().unwrap().as_ref(), &[1, kh as i64, 6, hd as i64]);
        assert_eq!(gv.shape().unwrap().as_ref(), &[1, kh as i64, 6, hd as i64]);
        let got_k = gk.astype(DType::Float32).unwrap().to_float32().unwrap();
        let got_v = gv.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert!(got_k.iter().all(|v| v.is_finite()));
        assert!(got_v.iter().all(|v| v.is_finite()));
    }
}

/// Round-4 #2 regression: rolling BF16 decode checkpoints must preflight room
/// and live headroom BEFORE calling `decoder.cell()` (avoiding a 115 MiB alloc
/// + sync eval when memory is tight) while allowing generation to continue.
#[test]
fn cuda_rolling_bf16_checkpoint_preflights_before_allocating_cell() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let mut inner = lanes::direct_inner();
    assert_eq!(
        inner.decoder.config.kv_format,
        mlx_core::transformer::KvFormat::Bf16
    );
    assert!(inner.design_b_bf16_enabled());
    inner.activate_paged_seq(1).unwrap();
    let prompt: Vec<u32> = (0..32).map(|i| ((i * 5 + 1) % 64) as u32).collect();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let _ = inner
        .paged_prefill(
            &prompt,
            &prefix,
            mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    assert_eq!(inner.decoder.history.len(), 32);

    // Tight host memory: zero free bytes -> preflight MUST refuse before
    // constructing `Cell` (incrementing `refused_live`, no checkpoint stored).
    let tight = memory::HostMemory {
        physical: 128 << 30,
        free: 0,
        file: 0,
        ..memory::HostMemory::default()
    };
    let before_refused = inner.prefix_states.counters.refused_live;
    let before_pub = inner.prefix_states.counters.published;
    {
        let _host = memory::scoped_test_host(tight);
        assert!(
            !inner.preflight_bf16_decode_checkpoint(1, 32),
            "preflight must reject rolling BF16 checkpoint under tight host memory"
        );
        inner.maybe_capture_bf16_decode_checkpoint(1);
    }
    assert!(
        inner.prefix_states.counters.refused_live > before_refused,
        "tight host memory must increment refused_live"
    );
    assert_eq!(
        inner.prefix_states.counters.published, before_pub,
        "tight host memory must not publish a rolling checkpoint"
    );
    // Generation still continues cleanly after refused checkpoint.
    let next = inner.decoder.step(7).unwrap();
    assert!(next.to_float32().unwrap().iter().all(|v| v.is_finite()));
}

/// Fix 4 regression: on CUDA, `state_fits_live_for_store` and
/// `preflight_bf16_decode_checkpoint` must not black out on `prefixRefusedLive`
/// when `active <= limit` and `host.available()` dips slightly below
/// `DIRECT_TURN_FLOOR` (`> 0`):
/// 1. Replacing an existing rolling decode checkpoint (`host_net == 0`) passes
///    with zero `refused_live`.
/// 2. Positive net growth recovers when MLX's CUDA freelist (`cache_memory_bytes`)
///    covers the shortfall via `clear_cache()`, and refuses when cache is empty.
/// 3. Synthetic OOM (`free == 0, file == 0`) and `active + active_need > limit`
///    remain strictly refused.
#[test]
fn cuda_state_fits_live_for_store_handles_zero_net_and_freelist_reclaim() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let mut inner = lanes::direct_inner();
    assert!(inner.design_b_bf16_enabled());
    inner.activate_paged_seq(1).unwrap();
    let prompt: Vec<u32> = (0..32).map(|i| ((i * 5 + 1) % 64) as u32).collect();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let _ = inner
        .paged_prefill(
            &prompt,
            &prefix,
            mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();

    // Capture an initial rolling BF16 checkpoint at depth 32 under ample host memory.
    {
        let _host = memory::scoped_fixture_host();
        assert!(inner.preflight_bf16_decode_checkpoint(1, 32));
        inner.maybe_capture_bf16_decode_checkpoint(1);
    }
    assert_eq!(inner.prefix_states.counters.published, 1);

    // Advance 32 decoded tokens to depth 64 so seq 1 replaces its own depth-32 checkpoint.
    for step in 0..32u32 {
        let tok = (step * 3 + 7) % 64;
        let _ = inner.decoder.step(tok).unwrap();
    }
    assert_eq!(inner.decoder.history.len(), 64);

    // 1. Host available dips 256 MiB below `DIRECT_TURN_FLOOR` (still > 0), while
    //    `active <= limit`: replacing seq 1's own rolling checkpoint (`host_net == 0`)
    //    must succeed with zero `refused_live`.
    let dipped = memory::HostMemory {
        physical: 128 << 30,
        free: memory::DIRECT_TURN_FLOOR - (256 << 20),
        file: 0,
        ..memory::HostMemory::default()
    };
    let refused_before = inner.prefix_states.counters.refused_live;
    {
        let _host = memory::scoped_test_host(dipped);
        assert!(
            inner.preflight_bf16_decode_checkpoint(1, 64),
            "zero-net rolling checkpoint replacement must pass when host.available() > 0 and active <= limit"
        );
        inner.maybe_capture_bf16_decode_checkpoint(1);
    }
    assert_eq!(
        inner.prefix_states.counters.refused_live, refused_before,
        "zero-net replacement must not increment refused_live"
    );
    assert_eq!(inner.prefix_states.counters.published, 2);

    // 2. Synthetic OOM (`free == 0, file == 0`) and low-RAM (`free < 1 GiB`) stay
    //    strictly refused even at `cell_net == 0`.
    let oom = memory::HostMemory {
        physical: 128 << 30,
        free: 0,
        file: 0,
        ..memory::HostMemory::default()
    };
    {
        let _host = memory::scoped_test_host(oom);
        assert!(
            !inner.state_fits_live_for_store(0, 0, 0),
            "free == 0, file == 0 must still refuse even for zero-net stores"
        );
    }
    let below_one_gib = memory::HostMemory {
        physical: 128 << 30,
        free: (1 << 30) - (1 << 20),
        file: 0,
        ..memory::HostMemory::default()
    };
    {
        let _host = memory::scoped_test_host(below_one_gib);
        assert!(
            !inner.state_fits_live_for_store(0, 0, 0),
            "host.available() < 1 GiB must refuse even for cell_net == 0"
        );
    }

    // 3. Positive cell growth below `DIRECT_TURN_FLOOR`: refuses when CUDA cache is
    //    empty, credits MLX's reusable CUDA freelist WITHOUT calling `clear_cache()`
    //    when `host.available() >= 1 GiB`, and still refuses when `host.available() < 1 GiB`.
    mlx_core::array::memory::synchronize_and_clear_cache();
    {
        let _host = memory::scoped_test_host(dipped);
        assert!(
            !inner.state_fits_live_for_store(1 << 20, 1 << 20, 1 << 20),
            "positive cell growth with empty CUDA freelist below floor must still refuse"
        );
    }
    // Seed MLX's CUDA freelist with a materialized & dropped 32 MiB buffer.
    {
        let scratch =
            MxArray::zeros(&[8 * 1024 * 1024], Some(mlx_core::array::DType::Float32)).unwrap();
        scratch.eval();
    }
    let seeded_cache = mlx_core::array::memory::cache_memory_bytes();
    if seeded_cache >= (16 << 20) {
        let near_floor = memory::HostMemory {
            physical: 128 << 30,
            free: memory::DIRECT_TURN_FLOOR.saturating_sub(seeded_cache / 2),
            file: 0,
            ..memory::HostMemory::default()
        };
        let clears_before = mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS.with(|c| c.get());
        {
            let _host = memory::scoped_test_host(near_floor);
            assert!(
                inner.state_fits_live_for_store(1 << 20, 1 << 20, 1 << 20),
                "positive cell growth must credit MLX CUDA freelist when host.available() >= 1 GiB"
            );
        }
        let clears_after = mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS.with(|c| c.get());
        assert_eq!(
            clears_after, clears_before,
            "state_fits_live_for_store must NEVER call clear_cache() mid-prefill on CUDA"
        );
        // Even with a seeded CUDA freelist, `< 1 GiB` physical RAM stays refused.
        {
            let _host = memory::scoped_test_host(below_one_gib);
            assert!(
                !inner.state_fits_live_for_store(1 << 20, 1 << 20, 1 << 20),
                "host.available() < 1 GiB must refuse positive cell growth even with cached freelist"
            );
        }
    }

    // 4. `active + active_need > limit` stays strictly refused even with ample host RAM.
    inner.decoder.weights.set_active_ceiling(1);
    {
        let _host = memory::scoped_fixture_host();
        assert!(
            !inner.state_fits_live_for_store(1024, 0, 0),
            "active_limit violation must never be bypassed"
        );
    }
}

/// Codex Class-(b) regression (`task-1607`): two overlapping live Design B
/// turns (`seq_a`, `seq_b`) with identical tokens and cache salt can share the
/// same rolling decode checkpoint `(id, pub_id, depth)`:
/// (a) when `seq_a` aborts (`discard_bf16_decode_checkpoint`), `id` stays alive
///     and `seq_b` promotes it to durable `Ordinary` on close;
/// (b) when `seq_a` advances to a deeper checkpoint, `preflight` does NOT
///     credit `id` as `own_retired` while `seq_b` still references it, and
///     storing `seq_a`'s deeper checkpoint keeps `id` alive for `seq_b` to
///     promote on close;
/// (c) when both `seq_a` and `seq_b` abort (or both advance), `id` IS retired
///     and removed from `store` with zero leak.
#[test]
fn cuda_shared_rolling_bf16_checkpoint_survives_peer_abort_and_advance_until_last_ref_drops() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let prompt: Vec<u32> = (0..32).map(|i| ((i * 5 + 3) % 64) as u32).collect();

    let setup_shared = || {
        let mut inner = lanes::direct_inner();
        assert!(inner.design_b_bf16_enabled());
        let _host = memory::scoped_fixture_host();
        for seq in [1u32, 2u32] {
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
            let _ = inner
                .paged_prefill(
                    &prompt,
                    &prefix,
                    mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu),
                )
                .unwrap();
            inner.maybe_capture_bf16_decode_checkpoint(seq);
        }
        let cp_1 = inner
            .prefix_states
            .decode_tracks
            .get(&1)
            .and_then(|t| t.checkpoint)
            .expect("seq 1 must hold a rolling checkpoint at depth 32");
        let cp_2 = inner
            .prefix_states
            .decode_tracks
            .get(&2)
            .and_then(|t| t.checkpoint)
            .expect("seq 2 must share the same rolling checkpoint at depth 32");
        assert_eq!(
            cp_1, cp_2,
            "identical overlapping turns must share (id, pub, depth)"
        );
        assert_eq!(
            inner.prefix_states.counters.published, 1,
            "sharing an existing RAM checkpoint must not double-count published"
        );
        assert!(inner.prefix_states.store.get(cp_1.0).unwrap().checkpoint());
        (inner, cp_1.0)
    };

    // (a) `seq 1` aborts -> shared checkpoint stays alive and `seq 2` promotes it on close.
    {
        let (mut inner, cp_id) = setup_shared();
        let _host = memory::scoped_fixture_host();
        inner.discard_bf16_decode_checkpoint(1);
        assert_eq!(
            inner.prefix_states.counters.retired, 0,
            "aborting seq 1 must not retire checkpoint still referenced by seq 2"
        );
        assert!(
            inner
                .prefix_states
                .store
                .get(cp_id)
                .is_some_and(|e| e.checkpoint()),
            "shared checkpoint must stay live for seq 2"
        );
        inner.activate_paged_seq(2).unwrap();
        inner.finalize_paged_turn(true, 0);
        assert_eq!(inner.prefix_states.counters.retired, 0);
        let promoted = inner
            .prefix_states
            .store
            .get(cp_id)
            .expect("seq 2 must promote shared checkpoint on turn close");
        assert!(
            !promoted.checkpoint(),
            "promoted checkpoint must become durable Ordinary"
        );
    }

    // (b) `seq 1` advances to depth 64 -> preflight must not credit shared `cp_32` as
    //     `own_retired`, and storing `cp_64` must keep `cp_32` alive for `seq 2` to promote.
    {
        let (mut inner, cp_32) = setup_shared();
        inner.activate_paged_seq(1).unwrap();
        for step in 0..32u32 {
            let tok = (step * 7 + 11) % 64;
            let _ = inner.decoder.step(tok).unwrap();
        }
        assert_eq!(inner.decoder.history.len(), 64);

        // Under dipped RAM (< DIRECT_TURN_FLOOR) with empty CUDA cache, preflight MUST
        // refuse because `cp_32` is shared with `seq 2` and therefore NOT freed!
        mlx_core::array::memory::synchronize_and_clear_cache();
        let dipped = memory::HostMemory {
            physical: 128 << 30,
            free: memory::DIRECT_TURN_FLOOR - (256 << 20),
            file: 0,
            ..memory::HostMemory::default()
        };
        {
            let _host = memory::scoped_test_host(dipped);
            assert!(
                !inner.preflight_bf16_decode_checkpoint(1, 64),
                "preflight must not credit shared checkpoint bytes as own_retired while peer seq 2 holds it"
            );
        }

        // Under ample RAM, advancing `seq 1` to depth 64 must keep `cp_32` alive for `seq 2`.
        {
            let _host = memory::scoped_fixture_host();
            inner.maybe_capture_bf16_decode_checkpoint(1);
        }
        let cp_64 = inner
            .prefix_states
            .decode_tracks
            .get(&1)
            .and_then(|t| t.checkpoint)
            .expect("seq 1 must advance to depth-64 checkpoint")
            .0;
        assert_ne!(cp_64, cp_32);
        assert_eq!(
            inner.prefix_states.counters.retired, 0,
            "advancing seq 1 must not retire cp_32 while seq 2 still references it"
        );
        assert!(
            inner
                .prefix_states
                .store
                .get(cp_32)
                .is_some_and(|e| e.checkpoint())
        );

        {
            let _host = memory::scoped_fixture_host();
            inner.activate_paged_seq(2).unwrap();
            inner.finalize_paged_turn(true, 0);
        }
        assert!(
            inner
                .prefix_states
                .store
                .get(cp_32)
                .is_some_and(|e| !e.checkpoint()),
            "seq 2 must still promote cp_32 to Ordinary after seq 1 advanced"
        );
    }

    // (c1) Both `seq 1` and `seq 2` abort -> `cp_32` IS retired once the last reference drops.
    {
        let (mut inner, cp_32) = setup_shared();
        inner.discard_bf16_decode_checkpoint(1);
        assert_eq!(inner.prefix_states.counters.retired, 0);
        assert!(inner.prefix_states.store.get(cp_32).is_some());

        inner.discard_bf16_decode_checkpoint(2);
        assert_eq!(
            inner.prefix_states.counters.retired, 1,
            "dropping the final reference must retire the shared checkpoint"
        );
        assert!(
            inner.prefix_states.store.get(cp_32).is_none(),
            "retired checkpoint must be removed from store with zero leak"
        );
    }

    // (c2) Both `seq 1` and `seq 2` advance past depth 32 -> `cp_32` IS retired when the
    //      second turn advances.
    {
        let (mut inner, cp_32) = setup_shared();
        let _host = memory::scoped_fixture_host();
        for (seq, seed) in [(1u32, 13u32), (2u32, 17u32)] {
            inner.activate_paged_seq(seq).unwrap();
            for step in 0..32u32 {
                let tok = (step * seed + 1) % 64;
                let _ = inner.decoder.step(tok).unwrap();
            }
            inner.maybe_capture_bf16_decode_checkpoint(seq);
        }
        assert_eq!(
            inner.prefix_states.counters.retired, 1,
            "cp_32 must be retired once both sharing turns advance past depth 32"
        );
        assert!(
            inner.prefix_states.store.get(cp_32).is_none(),
            "cp_32 must be removed from store once no turn references it"
        );
    }
}

// === Qwen4-35B-A3B: qwen4_moe config, native 1M context, fused GGUF weights, inline MTP ===

fn encode_q8_0_matrix(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0, "Q8_0 requires width multiple of 32");
    let mut out = Vec::with_capacity((values.len() / 32) * 34);
    for block in values.as_chunks::<32>().0 {
        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs == 0.0 {
            0.0f32
        } else {
            max_abs / 127.0
        };
        let d_f16 = half::f16::from_f32(scale);
        let d = d_f16.to_f32();
        out.extend_from_slice(&d_f16.to_bits().to_le_bytes());
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        for &v in block {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn make_q5k_bytes(rows: usize, width: usize, seed: u64) -> Vec<u8> {
    assert_eq!(width % 256, 0, "Q5_K requires width multiple of 256");
    let blocks = rows * (width / 256);
    let mut out = Vec::with_capacity(blocks * 176);
    let mut state = seed;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    for b in 0..blocks {
        let d = half::f16::from_f32(0.01 + ((b % 7) as f32) * 0.002);
        let dmin = half::f16::from_f32(0.005 + ((b % 5) as f32) * 0.001);
        out.extend_from_slice(&d.to_bits().to_le_bytes());
        out.extend_from_slice(&dmin.to_bits().to_le_bytes());
        for _ in 0..172 {
            out.push(next_u8());
        }
    }
    out
}

#[test]
fn qwen4_moe_config_and_native_1m_context() {
    let base: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture().join("bf16/paged/config.json")).unwrap())
            .unwrap();
    for model_type in ["qwen4_moe", "qwen4_moe_text"] {
        let mut raw = base.clone();
        raw["model_type"] = serde_json::json!(model_type);
        raw["text_config"]["max_position_embeddings"] = serde_json::json!(1_048_576);
        let mut cfg = config::Config::parse(&raw).unwrap();
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        let parsed =
            mlx_core::nn::rope_scaling::max_context_option("Qwen4Exp", Some(1_048_576)).unwrap();
        assert_eq!(parsed, Some(1_048_576));
        load_plan::serve_context("Qwen4Exp", &mut cfg, parsed).unwrap();
        assert!(!cfg.rope_scaling.yarn());
        assert_eq!(cfg.served_context_tokens(), 1_048_576);
        let err = load_plan::serve_context("Qwen4Exp", &mut cfg, Some(1_048_577)).unwrap_err();
        assert!(
            err.reason.contains("1048576"),
            "unexpected error for >1M context: {}",
            err.reason
        );
    }
    let mut bad = base;
    bad["model_type"] = serde_json::json!("qwen4_unknown");
    assert!(config::Config::parse(&bad).is_err());
}

#[test]
fn qwen4exp_gguf_config_with_block_count_41_and_inline_mtp_40() {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let _host = memory::scoped_fixture_host();
    let root = std::env::temp_dir().join(format!("qwen4-blk41-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();

    let mut ratios = Vec::with_capacity(41);
    for _ in 0..10 {
        ratios.extend([0u32, 0, 0, 4]);
    }
    ratios.push(4);
    assert_eq!(ratios.len(), 41);

    let base_meta = |nextn: u32| -> Vec<(&str, GgufMetaValue)> {
        vec![
            (
                "general.architecture",
                GgufMetaValue::String("qwen4exp".into()),
            ),
            ("qwen4exp.embedding_length", GgufMetaValue::Uint32(32)),
            ("qwen4exp.block_count", GgufMetaValue::Uint32(41)),
            (
                "qwen4exp.nextn_predict_layers",
                GgufMetaValue::Uint32(nextn),
            ),
            ("qwen4exp.attention.head_count", GgufMetaValue::Uint32(4)),
            ("qwen4exp.attention.head_count_kv", GgufMetaValue::Uint32(2)),
            ("qwen4exp.attention.key_length", GgufMetaValue::Uint32(32)),
            ("qwen4exp.expert_count", GgufMetaValue::Uint32(4)),
            ("qwen4exp.expert_used_count", GgufMetaValue::Uint32(2)),
            (
                "qwen4exp.expert_feed_forward_length",
                GgufMetaValue::Uint32(16),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                GgufMetaValue::Uint32(16),
            ),
            ("qwen4exp.ssm.group_count", GgufMetaValue::Uint32(2)),
            ("qwen4exp.ssm.time_step_rank", GgufMetaValue::Uint32(4)),
            ("qwen4exp.ssm.state_size", GgufMetaValue::Uint32(8)),
            ("qwen4exp.ssm.inner_size", GgufMetaValue::Uint32(32)),
            ("qwen4exp.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
            ("qwen4exp.hyper_connection.count", GgufMetaValue::Uint32(4)),
            (
                "qwen4exp.hyper_connection.low_rank",
                GgufMetaValue::Uint32(8),
            ),
            ("qwen4exp.context_length", GgufMetaValue::Uint32(1_048_576)),
            ("qwen4exp.full_attention_interval", GgufMetaValue::Uint32(4)),
            (
                "qwen4exp.attention.indexer.head_count",
                GgufMetaValue::Uint32(2),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                GgufMetaValue::Uint32(16),
            ),
            ("qwen4exp.attention.indexer.top_k", GgufMetaValue::Uint32(8)),
            (
                "qwen4exp.attention.compress_ratios",
                GgufMetaValue::ArrayU32(ratios.clone()),
            ),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                GgufMetaValue::Float32(1e-6),
            ),
            ("qwen4exp.rope.dimension_count", GgufMetaValue::Uint32(8)),
            ("qwen4exp.rope.freq_base", GgufMetaValue::Float32(1e7)),
            ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
            ("qwen4exp.ple.conv_kernel", GgufMetaValue::Uint32(4)),
            ("qwen4exp.ple.ngram_size", GgufMetaValue::Uint32(3)),
            ("qwen4exp.ple.heads_per_ngram", GgufMetaValue::Uint32(2)),
            ("qwen4exp.ple.eos_token_id", GgufMetaValue::Uint32(2)),
            (
                "qwen4exp.ple.head_vocab_sizes",
                GgufMetaValue::ArrayU32(vec![19, 19, 19, 19]),
            ),
        ]
    };

    let tok_bytes = vec![0u8; 64 * 32 * 4];
    let ple_bytes = vec![0u8; 76 * 8 * 4];
    let eh_bytes = vec![0u8; 32 * 64 * 4];
    let q5k_hc_bytes = make_q5k_bytes(12, 256, 7);
    let q5k_exp_bytes = make_q5k_bytes(2 * 4, 256, 13);

    // 1. With inline blk.40 tensors (including Q5_K hc_attn_down_inject + Q5_K experts).
    let with_mtp = root.join("with_mtp.gguf");
    let meta1 = base_meta(1);
    std::fs::write(
        &with_mtp,
        build_minimal_gguf(
            &meta1,
            &[
                (
                    "token_embd.weight",
                    &[32, 64],
                    GgufTensorType::F32,
                    &tok_bytes,
                ),
                (
                    "per_layer_token_embd.weight",
                    &[8, 76],
                    GgufTensorType::F32,
                    &ple_bytes,
                ),
                (
                    "blk.40.nextn.eh_proj.weight",
                    &[64, 32],
                    GgufTensorType::F32,
                    &eh_bytes,
                ),
                (
                    "blk.40.hc_attn_down_inject.weight",
                    &[256, 12],
                    GgufTensorType::Q5K,
                    &q5k_hc_bytes,
                ),
                (
                    "blk.40.ffn_gate_exps.weight",
                    &[256, 4, 2],
                    GgufTensorType::Q5K,
                    &q5k_exp_bytes,
                ),
                (
                    "blk.40.ffn_up_exps.weight",
                    &[256, 4, 2],
                    GgufTensorType::Q5K,
                    &q5k_exp_bytes,
                ),
                (
                    "blk.40.ffn_down_exps.weight",
                    &[256, 4, 2],
                    GgufTensorType::Q5K,
                    &q5k_exp_bytes,
                ),
            ],
        ),
    )
    .unwrap();

    let mut store = weights::Store::open_fixture(&with_mtp, None).unwrap();
    assert_eq!(store.inline_mtp_block, Some(40));
    let cfg = gguf::config(&store).unwrap();
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.layer_types.len(), 40);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert!(cfg.linear(0) && cfg.linear(1) && cfg.linear(2) && !cfg.linear(3));
    assert!(cfg.linear(38) && !cfg.linear(39));

    // Q5_K blk.40.hc_attn_down_inject split cleanly into down [8, 256] + inject [4, 256].
    assert!(
        !store
            .tensors
            .contains_key("blk.40.hc_attn_down_inject.weight")
    );
    assert_eq!(
        store
            .descriptor("blk.40.hc_attn_down.weight")
            .unwrap()
            .shape,
        vec![8, 256]
    );
    assert_eq!(
        store
            .descriptor("blk.40.hc_attn_inject.weight")
            .unwrap()
            .shape,
        vec![4, 256]
    );
    // Demand reads on the split Q5_K descriptors succeed without hot banks.
    assert_eq!(
        store
            .dense("blk.40.hc_attn_down.weight")
            .unwrap()
            .shape()
            .unwrap()
            .as_ref(),
        &[8, 256]
    );
    assert_eq!(
        store
            .dense("blk.40.hc_attn_inject.weight")
            .unwrap()
            .shape()
            .unwrap()
            .as_ref(),
        &[4, 256]
    );

    // Auxiliary isolation: blk.40.* excluded from trunk hot_bytes, projection banks, and direct sets.
    assert!(store.is_auxiliary("blk.40.nextn.eh_proj.weight"));
    assert!(store.is_auxiliary("blk.40.hc_attn_down.weight"));
    assert!(store.is_auxiliary("blk.40.ffn_gate_exps.weight"));
    assert!(!store.is_auxiliary("blk.39.ffn_gate_exps.weight"));
    assert_eq!(store.hot_bytes().unwrap(), 0);

    // Native Q5_K MTP expert banks install without re-quantizing to affine Q8_0.
    let est = store.mtp_bank_estimate().unwrap();
    let built = store.prepare_fixture_mtp_expert_banks().unwrap();
    assert!(built > 0);
    assert_eq!(built, est);
    assert_eq!(store.mtp_bank_bytes().unwrap(), built);
    let gate_bank = store.resident_bank("blk.40.ffn_gate_exps.weight").unwrap();
    assert_eq!(gate_bank.mode, "q5k");
    assert_eq!(gate_bank.bits, 5);
    assert_eq!(gate_bank.group, 32);

    // 2. Stripped GGUF (metadata block_count=41, nextn=1, no blk.40.* tensors): valid text-only.
    let stripped = root.join("stripped.gguf");
    std::fs::write(
        &stripped,
        build_minimal_gguf(
            &meta1,
            &[
                (
                    "token_embd.weight",
                    &[32, 64],
                    GgufTensorType::F32,
                    &tok_bytes,
                ),
                (
                    "per_layer_token_embd.weight",
                    &[8, 76],
                    GgufTensorType::F32,
                    &ple_bytes,
                ),
            ],
        ),
    )
    .unwrap();
    let stripped_store = weights::Store::open_fixture(&stripped, None).unwrap();
    assert_eq!(stripped_store.inline_mtp_block, None);
    let stripped_cfg = gguf::config(&stripped_store).unwrap();
    assert_eq!(stripped_cfg.num_hidden_layers, 40);
    assert!(!auxiliary::validate_mtp(&stripped_store, &stripped_cfg).unwrap());

    // 3. Unsupported nextn_predict_layers = 2 is rejected.
    let bad_nextn = root.join("bad_nextn.gguf");
    let meta2 = base_meta(2);
    std::fs::write(
        &bad_nextn,
        build_minimal_gguf(
            &meta2,
            &[(
                "token_embd.weight",
                &[32, 64],
                GgufTensorType::F32,
                &tok_bytes,
            )],
        ),
    )
    .unwrap();
    assert!(weights::Store::open_fixture(&bad_nextn, None).is_err());

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn qwen4_fused_gguf_weights_split_order_and_forward_parity() {
    use mlx_core::array::DType;
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let _host = memory::scoped_fixture_host();
    let root = std::env::temp_dir().join(format!("qwen4-fused-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();

    // Part A: 64-aligned Q8_0 hc_attn_down_inject ([68, 128]) splits into
    // Tiled64-eligible down ([64, 128]) + dense BF16 inject ([4, 128]).
    let hc_rows_down = 64usize;
    let hc_rows_inj = 4usize;
    let hc_width = 128usize;
    let down_f32: Vec<f32> = (0..hc_rows_down * hc_width)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
        .collect();
    let inj_f32: Vec<f32> = (0..hc_rows_inj * hc_width)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let mut fused_hc_q8 = encode_q8_0_matrix(&down_f32);
    fused_hc_q8.extend_from_slice(&encode_q8_0_matrix(&inj_f32));
    let hc_path = root.join("hc_split.gguf");
    std::fs::write(
        &hc_path,
        build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen4exp".into()),
                ),
                ("qwen4exp.hyper_connection.count", GgufMetaValue::Uint32(4)),
                (
                    "qwen4exp.hyper_connection.low_rank",
                    GgufMetaValue::Uint32(64),
                ),
            ],
            &[(
                "blk.0.hc_attn_down_inject.weight",
                &[hc_width as u64, (hc_rows_down + hc_rows_inj) as u64],
                GgufTensorType::Q8_0,
                &fused_hc_q8,
            )],
        ),
    )
    .unwrap();
    let mut hc_store = weights::Store::open_fixture(&hc_path, None).unwrap();
    assert!(
        !hc_store
            .tensors
            .contains_key("blk.0.hc_attn_down_inject.weight")
    );
    assert_eq!(
        hc_store
            .descriptor("blk.0.hc_attn_down.weight")
            .unwrap()
            .shape,
        vec![64, 128]
    );
    assert_eq!(
        hc_store
            .descriptor("blk.0.hc_attn_inject.weight")
            .unwrap()
            .shape,
        vec![4, 128]
    );
    // Demand read before prepare_fixture_hot matches source values.
    let uncached_inj = hc_store
        .dense("blk.0.hc_attn_inject.weight")
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    for (&got, &want) in uncached_inj.iter().zip(inj_f32.iter()) {
        assert!((got - want).abs() < 0.02, "got={got} want={want}");
    }
    hc_store.prepare_fixture_hot().unwrap();
    let inj_bank = hc_store
        .resident_bank("blk.0.hc_attn_inject.weight")
        .unwrap();
    assert!(
        inj_bank.bf16_matrix().unwrap().is_some(),
        "quantized hc_*_inject must be dequantized once to BF16 for fused hc_down_inject"
    );
    let down_bank = hc_store.resident_bank("blk.0.hc_attn_down.weight").unwrap();
    if weights::residency::tiled64_enabled() {
        assert!(
            down_bank.is_tiled64_q8(),
            "split 64-aligned Q8_0 hc_*_down must repack into Tiled64 Q8_0"
        );
    }

    // Part B: Full 4-layer model parity between unfused GGUF and fused GGUF
    // (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha` [beta FIRST, alpha SECOND],
    // `F16` `ple_conv1d.weight`).
    let source_path = fixture().join("bf16/paged/model.gguf");
    let source = parse_gguf(&source_path).unwrap();
    let source_bytes = std::fs::read(&source_path).unwrap();

    let raw_bytes = |name: &str| -> (Vec<u64>, GgufTensorType, Vec<u8>) {
        let t = source
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name} in fixture"));
        let start = usize::try_from(source.data_offset + t.offset).unwrap();
        let end = start + usize::try_from(t.data_size().unwrap()).unwrap();
        (
            t.dims.clone(),
            t.tensor_type,
            source_bytes[start..end].to_vec(),
        )
    };
    let read_f32 = |name: &str| -> (Vec<u64>, Vec<f32>) {
        let (dims, ty, bytes) = raw_bytes(name);
        let vals: Vec<f32> = match ty {
            GgufTensorType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            GgufTensorType::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect(),
            other => panic!("unexpected fixture dtype {other:?} for {name}"),
        };
        (dims, vals)
    };

    // Asymmetric alpha vs beta values so swapping [beta, alpha] fails loudly.
    let alpha_f32: Vec<f32> = (0..4 * 32)
        .map(|i| 0.35 + ((i % 13) as f32) * 0.04)
        .collect();
    let beta_f32: Vec<f32> = (0..4 * 32)
        .map(|i| -0.95 - ((i % 11) as f32) * 0.07)
        .collect();
    let alpha_q8 = encode_q8_0_matrix(&alpha_f32);
    let beta_q8 = encode_q8_0_matrix(&beta_f32);
    let mut beta_alpha_q8 = Vec::with_capacity(beta_q8.len() + alpha_q8.len());
    beta_alpha_q8.extend_from_slice(&beta_q8);
    beta_alpha_q8.extend_from_slice(&alpha_q8);
    let mut swapped_alpha_beta_q8 = Vec::with_capacity(beta_q8.len() + alpha_q8.len());
    swapped_alpha_beta_q8.extend_from_slice(&alpha_q8);
    swapped_alpha_beta_q8.extend_from_slice(&beta_q8);

    let meta_owned: Vec<(String, GgufMetaValue)> = source
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let meta_refs: Vec<(&str, GgufMetaValue)> = meta_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();

    let mut unfused_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    let mut fused_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    let mut swapped_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();

    for t in &source.tensors {
        let name = t.name.as_str();
        if name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_ffn_down.weight") {
            let inject_name = name.replace("_down.weight", "_inject.weight");
            let fused_name = name.replace("_down.weight", "_down_inject.weight");
            let (d_dims, d_vals) = read_f32(name);
            let (i_dims, i_vals) = read_f32(&inject_name);
            let d_q8 = encode_q8_0_matrix(&d_vals);
            let i_q8 = encode_q8_0_matrix(&i_vals);
            let mut both = Vec::with_capacity(d_q8.len() + i_q8.len());
            both.extend_from_slice(&d_q8);
            both.extend_from_slice(&i_q8);
            unfused_tensors.push((name.into(), d_dims.clone(), GgufTensorType::Q8_0, d_q8));
            unfused_tensors.push((inject_name, i_dims.clone(), GgufTensorType::Q8_0, i_q8));
            fused_tensors.push((
                fused_name.clone(),
                vec![d_dims[0], d_dims[1] + i_dims[1]],
                GgufTensorType::Q8_0,
                both.clone(),
            ));
            swapped_tensors.push((
                fused_name,
                vec![d_dims[0], d_dims[1] + i_dims[1]],
                GgufTensorType::Q8_0,
                both,
            ));
        } else if name.ends_with(".hc_attn_inject.weight")
            || name.ends_with(".hc_ffn_inject.weight")
        {
            continue;
        } else if name.ends_with(".attn_qkv.weight") {
            let gate_name = name.replace(".attn_qkv.weight", ".attn_gate.weight");
            let fused_name = name.replace(".attn_qkv.weight", ".attn_qkv_gate.weight");
            let (q_dims, q_vals) = read_f32(name);
            let (g_dims, g_vals) = read_f32(&gate_name);
            let q_q8 = encode_q8_0_matrix(&q_vals);
            let g_q8 = encode_q8_0_matrix(&g_vals);
            let mut both = Vec::with_capacity(q_q8.len() + g_q8.len());
            both.extend_from_slice(&q_q8);
            both.extend_from_slice(&g_q8);
            unfused_tensors.push((name.into(), q_dims.clone(), GgufTensorType::Q8_0, q_q8));
            unfused_tensors.push((gate_name, g_dims.clone(), GgufTensorType::Q8_0, g_q8));
            fused_tensors.push((
                fused_name.clone(),
                vec![q_dims[0], q_dims[1] + g_dims[1]],
                GgufTensorType::Q8_0,
                both.clone(),
            ));
            swapped_tensors.push((
                fused_name,
                vec![q_dims[0], q_dims[1] + g_dims[1]],
                GgufTensorType::Q8_0,
                both,
            ));
        } else if name.ends_with(".attn_gate.weight") {
            continue;
        } else if name.ends_with(".ssm_alpha.weight") {
            let beta_name = name.replace(".ssm_alpha.weight", ".ssm_beta.weight");
            let fused_name = name.replace(".ssm_alpha.weight", ".ssm_beta_alpha.weight");
            unfused_tensors.push((
                name.into(),
                vec![32, 4],
                GgufTensorType::Q8_0,
                alpha_q8.clone(),
            ));
            unfused_tensors.push((
                beta_name,
                vec![32, 4],
                GgufTensorType::Q8_0,
                beta_q8.clone(),
            ));
            fused_tensors.push((
                fused_name.clone(),
                vec![32, 8],
                GgufTensorType::Q8_0,
                beta_alpha_q8.clone(),
            ));
            swapped_tensors.push((
                fused_name,
                vec![32, 8],
                GgufTensorType::Q8_0,
                swapped_alpha_beta_q8.clone(),
            ));
        } else if name.ends_with(".ssm_beta.weight") {
            continue;
        } else if name.ends_with(".ple_conv1d.weight") {
            let (dims, vals) = read_f32(name);
            let f16_bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            // Reference uses the exact F16-rounded F32 values for bit-clean parity.
            let f32_rounded: Vec<u8> = vals
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_f32().to_le_bytes())
                .collect();
            unfused_tensors.push((name.into(), dims.clone(), GgufTensorType::F32, f32_rounded));
            fused_tensors.push((
                name.into(),
                dims.clone(),
                GgufTensorType::F16,
                f16_bytes.clone(),
            ));
            swapped_tensors.push((name.into(), dims, GgufTensorType::F16, f16_bytes));
        } else {
            let (dims, ty, bytes) = raw_bytes(name);
            unfused_tensors.push((name.into(), dims.clone(), ty, bytes.clone()));
            fused_tensors.push((name.into(), dims.clone(), ty, bytes.clone()));
            swapped_tensors.push((name.into(), dims, ty, bytes));
        }
    }

    let write_model = |filename: &str, list: &[(String, Vec<u64>, GgufTensorType, Vec<u8>)]| {
        let p = root.join(filename);
        let desc: Vec<_> = list
            .iter()
            .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
            .collect();
        std::fs::write(&p, build_minimal_gguf(&meta_refs, &desc)).unwrap();
        p
    };
    let unfused_path = write_model("unfused.gguf", &unfused_tensors);
    let fused_path = write_model("fused.gguf", &fused_tensors);
    let swapped_path = write_model("swapped.gguf", &swapped_tensors);

    // Verify F16 ple_conv1d promotes to F32 both uncached and in prepared hot banks.
    let mut ple_check = weights::Store::open_fixture(&fused_path, None).unwrap();
    assert_eq!(
        ple_check
            .dense("blk.1.ple_conv1d.weight")
            .unwrap()
            .dtype()
            .unwrap(),
        DType::Float32
    );
    ple_check.prepare_fixture_hot().unwrap();
    assert_eq!(
        ple_check
            .resident_bank("blk.1.ple_conv1d.weight")
            .unwrap()
            .values
            .dtype()
            .unwrap(),
        DType::Float32
    );

    let run = |path: &Path, hot: bool| -> (Vec<f32>, Vec<f32>) {
        let mut store = weights::Store::open_fixture(path, None).unwrap();
        if hot {
            store.prepare_fixture_hot().unwrap();
        }
        let cfg = gguf::config(&store).unwrap();
        let mut dec = decoder::Decoder::new(cfg, store).unwrap();
        let p = dec
            .prefill_chunk(&[1, 5, 9, 12], None, true)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let s = dec
            .step(7)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        (p, s)
    };

    for hot in [false, true] {
        let (want_p, want_s) = run(&unfused_path, hot);
        let (got_p, got_s) = run(&fused_path, hot);
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_diff(&got_p, &want_p) < 1e-3,
            "hot={hot} prefill fused vs unfused max_diff={}",
            max_diff(&got_p, &want_p)
        );
        assert!(
            max_diff(&got_s, &want_s) < 1e-3,
            "hot={hot} decode fused vs unfused max_diff={}",
            max_diff(&got_s, &want_s)
        );
        // Swapping [alpha, beta] order must diverge noticeably.
        let (bad_p, bad_s) = run(&swapped_path, hot);
        assert!(
            max_diff(&bad_p, &want_p).max(max_diff(&bad_s, &want_s)) > 1e-2,
            "swapped alpha/beta order must diverge from beta-first order"
        );
    }

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn qwen4_inline_gguf_mtp_auxiliary_isolation_validation_and_forward_parity() {
    use mlx_core::array::DType;
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let _host = memory::scoped_fixture_host();
    let root = std::env::temp_dir().join(format!("qwen4-inline-mtp-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();

    // Base 4-layer direct GGUF (layers 0..3; layer 3 is QSA, experts are 32-wide Q5_1).
    let base_path = root.join("base.gguf");
    let base_cfg = write_direct_gguf_fixture(&base_path);
    let base = parse_gguf(&base_path).unwrap();
    let base_bytes = std::fs::read(&base_path).unwrap();

    let h = base_cfg.hidden_size; // 32
    let hc = h * base_cfg.hc_count; // 64
    let lowrank = base_cfg.hc_lowrank; // 8
    let q_dim = base_cfg.num_attention_heads * base_cfg.head_dim; // 128
    let k_dim = base_cfg.num_key_value_heads * base_cfg.head_dim; // 64
    let ne = base_cfg.num_experts; // 4
    let moe_m = base_cfg.moe_intermediate_size; // 32
    let sh_m = base_cfg.shared_expert_intermediate_size; // 16
    let ih = base_cfg.indexer_n_heads; // 2
    let id = base_cfg.indexer_head_dim; // 16

    let mut metadata: Vec<(String, GgufMetaValue)> = base
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let set_meta = |meta: &mut Vec<(String, GgufMetaValue)>, key: &str, val: GgufMetaValue| {
        if let Some((_, cur)) = meta.iter_mut().find(|(k, _)| k == key) {
            *cur = val;
        } else {
            meta.push((key.into(), val));
        }
    };
    set_meta(
        &mut metadata,
        "qwen4exp.block_count",
        GgufMetaValue::Uint32(5),
    );
    set_meta(
        &mut metadata,
        "qwen4exp.nextn_predict_layers",
        GgufMetaValue::Uint32(1),
    );
    set_meta(
        &mut metadata,
        "qwen4exp.attention.compress_ratios",
        GgufMetaValue::ArrayU32(vec![0, 0, 0, 4, 4]),
    );

    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = base
        .tensors
        .iter()
        .map(|t| {
            let start = usize::try_from(base.data_offset + t.offset).unwrap();
            let end = start + usize::try_from(t.data_size().unwrap()).unwrap();
            (
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                base_bytes[start..end].to_vec(),
            )
        })
        .collect();

    // Deterministic non-trivial inline MTP weights for blk.4.* + blk.4.nextn.*.
    let det_f32 = |seed: usize, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let v =
                    ((i.wrapping_mul(37).wrapping_add(seed.wrapping_mul(17))) % 97) as f32 - 48.0;
                v * scale
            })
            .collect()
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let det_norm = |seed: usize, len: usize| -> Vec<u8> {
        f32_bytes(
            &(0..len)
                .map(|i| 0.8 + (((i + seed) % 13) as f32) * 0.05)
                .collect::<Vec<_>>(),
        )
    };

    // Asymmetric eh_proj: left half (`e_norm` cols 0..h) vs right half (`h_norm` cols h..2h)
    // have strongly distinct patterns so swapping [e_norm, h_norm] fails loudly.
    let mut eh_vals = vec![0.0f32; h * (2 * h)];
    for r in 0..h {
        for c in 0..h {
            eh_vals[r * (2 * h) + c] = 0.08 * ((((r * 7 + c * 3) % 19) as f32) - 4.0);
            eh_vals[r * (2 * h) + h + c] = -0.05 * ((((r * 11 + c * 5) % 17) as f32) - 11.0);
        }
    }
    let mtp_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = vec![
        (
            "blk.4.nextn.enorm.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            det_norm(1, h),
        ),
        (
            "blk.4.nextn.hnorm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            det_norm(2, hc),
        ),
        (
            "blk.4.nextn.eh_proj.weight".into(),
            vec![(2 * h) as u64, h as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&eh_vals),
        ),
        (
            "blk.4.nextn.hc_head_norm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            det_norm(3, hc),
        ),
        (
            "blk.4.nextn.hc_head_down.weight".into(),
            vec![hc as u64, lowrank as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(4, lowrank * hc, 0.008)),
        ),
        (
            "blk.4.nextn.hc_head_up.weight".into(),
            vec![lowrank as u64, hc as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(5, hc * lowrank, 0.01)),
        ),
        // Fused hc_attn_down_inject + hc_ffn_down_inject (Q8_0) inside inline MTP block!
        (
            "blk.4.hc_attn_norm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            det_norm(6, hc),
        ),
        (
            "blk.4.hc_attn_down_inject.weight".into(),
            vec![hc as u64, (lowrank + base_cfg.hc_count) as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(7, (lowrank + base_cfg.hc_count) * hc, 0.008)),
        ),
        (
            "blk.4.hc_attn_up.weight".into(),
            vec![lowrank as u64, hc as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(8, hc * lowrank, 0.01)),
        ),
        (
            "blk.4.hc_ffn_norm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            det_norm(9, hc),
        ),
        (
            "blk.4.hc_ffn_down_inject.weight".into(),
            vec![hc as u64, (lowrank + base_cfg.hc_count) as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(10, (lowrank + base_cfg.hc_count) * hc, 0.008)),
        ),
        (
            "blk.4.hc_ffn_up.weight".into(),
            vec![lowrank as u64, hc as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(11, hc * lowrank, 0.01)),
        ),
        (
            "blk.4.attn_q.weight".into(),
            vec![h as u64, (2 * q_dim) as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(12, 2 * q_dim * h, 0.008)),
        ),
        (
            "blk.4.attn_k.weight".into(),
            vec![h as u64, k_dim as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(13, k_dim * h, 0.008)),
        ),
        (
            "blk.4.attn_v.weight".into(),
            vec![h as u64, k_dim as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(14, k_dim * h, 0.008)),
        ),
        (
            "blk.4.attn_output.weight".into(),
            vec![q_dim as u64, h as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(15, h * q_dim, 0.008)),
        ),
        (
            "blk.4.attn_q_norm.weight".into(),
            vec![base_cfg.head_dim as u64],
            GgufTensorType::F32,
            det_norm(16, base_cfg.head_dim),
        ),
        (
            "blk.4.attn_k_norm.weight".into(),
            vec![base_cfg.head_dim as u64],
            GgufTensorType::F32,
            det_norm(17, base_cfg.head_dim),
        ),
        (
            "blk.4.indexer.q_proj.weight".into(),
            vec![h as u64, (ih * id) as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(18, ih * id * h, 0.01)),
        ),
        (
            "blk.4.indexer.k_proj.weight".into(),
            vec![h as u64, id as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(19, id * h, 0.01)),
        ),
        (
            "blk.4.indexer.q_norm.weight".into(),
            vec![id as u64],
            GgufTensorType::F32,
            det_norm(20, id),
        ),
        (
            "blk.4.indexer.k_norm.weight".into(),
            vec![id as u64],
            GgufTensorType::F32,
            det_norm(21, id),
        ),
        (
            "blk.4.ffn_gate_inp.weight".into(),
            vec![h as u64, ne as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(22, ne * h, 0.02)),
        ),
        (
            "blk.4.ffn_gate_exps.weight".into(),
            vec![h as u64, moe_m as u64, ne as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(23, ne * moe_m * h, 0.008)),
        ),
        (
            "blk.4.ffn_up_exps.weight".into(),
            vec![h as u64, moe_m as u64, ne as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(24, ne * moe_m * h, 0.008)),
        ),
        (
            "blk.4.ffn_down_exps.weight".into(),
            vec![moe_m as u64, h as u64, ne as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(25, ne * h * moe_m, 0.008)),
        ),
        (
            "blk.4.ffn_gate_shexp.weight".into(),
            vec![h as u64, sh_m as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(26, sh_m * h, 0.008)),
        ),
        (
            "blk.4.ffn_up_shexp.weight".into(),
            vec![h as u64, sh_m as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(27, sh_m * h, 0.008)),
        ),
        (
            "blk.4.ffn_down_shexp.weight".into(),
            vec![sh_m as u64, h as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(28, h * sh_m, 0.01)),
        ),
        (
            "blk.4.ffn_gate_inp_shexp.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(29, h, 0.02)),
        ),
    ];
    tensors.extend(mtp_tensors);

    let mtp_path = root.join("inline_mtp.gguf");
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let desc: Vec<_> = tensors
        .iter()
        .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
        .collect();
    std::fs::write(&mtp_path, build_minimal_gguf(&meta_refs, &desc)).unwrap();

    // 1. Store indexing, config, validate_mtp, and auxiliary isolation vs base_path.
    let base_store = weights::Store::open_fixture(&base_path, None).unwrap();
    let mut store = weights::Store::open_fixture(&mtp_path, None).unwrap();
    assert_eq!(store.inline_mtp_block, Some(4));
    let cfg = gguf::config(&store).unwrap();
    assert_eq!(cfg.num_hidden_layers, 4);
    assert!(auxiliary::validate_mtp(&store, &cfg).unwrap());
    assert_eq!(
        store.hot_bytes().unwrap(),
        base_store.hot_bytes().unwrap(),
        "inline MTP block 4 must not contribute to trunk hot_bytes"
    );

    // Corrupted inline MTP fails validation cleanly.
    let mut broken = weights::Store::open_fixture(&mtp_path, None).unwrap();
    broken.tensors.remove("blk.4.nextn.eh_proj.weight");
    assert!(auxiliary::validate_mtp(&broken, &cfg).is_err());

    // Stray .nextn. without nextn_predict_layers fails validation cleanly.
    let mut stray = weights::Store::open_fixture(&mtp_path, None).unwrap();
    stray.inline_mtp_block = None;
    assert!(auxiliary::validate_mtp(&stray, &cfg).is_err());

    // Prepare hot banks + direct trunk slots: blk.4 must NOT be in trunk hot banks or slots.
    store.plan_fixture_store().unwrap();
    store.prepare_fixture_hot().unwrap();
    assert!(
        store.resident_bank("blk.4.attn_q.weight").is_none()
            && store.resident_bank("blk.4.hc_attn_down.weight").is_none()
            && store.resident_bank("blk.4.ffn_gate_exps.weight").is_none(),
        "prepare_hot must exclude inline MTP block 4"
    );
    assert!(store.slot_occupants(4).is_none());

    // 2. Run draft_prefill + draft_step on per-expert fallback (no MTP expert banks yet).
    let mut dec_fallback = decoder::Decoder::new(cfg.clone(), store).unwrap();
    let _ = dec_fallback.prefill_chunk(&[1, 3, 5], None, true).unwrap();
    let h0 = MxArray::from_float32(&det_f32(101, hc, 0.03), &[1, 1, hc as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let h1 = MxArray::from_float32(&det_f32(102, hc, 0.03), &[1, 1, hc as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let h2 = MxArray::from_float32(&det_f32(103, hc, 0.03), &[1, 1, hc as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut cache_fb = decoder::LayerCache::default();
    dec_fallback
        .draft_prefill(&[h0.clone(), h1.clone()], &[4, 8], 0, &mut cache_fb)
        .unwrap();
    let (next_fb, logits_fb, _draft_fb) = dec_fallback
        .draft_step(std::slice::from_ref(&h2), &[11], 2, &mut cache_fb)
        .unwrap();
    let next_fb_v = next_fb
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let logits_fb_v = logits_fb
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();

    // 3. Install 3-bank native GGUF MTP experts and verify exact parity with fallback.
    let mut store_banks = weights::Store::open_fixture(&mtp_path, None).unwrap();
    store_banks.plan_fixture_store().unwrap();
    store_banks.prepare_fixture_hot().unwrap();
    let est = store_banks.mtp_bank_estimate().unwrap();
    let installed = store_banks.prepare_fixture_mtp_expert_banks().unwrap();
    assert!(installed > 0);
    assert_eq!(installed, est);
    assert_eq!(store_banks.mtp_bank_bytes().unwrap(), installed);
    assert!(
        store_banks
            .resident_bank("blk.4.ffn_gate_exps.weight")
            .is_some()
    );
    assert!(
        store_banks
            .resident_bank("blk.4.ffn_up_exps.weight")
            .is_some()
    );
    assert!(
        store_banks
            .resident_bank("blk.4.ffn_down_exps.weight")
            .is_some()
    );

    let mut dec_banks = decoder::Decoder::new(cfg.clone(), store_banks).unwrap();
    let mut cache_bk = decoder::LayerCache::default();
    dec_banks
        .draft_prefill(&[h0.clone(), h1.clone()], &[4, 8], 0, &mut cache_bk)
        .unwrap();
    let (next_bk, logits_bk, _) = dec_banks
        .draft_step(std::slice::from_ref(&h2), &[11], 2, &mut cache_bk)
        .unwrap();
    let next_bk_v = next_bk
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let logits_bk_v = logits_bk
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();

    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(
        max_diff(&next_bk_v, &next_fb_v) < 1e-4,
        "resident 3-bank MTP vs per-expert fallback next_hidden diff={}",
        max_diff(&next_bk_v, &next_fb_v)
    );
    assert!(
        max_diff(&logits_bk_v, &logits_fb_v) < 1e-4,
        "resident 3-bank MTP vs per-expert fallback logits diff={}",
        max_diff(&logits_bk_v, &logits_fb_v)
    );

    // 4. Explicit upstream reference math for single-token inline MTP step (position 0,
    // verifying `concat([enorm(e), hnorm(h)], axis=-1) @ eh_proj.T`, non-centered GGUF norms,
    // `hc_attn`, QSA, `hc_ffn`, MoE + shared expert, `hc_head`, `output.weight`).
    let mut cache_pos0 = decoder::LayerCache::default();
    let (got_next0, got_logits0, _) = dec_banks
        .draft_step(std::slice::from_ref(&h2), &[11], 0, &mut cache_pos0)
        .unwrap();
    let got_next0_v = got_next0
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let got_logits0_v = got_logits0
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();

    let ref_inline_mtp = |swap_eh: bool| -> (Vec<f32>, Vec<f32>) {
        let mut s = weights::Store::open_fixture(&mtp_path, None).unwrap();
        let emb = s
            .lookup_rows("token_embd.weight", &[11])
            .unwrap()
            .reshape(&[1, 1, h as i64])
            .unwrap();
        let enorm = s.dense("blk.4.nextn.enorm.weight").unwrap();
        let hnorm = s.dense("blk.4.nextn.hnorm.weight").unwrap();
        let e_n = math::norm(&emb, &enorm, h, cfg.rms_norm_eps, false).unwrap();
        let h_n = math::norm(&h2, &hnorm, h, cfg.rms_norm_eps, false)
            .unwrap()
            .reshape(&[1, 1, cfg.hc_count as i64, h as i64])
            .unwrap();
        let e_b = e_n
            .astype(h_n.dtype().unwrap())
            .unwrap()
            .expand_dims(2)
            .unwrap()
            .broadcast_to(&[1, 1, cfg.hc_count as i64, h as i64])
            .unwrap();
        let eh = if swap_eh {
            MxArray::concatenate(&h_n, &e_b, 3).unwrap()
        } else {
            MxArray::concatenate(&e_b, &h_n, 3).unwrap()
        }
        .reshape(&[1, cfg.hc_count as i64, (2 * h) as i64])
        .unwrap();
        let x0 = s
            .linear("blk.4.nextn.eh_proj.weight", &eh)
            .unwrap()
            .reshape(&[1, 1, hc as i64])
            .unwrap();

        let ref_hyper = |s: &mut weights::Store, x: &MxArray, prefix: &str, with_inj: bool| {
            let nw = s.dense(&format!("{prefix}_norm.weight")).unwrap();
            let n = math::norm(x, &nw, h, cfg.rms_norm_eps, false).unwrap();
            let d = s.linear(&format!("{prefix}_down.weight"), &n).unwrap();
            let d = mlx_core::nn::Activations::silu(&d.div_scalar(cfg.hc_count as f64).unwrap())
                .unwrap();
            let u = s.linear(&format!("{prefix}_up.weight"), &d).unwrap();
            let mixed = math::sigmoid_mul(&u, &n)
                .unwrap()
                .reshape(&[1, 1, cfg.hc_count as i64, h as i64])
                .unwrap()
                .mean(Some(&[-2]), Some(false))
                .unwrap();
            let gate = with_inj.then(|| {
                let raw = s.linear(&format!("{prefix}_inject.weight"), &n).unwrap();
                mlx_core::nn::Activations::sigmoid(&raw.div_scalar(cfg.hc_count as f64).unwrap())
                    .unwrap()
                    .mul_scalar(2.0)
                    .unwrap()
            });
            (mixed, gate)
        };
        let ref_inject = |x: &MxArray, y: &MxArray, g: &MxArray| {
            x.add(
                &y.expand_dims(-2)
                    .unwrap()
                    .mul(&g.expand_dims(-1).unwrap())
                    .unwrap()
                    .reshape(&x.shape().unwrap())
                    .unwrap(),
            )
            .unwrap()
        };

        let (attn_in, attn_gate) = ref_hyper(&mut s, &x0, "blk.4.hc_attn", true);
        let qg = s
            .linear("blk.4.attn_q.weight", &attn_in)
            .unwrap()
            .reshape(&[
                1,
                1,
                cfg.num_attention_heads as i64,
                (2 * cfg.head_dim) as i64,
            ])
            .unwrap();
        let q = qg.slice_axis(3, 0, cfg.head_dim as i64).unwrap();
        let qn = s.dense("blk.4.attn_q_norm.weight").unwrap();
        let q = math::norm(
            &q.transpose(Some(&[0, 2, 1, 3])).unwrap(),
            &qn,
            cfg.head_dim,
            cfg.rms_norm_eps,
            false,
        )
        .unwrap();
        let q = math::rope(&q, 0, cfg.rope_dims(), cfg.rope_theta(), None).unwrap();
        let k = s
            .linear("blk.4.attn_k.weight", &attn_in)
            .unwrap()
            .reshape(&[1, 1, cfg.num_key_value_heads as i64, cfg.head_dim as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let kn = s.dense("blk.4.attn_k_norm.weight").unwrap();
        let k = math::norm(&k, &kn, cfg.head_dim, cfg.rms_norm_eps, false).unwrap();
        let k = math::rope(&k, 0, cfg.rope_dims(), cfg.rope_theta(), None).unwrap();
        let v = s
            .linear("blk.4.attn_v.weight", &attn_in)
            .unwrap()
            .reshape(&[1, 1, cfg.num_key_value_heads as i64, cfg.head_dim as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let attn = mlx_core::array::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            (cfg.head_dim as f64).powf(-0.5),
            None,
        )
        .unwrap();
        let attn_out = s
            .linear(
                "blk.4.attn_output.weight",
                &math::attention_output(&attn, &qg).unwrap(),
            )
            .unwrap();
        let x1 = ref_inject(&x0, &attn_out, &attn_gate.unwrap());

        let (mlp_in, mlp_gate) = ref_hyper(&mut s, &x1, "blk.4.hc_ffn", true);
        let router = s.linear("blk.4.ffn_gate_inp.weight", &mlp_in).unwrap();
        let probs = mlx_core::nn::Activations::softmax_precise(&router, Some(-1)).unwrap();
        let top = cfg.num_experts_per_tok as i64;
        let sel = probs
            .argpartition(-(top as i32), Some(-1))
            .unwrap()
            .slice_axis(2, ne as i64 - top, ne as i64)
            .unwrap();
        let scores = probs.take_along_axis(&sel, -1).unwrap();
        let scores = scores
            .div(&scores.sum(Some(&[-1]), Some(true)).unwrap())
            .unwrap();
        let ids = sel.to_uint32().unwrap().to_vec();
        let mut parts = Vec::new();
        for (j, &e) in ids.iter().enumerate() {
            let e = e as usize;
            let gw = s
                .read("blk.4.ffn_gate_exps.weight", e * moe_m, moe_m)
                .unwrap()
                .linear(&mlp_in)
                .unwrap();
            let uw = s
                .read("blk.4.ffn_up_exps.weight", e * moe_m, moe_m)
                .unwrap()
                .linear(&mlp_in)
                .unwrap();
            let act = math::swiglu(&gw, &uw).unwrap();
            let dw = s
                .read("blk.4.ffn_down_exps.weight", e * h, h)
                .unwrap()
                .linear(&act)
                .unwrap();
            parts.push(
                dw.mul(&scores.slice_axis(2, j as i64, j as i64 + 1).unwrap())
                    .unwrap(),
            );
        }
        let routed = MxArray::concatenate_many(parts.iter().collect(), Some(1))
            .unwrap()
            .sum(Some(&[1]), Some(true))
            .unwrap();
        let sg = s.linear("blk.4.ffn_gate_shexp.weight", &mlp_in).unwrap();
        let su = s.linear("blk.4.ffn_up_shexp.weight", &mlp_in).unwrap();
        let sh = s
            .linear(
                "blk.4.ffn_down_shexp.weight",
                &math::swiglu(&sg, &su).unwrap(),
            )
            .unwrap();
        let sgate = s
            .linear("blk.4.ffn_gate_inp_shexp.weight", &mlp_in)
            .unwrap();
        let mlp_out = routed
            .astype(mlp_in.dtype().unwrap())
            .unwrap()
            .add(&math::sigmoid_mul(&sgate, &sh).unwrap())
            .unwrap();
        let x2 = ref_inject(&x1, &mlp_out, &mlp_gate.unwrap());
        let (mixed, _) = ref_hyper(&mut s, &x2, "blk.4.nextn.hc_head", false);
        let logits = s.linear("output.weight", &mixed).unwrap();
        (
            x2.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec(),
            logits
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec(),
        )
    };

    let (ref_next0, ref_logits0) = ref_inline_mtp(false);
    assert!(
        max_diff(&got_next0_v, &ref_next0) < 1e-4,
        "inline MTP next_hidden vs reference diff={}",
        max_diff(&got_next0_v, &ref_next0)
    );
    assert!(
        max_diff(&got_logits0_v, &ref_logits0) < 1e-4,
        "inline MTP logits vs reference diff={}",
        max_diff(&got_logits0_v, &ref_logits0)
    );

    // Negative check: swapping [h_norm, e_norm] order in reference must diverge!
    let (swapped_next0, swapped_logits0) = ref_inline_mtp(true);
    assert!(
        max_diff(&got_next0_v, &swapped_next0).max(max_diff(&got_logits0_v, &swapped_logits0))
            > 1e-2,
        "swapped [h_norm, e_norm] order must diverge from [e_norm, h_norm]"
    );

    let _ = std::fs::remove_dir_all(root);
}

#[test]
#[ignore = "requires local Qwen4-35B-A3B-UD-Q4_K_XL GGUF checkpoint"]
fn real_qwen4_35b_a3b_gguf_preflight_and_mtp_validation() {
    let home = std::env::var("HOME").unwrap();
    let path = PathBuf::from(home).join(
        ".mlx-node/models/qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    );
    if !path.is_file() {
        return;
    }
    let mut store = weights::Store::open_descriptors(&path).unwrap();
    assert_eq!(store.inline_mtp_block, Some(40));
    let mut cfg = gguf::config(&store).unwrap();
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_lowrank, 256);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    load_plan::serve_context("Qwen4Exp", &mut cfg, Some(1_048_576)).unwrap();
    assert!(!cfg.rope_scaling.yarn());
    assert!(auxiliary::validate_mtp(&store, &cfg).unwrap());
    let raw_vision = gguf::attach_mmproj(&mut store, &cfg, &path).unwrap();
    let vision = media::Vision::metadata(&raw_vision, &store, &cfg).unwrap();
    assert!(vision.available());
    let inv = store.load_inventory(&cfg, true).unwrap();
    assert!(inv.store_fixed_bytes > 0 && inv.experts.all > 0);
    let mtp_est = store.mtp_bank_estimate().unwrap();
    assert!(mtp_est > 500_000_000, "unexpected MTP estimate: {mtp_est}");
    // Full Decoder::new exercises preflight() + init_ple_meta() without reading weights.
    let dec = decoder::Decoder::new(cfg, store).unwrap();
    assert_eq!(dec.weights.bytes_read, 0);
}

#[test]
fn qwen4_35b_metal_gdn_decode_verify_tree_settle_and_prefill_parity() {
    use mlx_core::array::DType;
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let hk: usize = 16;
    let hv: usize = 32;
    let kd: usize = 128;
    let vd: usize = 128;
    let width: usize = (2 * hk + hv) * kd; // 8192
    let v_width: usize = hv * vd; // 4096
    let kc: usize = 4;
    let hist_len: usize = kc - 1;
    let eps: f64 = 1e-6;

    let det_f32 = |n: usize, seed: u32, scale: f32| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((s >> 8) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let conv_w =
        MxArray::from_float32(&det_f32(width * kc, 11, 0.35), &[width as i64, kc as i64]).unwrap();
    let scale = MxArray::from_float32(
        &(0..hv)
            .map(|i| -0.05 - 0.01 * (i as f32))
            .collect::<Vec<_>>(),
        &[hv as i64],
    )
    .unwrap();
    let dt = MxArray::from_float32(&det_f32(hv, 23, 0.5), &[hv as i64]).unwrap();
    let norm_w = MxArray::from_float32(
        &(0..vd)
            .map(|i| 0.8 + 0.003 * (i as f32))
            .collect::<Vec<_>>(),
        &[vd as i64],
    )
    .unwrap();

    // Reference step over a sequence [1, T, W] using math::* reference ops.
    let ref_run = |qkv: &MxArray,
                   z: &MxArray,
                   a: &MxArray,
                   b: &MxArray,
                   hist_in: &MxArray,
                   state_in: &MxArray,
                   tiled_heads: bool|
     -> (MxArray, MxArray, MxArray) {
        let t = qkv.shape_at(1).unwrap();
        let mut hist = Some(hist_in.clone());
        let conv = math::conv_sequence(qkv, &conv_w, &mut hist, kc).unwrap();
        let keydim = (hk * kd) as i64;
        let q = math::l2(
            &conv
                .slice_axis(2, 0, keydim)
                .unwrap()
                .reshape(&[1, t, hk as i64, kd as i64])
                .unwrap(),
        )
        .unwrap()
        .mul_scalar((kd as f64).powf(-0.5))
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
        let k = math::l2(
            &conv
                .slice_axis(2, keydim, 2 * keydim)
                .unwrap()
                .reshape(&[1, t, hk as i64, kd as i64])
                .unwrap(),
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
        let v = conv
            .slice_axis(2, 2 * keydim, width as i64)
            .unwrap()
            .reshape(&[1, t, hv as i64, vd as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let (decay, beta) = math::gdn_gates(a, b, &scale, &dt).unwrap();
        let (y_raw, state_out) = if tiled_heads {
            math::recurrent_sequence(&q, &k, &v, &decay, &beta, state_in).unwrap()
        } else {
            let repeats = (hv / hk) as i32;
            let qr = q.repeat(repeats, 2).unwrap();
            let kr = k.repeat(repeats, 2).unwrap();
            math::recurrent_sequence(&qr, &kr, &v, &decay, &beta, state_in).unwrap()
        };
        let y_norm = math::norm(
            &y_raw.astype(DType::BFloat16).unwrap(),
            &norm_w,
            vd,
            eps,
            false,
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
        let z4 = z
            .reshape(&[1, t, hv as i64, vd as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let out = math::sigmoid_mul(&z4, &y_norm)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[1, t, v_width as i64])
            .unwrap();
        (out, state_out, hist.unwrap())
    };

    // 1. Complete GDN + strided QKV/Z from fused attn_qkv_gate [1, 1, 12288]
    let fused_1 = MxArray::from_float32(
        &det_f32(width + v_width, 31, 0.4),
        &[1, 1, (width + v_width) as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let qkv_1 = fused_1.slice_axis(2, 0, width as i64).unwrap();
    let z_1 = fused_1
        .slice_axis(2, width as i64, (width + v_width) as i64)
        .unwrap()
        .reshape(&[1, 1, hv as i64, vd as i64])
        .unwrap();
    let a_1 = MxArray::from_float32(&det_f32(hv, 41, 0.6), &[1, 1, hv as i64]).unwrap();
    let b_1 = MxArray::from_float32(&det_f32(hv, 43, 0.6), &[1, 1, hv as i64]).unwrap();
    let hist_0 = MxArray::from_float32(
        &det_f32(hist_len * width, 47, 0.3),
        &[hist_len as i64, width as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let state_0 = MxArray::from_float32(
        &det_f32(hv * vd * kd, 53, 0.15),
        &[1, hv as i64, vd as i64, kd as i64],
    )
    .unwrap();

    let (ref_y1, ref_s1, ref_h1) = ref_run(&qkv_1, &z_1, &a_1, &b_1, &hist_0, &state_0, true);
    let (got_y1, got_s1, got_h1) = math::complete_gdn(
        &qkv_1, &z_1, &a_1, &b_1, &conv_w, &hist_0, &scale, &dt, &state_0, &norm_w, eps,
    )
    .unwrap();
    let d_y1 = max_diff(&got_y1.to_float32().unwrap(), &ref_y1.to_float32().unwrap());
    assert!(
        d_y1 < 1e-2,
        "complete_gdn (16,32) y mismatch: max_diff={d_y1}"
    );
    let d_s1 = max_diff(&got_s1.to_float32().unwrap(), &ref_s1.to_float32().unwrap());
    assert!(
        d_s1 < 1e-3,
        "complete_gdn (16,32) state mismatch: max_diff={d_s1}"
    );
    assert_eq!(
        &*got_h1.to_float32().unwrap(),
        &*ref_h1.to_float32().unwrap(),
        "complete_gdn (16,32) conv history mismatch"
    );

    // 2. Multi-lane gdn_decode_batch (L=2) with strided qkv/z
    let fused_l2 = MxArray::from_float32(
        &det_f32(2 * (width + v_width), 61, 0.4),
        &[1, 2, (width + v_width) as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let qkv_l2 = fused_l2.slice_axis(2, 0, width as i64).unwrap();
    let z_l2 = fused_l2
        .slice_axis(2, width as i64, (width + v_width) as i64)
        .unwrap();
    let a_l2 = MxArray::from_float32(&det_f32(2 * hv, 67, 0.5), &[1, 2, hv as i64]).unwrap();
    let b_l2 = MxArray::from_float32(&det_f32(2 * hv, 71, 0.5), &[1, 2, hv as i64]).unwrap();
    let hist_l2 = MxArray::from_float32(
        &det_f32(2 * hist_len * width, 73, 0.25),
        &[2, hist_len as i64, width as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let state_l2 = MxArray::from_float32(
        &det_f32(2 * hv * vd * kd, 79, 0.12),
        &[2, hv as i64, vd as i64, kd as i64],
    )
    .unwrap();
    let (dec_y, dec_s, dec_h) = km::gdn_decode_batch(
        &qkv_l2, &z_l2, &a_l2, &b_l2, &conv_w, &scale, &dt, &norm_w, &state_l2, &hist_l2, eps,
    )
    .unwrap()
    .expect("gdn_decode_batch must accept (16, 32, 128, 128)");
    for lane in 0..2i64 {
        let (ry, rs, rh) = ref_run(
            &qkv_l2.slice_axis(1, lane, lane + 1).unwrap(),
            &z_l2.slice_axis(1, lane, lane + 1).unwrap(),
            &a_l2.slice_axis(1, lane, lane + 1).unwrap(),
            &b_l2.slice_axis(1, lane, lane + 1).unwrap(),
            &hist_l2
                .slice_axis(0, lane, lane + 1)
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap(),
            &state_l2.slice_axis(0, lane, lane + 1).unwrap(),
            true,
        );
        assert!(
            max_diff(
                &dec_y
                    .slice_axis(1, lane, lane + 1)
                    .unwrap()
                    .to_float32()
                    .unwrap(),
                &ry.to_float32().unwrap(),
            ) < 1e-2,
            "gdn_decode_batch lane={lane} y mismatch"
        );
        assert!(
            max_diff(
                &dec_s
                    .slice_axis(0, lane, lane + 1)
                    .unwrap()
                    .to_float32()
                    .unwrap(),
                &rs.to_float32().unwrap(),
            ) < 1e-3,
            "gdn_decode_batch lane={lane} state mismatch"
        );
        assert_eq!(
            &*dec_h
                .slice_axis(0, lane, lane + 1)
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap()
                .to_float32()
                .unwrap(),
            &*rh.to_float32().unwrap(),
            "gdn_decode_batch lane={lane} conv mismatch"
        );
    }

    // 3. Deferred batch verify + replay settle for BOTH tiled_heads=true and false (hv / 2!)
    for tiled_heads in [true, false] {
        let t_step1: usize = 3;
        let t_step2: usize = 4;
        let keep_1: usize = 2;
        let fused_s1 = MxArray::from_float32(
            &det_f32(t_step1 * (width + v_width), 83, 0.35),
            &[1, t_step1 as i64, (width + v_width) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let qkv_s1 = fused_s1.slice_axis(2, 0, width as i64).unwrap();
        let z_s1 = fused_s1
            .slice_axis(2, width as i64, (width + v_width) as i64)
            .unwrap();
        let a_s1 = MxArray::from_float32(
            &det_f32(t_step1 * hv, 89, 0.4),
            &[1, t_step1 as i64, hv as i64],
        )
        .unwrap();
        let b_s1 = MxArray::from_float32(
            &det_f32(t_step1 * hv, 97, 0.4),
            &[1, t_step1 as i64, hv as i64],
        )
        .unwrap();
        let dummy_pqkv = MxArray::zeros(&[1, width as i64], Some(DType::BFloat16)).unwrap();
        let dummy_pk = MxArray::zeros(&[1, hk as i64, kd as i64], Some(DType::BFloat16)).unwrap();
        let dummy_pv = MxArray::zeros(&[1, hv as i64, vd as i64], Some(DType::BFloat16)).unwrap();
        let dummy_pg = MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap();
        let dummy_pb = MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap();
        let roff1 = MxArray::from_int32(&[0, t_step1 as i32], &[2]).unwrap();
        let proff0 = MxArray::from_int32(&[0, 1], &[2]).unwrap();
        let pkeep0 = MxArray::from_int32(&[0], &[1]).unwrap();
        let hist_b = hist_0.expand_dims(0).unwrap();

        let v1 = km::gdn_verify_batch_deferred(
            &qkv_s1,
            &z_s1,
            &a_s1,
            &b_s1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &state_0,
            &hist_b,
            &dummy_pqkv,
            &dummy_pk,
            &dummy_pv,
            &dummy_pg,
            &dummy_pb,
            &roff1,
            &proff0,
            &pkeep0,
            eps,
            tiled_heads,
        )
        .unwrap()
        .expect("gdn_verify_batch_deferred step1 must accept (16,32)");
        let (ref_y_s1, _, _) =
            ref_run(&qkv_s1, &z_s1, &a_s1, &b_s1, &hist_0, &state_0, tiled_heads);
        assert!(
            max_diff(
                &v1.out.to_float32().unwrap(),
                &ref_y_s1.to_float32().unwrap()
            ) < 1e-2,
            "verify_batch step1 tiled={tiled_heads} y mismatch"
        );

        // Step 2 folds keep_1=2 rows from step 1 and verifies t_step2=4 new rows (with strided prev_qkv!).
        let fused_s2 = MxArray::from_float32(
            &det_f32(t_step2 * (width + v_width), 101, 0.35),
            &[1, t_step2 as i64, (width + v_width) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let qkv_s2 = fused_s2.slice_axis(2, 0, width as i64).unwrap();
        let z_s2 = fused_s2
            .slice_axis(2, width as i64, (width + v_width) as i64)
            .unwrap();
        let a_s2 = MxArray::from_float32(
            &det_f32(t_step2 * hv, 103, 0.4),
            &[1, t_step2 as i64, hv as i64],
        )
        .unwrap();
        let b_s2 = MxArray::from_float32(
            &det_f32(t_step2 * hv, 107, 0.4),
            &[1, t_step2 as i64, hv as i64],
        )
        .unwrap();
        let prev_qkv_2d = qkv_s1.reshape(&[t_step1 as i64, width as i64]).unwrap();
        let roff2 = MxArray::from_int32(&[0, t_step2 as i32], &[2]).unwrap();
        let proff1 = MxArray::from_int32(&[0, t_step1 as i32], &[2]).unwrap();
        let pkeep1 = MxArray::from_int32(&[keep_1 as i32], &[1]).unwrap();

        let v2 = km::gdn_verify_batch_deferred(
            &qkv_s2,
            &z_s2,
            &a_s2,
            &b_s2,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &v1.state_out,
            &v1.conv_out,
            &prev_qkv_2d,
            &v1.k_tape,
            &v1.v_tape,
            &v1.g_tape,
            &v1.beta_tape,
            &roff2,
            &proff1,
            &pkeep1,
            eps,
            tiled_heads,
        )
        .unwrap()
        .expect("gdn_verify_batch_deferred step2 must accept (16,32)");
        let (_, ref_settled_s, ref_settled_h) = ref_run(
            &qkv_s1.slice_axis(1, 0, keep_1 as i64).unwrap(),
            &z_s1.slice_axis(1, 0, keep_1 as i64).unwrap(),
            &a_s1.slice_axis(1, 0, keep_1 as i64).unwrap(),
            &b_s1.slice_axis(1, 0, keep_1 as i64).unwrap(),
            &hist_0,
            &state_0,
            tiled_heads,
        );
        let (ref_y_s2, _, _) = ref_run(
            &qkv_s2,
            &z_s2,
            &a_s2,
            &b_s2,
            &ref_settled_h,
            &ref_settled_s,
            tiled_heads,
        );
        assert!(
            max_diff(
                &v2.out.to_float32().unwrap(),
                &ref_y_s2.to_float32().unwrap()
            ) < 1e-2,
            "verify_batch step2 tiled={tiled_heads} y mismatch"
        );
        assert!(
            max_diff(
                &v2.state_out.to_float32().unwrap(),
                &ref_settled_s.to_float32().unwrap()
            ) < 1e-3,
            "verify_batch step2 tiled={tiled_heads} settled state mismatch"
        );

        // Replay settle must match settled state & conv history identically!
        let (set_s, set_h) = km::gdn_replay_settle(
            &v1.state_out,
            &v1.conv_out,
            &prev_qkv_2d,
            &v1.k_tape,
            &v1.v_tape,
            &v1.g_tape,
            &v1.beta_tape,
            &proff1,
            &pkeep1,
            tiled_heads,
        )
        .unwrap()
        .expect("gdn_replay_settle must accept (16,32)");
        assert!(
            max_diff(
                &set_s.to_float32().unwrap(),
                &ref_settled_s.to_float32().unwrap()
            ) < 1e-3,
            "gdn_replay_settle tiled={tiled_heads} state mismatch"
        );
        assert_eq!(
            &*set_h.squeeze(Some(&[0])).unwrap().to_float32().unwrap(),
            &*ref_settled_h.to_float32().unwrap(),
            "gdn_replay_settle tiled={tiled_heads} conv mismatch"
        );
    }

    // 4. Tree verify deferred (T=5 branching tree: 0 -> 1 -> 2 and 0 -> 3 -> 4)
    let t_tree: usize = 5;
    let fused_tr = MxArray::from_float32(
        &det_f32(t_tree * (width + v_width), 109, 0.3),
        &[1, t_tree as i64, (width + v_width) as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let qkv_tr = fused_tr.slice_axis(2, 0, width as i64).unwrap();
    let z_tr = fused_tr
        .slice_axis(2, width as i64, (width + v_width) as i64)
        .unwrap();
    let a_tr = MxArray::from_float32(
        &det_f32(t_tree * hv, 113, 0.4),
        &[1, t_tree as i64, hv as i64],
    )
    .unwrap();
    let b_tr = MxArray::from_float32(
        &det_f32(t_tree * hv, 127, 0.4),
        &[1, t_tree as i64, hv as i64],
    )
    .unwrap();
    let pmask0 = MxArray::from_uint32(&[0u32], &[1]).unwrap();
    // ancestors bitmasks: node 0: {0}, 1: {0,1}, 2: {0,1,2}, 3: {0,3}, 4: {0,3,4}
    let anc = MxArray::from_uint32(&[0b00001, 0b00011, 0b00111, 0b01001, 0b11001], &[5]).unwrap();
    let taps = MxArray::from_int32(
        &[
            -3, -2, -1, 0, // node 0
            -2, -1, 0, 1, // node 1
            -1, 0, 1, 2, // node 2
            -2, -1, 0, 3, // node 3
            -1, 0, 3, 4, // node 4
        ],
        &[5, 4],
    )
    .unwrap();
    let dummy_pqkv = MxArray::zeros(&[1, width as i64], Some(DType::BFloat16)).unwrap();
    let dummy_pk = MxArray::zeros(&[1, hk as i64, kd as i64], Some(DType::BFloat16)).unwrap();
    let dummy_pv = MxArray::zeros(&[1, hv as i64, vd as i64], Some(DType::BFloat16)).unwrap();
    let dummy_pg = MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap();
    let dummy_pb = MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap();
    let tr_out = km::gdn_verify_tree_deferred(
        &qkv_tr,
        &z_tr,
        &a_tr,
        &b_tr,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        &state_0,
        &hist_0,
        &dummy_pqkv,
        &dummy_pk,
        &dummy_pv,
        &dummy_pg,
        &dummy_pb,
        &pmask0,
        &anc,
        &taps,
        eps,
        false,
        true,
    )
    .unwrap()
    .expect("gdn_verify_tree_deferred must accept (16,32)");
    // Verify branch B = [0, 3, 4] against linear reference!
    let idx_b = MxArray::from_int32(&[0, 3, 4], &[3]).unwrap();
    let (ref_yb, _, _) = ref_run(
        &qkv_tr.take(&idx_b, 1).unwrap(),
        &z_tr.take(&idx_b, 1).unwrap(),
        &a_tr.take(&idx_b, 1).unwrap(),
        &b_tr.take(&idx_b, 1).unwrap(),
        &hist_0,
        &state_0,
        false,
    );
    let got_yb = tr_out.out.take(&idx_b, 1).unwrap();
    assert!(
        max_diff(&got_yb.to_float32().unwrap(), &ref_yb.to_float32().unwrap()) < 2e-2,
        "gdn_verify_tree_deferred (16,32) branch [0,3,4] mismatch"
    );

    // 5. GDN prefill fused (T=12, strided BF16 qkv/z AND strided BF16 a/b from ssm_beta_alpha!) + gdn_prepare
    let t_pf: usize = 12;
    let fused_pf = MxArray::from_float32(
        &det_f32(t_pf * (width + v_width), 131, 0.3),
        &[1, t_pf as i64, (width + v_width) as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let qkv_pf = fused_pf.slice_axis(2, 0, width as i64).unwrap();
    let z_pf = fused_pf
        .slice_axis(2, width as i64, (width + v_width) as i64)
        .unwrap();
    let ba_pf = MxArray::from_float32(
        &det_f32(t_pf * 2 * hv, 137, 0.4),
        &[1, t_pf as i64, (2 * hv) as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let b_pf = ba_pf.slice_axis(2, 0, hv as i64).unwrap();
    let a_pf = ba_pf.slice_axis(2, hv as i64, (2 * hv) as i64).unwrap();
    let (pf_y, pf_s, pf_h) = km::gdn_prefill_fused(
        &qkv_pf,
        &z_pf,
        &a_pf,
        &b_pf,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        Some(&state_0),
        Some(&hist_0),
        eps as f32,
        true,
        true,
    )
    .unwrap()
    .expect("gdn_prefill_fused must accept (16,32)");
    let (ref_pf_y, ref_pf_s, ref_pf_h) =
        ref_run(&qkv_pf, &z_pf, &a_pf, &b_pf, &hist_0, &state_0, true);
    assert!(
        max_diff(&pf_y.to_float32().unwrap(), &ref_pf_y.to_float32().unwrap()) < 2e-2,
        "gdn_prefill_fused (16,32) y mismatch"
    );
    assert!(
        max_diff(&pf_s.to_float32().unwrap(), &ref_pf_s.to_float32().unwrap()) < 1e-2,
        "gdn_prefill_fused (16,32) state mismatch"
    );
    assert_eq!(
        &*pf_h.to_float32().unwrap(),
        &*ref_pf_h.to_float32().unwrap(),
        "gdn_prefill_fused (16,32) conv history mismatch"
    );

    let mut prep_hist = Some(hist_0.clone());
    let prepared = math::gdn_prepare(&qkv_pf, &a_pf, &b_pf, &conv_w, &mut prep_hist, &scale, &dt)
        .unwrap()
        .expect("gdn_prepare must accept (16,32)");
    assert_eq!(
        &*prepared[0].shape().unwrap(),
        &[1, t_pf as i64, hk as i64, kd as i64]
    );
    assert_eq!(
        &*prepared[2].shape().unwrap(),
        &[1, t_pf as i64, hv as i64, vd as i64]
    );
    assert_eq!(
        &*prep_hist.unwrap().to_float32().unwrap(),
        &*ref_pf_h.to_float32().unwrap(),
        "gdn_prepare (16,32) history mismatch"
    );
}

#[test]
fn qwen4_35b_metal_sparse_qsa_prefill_g8_parity() {
    use mlx_core::array::DType;
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let num_q_heads: usize = 16;
    let num_kv_heads: usize = 2;
    let group: usize = num_q_heads / num_kv_heads; // 8
    let hd: usize = 256;
    let page_size: usize = 32;
    let ratio: usize = 4;
    let rope_dims: usize = 64;
    let half_rope: usize = rope_dims / 2;
    let eps: f32 = 1e-6;
    let scale: f32 = (hd as f32).powf(-0.5);

    let det_f32 = |n: usize, seed: u32, amp: f32| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((s >> 8) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * amp
            })
            .collect()
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let q_norm_w = MxArray::from_float32(
        &det_f32(hd, 17, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
        &[hd as i64],
    )
    .unwrap();
    let k_norm_w = MxArray::from_float32(
        &det_f32(hd, 19, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
        &[hd as i64],
    )
    .unwrap();

    let ref_rope_norm =
        |raw: &MxArray, heads: usize, nw: &MxArray, cos: &MxArray, sin: &MxArray| -> MxArray {
            let t = raw.shape_at(1).unwrap();
            let raw4 = raw.reshape(&[1, t, heads as i64, hd as i64]).unwrap();
            let normed = math::norm(&raw4, nw, hd, eps as f64, false).unwrap();
            let h4 = normed.transpose(Some(&[0, 2, 1, 3])).unwrap();
            let rot = h4.slice_axis(3, 0, rope_dims as i64).unwrap();
            let pass = h4.slice_axis(3, rope_dims as i64, hd as i64).unwrap();
            let x1 = rot.slice_axis(3, 0, half_rope as i64).unwrap();
            let x2 = rot
                .slice_axis(3, half_rope as i64, rope_dims as i64)
                .unwrap();
            let c = cos.reshape(&[1, 1, t, half_rope as i64]).unwrap();
            let s = sin.reshape(&[1, 1, t, half_rope as i64]).unwrap();
            let r1 = x1.mul(&c).unwrap().sub(&x2.mul(&s).unwrap()).unwrap();
            let r2 = x2.mul(&c).unwrap().add(&x1.mul(&s).unwrap()).unwrap();
            MxArray::concatenate_many(vec![&r1, &r2, &pass], Some(3)).unwrap()
        };

    // Case A: BF16 KV pool + dense causal + fused sigmoid(gate), T=19 (crosses 8/16 tile boundaries)
    {
        let t: usize = 19;
        let pool_blocks: usize = 4;
        let qg = MxArray::from_float32(
            &det_f32(t * num_q_heads * 2 * hd, 211, 0.4),
            &[1, t as i64, (num_q_heads * 2 * hd) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let k_in = MxArray::from_float32(
            &det_f32(t * num_kv_heads * hd, 223, 0.4),
            &[1, t as i64, (num_kv_heads * hd) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let v_in = MxArray::from_float32(
            &det_f32(t * num_kv_heads * hd, 227, 0.4),
            &[1, t as i64, (num_kv_heads * hd) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let angles: Vec<f32> = (0..t)
            .flat_map(|pos| (0..half_rope).map(move |j| (pos as f32) * 0.03 * (j as f32 + 1.0)))
            .collect();
        let cos_tbl = MxArray::from_float32(
            &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
            &[t as i64, half_rope as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let sin_tbl = MxArray::from_float32(
            &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
            &[t as i64, half_rope as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let block_table = MxArray::from_int32(&[2, 0, 3, 1], &[4]).unwrap();
        let k_pool = MxArray::zeros(
            &[
                pool_blocks as i64,
                num_kv_heads as i64,
                page_size as i64,
                hd as i64,
            ],
            Some(DType::BFloat16),
        )
        .unwrap();
        let v_pool = MxArray::zeros(
            &[
                pool_blocks as i64,
                num_kv_heads as i64,
                page_size as i64,
                hd as i64,
            ],
            Some(DType::BFloat16),
        )
        .unwrap();

        let prep = km::sparse_qsa_qkv_prep_store(
            &qg,
            &k_in,
            &v_in,
            &q_norm_w,
            &k_norm_w,
            &cos_tbl,
            &sin_tbl,
            &block_table,
            &k_pool,
            &v_pool,
            None,
            None,
            0,
            page_size,
            rope_dims,
            eps,
            0.0,
        )
        .unwrap()
        .expect("sparse_qsa_qkv_prep_store must accept num_q_heads=16");
        assert_eq!(
            &*prep.q_staged.shape().unwrap(),
            &[2, 24, group as i64, hd as i64]
        );

        let got = km::sparse_qsa_prefill(
            &prep.q_staged,
            &prep.k_pool,
            &prep.v_pool,
            None,
            None,
            &block_table,
            None,
            None,
            Some(&qg),
            0,
            t,
            page_size,
            ratio,
            scale,
        )
        .unwrap()
        .expect("sparse_qsa_prefill must accept group=8 (BF16 dense)");
        assert_eq!(
            &*got.shape().unwrap(),
            &[1, t as i64, (num_q_heads * hd) as i64]
        );

        let qg4 = qg
            .reshape(&[1, t as i64, num_q_heads as i64, (2 * hd) as i64])
            .unwrap();
        let q_raw = qg4
            .slice_axis(3, 0, hd as i64)
            .unwrap()
            .reshape(&[1, t as i64, (num_q_heads * hd) as i64])
            .unwrap();
        let q_ref = ref_rope_norm(&q_raw, num_q_heads, &q_norm_w, &cos_tbl, &sin_tbl);
        let k_ref = ref_rope_norm(&k_in, num_kv_heads, &k_norm_w, &cos_tbl, &sin_tbl);
        let v_ref = v_in
            .reshape(&[1, t as i64, num_kv_heads as i64, hd as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let attn = mlx_core::array::scaled_dot_product_attention_causal(
            &q_ref,
            &k_ref,
            &v_ref,
            scale as f64,
        )
        .unwrap();
        let ref_out = math::attention_output(&attn, &qg4).unwrap();
        let diff = max_diff(&got.to_float32().unwrap(), &ref_out.to_float32().unwrap());
        assert!(
            diff < 2e-2,
            "sparse_qsa_prefill G=8 BF16 dense max diff={diff}"
        );
    }

    // Case B: Int8 KV pool + sparse block selection + non-zero base=40, T=12
    {
        let base: usize = 40;
        let t: usize = 12;
        let total: usize = base + t; // 52 tokens = 13 blocks (ratio=4)
        let pool_blocks: usize = 4;
        let qg_all = MxArray::from_float32(
            &det_f32(total * num_q_heads * 2 * hd, 251, 0.35),
            &[1, total as i64, (num_q_heads * 2 * hd) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let k_all = MxArray::from_float32(
            &det_f32(total * num_kv_heads * hd, 257, 0.35),
            &[1, total as i64, (num_kv_heads * hd) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let v_all = MxArray::from_float32(
            &det_f32(total * num_kv_heads * hd, 263, 0.35),
            &[1, total as i64, (num_kv_heads * hd) as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let angles: Vec<f32> = (0..total)
            .flat_map(|pos| (0..half_rope).map(move |j| (pos as f32) * 0.02 * (j as f32 + 1.0)))
            .collect();
        let cos_all = MxArray::from_float32(
            &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
            &[total as i64, half_rope as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let sin_all = MxArray::from_float32(
            &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
            &[total as i64, half_rope as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let block_table = MxArray::from_int32(&[3, 1, 0, 2], &[4]).unwrap();
        let k_pool = MxArray::zeros(
            &[
                pool_blocks as i64,
                num_kv_heads as i64,
                page_size as i64,
                hd as i64,
            ],
            Some(DType::Int8),
        )
        .unwrap();
        let v_pool = MxArray::zeros(
            &[
                pool_blocks as i64,
                num_kv_heads as i64,
                page_size as i64,
                hd as i64,
            ],
            Some(DType::Int8),
        )
        .unwrap();
        let k_scales = MxArray::zeros(
            &[pool_blocks as i64, num_kv_heads as i64, page_size as i64],
            Some(DType::Float32),
        )
        .unwrap();
        let v_scales = MxArray::zeros(
            &[pool_blocks as i64, num_kv_heads as i64, page_size as i64],
            Some(DType::Float32),
        )
        .unwrap();

        // Populate prefix [0..base) then query chunk [base..total)
        let prep_pfx = km::sparse_qsa_qkv_prep_store(
            &qg_all.slice_axis(1, 0, base as i64).unwrap(),
            &k_all.slice_axis(1, 0, base as i64).unwrap(),
            &v_all.slice_axis(1, 0, base as i64).unwrap(),
            &q_norm_w,
            &k_norm_w,
            &cos_all.slice_axis(0, 0, base as i64).unwrap(),
            &sin_all.slice_axis(0, 0, base as i64).unwrap(),
            &block_table,
            &k_pool,
            &v_pool,
            Some(&k_scales),
            Some(&v_scales),
            0,
            page_size,
            rope_dims,
            eps,
            0.0,
        )
        .unwrap()
        .unwrap();
        let qg_q = qg_all.slice_axis(1, base as i64, total as i64).unwrap();
        let prep_q = km::sparse_qsa_qkv_prep_store(
            &qg_q,
            &k_all.slice_axis(1, base as i64, total as i64).unwrap(),
            &v_all.slice_axis(1, base as i64, total as i64).unwrap(),
            &q_norm_w,
            &k_norm_w,
            &cos_all.slice_axis(0, base as i64, total as i64).unwrap(),
            &sin_all.slice_axis(0, base as i64, total as i64).unwrap(),
            &block_table,
            &prep_pfx.k_pool,
            &prep_pfx.v_pool,
            prep_pfx.k_scales.as_ref(),
            prep_pfx.v_scales.as_ref(),
            base,
            page_size,
            rope_dims,
            eps,
            0.0,
        )
        .unwrap()
        .unwrap();

        // Sparse picks: 4 blocks per row out of the complete blocks before each row
        let topk: usize = 4;
        let mut sel_data = Vec::with_capacity(t * topk);
        let mut qe_data = Vec::with_capacity(t);
        for r in 0..t {
            let qe = base + r + 1;
            qe_data.push(qe as i32);
            let complete = qe / ratio;
            let picks = [0i32, 3, (complete - 2) as i32, (complete - 1) as i32];
            sel_data.extend_from_slice(&picks);
        }
        let selected = MxArray::from_int32(&sel_data, &[1, t as i64, topk as i64]).unwrap();
        let query_ends = MxArray::from_int32(&qe_data, &[1, t as i64]).unwrap();

        let got = km::sparse_qsa_prefill(
            &prep_q.q_staged,
            &prep_q.k_pool,
            &prep_q.v_pool,
            prep_q.k_scales.as_ref(),
            prep_q.v_scales.as_ref(),
            &block_table,
            Some(&selected),
            Some(&query_ends),
            Some(&qg_q),
            base,
            t,
            page_size,
            ratio,
            scale,
        )
        .unwrap()
        .expect("sparse_qsa_prefill must accept group=8 (Int8 sparse)");

        let qg4_q = qg_q
            .reshape(&[1, t as i64, num_q_heads as i64, (2 * hd) as i64])
            .unwrap();
        let q_raw = qg4_q
            .slice_axis(3, 0, hd as i64)
            .unwrap()
            .reshape(&[1, t as i64, (num_q_heads * hd) as i64])
            .unwrap();
        let q_ref = ref_rope_norm(
            &q_raw,
            num_q_heads,
            &q_norm_w,
            &cos_all.slice_axis(0, base as i64, total as i64).unwrap(),
            &sin_all.slice_axis(0, base as i64, total as i64).unwrap(),
        );
        let k_ref = ref_rope_norm(&k_all, num_kv_heads, &k_norm_w, &cos_all, &sin_all);
        let v_ref = v_all
            .reshape(&[1, total as i64, num_kv_heads as i64, hd as i64])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let attn = math::qsa_attention_flat(
            &q_ref,
            &k_ref,
            &v_ref,
            &selected,
            &query_ends,
            base,
            scale as f64,
            ratio,
        )
        .unwrap();
        let ref_out = math::attention_output(&attn, &qg4_q).unwrap();
        let diff = max_diff(&got.to_float32().unwrap(), &ref_out.to_float32().unwrap());
        assert!(
            diff < 4e-2,
            "sparse_qsa_prefill G=8 Int8 sparse max diff={diff}"
        );
    }
}

#[test]
fn qwen4_35b_metal_inject_norm_ple_gate_conv_and_stream_mean_parity() {
    use mlx_core::array::DType;
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let h: usize = 2048;
    let hc: usize = 4;
    let w: usize = hc * h; // 8192
    let eps: f64 = 1e-6;
    let det_f32 = |n: usize, seed: u32, amp: f32| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((s >> 8) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * amp
            })
            .collect()
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    // 1. HC InjectNorm + hyper norm (H=2048, hc=4, W=8192) across rows=1, 5, 16
    let norm_w = MxArray::from_float32(
        &det_f32(w, 307, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
        &[w as i64],
    )
    .unwrap();
    for rows in [1i64, 5, 16] {
        let x = MxArray::from_float32(
            &det_f32(rows as usize * w, 311 + rows as u32, 0.8),
            &[1, rows, w as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let branch = MxArray::from_float32(
            &det_f32(rows as usize * h, 313 + rows as u32, 0.7),
            &[1, rows, h as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let gate = MxArray::from_float32(
            &det_f32(rows as usize * hc, 317 + rows as u32, 0.9),
            &[1, rows, hc as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

        let (got_s, got_n) = km::inject_norm(&x, &branch, &gate, &norm_w, eps)
            .unwrap()
            .expect("inject_norm must accept H=2048, hc=4");
        let ref_s = x
            .add(
                &branch
                    .expand_dims(-2)
                    .unwrap()
                    .mul(&gate.expand_dims(-1).unwrap())
                    .unwrap()
                    .reshape(&[1, rows, w as i64])
                    .unwrap(),
            )
            .unwrap();
        let grouped = ref_s
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[rows, hc as i64, h as i64])
            .unwrap();
        let denom = grouped
            .square()
            .unwrap()
            .mean(Some(&[-1]), Some(true))
            .unwrap()
            .add_scalar(eps)
            .unwrap()
            .sqrt()
            .unwrap();
        let ref_n = grouped
            .div(&denom)
            .unwrap()
            .mul(&norm_w.reshape(&[hc as i64, h as i64]).unwrap())
            .unwrap()
            .reshape(&[1, rows, w as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        assert_eq!(
            &*got_s.to_float32().unwrap(),
            &*ref_s.to_float32().unwrap(),
            "inject_norm stream rows={rows}"
        );
        assert_eq!(
            &*got_n.to_float32().unwrap(),
            &*ref_n.to_float32().unwrap(),
            "inject_norm normed rows={rows}"
        );

        // Direct norm-only path via mlx_qwen4_norm(group=2048, centered=false)
        let got_norm = math::norm(&ref_s, &norm_w, h, eps, false).unwrap();
        assert_eq!(
            &*got_norm.to_float32().unwrap(),
            &*ref_n.to_float32().unwrap(),
            "mlx_qwen4_norm W=8192 rows={rows}"
        );
    }

    // Negative check: single-stream [1, 4, 2048] with group=2048 must NOT mis-route into 4-stream hyper norm!
    {
        let single_x = MxArray::from_float32(&det_f32(4 * h, 331, 0.8), &[1, 4, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let single_w = MxArray::from_float32(
            &det_f32(h, 337, 0.4)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            &[h as i64],
        )
        .unwrap();
        let got = math::norm(&single_x, &single_w, h, eps, false).unwrap();
        let xf = single_x.astype(DType::Float32).unwrap();
        let denom = xf
            .square()
            .unwrap()
            .mean(Some(&[-1]), Some(true))
            .unwrap()
            .add_scalar(eps)
            .unwrap()
            .sqrt()
            .unwrap();
        let expected = xf
            .div(&denom)
            .unwrap()
            .mul(&single_w)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        assert_eq!(
            &*got.to_float32().unwrap(),
            &*expected.to_float32().unwrap(),
            "single-stream H=2048 norm must stay exact"
        );
    }

    // 2. StreamMean + Prefill HC mix (H=2048, W=8192)
    {
        let rows = 12i64;
        let x = MxArray::from_float32(&det_f32(rows as usize * w, 347, 0.7), &[1, rows, w as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got_mean = km::stream_mean_bf16(&x)
            .unwrap()
            .expect("stream_mean_bf16 must accept W=8192");
        let mut ref_sum = x
            .slice_axis(2, 0, h as i64)
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        for s in 1..hc {
            ref_sum = ref_sum
                .add(
                    &x.slice_axis(2, (s * h) as i64, ((s + 1) * h) as i64)
                        .unwrap()
                        .astype(DType::Float32)
                        .unwrap(),
                )
                .unwrap();
        }
        let ref_mean = ref_sum
            .div_scalar(hc as f64)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        assert_eq!(
            &*got_mean.to_float32().unwrap(),
            &*ref_mean.to_float32().unwrap(),
            "stream_mean W=8192 mismatch"
        );

        let up = MxArray::from_float32(&det_f32(rows as usize * w, 349, 0.6), &[1, rows, w as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got_mix = km::prefill_hc_mix(&up, &x)
            .unwrap()
            .expect("prefill_hc_mix must accept W=8192");
        let ref_mix = mlx_core::nn::Activations::sigmoid(&up)
            .unwrap()
            .mul(&x)
            .unwrap()
            .reshape(&[1, rows, hc as i64, h as i64])
            .unwrap()
            .sum(Some(&[2]), Some(false))
            .unwrap()
            .div_scalar(hc as f64)
            .unwrap();
        assert!(
            max_diff(
                &got_mix.to_float32().unwrap(),
                &ref_mix.to_float32().unwrap()
            ) < 2e-2,
            "prefill_hc_mix W=8192 mismatch"
        );
    }

    // 3. PLE GateConv (T=1, T=12) + PLE Tree GateConv (T=4) + prefill_ple_conv (W=8192)
    {
        let nk_w = MxArray::from_float32(
            &det_f32(w, 353, 0.4)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            &[w as i64],
        )
        .unwrap();
        let nq_w = MxArray::from_float32(
            &det_f32(w, 359, 0.4)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            &[w as i64],
        )
        .unwrap();
        let nc_w = MxArray::from_float32(
            &det_f32(w, 367, 0.4)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            &[w as i64],
        )
        .unwrap();
        let cw = MxArray::from_float32(&det_f32(w * 4, 373, 0.35), &[w as i64, 4]).unwrap();
        let hist = MxArray::from_float32(&det_f32(9 * w, 379, 0.3), &[9, w as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let ref_ple_pre = |x: &MxArray, key: &MxArray, value: &MxArray| -> (MxArray, MxArray) {
            let t = x.shape_at(1).unwrap();
            let k = math::norm(key, &nk_w, h, eps, false)
                .unwrap()
                .reshape(&[1, t, hc as i64, h as i64])
                .unwrap();
            let q = math::norm(x, &nq_w, h, eps, false)
                .unwrap()
                .reshape(&[1, t, hc as i64, h as i64])
                .unwrap();
            let score = k
                .mul(&q)
                .unwrap()
                .sum(Some(&[-1]), Some(true))
                .unwrap()
                .div_scalar((h as f64).sqrt())
                .unwrap();
            let score = score
                .sign()
                .unwrap()
                .mul(
                    &score
                        .abs()
                        .unwrap()
                        .clip(Some(1e-6), None)
                        .unwrap()
                        .sqrt()
                        .unwrap(),
                )
                .unwrap();
            let gated = mlx_core::nn::Activations::sigmoid(&score)
                .unwrap()
                .mul(&value.expand_dims(-2).unwrap())
                .unwrap()
                .reshape(&[1, t, w as i64])
                .unwrap();
            let normalized = math::norm(&gated, &nc_w, h, eps, false).unwrap();
            (gated, normalized)
        };

        for rows in [1i64, 12] {
            let x = MxArray::from_float32(
                &det_f32(rows as usize * w, 383 + rows as u32, 0.6),
                &[1, rows, w as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let key = MxArray::from_float32(
                &det_f32(rows as usize * w, 389 + rows as u32, 0.6),
                &[1, rows, w as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let val = MxArray::from_float32(
                &det_f32(rows as usize * h, 397 + rows as u32, 0.6),
                &[1, rows, h as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let (got_out, got_hist) = km::ple_gate_conv_metal(
                &x,
                &key,
                &val,
                &nk_w,
                &nq_w,
                &nc_w,
                &cw,
                Some(&hist),
                eps as f32,
                0.0,
                true,
            )
            .unwrap()
            .expect("ple_gate_conv_metal must accept H=2048, W=8192");

            let (gated, pre) = ref_ple_pre(&x, &key, &val);
            let mut ref_hist = Some(hist.clone());
            let conv = math::conv_window(&pre, &cw, &mut ref_hist, 4, 3).unwrap();
            let ref_out = x.add(&gated.add(&conv).unwrap()).unwrap();
            let diff = max_diff(
                &got_out.to_float32().unwrap(),
                &ref_out.to_float32().unwrap(),
            );
            assert!(
                diff < 3e-2,
                "ple_gate_conv_metal H=2048 rows={rows} max diff={diff}"
            );
            assert!(
                max_diff(
                    &got_hist.to_float32().unwrap(),
                    &ref_hist.unwrap().to_float32().unwrap()
                ) < 2e-2,
                "ple_gate_conv_metal H=2048 rows={rows} hist mismatch"
            );
        }

        // Tree PLE GateConv (T=4 branching tree: parents [-1, 0, 1, 0])
        let x4 = MxArray::from_float32(&det_f32(4 * w, 401, 0.6), &[1, 4, w as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let k4 = MxArray::from_float32(&det_f32(4 * w, 409, 0.6), &[1, 4, w as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v4 = MxArray::from_float32(&det_f32(4 * h, 419, 0.6), &[1, 4, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let parents = [-1i32, 0, 1, 0];
        let parent_arr = MxArray::from_int32(&parents, &[4]).unwrap();
        let (got_tree, got_conv_in) = km::ple_gate_conv_tree_metal(
            &x4,
            &k4,
            &v4,
            &nk_w,
            &nq_w,
            &nc_w,
            &cw,
            Some(&hist),
            &parent_arr,
            4,
            3,
            eps as f32,
            0.0,
            true,
            true,
        )
        .unwrap()
        .expect("ple_gate_conv_tree_metal must accept H=2048, W=8192");
        assert!(got_conv_in.is_some());
        let (gated4, pre4) = ref_ple_pre(&x4, &k4, &v4);
        let ref_tree = x4
            .add(
                &gated4
                    .add(
                        &math::conv_window_stateless_tree(&pre4, &cw, Some(&hist), &parents, 4, 3)
                            .unwrap(),
                    )
                    .unwrap(),
            )
            .unwrap();
        let diff = max_diff(
            &got_tree.to_float32().unwrap(),
            &ref_tree.to_float32().unwrap(),
        );
        assert!(
            diff < 3e-2,
            "ple_gate_conv_tree_metal H=2048 max diff={diff}"
        );
    }
}

#[test]
fn qwen4_35b_metal_moe_router_e256_topk8_and_sorted_combine_parity() {
    use mlx_core::array::DType;
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    let h: usize = 2048;
    let e: usize = 256;
    let top_k: usize = 8;
    let det_f32 = |n: usize, seed: u32, amp: f32| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((s >> 8) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * amp
            })
            .collect()
    };

    // Reference softmax + top_k + norm_topk_prob (exact BF16 probability-first + ascending slot order)
    let ref_route = |logits: &MxArray| -> (Vec<u32>, Vec<f32>) {
        let probs = mlx_core::nn::Activations::softmax_precise(logits, Some(-1)).unwrap();
        let sel = probs
            .argpartition(-(top_k as i32), Some(-1))
            .unwrap()
            .slice_axis(2, (e - top_k) as i64, e as i64)
            .unwrap();
        let sc = probs.take_along_axis(&sel, -1).unwrap();
        let sc = sc.div(&sc.sum(Some(&[-1]), Some(true)).unwrap()).unwrap();
        (
            sel.to_uint32().unwrap().to_vec(),
            sc.to_float32().unwrap().to_vec(),
        )
    };

    // 1. Fused router (`qwen4_moe_route_select_e256`) for M=1, 5, 16
    let gate_w = MxArray::from_float32(&det_f32(e * h, 503, 0.25), &[e as i64, h as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let shared_w = MxArray::from_float32(&det_f32(h, 509, 0.25), &[1, h as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    for m in [1usize, 5, 16] {
        let x = MxArray::from_float32(
            &det_f32(m * h, 521 + m as u32, 0.5),
            &[1, m as i64, h as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (got_ids, got_scores, got_sg) = km::fused_router(&x, &gate_w, &shared_w, top_k)
            .unwrap()
            .expect("fused_router must accept E=256, top_k=8");
        assert_eq!(&*got_ids.shape().unwrap(), &[1, m as i64, top_k as i64]);
        assert_eq!(&*got_scores.shape().unwrap(), &[1, m as i64, top_k as i64]);
        assert_eq!(&*got_sg.shape().unwrap(), &[1, m as i64, 1]);

        let ref_logits = x.matmul(&gate_w.transpose(None).unwrap()).unwrap();
        let ref_sg = x.matmul(&shared_w.transpose(None).unwrap()).unwrap();
        let (ref_ids, ref_scores) = ref_route(&ref_logits);
        let got_ids_v = got_ids.to_uint32().unwrap().to_vec();
        let got_sc_v = got_scores.to_float32().unwrap().to_vec();

        // Compare per-row expert sets & normalized scores (sorting both by expert ID so argpartition permutation differences don't flake)
        for row in 0..m {
            let mut g_pairs: Vec<(u32, f32)> = (0..top_k)
                .map(|j| (got_ids_v[row * top_k + j], got_sc_v[row * top_k + j]))
                .collect();
            let mut r_pairs: Vec<(u32, f32)> = (0..top_k)
                .map(|j| (ref_ids[row * top_k + j], ref_scores[row * top_k + j]))
                .collect();
            // Verify fused_router emits ascending weights across slots
            for j in 1..top_k {
                assert!(
                    g_pairs[j - 1].1 <= g_pairs[j].1,
                    "fused_router E=256 scores not ascending at row={row}: {g_pairs:?}"
                );
            }
            g_pairs.sort_by_key(|p| p.0);
            r_pairs.sort_by_key(|p| p.0);
            for j in 0..top_k {
                assert_eq!(
                    g_pairs[j].0, r_pairs[j].0,
                    "fused_router E=256 id mismatch row={row}"
                );
                assert!(
                    (g_pairs[j].1 - r_pairs[j].1).abs() < 2e-2,
                    "fused_router E=256 score mismatch row={row}: {:?} vs {:?}",
                    g_pairs[j],
                    r_pairs[j]
                );
            }
            let sum_sc: f32 = g_pairs.iter().map(|p| p.1).sum();
            assert!(
                (sum_sc - 1.0).abs() < 2e-2,
                "fused_router E=256 scores sum={sum_sc}"
            );
        }
        let sg_diff = got_sg
            .to_float32()
            .unwrap()
            .iter()
            .zip(ref_sg.to_float32().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sg_diff < 5e-2,
            "fused_router E=256 shared_gate diff={sg_diff}"
        );
    }

    // 2. singleton_routes ([1, 1, 256], top=8), rows::singleton_routes ([1, 4, 256], top=8), prefill_routes ([1, 16, 256], top=8)
    for rows in [1usize, 4, 16] {
        let logits = MxArray::from_float32(
            &det_f32(rows * e, 541 + rows as u32, 3.0),
            &[1, rows as i64, e as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (got_ids, got_sc) = match rows {
            1 => math::singleton_routes(&logits, top_k)
                .unwrap()
                .expect("singleton_routes must accept E=256, top=8"),
            4 => math::rows::singleton_routes(&logits, top_k)
                .unwrap()
                .expect("rows::singleton_routes must accept E=256, top=8"),
            _ => math::prefill_routes(&logits, top_k)
                .unwrap()
                .expect("prefill_routes must accept E=256, top=8"),
        };
        let (ref_ids, ref_sc) = ref_route(&logits);
        let g_ids = got_ids.to_uint32().unwrap().to_vec();
        let g_sc = got_sc.to_float32().unwrap().to_vec();
        for row in 0..rows {
            let mut gp: Vec<(u32, f32)> = (0..top_k)
                .map(|j| (g_ids[row * top_k + j], g_sc[row * top_k + j]))
                .collect();
            let mut rp: Vec<(u32, f32)> = (0..top_k)
                .map(|j| (ref_ids[row * top_k + j], ref_sc[row * top_k + j]))
                .collect();
            gp.sort_by_key(|p| p.0);
            rp.sort_by_key(|p| p.0);
            for j in 0..top_k {
                assert_eq!(
                    gp[j].0, rp[j].0,
                    "routes E=256 rows={rows} row={row} id mismatch"
                );
                assert!(
                    (gp[j].1 - rp[j].1).abs() < 1e-2,
                    "routes E=256 rows={rows} row={row} score mismatch"
                );
            }
        }
    }

    // 3. sorted_combine for H=2048, top_k=8, T=12
    {
        let tokens = 12usize;
        let rows = tokens * top_k;
        let values = MxArray::from_float32(&det_f32(rows * h, 547, 0.5), &[rows as i64, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scores =
            MxArray::from_float32(&det_f32(rows, 557, 0.25), &[1, tokens as i64, top_k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        let inverse = MxArray::from_uint32(
            &(0..rows)
                .map(|i| ((i * 29) % rows) as u32)
                .collect::<Vec<_>>(),
            &[rows as i64],
        )
        .unwrap();
        let got = km::sorted_combine(&values, &scores, &inverse, top_k)
            .unwrap()
            .expect("sorted_combine must accept top=8, H=2048");
        let expected = values
            .take(&inverse, 0)
            .unwrap()
            .reshape(&[1, tokens as i64, top_k as i64, h as i64])
            .unwrap()
            .mul(&scores.expand_dims(-1).unwrap())
            .unwrap()
            .sum(Some(&[2]), Some(false))
            .unwrap();
        assert_eq!(
            &*got.to_float32().unwrap(),
            &*expected.to_float32().unwrap(),
            "sorted_combine top=8 H=2048 must match bit-for-bit"
        );
    }
}
