use mlx_core::engine::memory_plan::LiveMemory;
use mlx_core::engine::memory_plan::MemoryFootprint;
use mlx_core::engine::memory_plan::MemoryPlan;
use mlx_core::engine::memory_plan::StorePlan;
use mlx_core::engine::memory_plan::StreamedPart;
use mlx_core::engine::memory_plan::allowance_dynamic_bytes;
use mlx_core::models::qwen3_5::dflash2::DFlash2Config;
use mlx_core::models::qwen3_5::dflash2::read_dflash2_config;
use mlx_core::models::qwen4_exp::config::Config;
use mlx_core::models::qwen4_exp::load_plan::*;
use mlx_core::models::qwen4_exp::memory::{
    self, PoolCharge, draft_state_bytes, flash_next_config, row_state_bytes, scheduled_state_budget,
};
use mlx_core::transformer::KvFormat;
use std::path::Path;
use std::path::PathBuf;

use crate::support::TempDir;
use crate::support::compact_35b_config;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// Splash `engine_memory_plan_test` `kStudio` (M5 Max 36 GB) working set.
const STUDIO_WORKING_SET: u64 = 30_150_672_384;
/// Splash `kFlashNext`: the images that load and the routed experts.
const FLASH_NEXT_LOADED: u64 = 3_076_735_760;
const FLASH_NEXT_EXPERTS: u64 = 33_976_681_712;
/// The bf16 pool block: the priced page, index keys included.
const PHYSICAL_BLOCK: u64 = 811_008;

/// The 36 GB input as a load's descriptors give it.
fn inventory() -> LoadInventory {
    let c = flash_next_config();
    LoadInventory {
        store_fixed_bytes: FLASH_NEXT_LOADED,
        vision_bytes: 0,
        experts: StreamedPart {
            all: FLASH_NEXT_EXPERTS,
            minimum: 10 * (FLASH_NEXT_EXPERTS + FLASH_NEXT_EXPERTS / 48) / 512,
        },
        rows: row_cache_share(&c, 6 * 64 * MIB),
    }
}

fn live(active: u64) -> LiveMemory {
    LiveMemory {
        working_set_bytes: STUDIO_WORKING_SET,
        active_bytes: active,
        registered_pool_bytes: 0,
    }
}

/// [`plan_store`] of the 36 GB [`inventory`].
fn store_of(
    c: &Config,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
) -> StoreDecision {
    plan_store(
        "Qwen4Exp",
        c,
        &inventory(),
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
    )
    .unwrap()
}

/// [`estimate`] of the 36 GB [`inventory`] with the disk tier off.
fn estimate_of(
    c: &Config,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    draft: DraftPrice,
) -> napi::Result<Qwen4ExpContextEstimate> {
    estimate(
        "Qwen4Exp",
        c,
        &inventory(),
        live,
        max_memory,
        max_context,
        has_mtp,
        false,
        draft,
    )
}

/// The store plan, then the engine plan of the loaded weights with the
/// store at its cap.
fn load(has_mtp: bool) -> (StoreDecision, MemoryPlan) {
    load_with(&flash_next_config(), has_mtp, STUDIO_WORKING_SET)
}

/// [`load`] of `c` on a `working_set`.
pub(crate) fn load_with(
    c: &Config,
    has_mtp: bool,
    working_set: u64,
) -> (StoreDecision, MemoryPlan) {
    let at = |active: u64| LiveMemory {
        working_set_bytes: working_set,
        ..live(active)
    };
    let decision = store_of(c, at(0), None, None, has_mtp, false, DraftPrice::default());
    let held_back = decision.store.expert_cap_bytes + decision.store.row_cache_bytes;
    let plan = plan_engine(
        "Qwen4Exp",
        c,
        at(FLASH_NEXT_LOADED),
        held_back,
        None,
        has_mtp,
        false,
        DraftPrice::default(),
        decision.states,
    )
    .unwrap();
    (decision, plan)
}

/// The Flash Next config with int8 pages.
pub(crate) fn int8_config() -> Config {
    let mut c = flash_next_config();
    c.kv_format = KvFormat::Int8;
    c
}

/// The load's wiring gives the plan of the fixed input: page 811,008, the
/// cell beside the pool, a 1,744,830,464-byte row share, a streamed store of
/// 14,459,363,158 less the three stored states it gives up, and a
/// 65,536-token window in 2,080 pages from a 96-page runway. Mutation:
/// `lane_in_pool: true` in `pool_input` → red (store 14,333,724,502 less
/// the states).
#[test]
fn flash_next_load_plans_the_fixed_input() {
    let c = flash_next_config();
    assert_eq!(flash_next_layout(&c).page_bytes(), 811_008);
    assert_eq!(inventory().rows.all, 1_744_830_464);
    let (decision, plan) = load(false);
    let states = states_reserve(&c, false, 65_536);
    assert_eq!(decision.states, states);
    assert_eq!(
        decision.store,
        StorePlan {
            whole: false,
            expert_cap_bytes: 14_459_363_158 - states,
            row_cache_bytes: 1_744_830_464,
        }
    );
    assert_eq!(decision.allowance, 4_468_093_952 + states);
    let pool = plan.pool.unwrap();
    assert_eq!(pool.lane.window.maximum(), 65_536);
    assert_eq!((pool.runway_blocks, pool.max_blocks), (96, 2_080));
}

/// Blocks a pool grown from `runway` by `extent`-block extents holds once
/// `pages` are in use.
fn grown(runway: u64, extent: u64, pages: u64) -> u64 {
    runway + pages.saturating_sub(runway).div_ceil(extent) * extent
}

/// On the MTP plan (one 65,536-token window) one MTP owner at the window
/// (847,737,856 B with the 255-token lookahead) fits the state budget beside
/// the stored states' reserve and its 2,056 pages in a pool grown by 165-block extents to 2,076 blocks
/// (the plan's maximum is 2,080), and two do not; four AR rows fit at the
/// runway. Mutation: leave the transient out
/// of `scheduled_state_budget` → red (two owners fit).
#[test]
fn flash_next_scheduled_state_budget_holds_one_long_mtp_owner() {
    let c = flash_next_config();
    let (decision, plan) = load(true);
    let pool = plan.pool.unwrap();
    let window = pool.lane.window.maximum();
    assert_eq!(window, 65_536);
    assert!(decision.states > 0);
    let row = row_state_bytes(&c);
    let owner = row + draft_state_bytes(&c, u64::from(window) + 255);
    assert_eq!(owner, 847_737_856);
    let pages = (u64::from(window) + 255).div_ceil(32);
    assert_eq!(pages, 2_056);
    let extent = u64::from(
        mlx_core::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks(PHYSICAL_BLOCK),
    );
    assert_eq!(extent, 165);
    let total = grown(96, extent, pages).min(u64::from(pool.max_blocks));
    assert_eq!(total, 2_076);
    let charge = |total: u64| PoolCharge {
        total_blocks: total,
        max_blocks: u64::from(pool.max_blocks),
        physical_block_bytes: PHYSICAL_BLOCK,
        growth_copy_bytes: total * PHYSICAL_BLOCK / 12,
    };
    let transient = memory::prefill_scratch(
        &c,
        mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK,
        window as usize,
    );
    let budget = scheduled_state_budget(plan.dynamic_budget_bytes, transient, &charge(total))
        - decision.states;
    assert!(owner <= budget, "one owner {owner} B, budget {budget} B");
    assert!(
        2 * owner > budget,
        "two owners {} B, budget {budget} B",
        2 * owner
    );
    let runway =
        scheduled_state_budget(plan.dynamic_budget_bytes, transient, &charge(96)) - decision.states;
    assert!(
        4 * row <= runway,
        "four rows {} B, budget {runway} B",
        4 * row
    );
}

/// A load whose weights measure 64 MiB over their descriptors gives the
/// shortfall back from the store's cap before any slot exists, and keeps the
/// 64K window. Mutation: return the first engine plan in `settle` → red
/// (nothing is given back).
#[test]
fn replan_after_load_keeps_the_allowance() {
    let c = flash_next_config();
    let (decision, _) = load(false);
    let held_back = decision.store.expert_cap_bytes + decision.store.row_cache_bytes;
    let engine = |held: u64| {
        plan_engine(
            "Qwen4Exp",
            &c,
            live(FLASH_NEXT_LOADED + 64 * MIB),
            held,
            None,
            false,
            false,
            DraftPrice::default(),
            decision.states,
        )
    };
    let unsettled = engine(held_back).unwrap();
    assert!(unsettled.pool.unwrap().lane.window.maximum() < 65_536);
    let mut lowered = 0;
    let plan = settle(&engine, held_back, decision.allowance, &mut |bytes| {
        lowered = bytes;
        Ok(true)
    })
    .unwrap();
    assert_eq!(lowered, 64 * MIB);
    assert!(plan.pool.unwrap().lane.window.maximum() >= 65_536);
    let refused = settle(&engine, held_back, decision.allowance, &mut |_| Ok(false)).unwrap();
    assert_eq!(refused, unsettled);
}

/// The pool starts at the plan's runway, grows by 165-block extents to its
/// pages and probes each growth against the plan's ceiling. Mutation: build
/// the pool at its maximum in `paged::create` → red (2,080 blocks).
/// An int8 load builds an int8 pool: 423,936-byte blocks (K/V, their f32
/// scale planes and the index keys), the 256-page runway, the plan's 2,304
/// pages.
/// Mutation D1: `pool_block` keeps BF16 for an int8 config → red.
#[test]
fn pool_starts_at_the_runway_and_grows_to_the_plan() {
    use mlx_paged_attn::metal::MetalDtype;
    let _idx = mlx_core::models::qwen4_exp::paged::scoped_ram_index_fp8_override(Some(false));
    let int8 = int8_config();
    for (c, plan, dtype, block, runway, max_blocks, extent) in [
        (
            flash_next_config(),
            load(false).1,
            MetalDtype::BFloat16,
            PHYSICAL_BLOCK,
            96,
            2_080,
            Some(165),
        ),
        (
            int8.clone(),
            load_with(&int8, false, STUDIO_WORKING_SET).1,
            MetalDtype::Int8,
            423_936,
            256,
            2_304,
            None,
        ),
    ] {
        let pool = plan.pool.unwrap();
        let adapter =
            mlx_core::models::qwen4_exp::paged::create(&c, &pool, plan.ceiling_bytes()).unwrap();
        assert_eq!(adapter.cache_dtype(), dtype);
        assert_eq!(adapter.bytes_per_block().unwrap(), block, "{dtype:?}");
        assert_eq!(adapter.block_capacity(), runway, "{dtype:?}");
        let telemetry = adapter.block_telemetry().unwrap();
        assert_eq!(telemetry.max_total_blocks, max_blocks, "{dtype:?}");
        if let Some(extent) = extent {
            assert_eq!(adapter.extent_growth_blocks(), Some(extent));
            assert_eq!(adapter.memory_ceiling(), Some(plan.ceiling_bytes()));
        }
    }
}

/// The context limits publish the plan: the one window and the pool's
/// pages, the trained window, the rest-of-window rules and the page format.
/// A cap bounds the published window; the trained one stays native.
/// Mutation: publish the trained window as the effective one in
/// `Qwen4ExpContextLimits::from_plan` → red (262,144).
/// Mutation: no cap in `from_plan` → red (65,536).
#[test]
fn context_limits_publish_the_plan() {
    let c = flash_next_config();
    let (_, ar) = load(false);
    let limits =
        mlx_core::models::qwen4_exp::Qwen4ExpContextLimits::from_plan(&c, &ar, 262_144).unwrap();
    assert_eq!(
        limits,
        mlx_core::models::qwen4_exp::Qwen4ExpContextLimits {
            effective_window_tokens: 65_536,
            paged_block_capacity: 2_080,
            paged_block_size: 32,
            trained_window_tokens: 262_144,
            rest_of_window_output_budget: true,
            omitted_budget_is_rest_of_window: true,
            kv_format: "bf16".into(),
        }
    );
    let (_, mtp) = load(true);
    let limits =
        mlx_core::models::qwen4_exp::Qwen4ExpContextLimits::from_plan(&c, &mtp, 262_144).unwrap();
    assert_eq!(limits.effective_window_tokens, 65_536);
    let capped =
        mlx_core::models::qwen4_exp::Qwen4ExpContextLimits::from_plan(&c, &mtp, 50_000).unwrap();
    assert_eq!(capped.effective_window_tokens, 50_000);
    assert_eq!(capped.trained_window_tokens, 262_144);
    let int8 = int8_config();
    let (_, plan) = load_with(&int8, false, STUDIO_WORKING_SET);
    let limits =
        mlx_core::models::qwen4_exp::Qwen4ExpContextLimits::from_plan(&int8, &plan, 262_144)
            .unwrap();
    assert_eq!(limits.kv_format, "int8");
}

/// The load-free estimate is the plan the load makes: 65,536 on the 36 GB
/// input with or without MTP weights and with int8 pages; a lower
/// `--max-memory` never serves more. Mutation: leave the stores' cap out of
/// the held-back bytes in `estimate` → red (the AR window grows past the
/// load's).
#[test]
fn estimate_is_the_load_plan() {
    let c = flash_next_config();
    let ar = estimate_of(&c, live(0), None, None, false, DraftPrice::default()).unwrap();
    assert_eq!(
        ar,
        Qwen4ExpContextEstimate {
            window_tokens: load(false).1.pool.unwrap().lane.window.maximum(),
            bound: "memory".into(),
        }
    );
    assert_eq!(ar.window_tokens, 65_536);
    let mtp = estimate_of(&c, live(0), None, None, true, DraftPrice::default()).unwrap();
    assert_eq!(mtp.window_tokens, 65_536);
    let int8 = estimate_of(
        &int8_config(),
        live(0),
        None,
        None,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(int8.window_tokens, 65_536);
    let lower = estimate_of(
        &c,
        live(0),
        Some(16 << 30),
        None,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert!(lower.window_tokens <= ar.window_tokens);
}

/// A transformers checkpoint's stacked experts are the store's experts, not
/// its fixed weights: 48 BF16 layers inventory 241,591,910,400 B of experts
/// with a 4,816,896,000 B minimum, and the 36 GB plan streams them under a
/// cap below the inventory. Mutation: drop the `.mlp.experts.` arm of
/// `routed_expert_layer` → red (no experts; the floors do not fit).
#[test]
fn hf_experts_stream_from_the_plan() {
    use mlx_core::models::qwen4_exp::weights::{Store, Tensor};
    let c = flash_next_config();
    let mut store = Store::open_descriptors(&mlx_core_tests::fixture("qwen4-exp/bf16")).unwrap();
    assert!(!store.gguf);
    store.tensors.clear();
    let bf16 = |shape: Vec<usize>| {
        let bytes = shape.iter().product::<usize>() as u64 * 2;
        Tensor::safe_descriptor(shape, "BF16", bytes)
    };
    for layer in 0..48 {
        store.tensors.insert(
            format!("layers.{layer}.mlp.experts.gate_up_proj"),
            bf16(vec![512, 1280, 2560]),
        );
        store.tensors.insert(
            format!("layers.{layer}.mlp.experts.down_proj"),
            bf16(vec![512, 2560, 640]),
        );
    }
    let fixed_bytes = 4096 * 2560 * 2;
    store.tensors.insert(
        "layers.0.self_attn.q_proj.weight".into(),
        bf16(vec![4096, 2560]),
    );
    let inventory = store.load_inventory(&c, false).unwrap();
    assert_eq!(inventory.experts.all, 241_591_910_400);
    assert_eq!(inventory.experts.minimum, 4_816_896_000);
    assert_eq!(inventory.store_fixed_bytes, fixed_bytes);
    let decision = plan_store(
        "Qwen4Exp",
        &c,
        &inventory,
        live(0),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap_or_else(|error| panic!("the HF store must stream: {error}"));
    assert!(!decision.store.whole);
    assert!(decision.store.expert_cap_bytes < inventory.experts.all);
}

/// The KV allowance follows the requested context (Splash `allowance`'s
/// non-spill branch), so a 100K cap on the 36 GB input serves 102,400; the
/// stored states beside it are priced at that context.
/// Mutation: keep `min(trained, 64K)` whatever the request → red
/// (refused, the plan holds 65,536).
#[test]
fn flash_next_allowance_is_the_requested_context() {
    let c = flash_next_config();
    let transient = |window: u32| transient(&c, window);
    let pool = pool_input(&c, &transient, &|_| 0);
    let ar = |dynamic: u64| pool.plan_at(dynamic).lane.window.maximum();
    let decision = store_of(
        &c,
        live(0),
        None,
        Some(102_400),
        false,
        false,
        DraftPrice::default(),
    );
    assert_eq!(decision.states, states_reserve(&c, false, 102_400));
    assert_eq!(
        decision.allowance,
        allowance_dynamic_bytes(&[&ar], 102_400) + decision.states
    );
    let estimate = estimate_of(
        &c,
        live(0),
        None,
        Some(102_400),
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(estimate.window_tokens, 102_400);
    let unset = store_of(&c, live(0), None, None, false, false, DraftPrice::default());
    assert_eq!(unset.states, states_reserve(&c, false, 65_536));
    assert_eq!(
        unset.allowance,
        allowance_dynamic_bytes(&[&ar], 65_536) + unset.states
    );
}

/// A context the plan cannot hold under `--max-memory` fails with Splash's
/// text. Mutation: skip `check_context` → red (Ok).
#[test]
fn flash_next_context_above_the_plan_is_refused() {
    let c = flash_next_config();
    let error = estimate_of(
        &c,
        live(0),
        Some(8 << 30),
        Some(131_072),
        false,
        DraftPrice::default(),
    )
    .unwrap_err();
    assert!(
        error
            .reason
            .starts_with("Qwen4Exp: --max-context 131072 exceeds the "),
        "{}",
        error.reason
    );
    assert!(
        error
            .reason
            .contains("tokens the model and --max-memory allow; omit it or pass at most "),
        "{}",
        error.reason
    );
}

/// 400K serves the YaRN window: the pool lane prices 409,600 and a 128 GiB
/// working set holds it. Mutation: price the native window in
/// `pool_input` → red (refused).
#[test]
fn flash_next_400k_serves_the_yarn_window() {
    let mut c = flash_next_config();
    serve_context("Qwen4Exp", &mut c, Some(409_600)).unwrap();
    assert!(c.rope_scaling.yarn());
    let transient = |window: u32| transient(&c, window);
    assert_eq!(pool_input(&c, &transient, &|_| 0).shape.trained, 409_600);
    let large = LiveMemory {
        working_set_bytes: 128 << 30,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let estimate =
        estimate_of(&c, large, None, Some(409_600), false, DraftPrice::default()).unwrap();
    assert_eq!(estimate.window_tokens, 409_600);
}

/// Splash `engine_memory_plan_test` M3 Pro working set.
const M3_PRO_WORKING_SET: u64 = 28_991_029_248;

/// The pool block is the priced page in both formats (Splash
/// `bytesPerModelPage`): K/V, scales and the indexer's pooled keys in the
/// block's index plane, 8 bf16 rows of 128 per layer; K and V token-major.
/// Mutation X1: `page_layout` without the index plane → red (399,360).
#[test]
fn flash_next_pool_block_is_the_priced_page() {
    let _idx = mlx_core::models::qwen4_exp::paged::scoped_ram_index_fp8_override(Some(false));
    for (c, page) in [(flash_next_config(), 811_008), (int8_config(), 423_936)] {
        assert_eq!(flash_next_layout(&c).page_bytes(), page);
        let adapter = mlx_core::models::qwen4_exp::paged::create_with_blocks(&c, 1, 1).unwrap();
        assert_eq!(adapter.bytes_per_block().unwrap(), page);
        assert_eq!(
            adapter.page_layout(),
            mlx_paged_attn::PageLayout {
                values_token_major: true,
                index_rows: 8,
                index_dimension: 128,
                ..mlx_paged_attn::PageLayout::default()
            }
        );
    }
}

/// Unset `kvFormat` is int8 on Metal where the int8 page kernels serve the head
/// (128, 256) and bf16 elsewhere (including all non-Metal/CUDA backends); an
/// explicit int8 they cannot serve and an unknown format fail.
#[test]
fn flash_next_kv_format_defaults_to_int8_where_pages_serve() {
    let mut c = flash_next_config();
    assert_eq!(
        resolve_kv_format_for_metal("Q", None, &c, true).unwrap(),
        KvFormat::Int8
    );
    assert_eq!(
        resolve_kv_format_for_metal("Q", None, &c, false).unwrap(),
        KvFormat::Bf16
    );
    assert!(resolve_kv_format_for_metal("Q", Some("int8"), &c, false).is_err());
    c.head_dim = 128;
    assert_eq!(
        resolve_kv_format_for_metal("Q", None, &c, true).unwrap(),
        KvFormat::Int8
    );
    assert_eq!(
        resolve_kv_format_for_metal("Q", None, &c, false).unwrap(),
        KvFormat::Bf16
    );
    c.head_dim = 32;
    assert_eq!(
        resolve_kv_format_for_metal("Q", None, &c, true).unwrap(),
        KvFormat::Bf16
    );
    let error = resolve_kv_format_for_metal("Q", Some("int8"), &c, true).unwrap_err();
    assert!(
        error
            .reason
            .contains("no int8 page kernels for head_dim 32"),
        "{error}"
    );
    c.head_dim = 256;
    assert_eq!(
        resolve_kv_format_for_metal("Q", Some("bf16"), &c, true).unwrap(),
        KvFormat::Bf16
    );
    assert_eq!(
        resolve_kv_format("Q", Some("bf16"), &c).unwrap(),
        KvFormat::Bf16
    );
    assert!(resolve_kv_format("Q", Some("fp8"), &c).is_err());
}

/// The int8 page is Splash's: K/V 16,384 + 256 B of scales per tensor and
/// the bf16 index, 423,936 B; 256-page extents and runway. The 36 GB plan
/// keeps the 64K window in 2,304 pages and gives the bytes int8 saves to
/// the experts (cap 15,228,690,262 less the stored states); the M3 Pro too. Mutation:
/// `flash_next_layout` keeps bf16 → red (page 811,008).
#[test]
fn int8_pool_window_from_the_plan() {
    let _idx = mlx_core::models::qwen4_exp::paged::scoped_ram_index_fp8_override(Some(false));
    let c = int8_config();
    let layout = flash_next_layout(&c);
    assert_eq!(layout.page_bytes(), 423_936);
    assert_eq!(layout.row_bytes(), 13_248);
    assert_eq!(layout.extent_alignment_pages(), 256);
    assert_eq!(layout.minimum_extent_pages(), 256);
    assert_eq!(layout.extent_pages_for(2_304), 256);
    assert_eq!(layout.runway_pages(), 256);
    let (decision, plan) = load_with(&c, false, STUDIO_WORKING_SET);
    let states = states_reserve(&c, false, 65_536);
    assert_eq!(decision.states, states);
    assert_eq!(decision.allowance, 3_698_766_848 + states);
    assert_eq!(
        decision.store,
        StorePlan {
            whole: false,
            expert_cap_bytes: 15_228_690_262 - states,
            row_cache_bytes: 1_744_830_464,
        }
    );
    let pool = plan.pool.unwrap();
    assert_eq!(pool.lane.window.maximum(), 65_536);
    assert_eq!(pool.lane.window.bound(), "memory");
    assert_eq!((pool.runway_blocks, pool.max_blocks), (256, 2_304));
    let (decision, plan) = load_with(&c, false, M3_PRO_WORKING_SET);
    assert_eq!(decision.store.expert_cap_bytes, 14_242_993_596 - states);
    assert_eq!(plan.pool.unwrap().lane.window.maximum(), 65_536);
}

/// The MTP draft state is the one lane's, charged once: at a fixed dynamic
/// budget the int8 window is 66,175 (90,964 without MTP), and a load with
/// MTP weights keeps 64K in both formats beside the stored states. Mutation: `LaneKv::Pool`
/// also takes the state from the pool's KV (the state charged twice) → red
/// (a smaller window).
#[test]
fn mtp_state_prices_the_one_pool_window() {
    const DYNAMIC: u64 = 4_468_093_952;
    let _idx = mlx_core::models::qwen4_exp::paged::scoped_ram_index_fp8_override(Some(false));
    let c = int8_config();
    let transient = |window: u32| transient(&c, window);
    let state = lane_state(&c, true, DraftPrice::default());
    let mtp = pool_input(&c, &transient, &state).plan_at(DYNAMIC);
    assert_eq!(mtp.lane.window.maximum(), 66_175);
    assert_eq!(mtp.max_blocks, 2_304);
    assert_eq!(
        mtp.lane.lane_bytes,
        row_state_bytes(&c) + lane_state(&c, true, DraftPrice::default())(66_175)
    );
    let ar = pool_input(&c, &transient, &|_| 0).plan_at(DYNAMIC);
    assert_eq!((ar.lane.window.maximum(), ar.max_blocks), (90_964, 3_072));
    for (config, allowance, cap, max_blocks) in [
        (int8_config(), 4_454_974_464, 14_472_482_646, 2_304),
        (flash_next_config(), 5_224_301_568, 13_703_155_542, 2_080),
    ] {
        let (decision, plan) = load_with(&config, true, STUDIO_WORKING_SET);
        let states = states_reserve(&config, true, 65_536);
        assert_eq!(decision.states, states);
        assert_eq!(decision.allowance, allowance + states);
        assert_eq!(decision.store.expert_cap_bytes, cap - states);
        let pool = plan.pool.unwrap();
        assert_eq!(pool.lane.window.maximum(), 65_536);
        assert_eq!(pool.max_blocks, max_blocks);
    }
}

/// With the MTP head every prefill keeps its draft history: the lane's state
/// at a window is the MTP turn's draft state, the draft indexer keys of every
/// row (64 B at the Flash Next geometry) and a full prefill window of BF16
/// hidden rows waiting for the next draft pass (1,024 x 20,480 B). Without
/// the head the lane holds none.
/// Mutation: the waiting rows are left out of `lane_state` → red.
#[test]
fn the_load_plan_prices_the_lane_draft() {
    let c = flash_next_config();
    assert_eq!(memory::draft_index_bytes_per_token(&c), 64);
    assert_eq!(memory::draft_hidden_row_bytes(&c), 20_480);
    for window in [65_536u32, 262_144] {
        assert_eq!(
            lane_state(&c, true, DraftPrice::default())(window),
            draft_state_bytes(&c, u64::from(window)) + u64::from(window) * 64 + 20_971_520
        );
        assert_eq!(lane_state(&c, false, DraftPrice::default())(window), 0);
    }
}

/// With the disk tier on, the plan books its host staging beside the lane,
/// whatever the window (`MemoryFootprint::state_staging_bytes`): one encoded
/// state for the one staging buffer every state record goes through (cell
/// and, with the head, a window of waiting rows and the seed), the largest
/// array's host copy while a state is encoded, the copy queue and the
/// writer's queue of pages or draft segments behind it; off, nothing. The
/// lane's own state holds none of it.
/// Mutation: a staging buffer per lane → red. Mutation: the engine plan
/// leaves the staging out of its footprint → red.
#[test]
fn the_load_plan_books_the_state_staging() {
    use mlx_core::models::qwen4_exp::prefix_disk::QUEUE_BYTES;
    let c = flash_next_config();
    let cell = memory::state_cell_bytes(&c);
    let page = mlx_core::models::qwen4_exp::load_plan::flash_next_layout(&c).page_bytes();
    let writer = (mlx_paged_attn::DEFAULT_QUEUE_DEPTH as u64 + 3) * page;
    let encoded = memory::encoded_state_bytes(&c, false);
    assert!(encoded > cell);
    assert!(memory::encoded_state_bytes(&c, true) > cell + 1025 * 20_480);
    let linear = (0..c.num_hidden_layers).filter(|&i| c.linear(i)).count() as u64;
    let [conv, recurrent, ple, _] = memory::row_state_parts(&c);
    let largest = (conv / linear).max(recurrent / linear).max(ple);
    let off = state_staging(&c, false, true);
    assert_eq!(off, encoded + largest + QUEUE_BYTES + writer);
    assert!(off < 2 * encoded + largest + QUEUE_BYTES + writer);
    assert_eq!(off, memory::disk_staging_bytes(&c, false));
    assert_eq!(
        state_staging(&c, true, true),
        memory::disk_staging_bytes(&c, true)
    );
    assert!(memory::disk_staging_bytes(&c, true) > off);
    assert_eq!(state_staging(&c, true, false), 0);
    assert_eq!(state_staging(&c, false, false), 0);
    let (_, without) = load_with(&c, false, STUDIO_WORKING_SET);
    let decision = store_of(&c, live(0), None, None, false, true, DraftPrice::default());
    let held_back = decision.store.expert_cap_bytes + decision.store.row_cache_bytes;
    let with = plan_engine(
        "Qwen4Exp",
        &c,
        LiveMemory {
            working_set_bytes: STUDIO_WORKING_SET,
            ..live(FLASH_NEXT_LOADED)
        },
        held_back,
        None,
        false,
        true,
        DraftPrice::default(),
        decision.states,
    )
    .unwrap();
    assert_eq!(without.footprint.state_staging_bytes, 0);
    assert_eq!(with.footprint.state_staging_bytes, off);
    assert_eq!(
        with.pool.unwrap().lane.lane_bytes,
        without.pool.unwrap().lane.lane_bytes,
        "the lane holds no staging"
    );
}

/// The context estimate sets the state staging aside exactly when the load
/// would: `--max-cache-disk 0` plans no staging; the bare load plans the
/// load's, with the switch on (a persistent tier) and with it unset (a
/// temporary one).
/// Mutation: the disk plan ignores `cacheDisk` → red.
#[test]
fn the_estimate_follows_the_load_switch() {
    let c = flash_next_config();
    let off = mlx_core::models::qwen4_exp::Qwen4ExpLoadOptions {
        cache_disk: Some("0".to_string()),
        ..Default::default()
    };
    let bare = mlx_core::models::qwen4_exp::Qwen4ExpLoadOptions::default();
    for env in [Some("1"), None] {
        let disk = |options| {
            mlx_core::models::qwen4_exp::disk_plan("Qwen4Exp", options, env)
                .unwrap()
                .1
        };
        assert!(!disk(&off), "{env:?}");
        assert_eq!(state_staging(&c, true, disk(&off)), 0, "{env:?}");
        assert!(disk(&bare), "{env:?}");
        assert!(state_staging(&c, true, disk(&bare)) > 0, "{env:?}");
    }
}

/// A logged Flash Next UD-Q4_K_XL load (409 slots): the
/// M5 Max working set, the routed banks (`hotWeightBytes -
/// residentBankBytes`), the resident banks, the MLX bytes live before the
/// load (the logged weight budget less this plan without them), and a
/// largest routed layer inside the range the logged 409 slots allow.
const LOGGED_WORKING_SET: u64 = 115_448_725_504;
const LOGGED_ROUTED: u64 = 78_538_342_400;
const LOGGED_FIXED: u64 = 5_245_160_960;
const LOGGED_ACTIVE: u64 = 7_536_640;
const LOGGED_LARGEST_LAYER: u64 = 2_113_929_216;
/// `maxMemoryBytes` of the logged 71G load.
const LOGGED_71G: u64 = 76_235_669_504;
/// The expert cap the logged 71G load ran with (`weightBudgetBytes
/// 71,466,324,992` less the resident banks and the row cache) before per-32
/// INT8 recurrent state caching shrank `state_staging` by 83,165,184 B
/// (`115,642,368 - 32,477,184`).
const LOGGED_71G_CAP: u64 = 64_476_333_568;
const LOGGED_71G_INT8_STAGING_SAVINGS: u64 = 115_642_368 - 32_477_184;
const LOGGED_71G_CAP_WITH_INT8_STAGING: u64 = LOGGED_71G_CAP + LOGGED_71G_INT8_STAGING_SAVINGS;

fn logged_inventory() -> LoadInventory {
    let c = int8_config();
    LoadInventory {
        store_fixed_bytes: LOGGED_FIXED,
        vision_bytes: 0,
        experts: StreamedPart {
            all: LOGGED_ROUTED,
            minimum: 10 * (LOGGED_ROUTED + LOGGED_LARGEST_LAYER) / 512,
        },
        rows: row_cache_share(&c, 6 * 64 * MIB),
    }
}

/// The logged load's store and engine plans (int8 pages, the disk tier on, no MTP
/// head) under `max_memory`.
fn logged_load(max_memory: Option<u64>) -> (StoreDecision, MemoryPlan) {
    logged_load_beside(max_memory, 0)
}

/// [`logged_load`] with `other` bytes of other MLX memory (another model's
/// weights or pool) live in the process at load.
fn logged_load_beside(max_memory: Option<u64>, other: u64) -> (StoreDecision, MemoryPlan) {
    let c = int8_config();
    let live = |active: u64| LiveMemory {
        working_set_bytes: LOGGED_WORKING_SET,
        active_bytes: active + other,
        registered_pool_bytes: 0,
    };
    let decision = plan_store(
        "Qwen4Exp",
        &c,
        &logged_inventory(),
        live(LOGGED_ACTIVE),
        max_memory,
        None,
        false,
        true,
        DraftPrice::default(),
    )
    .unwrap();
    let held_back = decision.store.expert_cap_bytes + decision.store.row_cache_bytes;
    let plan = plan_engine(
        "Qwen4Exp",
        &c,
        live(LOGGED_ACTIVE + LOGGED_FIXED),
        held_back,
        max_memory,
        false,
        true,
        DraftPrice::default(),
        decision.states,
    )
    .unwrap();
    (decision, plan)
}

/// Partial slots of a streamed cap (`select_direct_residency_with`: the
/// slot bank budget of the cap over every routed byte).
fn logged_slots(cap: u64, largest: u64) -> u64 {
    cap * 512 / (LOGGED_ROUTED + largest)
}

/// The room a publication finds (`Inner::state_room`) with the pool at its
/// largest, one prefill pass at the window and the one lane's row live.
fn room(c: &Config, plan: &MemoryPlan) -> u64 {
    let pool = plan.pool.unwrap();
    let window = pool.lane.window.maximum();
    memory::state_room(
        plan.dynamic_budget_bytes,
        memory::prefill_scratch(
            c,
            mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK,
            window as usize,
        ),
        &PoolCharge {
            total_blocks: u64::from(pool.max_blocks),
            max_blocks: u64::from(pool.max_blocks),
            physical_block_bytes: pool.bytes_per_block,
            growth_copy_bytes: 0,
        },
        row_state_bytes(c),
    )
}

/// Under the logged 71G bound the streamed experts take everything the
/// allowance leaves. The plan gives three stored states of the 64K window
/// back from them: the room a publication finds holds three, the window
/// stays 65,536 in the same pool, and the store keeps 405 slots or more of
/// the 409 it had at either end of the largest layer's range. The fixture is
/// the record: without the states the cap is the logged 64,476,333,568.
/// Mutation: `states_reserve` gives 0 → red (the room is
/// below one state).
#[test]
fn a_71g_plan_leaves_room_for_three_states() {
    let _idx = mlx_core::models::qwen4_exp::paged::scoped_ram_index_fp8_override(Some(false));
    let c = int8_config();
    let (decision, plan) = logged_load(Some(LOGGED_71G));
    let pool = plan.pool.unwrap();
    let window = pool.lane.window.maximum();
    let one = memory::state_bytes(
        &c,
        65_536,
        mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK as u64,
        false,
    ) + mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes(65_536, 2_048);
    let room = room(&c, &plan);
    let cap = decision.store.expert_cap_bytes;
    let largest = [1_978_444_886, LOGGED_LARGEST_LAYER, 2_175_307_445];
    eprintln!(
        "71G: whole {}, cap {cap} B, states {} B, allowance {} B, dynamic {} B, window {window}, \
         pool max blocks {}, block {} B, room {room} B, one state at 65,536 {one} B, \
         cell {} B, slots at largest {largest:?}: {:?} (cap + states: {:?})",
        decision.store.whole,
        decision.states,
        decision.allowance,
        plan.dynamic_budget_bytes,
        pool.max_blocks,
        pool.bytes_per_block,
        memory::state_cell_bytes(&c),
        largest.map(|l| logged_slots(cap, l)),
        largest.map(|l| logged_slots(cap + decision.states, l)),
    );
    assert!(!decision.store.whole);
    assert_eq!(memory::state_cell_bytes(&c), 32_477_184);
    assert_eq!(STORED_STATES, 10);
    assert!(room >= STORED_STATES * one, "room {room} B");
    assert_eq!(cap + decision.states, LOGGED_71G_CAP_WITH_INT8_STAGING);
    assert_eq!(decision.states, STORED_STATES * one);
    assert_eq!(window, 65_536);
    for largest in largest {
        assert_eq!(logged_slots(LOGGED_71G_CAP, largest), 409);
        assert!(logged_slots(cap, largest) >= 405, "{largest}");
    }
}

/// One stored state of the logged load's 64K window, as a publication prices it.
fn logged_state(c: &Config) -> u64 {
    memory::state_bytes(
        c,
        65_536,
        mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK as u64,
        false,
    ) + mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes(65_536, 2_048)
}

/// With no bound the logged 128 GB Mac holds every expert and the stored
/// states beside the pool: the store is the one of the plan without states,
/// the window stays 262,144 and the room a publication finds holds three
/// states.
/// Mutation: a whole store keeps the plan without
/// states → red (states 0).
#[test]
fn the_unbounded_whole_store_keeps_its_store_and_holds_three_states() {
    let c = int8_config();
    let (decision, plan) = logged_load(None);
    let one = logged_state(&c);
    let base = plan_lanes(
        "Qwen4Exp",
        &c,
        &logged_inventory(),
        LiveMemory {
            working_set_bytes: LOGGED_WORKING_SET,
            active_bytes: LOGGED_ACTIVE,
            registered_pool_bytes: 0,
        },
        None,
        None,
        false,
        true,
        DraftPrice::default(),
        0,
    )
    .unwrap();
    let room = room(&c, &plan);
    eprintln!(
        "unbounded: {decision:?}; dynamic {} B, window {}, room {room} B, one state {one} B",
        plan.dynamic_budget_bytes,
        plan.pool.unwrap().lane.window.maximum(),
    );
    assert!(decision.store.whole);
    assert_eq!(decision.states, STORED_STATES * one);
    assert_eq!(decision.store, base.store);
    assert_eq!(decision.allowance, base.allowance + decision.states);
    assert_eq!(plan.pool.unwrap().lane.window.maximum(), 262_144);
    assert!(room >= STORED_STATES * one, "room {room} B");
}

/// A whole store's pool grows into all its slack, so the stored states need
/// the reserve there too. At the first bound at which the logged plan without
/// states holds every expert, 944 MiB above it (the plan without states had
/// under one state's room in that band), and with no bound beside 0.125 to
/// 6.25 GiB of other MLX memory live at load (a draft, another model), the
/// room a publication finds holds three states of the 64K window and the
/// window holds 64K; a store that streams for the reserve keeps 480 slots or
/// more.
/// Mutation: a whole store keeps the plan without
/// states → red (room 81,395,712 B at the first bound).
#[test]
fn a_whole_store_with_little_slack_leaves_room_for_three_states() {
    let c = int8_config();
    let one = logged_state(&c);
    let whole_without = |bound: u64| {
        plan_lanes(
            "Qwen4Exp",
            &c,
            &logged_inventory(),
            LiveMemory {
                working_set_bytes: LOGGED_WORKING_SET,
                active_bytes: LOGGED_ACTIVE,
                registered_pool_bytes: 0,
            },
            Some(bound),
            None,
            false,
            true,
            DraftPrice::default(),
            0,
        )
        .is_ok_and(|decision| decision.store.whole)
    };
    let (mut low, mut high) = (LOGGED_71G, LOGGED_WORKING_SET);
    while low < high {
        let mid = low + (high - low) / 2;
        if whole_without(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    let first = low;
    assert!(whole_without(first) && !whole_without(first - 1));
    let cases = [
        ("first whole bound", Some(first), 0),
        ("first whole bound + 944 MiB", Some(first + 944 * MIB), 0),
        ("no bound, other 0.125 GiB", None, GIB / 8),
        ("no bound, other 1.25 GiB", None, 5 * GIB / 4),
        ("no bound, other 5.5 GiB", None, 11 * GIB / 2),
        ("no bound, other 6.25 GiB", None, 25 * GIB / 4),
    ];
    for (name, bound, other) in cases {
        let (decision, plan) = logged_load_beside(bound, other);
        let window = plan.pool.unwrap().lane.window.maximum();
        let room = room(&c, &plan);
        let slots = if decision.store.whole {
            512
        } else {
            logged_slots(decision.store.expert_cap_bytes, LOGGED_LARGEST_LAYER)
        };
        eprintln!(
            "{name} ({bound:?} B, other {other} B): whole {}, states {} B, window {window}, \
             room {room} B = {:.2} states, slots {slots}",
            decision.store.whole,
            decision.states,
            room as f64 / one as f64
        );
        assert!(room >= STORED_STATES * one, "{name}: room {room} B");
        assert!(window >= 65_536, "{name}: window {window}");
        assert!(
            decision.store.whole || slots >= 480,
            "{name}: slots {slots}"
        );
    }
}

/// A draft checkpoint directory holding `config` as its `config.json`.
fn draft_dir(config: serde_json::Value) -> TempDir {
    let dir = TempDir::new("mlx-qwen4-draft");
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    dir
}

/// The released Flash Next DFlash2 config (`config.json` of
/// `incoai/Qwen3.8-Flash-Next-DFlash2`), read by the checkpoint parser.
fn flash_next_draft_config() -> DFlash2Config {
    read_dflash2_config(
        draft_dir(serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                "mask_token_id": 248_077, "selector_rank": 256, "selector_top_k": 16,
                "target_layer_ids": [5, 15, 25, 35, 45]
            },
            "head_dim": 128, "hidden_size": 2560, "intermediate_size": 7680,
            "is_causal": false,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention"
            ],
            "max_position_embeddings": 262_144, "num_attention_heads": 32,
            "num_hidden_layers": 5, "num_key_value_heads": 8, "num_target_layers": 48,
            "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10_000, "rope_type": "default"},
            "sliding_window": 2048, "vocab_size": 248_320
        }))
        .path(),
    )
    .unwrap()
}

/// The released draft on the Flash Next geometry: a 42,106,880-byte K/V
/// ring, the five tapped layers' outputs of a 1,024-row pass held until it
/// ends (5 x 1,024 x 20,480 B) and the evaluated taps of the ring's 2,047
/// rows and one pass kept between cycles (5 x 3,071 x 5,120 B). The lane
/// holds them whatever the window, beside the MTP terms. On the 36 GB
/// input the allowance grows by the lane, the streamed store gives it up,
/// the window stays and the engine plan reports the weights; an estimate
/// counts the weights as loaded.
/// MUTATION: the draft priced at 0 → red (the lane).
#[test]
fn the_draft_is_priced_in_the_lane_and_the_plan() {
    let c = flash_next_config();
    let price = DraftPrice::of(&c, &flash_next_draft_config(), 547_000_000);
    assert_eq!(price.ring, 42_106_880);
    assert_eq!(price.pass_taps, 104_857_600);
    assert_eq!(price.kept_taps, 78_617_600);
    assert_eq!(price.lane(), 225_582_080, "the lane");
    for window in [65_536u32, 262_144] {
        assert_eq!(lane_state(&c, false, price)(window), price.lane());
        assert_eq!(
            lane_state(&c, true, price)(window),
            lane_state(&c, true, DraftPrice::default())(window) + price.lane()
        );
    }
    let live_at = |active: u64| LiveMemory {
        working_set_bytes: STUDIO_WORKING_SET,
        ..live(active)
    };
    let plan_of = |draft: DraftPrice| {
        let decision = store_of(&c, live_at(draft.weights), None, None, false, false, draft);
        let held_back = decision.store.expert_cap_bytes + decision.store.row_cache_bytes;
        let plan = plan_engine(
            "Qwen4Exp",
            &c,
            live_at(FLASH_NEXT_LOADED + draft.weights),
            held_back,
            None,
            false,
            false,
            draft,
            decision.states,
        )
        .unwrap();
        (decision, plan)
    };
    let (plain, plain_plan) = plan_of(DraftPrice::default());
    let (drafted, drafted_plan) = plan_of(price);
    eprintln!(
        "draft price {price:?}: allowance {} -> {}, cap {} -> {}, max blocks {} -> {}",
        plain.allowance,
        drafted.allowance,
        plain.store.expert_cap_bytes,
        drafted.store.expert_cap_bytes,
        plain_plan.pool.unwrap().max_blocks,
        drafted_plan.pool.unwrap().max_blocks,
    );
    assert_eq!(drafted.allowance, plain.allowance + price.lane());
    assert_eq!(drafted.states, plain.states);
    assert!(!drafted.store.whole);
    assert_eq!(
        drafted.store.expert_cap_bytes + price.lane() + price.weights,
        plain.store.expert_cap_bytes
    );
    assert_eq!(drafted_plan.footprint.draft_weights_bytes, price.weights);
    assert_eq!(plain_plan.footprint.draft_weights_bytes, 0);
    assert_eq!(drafted_plan.pool.unwrap().lane.window.maximum(), 65_536);
    assert_eq!(
        estimate_of(&c, live_at(0), None, Some(65_536), false, price)
            .unwrap()
            .window_tokens,
        65_536
    );
    let squeezed = DraftPrice {
        weights: 24 * GIB,
        ..price
    };
    assert!(
        estimate_of(&c, live_at(0), None, Some(65_536), false, squeezed).is_err(),
        "an estimate counts the draft's weights"
    );
}

/// The released Qwen4-35B-A3B DFlash2 config (`RadixArk/Qwen4-35B-A3B-Dflash2`),
/// with `num_target_layers: null`, `is_causal: true`, `16Q/2KV/128D`.
fn qwen4_35b_draft_config() -> DFlash2Config {
    read_dflash2_config(
        draft_dir(serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "attention_value_scale": null,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248_070,
                "num_target_layers": null,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [1, 8, 16, 24, 32]
            },
            "head_dim": 128,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "is_causal": true,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention"
            ],
            "max_position_embeddings": 262_144,
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "num_target_layers": null,
            "projector_type": null,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
            "sliding_window": 2048,
            "vocab_size": 248_320
        }))
        .path(),
    )
    .unwrap()
}

/// A DFlash2 draft takes precedence over an inline `blk.{L}` or auxiliary MTP
/// head instead of refusing to load: `check_auto_draft_residency` compares the
/// base MTP inventory against the MTP-disabled candidate inventory without
/// double-charging MTP alongside DFlash2.
#[test]
fn the_head_and_a_draft_do_not_load_together() {
    let c = compact_35b_config();

    let mut store = mlx_core::models::qwen4_exp::weights::Store::open_descriptors(
        &mlx_core_tests::fixture("qwen4-exp/bf16"),
    )
    .unwrap();
    store.tensors.clear();
    store.inline_mtp_block = Some(40);
    for part in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        store.tensors.insert(
            format!("blk.40.{part}.weight"),
            mlx_core::models::qwen4_exp::weights::Tensor::gguf_descriptor(
                vec![256 * 512, 2048],
                mlx_core::utils::gguf::GgufTensorType::Q4K,
            ),
        );
    }
    store.tensors.insert(
        "visual.patch_embed.weight".into(),
        mlx_core::models::qwen4_exp::weights::Tensor::safe_descriptor(
            vec![1024, 1024],
            "BF16",
            2 << 20,
        ),
    );
    let base_inv = store.load_inventory(&c, true).unwrap();
    let mtp_est = store.mtp_bank_estimate().unwrap();
    assert!(
        mtp_est > 0,
        "inline blk.40 MTP banks must be estimated when enabled"
    );
    assert_eq!(base_inv.store_fixed_bytes, mtp_est);
    let aux_with_mtp = store.auxiliary_cache_allowance().unwrap();

    // Enabling DFlash2 disables inline MTP budgeting while preserving
    // `inline_mtp_block` (so blk.40 stays non-hot) and keeping vision.
    store.set_mtp_disabled(true);
    let cand_inv = store.load_inventory(&c, true).unwrap();
    assert_eq!(store.inline_mtp_block, Some(40));
    assert_eq!(
        store.hot_bytes().unwrap(),
        0,
        "blk.40 must stay excluded from trunk hot_bytes even when mtp_disabled is true"
    );
    assert!(store.is_auxiliary("blk.40.ffn_gate_exps.weight"));
    assert_eq!(store.mtp_bank_estimate().unwrap(), 0);
    assert_eq!(store.mtp_bank_bytes().unwrap(), 0);
    assert!(!store.mtp_banks_ready());
    assert_eq!(cand_inv.store_fixed_bytes, 0);
    assert_eq!(cand_inv.vision_bytes, base_inv.vision_bytes);
    assert!(
        store.auxiliary_cache_allowance().unwrap() <= aux_with_mtp,
        "disabling MTP must not increase auxiliary_cache_allowance"
    );

    // Fallback re-enables inline blk.40 MTP cleanly.
    store.set_mtp_disabled(false);
    let restored_inv = store.load_inventory(&c, true).unwrap();
    assert_eq!(restored_inv.store_fixed_bytes, base_inv.store_fixed_bytes);
    assert_eq!(store.mtp_bank_estimate().unwrap(), mtp_est);

    let draft_cfg = qwen4_35b_draft_config();
    assert!(draft_cfg.is_causal);
    let price = DraftPrice::of(&c, &draft_cfg, 1_100_000_000);
    assert!(
        check_auto_draft_residency(
            "Qwen4Exp",
            &c,
            &base_inv,
            &cand_inv,
            live(0),
            None,
            None,
            true,
            false,
            price,
            mlx_core::engine::memory_plan::Margin::Unguarded,
            None,
        )
        .is_ok(),
        "DFlash2 must take precedence over inline blk.40 MTP when residency fits"
    );
}

#[test]
fn auto_draft_discovery_pairs_qwen4_35b_without_cross_pairing_flash_next() {
    // No "qwen" in the root's name: with "qwen4" a uuid holding "35b" made the root a Qwen4-35B repo (case 4 failed).
    let root = std::env::temp_dir().join(format!("mlx-draft-disc-{}", uuid::Uuid::new_v4()));
    let make_draft = |dir: &Path| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("model.safetensors"), "x").unwrap();
    };

    // Place BOTH sibling companion directories side-by-side under `root`.
    let flash_sibling = root.join("Qwen3.8-Flash-Next-DFlash2");
    let qwen4_35b_sibling = root.join("Qwen4-35B-A3B-DFlash2");
    make_draft(&flash_sibling);
    make_draft(&qwen4_35b_sibling);

    // 1. Qwen4-35B-A3B quant subfolder pairs ONLY with `qwen4-35b-a3b-dflash2`.
    let quant_35b = root.join("Qwen4-35B-A3B-GGUF").join("UD-Q4_K_XL");
    std::fs::create_dir_all(&quant_35b).unwrap();
    let shard_35b = quant_35b.join("Qwen4-35B-A3B-UD-Q4_K_XL.gguf");
    std::fs::write(&shard_35b, "gguf").unwrap();
    assert_eq!(
        discover_qwen4_dflash2_candidates(&shard_35b, None),
        vec![qwen4_35b_sibling.clone()],
        "Qwen4-35B-A3B must pair ONLY with qwen4-35b-a3b-dflash2, never Flash-Next"
    );

    // 2. Qwen3.8-Flash-Next quant subfolder pairs ONLY with `qwen3.8-flash-next-dflash2`.
    let quant_fn = root.join("qwen3.8-flash-next-gguf").join("UD-Q4_K_XL");
    std::fs::create_dir_all(&quant_fn).unwrap();
    let shard_fn = quant_fn.join("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf");
    std::fs::write(&shard_fn, "gguf").unwrap();
    assert_eq!(
        discover_qwen4_dflash2_candidates(&shard_fn, None),
        vec![flash_sibling.clone()],
        "Qwen3.8-Flash-Next must pair ONLY with qwen3.8-flash-next-dflash2, never 35B"
    );

    // 3. Colocated `<repoDir>/draft/` outranks sibling `Qwen4-35B-A3B-DFlash2`.
    let repo_draft = root.join("Qwen4-35B-A3B-GGUF").join("draft");
    make_draft(&repo_draft);
    let found = discover_qwen4_dflash2_candidates(&shard_35b, None);
    assert_eq!(found, vec![repo_draft, qwen4_35b_sibling]);

    // 4. Flat standalone `.gguf` in a bare dir does NOT wander into parent.
    let flat = root.join("bare-store");
    std::fs::create_dir_all(&flat).unwrap();
    let flat_shard = flat.join("model.gguf");
    std::fs::write(&flat_shard, "gguf").unwrap();
    assert!(discover_qwen4_dflash2_candidates(&flat_shard, None).is_empty());

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn draft_price_of_checkpoint_rejects_out_of_range_next_attn_mix_layer() {
    let c = compact_35b_config();
    let dir = draft_dir(serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 248_070,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [1, 8, 16, 24, 39]
        },
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "is_causal": true,
        "layer_types": ["sliding_attention"],
        "max_position_embeddings": 262_144,
        "num_attention_heads": 16,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "num_target_layers": null,
        "rms_norm_eps": 1e-6,
        "sliding_window": 2048,
        "vocab_size": 248_320
    }));
    std::fs::write(dir.join("model.safetensors"), "x").unwrap();
    let err = DraftPrice::of_checkpoint("Qwen4Exp", &c, &dir).unwrap_err();
    assert!(
        err.reason.contains("NextAttnMix"),
        "expected NextAttnMix range error, got: {}",
        err.reason
    );
}

#[test]
fn metal_prefill_chunk_defaults_2048_for_35b_and_1024_for_flash_next() {
    if std::env::var_os("MLX_QWEN4_PREFILL_CHUNK").is_some() {
        return;
    }
    let flash = flash_next_config();
    let c35b = compact_35b_config();
    assert_eq!(
        mlx_core::models::qwen4_exp::prefill_chunk_for(&flash),
        mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK
    );
    if mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        let want_35b = mlx_core::models::qwen4_exp::prefill_chunk_for(&c35b);
        assert!(
            matches!(want_35b, 4096 | 2048 | 1024),
            "unexpected 35B chunk {want_35b}"
        );
        // On < 64 GiB Macs (e.g. 36 GiB M3 Pro), 35B keeps default 1024.
        {
            let _host = memory::scoped_test_host(memory::HostMemory {
                physical: 36 * GIB,
                free: 20 * GIB,
                ..Default::default()
            });
            let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
            assert_eq!(mlx_core::models::qwen4_exp::prefill_chunk_for(&c35b), 1024);
        }
        // On >= 64 GiB macOS Metal, 35B upgrades to 4096 even when other apps
        // leave low `host.available()`.
        if mlx_core::accelerator::host_has_metal() && !mlx_core::accelerator::cuda_ops_available() {
            let _host = memory::scoped_test_host(memory::HostMemory {
                physical: 64 * GIB,
                free: 512 * MIB,
                anonymous: 40 * GIB,
                ..Default::default()
            });
            let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
            assert_eq!(mlx_core::models::qwen4_exp::prefill_chunk_for(&c35b), 4096);
        }
        // Verify `Decoder::prefill_rows_at` does NOT clamp `4096` back down to `1024`
        // when `host_prefill_scratch` is `None`, and halves cleanly when set.
        let (mut decoder, _) = super::super::tests::tiny_decoder();
        decoder.config = std::sync::Arc::new(c35b.clone());
        decoder.prefill_chunk_size = 4096;
        decoder.host_prefill_scratch = None;
        assert_eq!(decoder.prefill_rows_at(0), 4096);
        assert_eq!(decoder.prefill_rows_at(32_768), 4096);
        let tiny_budget = mlx_core::models::qwen4_exp::memory::prefill_scratch(&c35b, 512, 4096);
        decoder.host_prefill_scratch = Some(tiny_budget);
        let halved = decoder.prefill_rows_at(2048);
        assert!(
            (1..=512).contains(&halved),
            "host_prefill_scratch must halve 4096 chunk cleanly, got {halved}"
        );
    }
}

/// Round-2 High #2 regression: on a tight memory budget where target-only fits
/// at `max_context` but target + DFlash2 draft does not fit, an auto-discovered
/// draft (`draft_is_auto = true`) falls back cleanly to target-only (both in
/// `estimate_with_draft_policy` and `plan_store_with_draft_policy`), while an
/// explicit `draftModelPath` (`draft_is_auto = false`) still fails with `Err`.
#[test]
fn auto_discovered_draft_falls_back_to_target_only_on_tight_memory() {
    let c = flash_next_config();
    let inv = inventory();
    let live_base = live(0);
    let margin = mlx_core::engine::memory_plan::Margin::Unguarded;
    let max_ctx = Some(65_536u32);

    // Measure exact target-only budget that succeeds at 65_536 tokens.
    let target_only_est = estimate_with_margin(
        "Qwen4Exp",
        &c,
        &inv,
        live_base,
        None,
        max_ctx,
        false,
        false,
        DraftPrice::default(),
        margin,
    )
    .unwrap();
    assert_eq!(target_only_est.window_tokens, 65_536);

    // Choose a tight `max_memory` (13 GiB) where target-only fits 65_536 tokens,
    // while adding a 6 GiB draft pushes target + draft over the budget.
    let draft = DraftPrice {
        weights: 6 * GIB,
        ring: 64 * MIB,
        pass_taps: 128 * MIB,
        kept_taps: 128 * MIB,
    };
    let tight_max_mem = Some(13 * GIB);
    let target_only_tight = estimate_with_margin(
        "Qwen4Exp",
        &c,
        &inv,
        live_base,
        tight_max_mem,
        max_ctx,
        false,
        false,
        DraftPrice::default(),
        margin,
    )
    .expect("target-only must fit at tight_max_mem");
    assert_eq!(target_only_tight.window_tokens, 65_536);

    // Explicit draft (`draft_is_auto = false`) must fail strictly.
    assert!(
        estimate_with_draft_policy(
            "Qwen4Exp",
            &c,
            &inv,
            live_base,
            tight_max_mem,
            max_ctx,
            false,
            false,
            draft,
            false,
            margin,
        )
        .is_err(),
        "explicit draftModelPath must fail when draft exceeds tight max_memory"
    );

    // Auto-discovered draft (`draft_is_auto = true`) must fall back to target-only.
    let auto_est = estimate_with_draft_policy(
        "Qwen4Exp",
        &c,
        &inv,
        live_base,
        tight_max_mem,
        max_ctx,
        false,
        false,
        draft,
        true,
        margin,
    )
    .expect("auto-discovered draft must fall back to target-only on tight max_memory");
    assert_eq!(auto_est, target_only_tight);

    // Store planning must also drop the auto-discovered draft before shrinking
    // target residency, returning the exact target-only StoreDecision.
    let target_only_store = plan_store_with_margin(
        "Qwen4Exp",
        &c,
        &inv,
        live_base,
        tight_max_mem,
        max_ctx,
        false,
        false,
        DraftPrice::default(),
        margin,
    )
    .unwrap();
    let (auto_store, keep_draft) = plan_store_with_draft_policy(
        "Qwen4Exp",
        &c,
        &inv,
        live_base,
        tight_max_mem,
        max_ctx,
        false,
        false,
        draft,
        true,
        margin,
    )
    .expect("plan_store_with_draft_policy must succeed target-only when auto draft does not fit");
    assert!(!keep_draft, "auto draft must be dropped on tight memory");
    assert_eq!(auto_store, target_only_store);

    // With ample memory (`WORKING_SET`, no `max_memory`), auto draft is kept.
    let (_, kept_when_fits) = plan_store_with_draft_policy(
        "Qwen4Exp", &c, &inv, live_base, None, max_ctx, false, false, draft, true, margin,
    )
    .expect("auto draft must be kept when it fits");
    assert!(
        kept_when_fits,
        "auto draft should remain enabled when it fits"
    );
}

/// Fix 3 regression: on live CUDA loads with a DFlash2 draft,
/// `plan_engine_with_margin` reserves multi-lane working memory for lanes
/// `2..=LANES` (`row_state + ring + kept_taps` each) beside the KV pool so
/// `scheduled_state_budget` holds all 4 concurrent DFlash2 lanes plus
/// `states_reserve` even at the worst-case `total_blocks = max_blocks - 1`
/// growth-copy peak, while never shrinking served context on tight hosts and
/// staying 0 on default Metal-calibrated plans.
#[test]
fn cuda_multilane_draft_reserve_protects_four_lanes_without_shrinking_tight_context() {
    let mut c = flash_next_config();
    c.kv_format = mlx_core::transformer::KvFormat::Bf16;
    c.activation_bf16 = true;
    let draft = DraftPrice {
        weights: 512 * MIB,
        ring: 41 * MIB,
        pass_taps: 320 * MIB,
        kept_taps: 150 * MIB,
    };

    // Default Metal-calibrated unit-test mode keeps both CUDA reserves at 0.
    assert_eq!(cuda_multilane_draft_reserve(&c, draft), 0);
    assert_eq!(cuda_windows_wddm_commit_reserve(), 0);

    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }

    mlx_core::models::qwen4_exp::memory::with_tiled_cuda_prefill_scratch(true, || {
        mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
            mlx_core::models::qwen4_exp::memory::with_cuda_planned_prefill_chunk(
                Some(4096),
                || {
                    let expected_extra = (mlx_core::models::qwen4_exp::LANES.saturating_sub(1)
                        as u64)
                        * (row_state_bytes(&c) + draft.ring + draft.kept_taps);
                    assert_eq!(cuda_multilane_draft_reserve(&c, draft), expected_extra);
                    assert_eq!(cuda_multilane_draft_reserve(&c, DraftPrice::default()), 0);
                    let expected_wddm = if cfg!(target_os = "windows") {
                        3 * GIB
                    } else {
                        0
                    };
                    assert_eq!(cuda_windows_wddm_commit_reserve(), expected_wddm);

                    // Spark-like 102 GiB unified host with ~80 GiB active weights.
                    let spark_live = LiveMemory {
                        working_set_bytes: 102 * GIB,
                        active_bytes: 80 * GIB,
                        registered_pool_bytes: 0,
                    };
                    let states = states_reserve(&c, false, 65_536);
                    let plan = plan_engine_with_margin(
                        "Qwen4Exp",
                        &c,
                        spark_live,
                        0,
                        None,
                        false,
                        true,
                        draft,
                        states,
                        mlx_core::engine::memory_plan::Margin::Ledger,
                    )
                    .expect("Spark plan with multi-lane DFlash2 reserve must succeed");
                    assert_eq!(
                        plan.footprint.held_back_bytes, expected_wddm,
                        "Windows CUDA Spark plan must hold back 3 GiB WDDM commit safety reserve"
                    );
                    let pool = plan.pool.unwrap();
                    assert_eq!(
                        pool.lane.window.maximum(),
                        262_144,
                        "multi-lane + WDDM reserves must preserve the full 262,144 served context on Spark"
                    );

                    // At worst-case `total_blocks = max_blocks - 1` (growth copy active!),
                    // `scheduled_state_budget - reserved_draft_lane` must cover all 4
                    // concurrent DFlash2 lanes plus `states_reserve`.
                    let physical = flash_next_layout(&c).page_bytes();
                    let max_blocks = u64::from(pool.max_blocks);
                    let worst_total = max_blocks.saturating_sub(1);
                    let worst_pool = mlx_core::models::qwen4_exp::memory::PoolCharge {
                        total_blocks: worst_total,
                        max_blocks,
                        physical_block_bytes: physical,
                        growth_copy_bytes: worst_total.saturating_mul(physical)
                            / full_attention_layers(&c).max(1) as u64,
                    };
                    let budget_after_reserved =
                        mlx_core::models::qwen4_exp::memory::scheduled_state_budget(
                            plan.dynamic_budget_bytes,
                            transient(&c, pool.lane.window.maximum()),
                            &worst_pool,
                        )
                        .saturating_sub(draft.lane());
                    let four_lanes_need = row_state_bytes(&c) + expected_extra;
                    assert!(
                        budget_after_reserved >= four_lanes_need + states,
                        "worst-case budget ({} MiB) must cover 4 DFlash2 lanes ({} MiB) + states ({} MiB)",
                        budget_after_reserved >> 20,
                        four_lanes_need >> 20,
                        states >> 20,
                    );

                    // Tight host where `expected_wddm` reduces max context below the
                    // unreserved window AND `expected_extra` would shrink it further:
                    // 1. On Windows CUDA, `expected_wddm` MUST still be retained (never
                    //    silently dropped even though it reduces max context).
                    // 2. `expected_extra` MUST still be skipped so it never shrinks
                    //    served context below the WDDM-safe baseline.
                    let tight_live = LiveMemory {
                        working_set_bytes: 102 * GIB,
                        active_bytes: 90 * GIB,
                        registered_pool_bytes: 0,
                    };
                    let tight_unreserved = MemoryPlan::evaluate(
                        MemoryFootprint {
                            working_set_bytes: tight_live.working_set_bytes,
                            max_memory_bytes: None,
                            active_bytes: tight_live.active_bytes,
                            other_pool_bytes: 0,
                            staging_bytes: 0,
                            state_staging_bytes: state_staging(&c, false, false),
                            draft_weights_bytes: draft.weights,
                            held_back_bytes: 0,
                            margin: mlx_core::engine::memory_plan::Margin::Ledger,
                        },
                        Some(pool_input(&c, &|w| transient(&c, w), &|w| {
                            lane_state(&c, false, draft)(w).saturating_add(states)
                        })),
                    )
                    .expect("tight unreserved plan must fit");
                    let tight_base = MemoryPlan::evaluate(
                        MemoryFootprint {
                            working_set_bytes: tight_live.working_set_bytes,
                            max_memory_bytes: None,
                            active_bytes: tight_live.active_bytes,
                            other_pool_bytes: 0,
                            staging_bytes: 0,
                            state_staging_bytes: state_staging(&c, false, false),
                            draft_weights_bytes: draft.weights,
                            held_back_bytes: expected_wddm,
                            margin: mlx_core::engine::memory_plan::Margin::Ledger,
                        },
                        Some(pool_input(&c, &|w| transient(&c, w), &|w| {
                            lane_state(&c, false, draft)(w).saturating_add(states)
                        })),
                    )
                    .expect("tight WDDM-safe baseline plan must fit");
                    let tight_plan = plan_engine_with_margin(
                        "Qwen4Exp",
                        &c,
                        tight_live,
                        0,
                        None,
                        false,
                        false,
                        draft,
                        states,
                        mlx_core::engine::memory_plan::Margin::Ledger,
                    )
                    .expect("tight plan must succeed with WDDM reserve retained");
                    if expected_wddm > 0 {
                        assert!(
                            tight_base.pool.unwrap().lane.window.maximum()
                                < tight_unreserved.pool.unwrap().lane.window.maximum(),
                            "test fixture must exercise a tight host where 3 GiB WDDM reserve lowers max context"
                        );
                        assert!(
                            tight_plan.footprint.held_back_bytes >= expected_wddm,
                            "Windows CUDA WDDM reserve must be kept even when it lowers max context"
                        );
                    }
                    assert_eq!(
                        tight_plan.pool.unwrap().lane.window.maximum(),
                        tight_base.pool.unwrap().lane.window.maximum(),
                        "multi-lane reserve must never shrink served context below the WDDM-safe baseline"
                    );
                },
            );
        });
    });
}

#[test]
fn auto_draft_request_and_soft_residency_gate() {
    assert_eq!(
        DraftRequest::from_options(Some("/explicit"), Some("/auto".into()), Some(false)),
        DraftRequest::Explicit(PathBuf::from("/explicit"))
    );
    assert_eq!(
        DraftRequest::from_options(Some("off"), Some("/auto".into()), Some(true)),
        DraftRequest::Disabled
    );
    assert_eq!(
        DraftRequest::from_options(None, Some("/auto".into()), Some(false)),
        DraftRequest::Disabled
    );
    assert_eq!(
        DraftRequest::from_options(None, Some("/auto".into()), None),
        DraftRequest::Auto {
            auto_draft_model_path: Some("/auto".into())
        }
    );

    // Soft residency gate rejects auto-draft when `!store.whole` (36 GB Studio)
    // and when a borderline host `direct_gate` would degrade.
    let c = flash_next_config();
    let price = DraftPrice::of(&c, &flash_next_draft_config(), 1_210_000_000);
    let studio_live = LiveMemory {
        working_set_bytes: STUDIO_WORKING_SET,
        ..live(0)
    };
    assert!(
        check_auto_draft_residency(
            "Qwen4Exp",
            &c,
            &inventory(),
            &inventory(),
            studio_live,
            None,
            None,
            false,
            false,
            price,
            mlx_core::engine::memory_plan::Margin::Unguarded,
            None,
        )
        .is_err(),
        "36 GB Studio (!store.whole) must soft-skip auto-draft"
    );
}

#[test]
fn vision_reserve_includes_feature_cache_budget_when_vision_present() {
    let c = flash_next_config();
    let expected_cache_budget = 128u64 * 256 * c.hidden_size as u64 * 2;
    assert_eq!(
        mlx_core::models::qwen4_exp::media::vision_feature_cache_budget_bytes(&c),
        expected_cache_budget
    );
    assert_eq!(expected_cache_budget, 160 << 20);

    let inv_text = inventory();
    assert_eq!(inv_text.vision_bytes, 0);
    assert_eq!(vision_reserve_bytes(&c, &inv_text), 0);

    let vision_weights = 500 << 20;
    let inv_vision = LoadInventory {
        vision_bytes: vision_weights,
        ..inv_text
    };
    let expected_reserve = vision_weights + expected_cache_budget;
    assert_eq!(vision_reserve_bytes(&c, &inv_vision), expected_reserve);

    // `plan_engine_with_margin` deducts the full `vision_reserve_bytes` from
    // dynamic headroom (`held_back`).
    let margin = mlx_core::engine::memory_plan::Margin::Unguarded;
    let plan_no_vision = plan_engine_with_margin(
        "Qwen4Exp",
        &c,
        live(0),
        0,
        None,
        false,
        false,
        DraftPrice::default(),
        0,
        margin,
    )
    .unwrap();
    let plan_with_vision = plan_engine_with_margin(
        "Qwen4Exp",
        &c,
        live(0),
        vision_reserve_bytes(&c, &inv_vision),
        None,
        false,
        false,
        DraftPrice::default(),
        0,
        margin,
    )
    .unwrap();
    assert_eq!(
        plan_no_vision
            .dynamic_budget_bytes
            .saturating_sub(plan_with_vision.dynamic_budget_bytes),
        expected_reserve,
        "plan_engine_with_margin must deduct vision weights + 160 MiB feature cache budget"
    );

    // `plan_store_with_margin` deducts the exact `vision_reserve_bytes`
    // (`vision_weights + 160 MiB` feature cache) from store headroom: planning
    // `inv_vision` at `live(0)` must match `inv_text` at `live(expected_reserve)`
    // bit-for-bit, and allocate strictly less store capacity than `inv_text` at
    // `live(vision_weights)` (which omits the 160 MiB feature cache).
    let store_with_vision = plan_store_with_margin(
        "Qwen4Exp",
        &c,
        &inv_vision,
        live(0),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
        margin,
    )
    .unwrap();
    let store_equiv = plan_store_with_margin(
        "Qwen4Exp",
        &c,
        &inv_text,
        live(expected_reserve),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
        margin,
    )
    .unwrap();
    let store_weights_only = plan_store_with_margin(
        "Qwen4Exp",
        &c,
        &inv_text,
        live(vision_weights),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
        margin,
    )
    .unwrap();
    assert_eq!(store_with_vision.store.whole, store_equiv.store.whole);
    assert_eq!(
        store_with_vision.store.expert_cap_bytes, store_equiv.store.expert_cap_bytes,
        "plan_store_with_margin must deduct exact vision_bytes + 160 MiB feature cache budget"
    );
    assert_eq!(
        store_with_vision.store.row_cache_bytes,
        store_equiv.store.row_cache_bytes
    );
    let total_cap = |d: &StoreDecision| d.store.expert_cap_bytes + d.store.row_cache_bytes;
    assert_eq!(
        total_cap(&store_weights_only).saturating_sub(total_cap(&store_with_vision)),
        expected_cache_budget,
        "feature cache reserve must reduce partial-store capacity by exactly 160 MiB"
    );
}

fn qwen4_35b_ud_q4_k_xl_config() -> Config {
    let mut c = compact_35b_config();
    c.kv_format = KvFormat::Int8;
    c.activation_bf16 = true;
    c.ple_layer_ids = vec![1];
    c
}

/// Real `Qwen4-35B-A3B UD-Q4_K_XL` inventory on macOS:
/// - Shard 1 hot weights = `22.99 GiB` (`3.29 GiB` fixed including resident
///   `IQ4_NL` `token_embd` + `19.70 GiB` routed experts across 40 layers x 256 experts)
/// - Inline `blk.40` MTP expert banks = `540 MiB` when enabled
/// - `mmproj-BF16` vision weights = `0.96 GiB`
/// - Inline `PlePool` + resident `token_embd` row cache = exact `DirectFill`
///   staging ring (`2 * (64 MiB + 16 KiB)`).
fn qwen4_35b_ud_q4_k_xl_inventory(c: &Config, with_inline_mtp: bool) -> LoadInventory {
    const ROUTED_BYTES: u64 = 21_152_715_571; // 19.70 GiB
    const FIXED_BYTES: u64 = 3_532_610_601; // 3.29 GiB (total hot = 22.99 GiB)
    const INLINE_MTP_BANKS: u64 = 540 * MIB;
    const MMPROJ_BF16: u64 = 898_000_000; // ~0.836 GiB weights (+ 128 MiB cache = 0.96 GiB vision reserve)
    let largest = ROUTED_BYTES / 40;
    let minimum = 8 * (ROUTED_BYTES + largest) / 256;
    let staging =
        mlx_core::models::qwen4_exp::weights::expert_slots::direct_staging_reserve_bytes();
    LoadInventory {
        store_fixed_bytes: FIXED_BYTES + if with_inline_mtp { INLINE_MTP_BANKS } else { 0 },
        vision_bytes: MMPROJ_BF16,
        experts: StreamedPart {
            all: ROUTED_BYTES,
            minimum,
        },
        rows: row_cache_share_with_options(c, staging, true, true),
    }
}

/// 36 GiB M3 Pro (`ws = 28.125 GiB`, `17.71 GiB` other apps open) with real
/// `Qwen4-35B-A3B UD-Q4_K_XL` + `mmproj-BF16` + `qwen4-35b-a3b-dflash2`:
/// must achieve `store.whole == true`, `256/256` direct residency, DFlash2
/// attached, `ctxWindow >= 90_000`, and `direct_gate` passing despite
/// `17.71 GiB` of other apps' non-reclaimable RAM.
#[test]
fn m3_pro_36gb_qwen4_35b_with_mmproj_and_dflash2_admits_direct_and_90k_plus_context() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
    let m3_pro_host = memory::HostMemory {
        physical: 36 * GIB,
        free: 4 * GIB,
        file: 2 * GIB,
        anonymous: 12_000_000_000,
        purgeable: 0,
        wired: 5_000_000_000,
        compressor: 2_015_000_000, // total non_reclaimable ~= 17.71 GiB
        ..Default::default()
    };
    let _host = memory::scoped_test_host(m3_pro_host);
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);

    let c = qwen4_35b_ud_q4_k_xl_config();
    let base_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, true);
    let cand_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, false);
    let expected_staging =
        mlx_core::models::qwen4_exp::weights::expert_slots::direct_staging_reserve_bytes();
    assert_eq!(
        cand_inv.rows,
        StreamedPart {
            all: expected_staging,
            minimum: expected_staging
        }
    );
    assert_eq!(host_margin(), mlx_core::engine::memory_plan::Margin::Ledger);

    // Price DFlash2 at actual Q4/g64 resident bytes (~389.96 MiB).
    let dir = std::env::temp_dir().join(format!("mlx-qwen4-35b-36g-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let draft_cfg = qwen4_35b_draft_config();
    let fake_file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    fake_file.set_len(800 * MIB).unwrap();
    let resident_draft =
        mlx_core::models::qwen3_5::dflash2::dflash2_resident_bytes(&dir, &draft_cfg)
            .expect("dflash2_resident_bytes");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        (385 * MIB..=395 * MIB).contains(&resident_draft),
        "35B DFlash2 Q4/g64 resident bytes expected ~390 MiB, got {:.2} MiB",
        resident_draft as f64 / MIB as f64
    );

    memory::with_tiled_metal_prefill_scratch(true, || {
        let draft_price = DraftPrice::of(&c, &draft_cfg, resident_draft);
        let live_36g = LiveMemory {
            working_set_bytes: M3_PRO_36G_WS,
            active_bytes: 0,
            registered_pool_bytes: 0,
        };
        let margin = host_margin();

        // Auto-draft residency check admits DFlash2 despite 17.71 GiB other apps.
        check_auto_draft_residency(
            "Qwen4Exp",
            &c,
            &base_inv,
            &cand_inv,
            live_36g,
            None,
            None,
            true,
            true,
            draft_price,
            margin,
            Some(&m3_pro_host),
        )
        .expect("36 GiB M3 Pro must admit auto-DFlash2 despite 17.71 GiB other apps");

        // Store plan achieves whole-store 256/256 residency.
        let cand_live = LiveMemory {
            active_bytes: draft_price.weights,
            ..live_36g
        };
        let decision = plan_store_with_margin(
            "Qwen4Exp",
            &c,
            &cand_inv,
            cand_live,
            None,
            None,
            false,
            true,
            draft_price,
            margin,
        )
        .expect("36 GiB M3 Pro store plan with DFlash2 must succeed");
        assert!(decision.store.whole, "36 GiB M3 Pro must get whole store");
        assert_eq!(decision.store.expert_cap_bytes, cand_inv.experts.all);

        // `direct_gate` admits 256/256 direct banks while still recording other apps' telemetry.
        let anon_need = cand_inv
            .store_fixed_bytes
            .saturating_add(decision.store.row_cache_bytes)
            .saturating_add(decision.allowance)
            .saturating_add(state_staging(&c, false, true))
            .saturating_add(draft_price.weights);
        let mut plan = memory::Plan {
            budget: 0,
            hot_bytes: cand_inv.store_fixed_bytes + cand_inv.experts.all,
            available_bytes: Some(m3_pro_host.available()),
            physical_bytes: Some(m3_pro_host.physical),
            resident_bank_bytes: Default::default(),
            partial_expert_slots: 0,
            direct: false,
            partial_direct_gate: false,
            direct_bytes: 0,
            direct_layers: 0,
            bank_budget: 0,
            live_non_reclaimable: 0,
            host: None,
            anonymous_need: anon_need,
            self_mlx_bytes: 0,
        };
        memory::direct_gate(&mut plan, anon_need, cand_inv.experts.all)
            .expect("macOS Metal direct_gate must ignore other apps' 17.71 GiB");
        assert_eq!(plan.live_non_reclaimable, m3_pro_host.non_reclaimable());
        assert_eq!(
            plan.bank_budget,
            m3_pro_host
                .physical
                .saturating_sub(memory::DIRECT_MARGIN)
                .saturating_sub(anon_need)
        );

        // Served context window reaches >= 90K (no longer stuck at 64K).
        let est = estimate_with_margin(
            "Qwen4Exp",
            &c,
            &cand_inv,
            live_36g,
            None,
            None,
            false,
            true,
            draft_price,
            margin,
        )
        .expect("36 GiB M3 Pro estimate with DFlash2 must succeed");
        assert!(
            est.window_tokens >= 90_000,
            "36 GiB M3 Pro + DFlash2 expected ctxWindow >= 90_000, got {}",
            est.window_tokens
        );
    });
}

/// 36 GiB M3 Pro target-only (no DFlash2): inline `blk.40` MTP is soft-skipped
/// so the store achieves `store.whole == true` (`256/256` direct residency) and
/// `ctxWindow >= 130_000`, while a 64 GiB Mac keeps inline MTP enabled and
/// explicit `auxiliaryModelPath` (`is_inline_mtp = false`) is never soft-skipped.
#[test]
fn m3_pro_36gb_qwen4_35b_target_only_soft_skips_inline_mtp_for_direct_and_130k_plus_context() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
    let _host = memory::scoped_test_host(memory::HostMemory {
        physical: 36 * GIB,
        free: 4 * GIB,
        ..Default::default()
    });
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);

    let c = qwen4_35b_ud_q4_k_xl_config();
    let base_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, true);
    let cand_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, false);
    let live_36g = LiveMemory {
        working_set_bytes: M3_PRO_36G_WS,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let margin = host_margin();

    memory::with_tiled_metal_prefill_scratch(true, || {
        // Keeping inline blk.40 MTP on 36 GiB forces partial slots (!store.whole).
        let with_mtp = plan_store_with_margin(
            "Qwen4Exp",
            &c,
            &base_inv,
            live_36g,
            None,
            None,
            true,
            true,
            DraftPrice::default(),
            margin,
        );
        assert!(
            with_mtp.is_err() || !with_mtp.as_ref().unwrap().store.whole,
            "keeping inline blk.40 MTP on 36 GiB should not fit whole store"
        );

        // Policy soft-skips inline MTP -> whole store 256/256 and >= 130K context.
        let (decision, effective_has_mtp) = plan_store_with_inline_mtp_policy(
            "Qwen4Exp",
            &c,
            &base_inv,
            &cand_inv,
            live_36g,
            None,
            None,
            true,
            true,
            true,
            DraftPrice::default(),
            margin,
        )
        .expect("36 GiB target-only policy plan must succeed");
        assert!(
            !effective_has_mtp,
            "inline blk.40 MTP must be soft-skipped on 36 GiB"
        );
        assert!(
            decision.store.whole,
            "36 GiB target-only must achieve whole store"
        );
        assert_eq!(decision.store.expert_cap_bytes, cand_inv.experts.all);

        let est = estimate_with_margin(
            "Qwen4Exp",
            &c,
            &cand_inv,
            live_36g,
            None,
            None,
            false,
            true,
            DraftPrice::default(),
            margin,
        )
        .expect("36 GiB target-only estimate must succeed");
        assert!(
            est.window_tokens >= 130_000,
            "36 GiB target-only expected ctxWindow >= 130_000, got {}",
            est.window_tokens
        );

        // Explicit `auxiliaryModelPath` (`is_inline_mtp = false`) is never soft-skipped.
        if let Ok((explicit_dec, explicit_mtp)) = plan_store_with_inline_mtp_policy(
            "Qwen4Exp",
            &c,
            &base_inv,
            &cand_inv,
            live_36g,
            None,
            None,
            true,
            false,
            true,
            DraftPrice::default(),
            margin,
        ) {
            assert!(
                explicit_mtp,
                "explicit auxiliary MTP must not be soft-skipped"
            );
            assert!(!explicit_dec.store.whole);
        }

        // On a 64 GiB Mac (`ws = 48 GiB`), inline MTP fits whole store and stays enabled.
        let live_64g = LiveMemory {
            working_set_bytes: 48 * GIB,
            active_bytes: 0,
            registered_pool_bytes: 0,
        };
        let (dec_64g, mtp_64g) = plan_store_with_inline_mtp_policy(
            "Qwen4Exp",
            &c,
            &base_inv,
            &cand_inv,
            live_64g,
            None,
            None,
            true,
            true,
            true,
            DraftPrice::default(),
            margin,
        )
        .expect("64 GiB plan with inline MTP must succeed");
        assert!(mtp_64g, "64 GiB Mac must keep inline MTP enabled");
        assert!(dec_64g.store.whole);
    });
}

/// 32 GiB Mac (`ws = 24.0 GiB`): inline `blk.40` MTP is soft-skipped and
/// partial expert slots jump to `>= 195 / 256` (up from ~62 with inline MTP).
#[test]
fn mac_32gb_qwen4_35b_soft_skips_inline_mtp_and_reaches_195_plus_partial_slots() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const MAC_32G_WS: u64 = 24 * GIB;
    let _host = memory::scoped_test_host(memory::HostMemory {
        physical: 32 * GIB,
        free: 4 * GIB,
        ..Default::default()
    });
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);

    let c = qwen4_35b_ud_q4_k_xl_config();
    let base_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, true);
    let cand_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, false);
    let live_32g = LiveMemory {
        working_set_bytes: MAC_32G_WS,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let margin = host_margin();

    memory::with_tiled_metal_prefill_scratch(true, || {
        let (decision, effective_has_mtp) = plan_store_with_inline_mtp_policy(
            "Qwen4Exp",
            &c,
            &base_inv,
            &cand_inv,
            live_32g,
            None,
            None,
            true,
            true,
            true,
            DraftPrice::default(),
            margin,
        )
        .expect("32 GiB Mac plan must succeed after soft-skipping inline MTP");
        assert!(!effective_has_mtp, "32 GiB Mac must soft-skip inline MTP");
        assert!(!decision.store.whole);
        let largest_layer = cand_inv.experts.all / 40;
        let slots = decision.store.expert_cap_bytes * 256 / (cand_inv.experts.all + largest_layer);
        assert!(
            slots >= 195,
            "32 GiB Mac expected >= 195 / 256 partial slots, got {slots} (cap {:.2} GiB)",
            decision.store.expert_cap_bytes as f64 / GIB as f64
        );
    });
}

/// `dflash2_resident_bytes` computes post-Q4/g64 resident weight bytes
/// matching `load_dflash2` (~390 MiB on Qwen4-35B-A3B draft) and clamps safely
/// to `file_bytes` on tiny dummy test files.
#[test]
fn dflash2_resident_bytes_matches_35b_geometry_and_handles_dummy_files() {
    use mlx_core::models::qwen3_5::dflash2::{
        dflash2_resident_bytes, load_dflash2, write_test_checkpoint,
    };

    // 1. Real Qwen4-35B-A3B DFlash2 geometry (~389.96 MiB tiled / ~387.15 MiB untiled).
    let dir_35b =
        std::env::temp_dir().join(format!("mlx-dflash2-res-35b-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir_35b).unwrap();
    let cfg_35b = qwen4_35b_draft_config();
    let f = std::fs::File::create(dir_35b.join("model.safetensors")).unwrap();
    f.set_len(800 * MIB).unwrap();
    let est_35b = dflash2_resident_bytes(&dir_35b, &cfg_35b).unwrap();
    let expected_merged = mlx_core::models::quant_dispatch::kquant_tiled_enabled()
        || mlx_core::accelerator::cuda_ops_available();
    let expected_35b = if expected_merged {
        408_902_144u64 // 389.96 MiB
    } else {
        405_953_024u64 // 387.15 MiB
    };
    assert_eq!(est_35b, expected_35b);

    // 2. Tiny dummy file ("x") clamps safely to 1 byte without failing.
    std::fs::write(dir_35b.join("model.safetensors"), "x").unwrap();
    assert_eq!(dflash2_resident_bytes(&dir_35b, &cfg_35b).unwrap(), 1);
    std::fs::remove_dir_all(&dir_35b).unwrap();

    // 3. Real loaded tiny DFlash2 checkpoint matches `load_dflash2` resident bytes
    //    within the optional `mask_embedding` row (`hidden_size * 2`).
    let dir_real =
        std::env::temp_dir().join(format!("mlx-dflash2-res-real-{}", uuid::Uuid::new_v4()));
    let json = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 0,
            "selector_rank": 64,
            "selector_top_k": 4,
            "target_layer_ids": [0]
        },
        "head_dim": 64,
        "hidden_size": 256,
        "intermediate_size": 256,
        "is_causal": false,
        "layer_types": ["sliding_attention"],
        "max_position_embeddings": 1024,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "num_key_value_heads": 1,
        "num_target_layers": 1,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000, "rope_type": "default"},
        "sliding_window": 16,
        "vocab_size": 256
    });
    write_test_checkpoint(&dir_real, &json).unwrap();
    let parsed = read_dflash2_config(&dir_real).unwrap();
    let est_real = dflash2_resident_bytes(&dir_real, &parsed).unwrap();
    let (_model, loaded_bytes) = load_dflash2(&dir_real).unwrap();
    let mask_allowance = (parsed.hidden_size * 2) as u64;
    assert!(
        (loaded_bytes..=loaded_bytes + mask_allowance).contains(&est_real),
        "dflash2_resident_bytes ({est_real}) must match load_dflash2 ({loaded_bytes}) within mask_embedding ({mask_allowance})"
    );
    std::fs::remove_dir_all(&dir_real).unwrap();
}

/// 36 GiB M3 Pro (`ws = 28.125 GiB`) with real `Qwen4-35B-A3B UD-Q4_K_XL` +
/// `mmproj-BF16` (both with `qwen4-35b-a3b-dflash2` and target-only):
/// SSD-backed KV streaming reaches the full 262,144-token window without
/// stealing a single byte from `store.whole` (256/256 experts), even when an
/// explicit `--max-context 262144` is requested, while strictly refusing
/// `--max-context 524288` (mentioning `262144`) and falling back to the
/// physical window (`~90,105`) when disabled via `scoped_ssd_kv_override`.
#[test]
fn m3_pro_36gb_qwen4_35b_ssd_kv_reaches_256k_without_stealing_expert_ram() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::models::qwen4_exp::ssd_kv::{
        SSD_KV_MAX_CONTEXT_TOKENS, SSD_KV_RECORD_BYTES, SSD_KV_WRITE_STAGING_BUDGET_BYTES,
    };

    const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
    let m3_pro_host = memory::HostMemory {
        physical: 36 * GIB,
        free: 4 * GIB,
        file: 2 * GIB,
        anonymous: 12_000_000_000,
        purgeable: 0,
        wired: 5_000_000_000,
        compressor: 2_015_000_000,
        ..Default::default()
    };
    let _host = memory::scoped_test_host(m3_pro_host);
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
    let _ssd_on = scoped_ssd_kv_override(Some(true));

    let c = qwen4_35b_ud_q4_k_xl_config();
    let base_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, true);
    let cand_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, false);

    let dir = TempDir::new("mlx-qwen4-35b-ssd-kv-36g");
    let draft_cfg = qwen4_35b_draft_config();
    let fake_file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    fake_file.set_len(800 * MIB).unwrap();
    let resident_draft =
        mlx_core::models::qwen3_5::dflash2::dflash2_resident_bytes(&dir, &draft_cfg)
            .expect("dflash2_resident_bytes");

    memory::with_tiled_metal_prefill_scratch(true, || {
        let draft_price = DraftPrice::of(&c, &draft_cfg, resident_draft);
        let live_36g = LiveMemory {
            working_set_bytes: M3_PRO_36G_WS,
            active_bytes: 0,
            registered_pool_bytes: 0,
        };
        let cand_live = LiveMemory {
            active_bytes: draft_price.weights,
            ..live_36g
        };
        let margin = host_margin();

        // --- Case 1: 36 GB + DFlash2 + mmproj ---
        for max_ctx in [None, Some(SSD_KV_MAX_CONTEXT_TOKENS)] {
            check_auto_draft_residency(
                "Qwen4Exp",
                &c,
                &base_inv,
                &cand_inv,
                live_36g,
                None,
                max_ctx,
                true,
                true,
                draft_price,
                margin,
                Some(&m3_pro_host),
            )
            .unwrap_or_else(|reason| {
                panic!("36 GiB M3 Pro must admit auto-DFlash2 at max_context={max_ctx:?}: {reason}")
            });

            let decision = plan_store_with_ssd_kv_policy(
                "Qwen4Exp",
                &c,
                &cand_inv,
                cand_live,
                None,
                max_ctx,
                false,
                true,
                draft_price,
                margin,
            )
            .expect("36 GiB + DFlash2 store plan must succeed");
            assert!(
                decision.store.whole,
                "36 GiB + DFlash2 must keep store.whole at max_context={max_ctx:?}"
            );
            assert_eq!(
                decision.store.expert_cap_bytes, cand_inv.experts.all,
                "ZERO bytes may be stolen from experts at max_context={max_ctx:?}"
            );

            let loaded = LiveMemory {
                active_bytes: cand_live
                    .active_bytes
                    .saturating_add(cand_inv.store_fixed_bytes),
                ..cand_live
            };
            let held_back = decision
                .store
                .expert_cap_bytes
                .saturating_add(decision.store.row_cache_bytes)
                .saturating_add(vision_reserve_bytes(&c, &cand_inv));
            let plan = plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                loaded,
                held_back,
                None,
                false,
                true,
                draft_price,
                decision.states,
                margin,
            )
            .expect("36 GiB + DFlash2 engine plan must succeed");
            let pool = plan.pool.as_ref().expect("pool plan");
            let ssd_kv = SsdKvPlan::resolve(&c, pool, false, true, max_ctx, true)
                .expect("SsdKvPlan must activate on 36 GiB + DFlash2");
            assert_eq!(ssd_kv.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
            assert_eq!(ssd_kv.physical_window_tokens, pool.lane.window.maximum());
            assert_eq!(ssd_kv.num_layers, 10);
            assert!(
                ssd_kv.aggregate_window_tokens >= SSD_KV_MAX_CONTEXT_TOKENS as usize
                    && ssd_kv.aggregate_window_tokens.is_multiple_of(
                        mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_SLAB_BLOCKS * 4
                    ),
                "aggregate_window_tokens ({}) must be >= 256K and a multiple of 1024",
                ssd_kv.aggregate_window_tokens
            );
            assert!(
                ssd_kv.max_concurrent_lanes >= 1,
                "expected max_concurrent_lanes >= 1, got {}",
                ssd_kv.max_concurrent_lanes
            );
            // FP8 index (128 B/blk) + exact F32 scale sidecar (64 B/blk) = 192 B/blk
            // (25% less resident RAM per token than legacy 256 B/blk BF16-only index).
            let expected_idx_bytes = 10u64
                * (ssd_kv.aggregate_window_tokens as u64 / 32)
                * mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_INDEX_PAGE_BYTES_FP8 as u64;
            let expected_scale_bytes = 10u64
                * (ssd_kv.aggregate_window_tokens as u64 / 4)
                * mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_SCALE_BYTES_PER_BLOCK as u64;
            assert_eq!(ssd_kv.index_bytes, expected_idx_bytes);
            assert_eq!(ssd_kv.scale_sidecar_bytes, expected_scale_bytes);
            assert!(
                ssd_kv.hot_slots_per_layer >= 18_000,
                "expected >= 18,000 hot slots/layer on 36 GiB + DFlash2, got {}",
                ssd_kv.hot_slots_per_layer
            );
            assert!(
                ssd_kv.index_bytes
                    + ssd_kv.scale_sidecar_bytes
                    + SSD_KV_WRITE_STAGING_BUDGET_BYTES
                    + u64::from(ssd_kv.hot_slots_per_layer) * 10 * SSD_KV_RECORD_BYTES as u64
                    <= ssd_kv.budget_bytes,
                "SSD KV allocations must stay within pool budget"
            );
            check_context_with_ssd_kv("Qwen4Exp", &plan, max_ctx, Some(ssd_kv))
                .expect("check_context_with_ssd_kv must admit max_ctx");

            let est = estimate_with_margin(
                "Qwen4Exp",
                &c,
                &cand_inv,
                live_36g,
                None,
                max_ctx,
                false,
                true,
                draft_price,
                margin,
            )
            .expect("36 GiB + DFlash2 estimate must succeed");
            assert_eq!(est.window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
            assert_eq!(est.bound, "model");
        }

        // Strict 256K cap: 524,288 is refused with an error mentioning `262144`.
        let err_512k = estimate_with_margin(
            "Qwen4Exp",
            &c,
            &cand_inv,
            live_36g,
            None,
            Some(524_288),
            false,
            true,
            draft_price,
            margin,
        )
        .expect_err("max_context=524288 must be refused");
        assert!(
            err_512k.reason.contains("262144"),
            "expected error mentioning 262144, got: {}",
            err_512k.reason
        );

        // Disabling SSD KV falls back cleanly to the physical window (~90,105).
        {
            let _ssd_off = scoped_ssd_kv_override(Some(false));
            let est_off = estimate_with_margin(
                "Qwen4Exp",
                &c,
                &cand_inv,
                live_36g,
                None,
                None,
                false,
                true,
                draft_price,
                margin,
            )
            .expect("36 GiB + DFlash2 estimate with SSD KV off must succeed");
            assert!(
                (88_000..100_000).contains(&est_off.window_tokens),
                "expected physical fallback window around ~90,105, got {}",
                est_off.window_tokens
            );
            assert_eq!(est_off.bound, "memory");
        }

        // --- Case 2: 36 GB target-only (inline MTP soft-skipped) ---
        for max_ctx in [None, Some(SSD_KV_MAX_CONTEXT_TOKENS)] {
            let (decision, effective_has_mtp) = plan_store_with_inline_mtp_policy(
                "Qwen4Exp",
                &c,
                &base_inv,
                &cand_inv,
                live_36g,
                None,
                max_ctx,
                true,
                true,
                true,
                DraftPrice::default(),
                margin,
            )
            .expect("36 GiB target-only inline MTP policy must succeed");
            assert!(
                !effective_has_mtp,
                "36 GiB target-only must soft-skip inline MTP at max_context={max_ctx:?}"
            );
            assert!(
                decision.store.whole,
                "36 GiB target-only must keep store.whole at max_context={max_ctx:?}"
            );
            assert_eq!(decision.store.expert_cap_bytes, cand_inv.experts.all);

            let loaded = LiveMemory {
                active_bytes: cand_inv.store_fixed_bytes,
                ..live_36g
            };
            let held_back = decision
                .store
                .expert_cap_bytes
                .saturating_add(decision.store.row_cache_bytes)
                .saturating_add(vision_reserve_bytes(&c, &cand_inv));
            let plan = plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                loaded,
                held_back,
                None,
                false,
                true,
                DraftPrice::default(),
                decision.states,
                margin,
            )
            .expect("36 GiB target-only engine plan must succeed");
            let pool = plan.pool.as_ref().expect("pool plan");
            let ssd_kv = SsdKvPlan::resolve(&c, pool, false, true, max_ctx, true)
                .expect("SsdKvPlan must activate on 36 GiB target-only");
            assert_eq!(ssd_kv.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
            assert!(
                ssd_kv.hot_slots_per_layer >= 30_000,
                "expected >= 30,000 hot slots/layer on 36 GiB target-only, got {}",
                ssd_kv.hot_slots_per_layer
            );

            let est = estimate_with_margin(
                "Qwen4Exp",
                &c,
                &cand_inv,
                live_36g,
                None,
                max_ctx,
                false,
                true,
                DraftPrice::default(),
                margin,
            )
            .expect("36 GiB target-only estimate must succeed");
            assert_eq!(est.window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
            assert_eq!(est.bound, "model");
        }
    });
}

/// 32 GiB Mac (`ws = 24 GiB`, inline MTP soft-skipped): SSD-backed KV streaming
/// reaches 262,144 tokens (both `max_context = None` and `Some(262_144)`) with
/// `>= 14,000` hot slots/layer while keeping partial expert slots bit-for-bit
/// identical (`>= 195 / 256`, ZERO bytes stolen).
#[test]
fn mac_32gb_qwen4_35b_ssd_kv_reaches_256k_preserving_partial_expert_slots() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS;

    const MAC_32G_WS: u64 = 24 * GIB;
    let _host = memory::scoped_test_host(memory::HostMemory {
        physical: 32 * GIB,
        free: 4 * GIB,
        ..Default::default()
    });
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);

    let c = qwen4_35b_ud_q4_k_xl_config();
    let base_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, true);
    let cand_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, false);
    let live_32g = LiveMemory {
        working_set_bytes: MAC_32G_WS,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let margin = host_margin();
    let largest_layer = cand_inv.experts.all / 40;
    let slots_of = |cap: u64| cap * 256 / (cand_inv.experts.all + largest_layer);

    memory::with_tiled_metal_prefill_scratch(true, || {
        // Baseline with SSD KV disabled (`max_context = None`).
        let baseline_cap = {
            let _ssd_off = scoped_ssd_kv_override(Some(false));
            let (dec_off, mtp_off) = plan_store_with_inline_mtp_policy(
                "Qwen4Exp",
                &c,
                &base_inv,
                &cand_inv,
                live_32g,
                None,
                None,
                true,
                true,
                true,
                DraftPrice::default(),
                margin,
            )
            .expect("32 GiB baseline plan must succeed");
            assert!(!mtp_off);
            assert!(!dec_off.store.whole);
            assert!(slots_of(dec_off.store.expert_cap_bytes) >= 195);
            dec_off.store.expert_cap_bytes
        };

        // With SSD KV enabled: both `None` and `Some(262_144)` keep the EXACT same
        // expert cap & partial slot count while serving 262,144 tokens.
        let _ssd_on = scoped_ssd_kv_override(Some(true));
        for max_ctx in [None, Some(SSD_KV_MAX_CONTEXT_TOKENS)] {
            let (decision, effective_has_mtp) = plan_store_with_inline_mtp_policy(
                "Qwen4Exp",
                &c,
                &base_inv,
                &cand_inv,
                live_32g,
                None,
                max_ctx,
                true,
                true,
                true,
                DraftPrice::default(),
                margin,
            )
            .expect("32 GiB SSD KV plan must succeed");
            assert!(!effective_has_mtp);
            assert!(!decision.store.whole);
            assert_eq!(
                decision.store.expert_cap_bytes, baseline_cap,
                "32 GiB partial expert cap must be identical with SSD KV on at max_context={max_ctx:?}"
            );
            assert!(
                slots_of(decision.store.expert_cap_bytes) >= 195,
                "expected >= 195 / 256 partial slots, got {}",
                slots_of(decision.store.expert_cap_bytes)
            );

            let loaded = LiveMemory {
                active_bytes: cand_inv.store_fixed_bytes,
                ..live_32g
            };
            let held_back = decision
                .store
                .expert_cap_bytes
                .saturating_add(decision.store.row_cache_bytes)
                .saturating_add(vision_reserve_bytes(&c, &cand_inv));
            let plan = plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                loaded,
                held_back,
                None,
                false,
                true,
                DraftPrice::default(),
                decision.states,
                margin,
            )
            .expect("32 GiB engine plan must succeed");
            let pool = plan.pool.as_ref().expect("pool plan");
            let ssd_kv = SsdKvPlan::resolve(&c, pool, false, true, max_ctx, true)
                .expect("SsdKvPlan must activate on 32 GiB target-only");
            assert_eq!(ssd_kv.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
            assert!(
                ssd_kv.hot_slots_per_layer >= 14_000,
                "expected >= 14,000 hot slots/layer on 32 GiB, got {}",
                ssd_kv.hot_slots_per_layer
            );

            let est = estimate_with_margin(
                "Qwen4Exp",
                &c,
                &cand_inv,
                live_32g,
                None,
                max_ctx,
                false,
                true,
                DraftPrice::default(),
                margin,
            )
            .expect("32 GiB estimate must succeed");
            assert_eq!(est.window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
            assert_eq!(est.bound, "model");
        }
    });
}

/// `SsdKvPlan::resolve` stays inactive (`None`) whenever physical RAM already
/// covers the full 256K window (64/128 GiB host), when the disk tier is off
/// (`disk == false`), when native MTP is enabled (`has_mtp == true`), or when
/// the KV cache format is BF16.
#[test]
fn ssd_kv_inactive_when_physical_window_already_covers_256k_or_disk_off_or_mtp_on() {
    let _ssd_on = scoped_ssd_kv_override(Some(true));
    let c = qwen4_35b_ud_q4_k_xl_config();
    let cand_inv = qwen4_35b_ud_q4_k_xl_inventory(&c, false);
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;

    memory::with_tiled_metal_prefill_scratch(true, || {
        // 1. 64/128 GiB host where physical_window already covers 262,144 -> None.
        for ws in [48 * GIB, 96 * GIB] {
            let live_big = LiveMemory {
                working_set_bytes: ws,
                active_bytes: cand_inv.store_fixed_bytes,
                registered_pool_bytes: 0,
            };
            let held_back = cand_inv
                .experts
                .all
                .saturating_add(cand_inv.rows.all)
                .saturating_add(vision_reserve_bytes(&c, &cand_inv));
            let states = states_reserve(&c, false, 65_536);
            let plan = plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                live_big,
                held_back,
                None,
                false,
                true,
                DraftPrice::default(),
                states,
                margin,
            )
            .expect("64/128 GiB engine plan must succeed");
            let pool = plan.pool.as_ref().expect("pool plan");
            assert!(
                pool.lane.window.maximum() >= 262_144,
                "expected physical window >= 262,144 on ws={} GiB, got {}",
                ws / GIB,
                pool.lane.window.maximum()
            );
            assert_eq!(
                SsdKvPlan::resolve(&c, pool, false, true, None, true),
                None,
                "SSD KV must be inactive when physical RAM already covers 262,144 (ws={} GiB)",
                ws / GIB
            );
        }

        // Build a 36 GiB pool whose physical window is < 262,144 so eligibility
        // flags are the sole deciding factor below.
        let _host = memory::scoped_test_host(memory::HostMemory {
            physical: 36 * GIB,
            free: 4 * GIB,
            ..Default::default()
        });
        let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
        let live_36g = LiveMemory {
            working_set_bytes: 30_198_988_800,
            active_bytes: cand_inv.store_fixed_bytes,
            registered_pool_bytes: 0,
        };
        let held_back = cand_inv
            .experts
            .all
            .saturating_add(cand_inv.rows.all)
            .saturating_add(vision_reserve_bytes(&c, &cand_inv));
        let states = states_reserve(&c, false, 65_536);
        let tight_plan = plan_engine_with_margin(
            "Qwen4Exp",
            &c,
            live_36g,
            held_back,
            None,
            false,
            true,
            DraftPrice::default(),
            states,
            margin,
        )
        .expect("36 GiB engine plan must succeed");
        let tight_pool = tight_plan.pool.as_ref().expect("pool plan");
        assert!(
            tight_pool.lane.window.maximum() < 262_144,
            "fixture pool must have physical window < 262,144"
        );
        if cfg!(target_os = "macos")
            && mlx_core::accelerator::host_has_metal()
            && !mlx_core::accelerator::cuda_ops_available()
        {
            assert!(
                SsdKvPlan::resolve(&c, tight_pool, false, true, None, true).is_some(),
                "fixture pool must activate SSD KV when all eligibility conditions hold"
            );
        }

        // 2. `disk == false` (`--max-cache-disk 0`) -> None.
        assert!(!ssd_kv_eligible_config(&c, false, false, true));
        assert_eq!(
            SsdKvPlan::resolve(&c, tight_pool, false, false, None, true),
            None
        );

        // 3. `has_mtp == true` -> None.
        assert!(!ssd_kv_eligible_config(&c, true, true, true));
        assert_eq!(
            SsdKvPlan::resolve(&c, tight_pool, true, true, None, true),
            None
        );

        // 4. BF16 KV format -> None.
        let mut c_bf16 = c.clone();
        c_bf16.kv_format = KvFormat::Bf16;
        assert!(!ssd_kv_eligible_config(&c_bf16, false, true, true));
        assert_eq!(
            SsdKvPlan::resolve(&c_bf16, tight_pool, false, true, None, true),
            None
        );

        // 5. Non-Metal (`has_metal == false`) and env override disabled -> None.
        assert!(!ssd_kv_eligible_config(&c, false, true, false));
        assert_eq!(
            SsdKvPlan::resolve(&c, tight_pool, false, true, None, false),
            None
        );
        {
            let _ssd_off = scoped_ssd_kv_override(Some(false));
            assert!(!ssd_kv_eligible_config(&c, false, true, true));
            assert_eq!(
                SsdKvPlan::resolve(&c, tight_pool, false, true, None, true),
                None
            );
        }
    });
}

/// Simulating an older 32-token-only `paged_attn.metallib` (missing
/// `qwen4_sparse_qsa_varpage_v1`) via `scoped_sparse_qsa_varpage_override(Some(false))`
/// cleanly refuses SSD KV eligibility and `SsdKvPlan::resolve` admission.
#[test]
fn ssd_kv_refused_when_metallib_lacks_varpage_capability() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::engine::memory_plan::{ContextBounds, LanePlan, PoolPlan};
    use mlx_core::kernels::qwen4::metal::scoped_sparse_qsa_varpage_override;
    use mlx_core::models::qwen4_exp::ssd_kv::{
        SSD_KV_INDEX_PAGE_BYTES, SSD_KV_INDEX_ROWS_PER_PAGE, SSD_KV_MAX_CONTEXT_TOKENS,
        SSD_KV_PAGE_TOKENS, SSD_KV_RECORD_BYTES, SSD_KV_WRITE_STAGING_BUDGET_BYTES,
    };

    let _ssd_on = scoped_ssd_kv_override(Some(true));
    let c = qwen4_35b_ud_q4_k_xl_config();
    let num_layers = full_attention_layers(&c) as u64;
    let max_logical_blocks = SSD_KV_MAX_CONTEXT_TOKENS.div_ceil(SSD_KV_PAGE_TOKENS as u32);
    let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
    let index_bytes = num_layers * u64::from(num_idx_pages) * SSD_KV_INDEX_PAGE_BYTES as u64;
    let budget_bytes = index_bytes
        + SSD_KV_WRITE_STAGING_BUDGET_BYTES
        + 4_096 * num_layers * SSD_KV_RECORD_BYTES as u64;
    let pool = PoolPlan {
        max_blocks: 1,
        runway_blocks: 1,
        initial_blocks: 1,
        bytes_per_block: budget_bytes,
        lane: LanePlan {
            window: ContextBounds {
                window: SSD_KV_MAX_CONTEXT_TOKENS,
                resident: 65_536,
            },
            lane_bytes: 0,
            extent_pages: 1,
            capacity_pages: 1,
            kv_bytes: budget_bytes,
            transient_bytes: 0,
            minimum_bytes: 0,
        },
        lanes: 1,
    };

    // Baseline on the rebuilt metallib admits SSD KV.
    assert!(ssd_kv_eligible_config(&c, false, true, true));
    assert!(
        SsdKvPlan::resolve(&c, &pool, false, true, None, true).is_some(),
        "rebuilt metallib exporting qwen4_sparse_qsa_varpage_v1 must admit SsdKvPlan"
    );

    // Simulating an older 32-token-only metallib refuses admission cleanly.
    {
        let _no_varpage = scoped_sparse_qsa_varpage_override(Some(false));
        assert!(!ssd_kv_eligible_config(&c, false, true, true));
        assert_eq!(
            SsdKvPlan::resolve(&c, &pool, false, true, None, true),
            None,
            "SsdKvPlan::resolve must refuse admission without qwen4_sparse_qsa_varpage_v1"
        );
    }

    // Dropping the guard restores admission.
    assert!(ssd_kv_eligible_config(&c, false, true, true));
    assert!(SsdKvPlan::resolve(&c, &pool, false, true, None, true).is_some());
}

/// `SsdKvPlan::resolve` requires `hot_slots_per_layer >= tile_rows * (topk + 1)`
/// so Case B sub-tiling never splits through a native sparse QSA query tile:
/// - 24-head (`tile_rows = 8`, `topk = 512`): rejects `2048..4104` and admits `>= 4104`.
/// - 16-head (`tile_rows = 4`, `topk = 512`): rejects `2048..2052` and admits `>= 2052`.
#[test]
fn ssd_kv_admission_enforces_full_native_query_tile_hot_slot_floor() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::engine::memory_plan::{ContextBounds, LanePlan, PoolPlan};
    use mlx_core::models::qwen4_exp::ssd_kv::{
        SSD_KV_INDEX_PAGE_BYTES_BF16, SSD_KV_INDEX_PAGE_BYTES_FP8, SSD_KV_INDEX_ROWS_PER_PAGE,
        SSD_KV_MAX_CONTEXT_TOKENS, SSD_KV_PAGE_TOKENS, SSD_KV_RECORD_BYTES,
        SSD_KV_SCALE_BYTES_PER_BLOCK, SSD_KV_WRITE_STAGING_BUDGET_BYTES,
        default_ssd_kv_index_dtype,
    };

    let _ssd_on = scoped_ssd_kv_override(Some(true));

    // Updated for Phase 2.3B pricing: resident metadata per 4-token block is
    // FP8 index (128 B/blk = 1,024 B/page) + exact F32 scale sidecar (64 B/blk)
    // = 192 B/blk (or 256 + 64 = 320 B/blk when BF16 index is forced).
    let pool_for_hot_slots = |c: &Config, target_slots: u32| -> PoolPlan {
        let num_layers = full_attention_layers(c) as u64;
        let max_logical_blocks = SSD_KV_MAX_CONTEXT_TOKENS.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let index_page_bytes = match default_ssd_kv_index_dtype() {
            mlx_paged_attn::metal::MetalDtype::Fp8E4M3 => SSD_KV_INDEX_PAGE_BYTES_FP8 as u64,
            _ => SSD_KV_INDEX_PAGE_BYTES_BF16 as u64,
        };
        let index_bytes = num_layers * u64::from(num_idx_pages) * index_page_bytes;
        let scale_bytes =
            num_layers * u64::from(max_logical_blocks) * SSD_KV_SCALE_BYTES_PER_BLOCK as u64;
        let bytes_per_slot_all_layers = num_layers * SSD_KV_RECORD_BYTES as u64;
        let budget_bytes = index_bytes
            + scale_bytes
            + SSD_KV_WRITE_STAGING_BUDGET_BYTES
            + u64::from(target_slots) * bytes_per_slot_all_layers;
        PoolPlan {
            max_blocks: 1,
            runway_blocks: 1,
            initial_blocks: 1,
            bytes_per_block: budget_bytes,
            lane: LanePlan {
                window: ContextBounds {
                    window: SSD_KV_MAX_CONTEXT_TOKENS,
                    resident: 65_536,
                },
                lane_bytes: 0,
                extent_pages: 1,
                capacity_pages: 1,
                kv_bytes: budget_bytes,
                transient_bytes: 0,
                minimum_bytes: 0,
            },
            lanes: 1,
        }
    };

    // 24-head Flash-Next config (`num_attention_heads = 24`, `topk = 512`):
    // native query tile is `8 * (512 + 1) = 4,104` hot slots/layer.
    let c24 = int8_config();
    assert_eq!(c24.num_attention_heads, 24);
    assert_eq!(c24.indexer_budget / c24.indexer_compress_ratio, 512);
    for rejected in [2_048u32, 2_052, 3_072, 4_103] {
        let pool = pool_for_hot_slots(&c24, rejected);
        assert_eq!(
            SsdKvPlan::resolve(&c24, &pool, false, true, None, true),
            None,
            "24-head config must reject hot_slots={rejected} (< 4104)"
        );
    }
    for admitted in [4_104u32, 4_105, 8_192] {
        let pool = pool_for_hot_slots(&c24, admitted);
        let resolved = SsdKvPlan::resolve(&c24, &pool, false, true, None, true)
            .unwrap_or_else(|| panic!("24-head config must admit hot_slots={admitted} (>= 4104)"));
        assert_eq!(resolved.hot_slots_per_layer, admitted);
    }

    // 16-head Qwen4-35B-A3B config (`num_attention_heads = 16`, `topk = 512`):
    // native query tile is `4 * (512 + 1) = 2,052` hot slots/layer.
    let c16 = qwen4_35b_ud_q4_k_xl_config();
    assert_eq!(c16.num_attention_heads, 16);
    assert_eq!(c16.indexer_budget / c16.indexer_compress_ratio, 512);
    for rejected in [2_048u32, 2_051] {
        let pool = pool_for_hot_slots(&c16, rejected);
        assert_eq!(
            SsdKvPlan::resolve(&c16, &pool, false, true, None, true),
            None,
            "16-head config must reject hot_slots={rejected} (< 2052)"
        );
    }
    let pool_16_ok = pool_for_hot_slots(&c16, 2_052);
    let resolved_16 = SsdKvPlan::resolve(&c16, &pool_16_ok, false, true, None, true)
        .expect("16-head config must admit hot_slots=2052");
    assert_eq!(resolved_16.hot_slots_per_layer, 2_052);
}

/// Phase 2.3B: Verify `SsdKvPlan::resolve` FP8 (`128 B/blk`) + exact F32 scale
/// sidecar (`64 B/blk`) = `192 B/blk` pricing (25% less than legacy `256 B/blk`
/// BF16-only), BF16 override pricing (`320 B/blk`), multi-sequence
/// `aggregate_window_tokens` slab rounding and scaling up to 1M tokens, and
/// `max_concurrent_lanes = (hot_slots / (topk + 4)).clamp(1, MAX_LANES)`.
#[test]
fn ssd_kv_plan_fp8_index_scale_sidecar_and_aggregate_capacity() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::engine::memory_plan::{ContextBounds, LanePlan, PoolPlan};
    use mlx_core::models::qwen4_exp::MAX_LANES;
    use mlx_core::models::qwen4_exp::ssd_kv::{
        SSD_KV_INDEX_PAGE_BYTES_BF16, SSD_KV_INDEX_PAGE_BYTES_FP8, SSD_KV_MAX_AGGREGATE_TOKENS,
        SSD_KV_MAX_CONTEXT_TOKENS, SSD_KV_RECORD_BYTES, SSD_KV_SCALE_BYTES_PER_BLOCK,
        SSD_KV_SLAB_BLOCKS, SSD_KV_WRITE_STAGING_BUDGET_BYTES, scoped_ssd_kv_index_fp8_override,
    };

    let _ssd_on = scoped_ssd_kv_override(Some(true));
    let c = qwen4_35b_ud_q4_k_xl_config();
    let num_layers = full_attention_layers(&c) as u64;
    let topk = c.indexer_budget / c.indexer_compress_ratio;
    let make_pool = |budget_bytes: u64| PoolPlan {
        max_blocks: 1,
        runway_blocks: 1,
        initial_blocks: 1,
        bytes_per_block: budget_bytes,
        lane: LanePlan {
            window: ContextBounds {
                window: SSD_KV_MAX_CONTEXT_TOKENS,
                resident: 65_536,
            },
            lane_bytes: 0,
            extent_pages: 1,
            capacity_pages: 1,
            kv_bytes: budget_bytes,
            transient_bytes: 0,
            minimum_bytes: 0,
        },
        lanes: MAX_LANES as u32,
    };

    // 1. Tight 256K pool (`min_slabs = 256`): FP8 uses 80 MiB index + 40 MiB scales = 120 MiB
    //    (25% less than legacy 160 MiB BF16-only), yielding strictly more hot slots than BF16.
    let tight_budget = 260 * MIB;
    let fp8_tight = {
        let _fp8 = scoped_ssd_kv_index_fp8_override(Some(true));
        SsdKvPlan::resolve(&c, &make_pool(tight_budget), false, true, None, true)
            .expect("FP8 tight budget must resolve")
    };
    assert_eq!(fp8_tight.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
    assert_eq!(
        fp8_tight.aggregate_window_tokens,
        SSD_KV_MAX_CONTEXT_TOKENS as usize
    );
    assert_eq!(fp8_tight.index_bytes, 80 * MIB);
    assert_eq!(fp8_tight.scale_sidecar_bytes, 40 * MIB);
    assert_eq!(
        fp8_tight.index_bytes + fp8_tight.scale_sidecar_bytes,
        120 * MIB
    );
    assert_eq!(
        fp8_tight.max_concurrent_lanes,
        (fp8_tight.hot_slots_per_layer as usize / (topk + 4)).clamp(1, MAX_LANES)
    );

    // 2. BF16 override on the same 260 MiB tight pool cannot fit (needs 200 MiB meta + 16 MiB
    //    staging + 81 MiB min hot slots > 260 MiB); on 320 MiB it resolves with 160 MiB index
    //    + 40 MiB scales and fewer hot slots than FP8.
    let med_budget = 340 * MIB;
    let (fp8_med, bf16_med) = {
        let fp8 = {
            let _fp8 = scoped_ssd_kv_index_fp8_override(Some(true));
            SsdKvPlan::resolve(&c, &make_pool(med_budget), false, true, None, true)
                .expect("FP8 340 MiB must resolve")
        };
        let bf16 = {
            let _bf16 = scoped_ssd_kv_index_fp8_override(Some(false));
            SsdKvPlan::resolve(&c, &make_pool(med_budget), false, true, None, true)
                .expect("BF16 340 MiB must resolve")
        };
        (fp8, bf16)
    };
    assert_eq!(
        bf16_med.index_bytes,
        num_layers
            * (bf16_med.aggregate_window_tokens as u64 / 32)
            * SSD_KV_INDEX_PAGE_BYTES_BF16 as u64
    );
    assert_eq!(
        fp8_med.index_bytes,
        num_layers
            * (fp8_med.aggregate_window_tokens as u64 / 32)
            * SSD_KV_INDEX_PAGE_BYTES_FP8 as u64
    );
    assert!(
        fp8_med.hot_slots_per_layer > bf16_med.hot_slots_per_layer,
        "FP8 index must leave strictly more hot slots than BF16 ({} vs {})",
        fp8_med.hot_slots_per_layer,
        bf16_med.hot_slots_per_layer
    );

    // 3. Generous budget scales `aggregate_window_tokens` cleanly up to 1M tokens
    //    (multiple of `SSD_KV_SLAB_BLOCKS * 4 = 1024`) while preserving 256K per sequence.
    let big_budget = 6 * GIB;
    let fp8_big = {
        let _fp8 = scoped_ssd_kv_index_fp8_override(Some(true));
        SsdKvPlan::resolve(&c, &make_pool(big_budget), false, true, None, true)
            .expect("FP8 6 GiB must resolve")
    };
    assert_eq!(fp8_big.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
    assert_eq!(
        fp8_big.aggregate_window_tokens,
        SSD_KV_MAX_AGGREGATE_TOKENS as usize
    );
    assert!(
        fp8_big
            .aggregate_window_tokens
            .is_multiple_of(SSD_KV_SLAB_BLOCKS * 4)
    );
    assert_eq!(fp8_big.max_concurrent_lanes, MAX_LANES);
    assert_eq!(
        fp8_big.scale_sidecar_bytes,
        num_layers
            * (fp8_big.aggregate_window_tokens as u64 / 4)
            * SSD_KV_SCALE_BYTES_PER_BLOCK as u64
    );
    assert!(
        fp8_big.index_bytes
            + fp8_big.scale_sidecar_bytes
            + SSD_KV_WRITE_STAGING_BUDGET_BYTES
            + u64::from(fp8_big.hot_slots_per_layer) * num_layers * SSD_KV_RECORD_BYTES as u64
            <= fp8_big.budget_bytes
    );
}

#[test]
fn nvfp4_kv_format_host_policy_and_projected_bytes() {
    use mlx_core::models::qwen4_exp::cuda_sm_supports_nvfp4_kv;

    // SM compute capability policy: Blackwell (sm >= 12.0) only.
    assert!(cuda_sm_supports_nvfp4_kv(Some((12, 0))));
    assert!(cuda_sm_supports_nvfp4_kv(Some((12, 1))));
    assert!(cuda_sm_supports_nvfp4_kv(Some((13, 0))));
    assert!(!cuda_sm_supports_nvfp4_kv(Some((9, 0))));
    assert!(!cuda_sm_supports_nvfp4_kv(Some((8, 9))));
    assert!(!cuda_sm_supports_nvfp4_kv(Some((8, 0))));
    assert!(!cuda_sm_supports_nvfp4_kv(None));

    let mut c = flash_next_config();

    // Blackwell CUDA paged -> defaults to Nvfp4; explicit bf16 still allowed; int8 rejected.
    assert_eq!(
        resolve_kv_format_for_host("Q", None, &c, false, true).unwrap(),
        KvFormat::Nvfp4
    );
    assert_eq!(
        resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, true).unwrap(),
        KvFormat::Nvfp4
    );
    assert_eq!(
        resolve_kv_format_for_host("Q", Some("bf16"), &c, false, true).unwrap(),
        KvFormat::Bf16
    );
    assert!(resolve_kv_format_for_host("Q", Some("int8"), &c, false, true).is_err());

    // Non-Blackwell CUDA / CPU -> defaults to Bf16; explicit nvfp4 rejected with clear error.
    assert_eq!(
        resolve_kv_format_for_host("Q", None, &c, false, false).unwrap(),
        KvFormat::Bf16
    );
    let err_non_bw = resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, false).unwrap_err();
    assert!(
        err_non_bw.reason.contains("Blackwell") && err_non_bw.reason.contains("bf16"),
        "{err_non_bw}"
    );

    // Metal -> defaults to Int8; explicit nvfp4 rejected.
    assert_eq!(
        resolve_kv_format_for_host("Q", None, &c, true, false).unwrap(),
        KvFormat::Int8
    );
    assert!(resolve_kv_format_for_host("Q", Some("nvfp4"), &c, true, false).is_err());
    assert!(resolve_kv_format_for_host("Q", Some("nvfp4"), &c, true, true).is_err());

    // Incompatible geometry (e.g. non-BF16 activations or head_dim != 256) falls back to Bf16.
    c.head_dim = 128;
    assert_eq!(
        resolve_kv_format_for_host("Q", None, &c, false, true).unwrap(),
        KvFormat::Bf16
    );
    assert!(resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, true).is_err());

    // Exact NVFP4+FP8 page geometry & projected resident bytes parity vs live LayerKVPool.
    let mut nv_cfg = flash_next_config();
    nv_cfg.kv_format = KvFormat::Nvfp4;
    let layout = flash_next_layout(&nv_cfg);
    // 12 full-attention layers × (2 × (8192 + 1024) + 1024) = 12 × 19,456 = 233,472 B/page.
    assert_eq!(layout.page_bytes(), 12 * 19_456);
    let bf16_cfg = flash_next_config();
    let bf16_layout = flash_next_layout(&bf16_cfg);
    assert_eq!(bf16_layout.page_bytes(), 811_008);

    let initial_blocks = 16u32;
    let max_blocks = 64u32;
    let projected = projected_initial_pool_resident_bytes(&nv_cfg, initial_blocks, max_blocks);
    assert!(projected >= u64::from(initial_blocks) * layout.page_bytes());

    if mlx_core::accelerator::cuda_ops_available() {
        let live_adapter = mlx_core::models::qwen4_exp::paged::create_with_blocks(
            &nv_cfg,
            initial_blocks,
            max_blocks,
        )
        .unwrap();
        assert_eq!(
            projected,
            live_adapter.layer_kv_pool().resident_bytes(),
            "projected_initial_pool_resident_bytes for Nvfp4 must match live LayerKVPool::resident_bytes()"
        );
    }
}

#[test]
fn nvfp4_kv_format_respects_exact_and_strict_precision_plans() {
    use mlx_core::models::qwen4_exp::precision::{Plan, with_plan};
    use mlx_core::models::qwen4_exp::with_cuda_qwen4_fast;

    let c = flash_next_config();

    // Normal Blackwell paged fast plan -> defaults to Nvfp4; explicit nvfp4 accepted.
    with_plan(Plan::DEFAULT_FAST, || {
        assert_eq!(
            resolve_kv_format_for_host("Q", None, &c, false, true).unwrap(),
            KvFormat::Nvfp4
        );
        assert_eq!(
            resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, true).unwrap(),
            KvFormat::Nvfp4
        );
        assert_eq!(
            resolve_kv_format_for_host("Q", Some("bf16"), &c, false, true).unwrap(),
            KvFormat::Bf16
        );
    });

    // `exact` plan -> implicit Blackwell selection stays Bf16; explicit nvfp4 cleanly rejected.
    with_plan(Plan::EXACT, || {
        assert_eq!(
            resolve_kv_format_for_host("Q", None, &c, false, true).unwrap(),
            KvFormat::Bf16
        );
        assert_eq!(
            resolve_kv_format_for_host("Q", Some("bf16"), &c, false, true).unwrap(),
            KvFormat::Bf16
        );
        let err = resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, true).unwrap_err();
        assert!(
            err.reason.contains("exact/strict") && err.reason.contains("bf16"),
            "{err}"
        );
        // Metal default remains Int8 unaffected by CUDA fast plan.
        assert_eq!(
            resolve_kv_format_for_host("Q", None, &c, true, false).unwrap(),
            KvFormat::Int8
        );
        if !mlx_core::accelerator::host_has_metal() {
            assert_eq!(resolve_kv_format("Q", None, &c).unwrap(), KvFormat::Bf16);
            assert!(resolve_kv_format("Q", Some("nvfp4"), &c).is_err());
        }
    });

    // `strict` plan -> implicit Blackwell selection stays Bf16; explicit nvfp4 cleanly rejected.
    with_plan(Plan::STRICT_REFERENCE, || {
        assert_eq!(
            resolve_kv_format_for_host("Q", None, &c, false, true).unwrap(),
            KvFormat::Bf16
        );
        let err = resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, true).unwrap_err();
        assert!(
            err.reason.contains("exact/strict") && err.reason.contains("bf16"),
            "{err}"
        );
        if !mlx_core::accelerator::host_has_metal() {
            assert_eq!(resolve_kv_format("Q", None, &c).unwrap(), KvFormat::Bf16);
            assert!(resolve_kv_format("Q", Some("nvfp4"), &c).is_err());
        }
    });

    // `MLX_QWEN4_CUDA_FAST=0` (fast-path disabled) -> stays Bf16; explicit nvfp4 rejected.
    with_plan(Plan::DEFAULT_FAST, || {
        with_cuda_qwen4_fast(false, || {
            assert_eq!(
                resolve_kv_format_for_host("Q", None, &c, false, true).unwrap(),
                KvFormat::Bf16
            );
            let err = resolve_kv_format_for_host("Q", Some("nvfp4"), &c, false, true).unwrap_err();
            assert!(
                err.reason.contains("MLX_QWEN4_CUDA_FAST=0") && err.reason.contains("bf16"),
                "{err}"
            );
            if !mlx_core::accelerator::host_has_metal() {
                assert_eq!(resolve_kv_format("Q", None, &c).unwrap(), KvFormat::Bf16);
                assert!(resolve_kv_format("Q", Some("nvfp4"), &c).is_err());
            }
        });
    });
}

#[test]
fn qwen4_lane_ceiling_and_plan_max_lanes_scale_by_memory_tier_and_budget() {
    use mlx_core::models::qwen4_exp::{
        HIGH_RAM_LANES_PHYSICAL_BYTES, LANES, MAX_LANES, lane_ceiling_for,
        load_plan::AUTO_HIGH_LANES_MIN_MAX_MEMORY_BYTES,
    };

    assert_eq!(LANES, 4);
    assert_eq!(MAX_LANES, 8);
    assert_eq!(HIGH_RAM_LANES_PHYSICAL_BYTES, 64 * GIB);
    assert_eq!(AUTO_HIGH_LANES_MIN_MAX_MEMORY_BYTES, 48 * GIB);

    // Host-tier ceiling: < 64 GiB stays at 4; >= 64 GiB Metal unlocks 8; CUDA/CPU stay at 4.
    assert_eq!(lane_ceiling_for(Some(32 * GIB), true, None), 4);
    assert_eq!(lane_ceiling_for(Some(36 * GIB), true, None), 4);
    assert_eq!(lane_ceiling_for(Some(48 * GIB), true, None), 4);
    assert_eq!(lane_ceiling_for(Some(64 * GIB), true, None), 8);
    assert_eq!(lane_ceiling_for(Some(96 * GIB), true, None), 8);
    assert_eq!(lane_ceiling_for(Some(128 * GIB), true, None), 8);
    assert_eq!(lane_ceiling_for(Some(192 * GIB), true, None), 8);
    assert_eq!(lane_ceiling_for(None, true, None), 4);
    assert_eq!(lane_ceiling_for(Some(64 * GIB), false, None), 4);
    assert_eq!(lane_ceiling_for(Some(128 * GIB), false, None), 4);

    // Explicit `MLX_QWEN4_MAX_LANES` override clamps to 1..=8 on Metal and 1..=4 on CUDA/CPU.
    assert_eq!(lane_ceiling_for(Some(128 * GIB), true, Some(4)), 4);
    assert_eq!(lane_ceiling_for(Some(64 * GIB), true, Some(6)), 6);
    assert_eq!(lane_ceiling_for(Some(128 * GIB), true, Some(16)), 8);
    assert_eq!(lane_ceiling_for(Some(128 * GIB), false, Some(2)), 2);
    assert_eq!(lane_ceiling_for(Some(128 * GIB), false, Some(6)), 4);
    assert_eq!(lane_ceiling_for(Some(128 * GIB), false, Some(8)), 4);

    // Plan-aware headroom check on Qwen4-35B-A3B and Flash-Next with a DFlash2 draft.
    let c35b = qwen4_35b_ud_q4_k_xl_config();
    let cfn = int8_config();
    let draft = DraftPrice {
        weights: 512 * MIB,
        ring: 41 * MIB,
        pass_taps: 320 * MIB,
        kept_taps: 150 * MIB,
    };

    // 1. 64 GiB Mac (working_set ~48 GiB, Qwen4-35B ~22 GiB active): ceiling=8 and ample
    //    headroom unlock all 8 lanes; 36 GiB Mac stays at 4 lanes.
    let live_64 = LiveMemory {
        working_set_bytes: 48 * GIB,
        active_bytes: 22 * GIB,
        registered_pool_bytes: 0,
    };
    let plan_64 = memory::with_tiled_metal_prefill_scratch(true, || {
        plan_engine(
            "Qwen4Exp",
            &c35b,
            live_64,
            0,
            None,
            false,
            true,
            draft,
            states_reserve(&c35b, false, 65_536),
        )
    })
    .expect("64 GiB 35B plan must succeed");
    assert_eq!(
        plan_max_lanes(
            &c35b,
            &plan_64,
            draft,
            false,
            lane_ceiling_for(Some(64 * GIB), true, None),
            false,
        ),
        8,
        "64 GiB host with Qwen4-35B headroom must unlock 8 lanes"
    );
    assert_eq!(
        plan_max_lanes(
            &c35b,
            &plan_64,
            draft,
            false,
            lane_ceiling_for(Some(36 * GIB), true, None),
            false,
        ),
        4,
        "36 GiB host must stay at 4 lanes"
    );

    // 2. 128 GiB Mac (working_set ~96 GiB): both Qwen4-35B (~22 GiB) and
    //    Flash-Next (~65 GiB) with DFlash2 draft unlock all 8 lanes!
    let live_128_35b = LiveMemory {
        working_set_bytes: 96 * GIB,
        active_bytes: 22 * GIB,
        registered_pool_bytes: 0,
    };
    let plan_128_35b = plan_engine(
        "Qwen4Exp",
        &c35b,
        live_128_35b,
        0,
        None,
        false,
        true,
        draft,
        states_reserve(&c35b, false, 65_536),
    )
    .expect("128 GiB 35B plan must succeed");
    assert_eq!(
        plan_max_lanes(
            &c35b,
            &plan_128_35b,
            draft,
            false,
            lane_ceiling_for(Some(128 * GIB), true, None),
            false,
        ),
        8,
        "128 GiB Mac with ample headroom must unlock 8 lanes for Qwen4-35B"
    );

    let live_128_fn = LiveMemory {
        working_set_bytes: 96 * GIB,
        active_bytes: 65 * GIB,
        registered_pool_bytes: 0,
    };
    let plan_128_fn = plan_engine(
        "Qwen4Exp",
        &cfn,
        live_128_fn,
        0,
        None,
        false,
        true,
        draft,
        states_reserve(&cfn, false, 65_536),
    )
    .expect("128 GiB Flash-Next plan must succeed");
    assert_eq!(
        plan_max_lanes(
            &cfn,
            &plan_128_fn,
            draft,
            false,
            lane_ceiling_for(Some(128 * GIB), true, None),
            false,
        ),
        8,
        "128 GiB Mac with ample headroom must unlock 8 lanes for Flash-Next"
    );

    // 3. Tight explicit `--max-memory 32 GiB` (< 48 GiB) stays safely at 4 on 128 GiB hosts.
    let plan_128_tight_cap = plan_engine(
        "Qwen4Exp",
        &c35b,
        live_128_35b,
        0,
        Some(32 * GIB),
        false,
        true,
        draft,
        states_reserve(&c35b, false, 65_536),
    )
    .expect("128 GiB 35B plan with 32 GiB max-memory must succeed");
    assert_eq!(
        plan_max_lanes(
            &c35b,
            &plan_128_tight_cap,
            draft,
            false,
            lane_ceiling_for(Some(128 * GIB), true, None),
            false,
        ),
        4,
        "tight --max-memory (< 48 GiB) on 128 GiB host must stay safely at 4 lanes"
    );

    // 4. 128 GiB Mac with `--max-memory 69 GiB` on 65 GiB Flash-Next (tight post-transient
    //    dynamic headroom) must automatically step down from 8 to 4 lanes!
    let plan_128_tight_dyn = plan_engine(
        "Qwen4Exp",
        &cfn,
        live_128_fn,
        0,
        Some(69 * GIB),
        false,
        true,
        draft,
        states_reserve(&cfn, false, 65_536),
    )
    .expect("128 GiB Flash-Next tight dynamic plan must succeed");
    assert_eq!(
        plan_max_lanes(
            &cfn,
            &plan_128_tight_dyn,
            draft,
            false,
            lane_ceiling_for(Some(128 * GIB), true, None),
            false,
        ),
        4,
        "tight post-transient dynamic budget on 128 GiB host must step down to 4 lanes"
    );

    // 5. Explicit `MLX_QWEN4_MAX_LANES` override (`explicit_override == true`) is preserved.
    assert_eq!(
        plan_max_lanes(&c35b, &plan_128_tight_cap, draft, false, 6, true),
        6,
        "explicit MLX_QWEN4_MAX_LANES override must be preserved"
    );

    // 6. Cutoff accounting matches live admission (`paged.rs:2821` + `paged.rs:5890`):
    //    (a) 1-layer pool growth copy reserve when `needed_kv_blocks < max_blocks`,
    //    (b) native-MTP draft caches + draft index keys for ALL `lanes`,
    //    (c) DFlash2 per-lane `verify_wave_scratch_bytes`.
    let base_pool = plan_128_fn.pool.expect("128 GiB Flash-Next has pool");
    let kv_tokens = u64::from(base_pool.lane.window.maximum().min(4_096));
    let kv_blocks_per_lane = kv_tokens.div_ceil(32);
    let full_layers = full_attention_layers(&cfn).max(1) as u64;
    let needed_8_blocks = (8 * kv_blocks_per_lane).max(u64::from(base_pool.runway_blocks));
    assert!(
        needed_8_blocks < u64::from(base_pool.max_blocks),
        "test requires a growable pool above 8-lane KV working set"
    );
    let total_kv_8 = needed_8_blocks * base_pool.bytes_per_block;
    let growth_copy_8 = total_kv_8 / full_layers;
    assert!(growth_copy_8 > 0);

    // 6a. Plain target-only: exact budget without growth copy steps down below 8
    //     when `needed_8_blocks < max_blocks`, while adding the growth copy OR
    //     capping `max_blocks == needed_8_blocks` unlocks 8 lanes.
    let plain_state_8 = 8 * row_state_bytes(&cfn);
    // Size the synthetic runway so KV + state > 2 * state, isolating the exact
    // 1-layer growth-copy boundary (`required <= avail`).
    let growth_runway_blocks =
        (plain_state_8.div_ceil(base_pool.bytes_per_block) + 64).max(needed_8_blocks) as u32;
    let growth_kv = u64::from(growth_runway_blocks) * base_pool.bytes_per_block;
    let growth_copy = growth_kv / full_layers;
    assert!(growth_copy > 0);
    let without_growth = growth_kv + plain_state_8;
    let with_growth = without_growth + growth_copy;
    assert!(
        without_growth >= plain_state_8 * 2,
        "KV + state dominates 2*state so growth-copy boundary is directly exercised"
    );
    let mut plan_no_growth = plan_128_fn.clone();
    plan_no_growth.pool.as_mut().unwrap().runway_blocks = growth_runway_blocks;
    plan_no_growth.pool.as_mut().unwrap().max_blocks = growth_runway_blocks * 2;
    plan_no_growth.dynamic_budget_bytes = base_pool.lane.transient_bytes + without_growth;
    assert!(
        plan_max_lanes(
            &cfn,
            &plan_no_growth,
            DraftPrice::default(),
            false,
            8,
            false
        ) < 8,
        "omitting 1-layer growth copy reserve below max_blocks must step down below 8 lanes"
    );
    let mut plan_with_growth = plan_no_growth.clone();
    plan_with_growth.dynamic_budget_bytes = base_pool.lane.transient_bytes + with_growth;
    assert_eq!(
        plan_max_lanes(
            &cfn,
            &plan_with_growth,
            DraftPrice::default(),
            false,
            8,
            false
        ),
        8,
        "exact 1-layer growth copy headroom must unlock 8 lanes"
    );
    let mut plan_at_ceiling = plan_no_growth.clone();
    plan_at_ceiling.pool.as_mut().unwrap().max_blocks = growth_runway_blocks;
    assert_eq!(
        plan_max_lanes(
            &cfn,
            &plan_at_ceiling,
            DraftPrice::default(),
            false,
            8,
            false
        ),
        8,
        "at pool max_blocks ceiling (no growth copy needed), exact budget unlocks 8 lanes"
    );

    // 6b. Native MTP charges draft K/V + draft index keys for ALL 8 lanes (not 7).
    let mtp_per_lane = row_state_bytes(&cfn)
        + draft_state_bytes(&cfn, kv_tokens)
        + kv_tokens * memory::draft_index_bytes_per_token(&cfn);
    let mtp_state_8 = 8 * mtp_per_lane;
    let mtp_avail_8 = (mtp_state_8 * 2).max(mtp_state_8 + total_kv_8 + growth_copy_8);
    let mut plan_mtp_edge = plan_128_fn.clone();
    plan_mtp_edge.dynamic_budget_bytes = base_pool.lane.transient_bytes + mtp_avail_8;
    assert_eq!(
        plan_max_lanes(&cfn, &plan_mtp_edge, DraftPrice::default(), true, 8, false),
        8,
        "native MTP must admit 8 lanes at the exact all-lanes cutoff"
    );
    plan_mtp_edge.dynamic_budget_bytes -= 2;
    assert!(
        plan_max_lanes(&cfn, &plan_mtp_edge, DraftPrice::default(), true, 8, false) < 8,
        "dropping below native-MTP all-lanes cutoff must step down below 8 lanes"
    );

    // 6c. DFlash2 charges per-lane `verify_wave_scratch_bytes` for all 8 lanes.
    let dflash_verify_scratch = memory::verify_wave_scratch_bytes(
        &cfn,
        mlx_core::models::qwen4_exp::decoder::DRAFT_VERIFY_ROWS,
    );
    let dflash_state_8 = draft.lane()
        + 8 * (row_state_bytes(&cfn) + dflash_verify_scratch)
        + 7 * (draft.ring + draft.kept_taps);
    let dflash_avail_8 = (dflash_state_8 * 2).max(dflash_state_8 + total_kv_8 + growth_copy_8);
    let mut plan_dflash_edge = plan_128_fn.clone();
    plan_dflash_edge.dynamic_budget_bytes = base_pool.lane.transient_bytes + dflash_avail_8;
    assert_eq!(
        plan_max_lanes(&cfn, &plan_dflash_edge, draft, false, 8, false),
        8,
        "DFlash2 must admit 8 lanes at the exact per-lane verify-scratch cutoff"
    );
    plan_dflash_edge.dynamic_budget_bytes -= 2;
    assert!(
        plan_max_lanes(&cfn, &plan_dflash_edge, draft, false, 8, false) < 8,
        "dropping below DFlash2 per-lane verify-scratch cutoff must step down below 8 lanes"
    );
}

#[test]
fn qwen4_35b_draft_price_next_attn_mix_and_64gb_eight_lane_unlock() {
    use mlx_core::models::qwen4_exp::lane_ceiling_for;

    let c35b = qwen4_35b_ud_q4_k_xl_config();
    let cfn = int8_config();
    let draft_cfg = qwen4_35b_draft_config();
    assert!(mlx_core::models::qwen4_exp::decoder::draft_reads_next_mix(
        &c35b
    ));
    assert!(!mlx_core::models::qwen4_exp::decoder::draft_reads_next_mix(
        &cfn
    ));

    // Exact `DraftPrice::of` accounting for `Qwen4-35B-A3B` (`NextAttnMix`, 5 taps,
    // `hidden = 2048`, `sliding_window = 2048`, `5L/2KV/128D` draft ring with
    // `DFLASH2_DRAFT_PROPOSALS = 7` -> `2048 + 7 + 1 = 2056` ring rows):
    // - `ring = 5 * 2 * 2 * 128 * 2 * 2056 = 10,526,720 B` (~10.04 MiB)
    // - `kept_taps = 5 * (2047 + min(pass, 1024)) * 2048 * 2 = 62,894,080 B` (~59.98 MiB)
    // - At `chunk = 4096` (>= 64 GiB Metal): `pass_taps = 5 * 4096 * 2048 * 2 = 83,886,080 B` (80 MiB),
    //   `lane() = 157,306,880 B` (~150.02 MiB; down 300 MiB from 450 MiB).
    let expected_ring = 5u64 * 2 * 2 * 128 * 2 * (2048 + 7 + 1);
    let expected_kept = 5u64 * (2047 + 1024) * 2048 * 2;
    assert_eq!(expected_ring, 10_526_720);
    assert_eq!(expected_kept, 62_894_080);

    let price_35b = if std::env::var_os("MLX_QWEN4_PREFILL_CHUNK").is_none()
        && mlx_core::accelerator::host_has_metal()
        && !mlx_core::accelerator::cuda_ops_available()
    {
        let _host_64 = memory::scoped_test_host(memory::HostMemory {
            physical: 64 * GIB,
            free: 40 * GIB,
            ..Default::default()
        });
        let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
        assert_eq!(mlx_core::models::qwen4_exp::prefill_chunk_for(&c35b), 4096);
        let p = DraftPrice::of(&c35b, &draft_cfg, 1_100_000_000);
        assert_eq!(p.ring, expected_ring);
        assert_eq!(p.pass_taps, 80 * MIB);
        assert_eq!(p.kept_taps, expected_kept);
        assert_eq!(p.lane(), expected_ring + 80 * MIB + expected_kept);
        assert_eq!(p.lane(), 157_306_880);
        p
    } else {
        let p = DraftPrice::of(&c35b, &draft_cfg, 1_100_000_000);
        assert_eq!(p.ring, expected_ring);
        assert_eq!(p.kept_taps, expected_kept);
        p
    };

    // On < 64 GiB Metal host (`chunk = 1024`), `NextAttnMix` still prices 1 stream
    // (`20 MiB` `pass_taps`) and identical `kept_taps`.
    if std::env::var_os("MLX_QWEN4_PREFILL_CHUNK").is_none()
        && mlx_core::accelerator::host_has_metal()
        && !mlx_core::accelerator::cuda_ops_available()
    {
        let _host_36 = memory::scoped_test_host(memory::HostMemory {
            physical: 36 * GIB,
            free: 20 * GIB,
            ..Default::default()
        });
        let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
        assert_eq!(mlx_core::models::qwen4_exp::prefill_chunk_for(&c35b), 1024);
        let p36 = DraftPrice::of(&c35b, &draft_cfg, 1_100_000_000);
        assert_eq!(p36.ring, expected_ring);
        assert_eq!(p36.pass_taps, 20 * MIB);
        assert_eq!(p36.kept_taps, expected_kept);
        assert_eq!(p36.lane(), expected_ring + 20 * MIB + expected_kept);
    }

    // 64 GiB Mac (`ws = 48 GiB`, Metal) lane-unlock matrix with production
    // tiled Metal prefill scratch and `Margin::Ledger`:
    let _host_64 = memory::scoped_test_host(memory::HostMemory {
        physical: 64 * GIB,
        free: 40 * GIB,
        ..Default::default()
    });
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
    let ceil_64 = lane_ceiling_for(Some(64 * GIB), true, None);
    let ceil_36 = lane_ceiling_for(Some(36 * GIB), true, None);
    assert_eq!(ceil_64, 8);
    assert_eq!(ceil_36, 4);
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;

    memory::with_tiled_metal_prefill_scratch(true, || {
        // 1. 64 GiB Mac + Qwen4-35B-A3B UD-Q4_K_XL (~22 GiB active + draft) -> 8 lanes
        //    (both default and explicit `--max-memory 48 GiB`).
        let live_64_q4 = LiveMemory {
            working_set_bytes: 48 * GIB,
            active_bytes: 22 * GIB + price_35b.weights,
            registered_pool_bytes: 0,
        };
        for max_mem in [None, Some(48 * GIB)] {
            let plan = plan_engine_with_margin(
                "Qwen4Exp",
                &c35b,
                live_64_q4,
                0,
                max_mem,
                false,
                true,
                price_35b,
                states_reserve(&c35b, false, 65_536),
                margin,
            )
            .expect("64 GiB UD-Q4_K_XL plan must succeed");
            assert_eq!(
                plan_max_lanes(&c35b, &plan, price_35b, false, ceil_64, false),
                8,
                "64 GiB Mac + Qwen4-35B UD-Q4_K_XL (max_mem={max_mem:?}) must unlock 8 lanes"
            );
        }

        // 2. 64 GiB Mac + Qwen4-35B-A3B UD-Q6_K (~27.7 GiB active incl. draft + ~0.9 GiB mmproj) -> 8 lanes.
        let inv_q6 = qwen4_35b_ud_q6_k_inventory(&c35b, false, true);
        let active_q6 = inv_q6.store_fixed_bytes + inv_q6.experts.all + price_35b.weights;
        let live_64_q6 = LiveMemory {
            working_set_bytes: 48 * GIB,
            active_bytes: active_q6,
            registered_pool_bytes: 0,
        };
        let plan_64_q6 = plan_engine_with_margin(
            "Qwen4Exp",
            &c35b,
            live_64_q6,
            inv_q6.vision_bytes,
            None,
            false,
            true,
            price_35b,
            states_reserve(&c35b, false, 65_536),
            margin,
        )
        .expect("64 GiB UD-Q6_K plan must succeed");
        assert_eq!(
            plan_max_lanes(&c35b, &plan_64_q6, price_35b, false, ceil_64, false),
            8,
            "64 GiB Mac + Qwen4-35B UD-Q6_K must unlock 8 lanes"
        );

        // 3. 36 GiB Mac + Qwen4-35B-A3B -> stays at 4 lanes.
        let live_36_q4 = LiveMemory {
            working_set_bytes: 27 * GIB,
            active_bytes: 22 * GIB + price_35b.weights,
            registered_pool_bytes: 0,
        };
        let plan_36_q4 = plan_engine_with_margin(
            "Qwen4Exp",
            &c35b,
            live_36_q4,
            0,
            None,
            false,
            true,
            price_35b,
            states_reserve(&c35b, false, 65_536),
            margin,
        )
        .expect("36 GiB UD-Q4_K_XL plan must succeed");
        assert_eq!(
            plan_max_lanes(&c35b, &plan_36_q4, price_35b, false, ceil_36, false),
            4,
            "36 GiB Mac + Qwen4-35B must stay at 4 lanes"
        );

        // 4. 64 GiB Mac + tight `--max-memory 32 GiB` (< 48 GiB) -> stays at 4 lanes.
        let plan_64_tight_cap = plan_engine_with_margin(
            "Qwen4Exp",
            &c35b,
            live_64_q4,
            0,
            Some(32 * GIB),
            false,
            true,
            price_35b,
            states_reserve(&c35b, false, 65_536),
            margin,
        )
        .expect("64 GiB UD-Q4_K_XL with 32 GiB max-memory must succeed");
        assert_eq!(
            plan_max_lanes(&c35b, &plan_64_tight_cap, price_35b, false, ceil_64, false),
            4,
            "64 GiB Mac with tight --max-memory 32 GiB must stay at 4 lanes"
        );

        // 5. 64 GiB Mac + tight Flash-Next dynamic headroom -> steps down to 4 lanes.
        let fn_draft = DraftPrice::of(&cfn, &flash_next_draft_config(), 547_000_000);
        let live_64_fn_tight = LiveMemory {
            working_set_bytes: 48 * GIB,
            active_bytes: 44 * GIB,
            registered_pool_bytes: 0,
        };
        let plan_64_fn_tight = plan_engine_with_margin(
            "Qwen4Exp",
            &cfn,
            live_64_fn_tight,
            0,
            None,
            false,
            true,
            fn_draft,
            states_reserve(&cfn, false, 65_536),
            margin,
        )
        .expect("64 GiB tight Flash-Next plan must succeed");
        assert_eq!(
            plan_max_lanes(&cfn, &plan_64_fn_tight, fn_draft, false, ceil_64, false),
            4,
            "64 GiB Mac with tight Flash-Next budget must step down to 4 lanes"
        );
    });
}

#[test]
fn fit_initial_pool_plan_falls_back_to_runway_blocks_when_upfront_exceeds_resident_budget() {
    use mlx_core::models::qwen4_exp::load_plan::{
        check_initial_pool_resident_budget, fit_initial_pool_plan,
        projected_initial_pool_resident_bytes,
    };

    let cfn = int8_config();
    let draft = DraftPrice {
        weights: 512 * MIB,
        ring: 41 * MIB,
        pass_taps: 320 * MIB,
        kept_taps: 150 * MIB,
    };
    let live_128_fn = LiveMemory {
        working_set_bytes: 96 * GIB,
        active_bytes: 65 * GIB,
        registered_pool_bytes: 0,
    };
    let mut plan = plan_engine(
        "Qwen4Exp",
        &cfn,
        live_128_fn,
        0,
        None,
        false,
        true,
        draft,
        states_reserve(&cfn, false, 65_536),
    )
    .expect("128 GiB Flash-Next plan must succeed");
    let pool = plan.pool.expect("plan has pool");
    assert!(
        pool.initial_blocks > pool.runway_blocks,
        "large host must scale upfront initial_blocks ({}) above runway_blocks ({})",
        pool.initial_blocks,
        pool.runway_blocks
    );

    // Abundant dynamic budget keeps the scaled upfront `initial_blocks`.
    let kept = fit_initial_pool_plan("Qwen4Exp", &cfn, &plan).expect("pool");
    assert_eq!(kept.initial_blocks, pool.initial_blocks);

    // Tighten dynamic budget so `runway_blocks` fits, while scaled `initial_blocks`
    // exceeds `check_initial_pool_resident_budget`: `fit_initial_pool_plan` must
    // step cleanly back to `runway_blocks`.
    let runway_projected =
        projected_initial_pool_resident_bytes(&cfn, pool.runway_blocks, pool.max_blocks);
    let initial_projected =
        projected_initial_pool_resident_bytes(&cfn, pool.initial_blocks, pool.max_blocks);
    assert!(initial_projected > runway_projected);
    let budgeted_runway = u64::from(pool.runway_blocks) * pool.bytes_per_block;
    let runway_extra = runway_projected.saturating_sub(budgeted_runway);
    plan.dynamic_budget_bytes = pool.lane.minimum_bytes + runway_extra;
    assert!(check_initial_pool_resident_budget("Qwen4Exp", &cfn, &plan, runway_projected).is_ok());
    assert!(
        check_initial_pool_resident_budget("Qwen4Exp", &cfn, &plan, initial_projected).is_err()
    );
    let stepped = fit_initial_pool_plan("Qwen4Exp", &cfn, &plan).expect("pool");
    assert_eq!(stepped.initial_blocks, pool.runway_blocks);
    assert_eq!(stepped.runway_blocks, pool.runway_blocks);
    assert_eq!(stepped.max_blocks, pool.max_blocks);
}
const QWEN4_35B_UD_Q6_K_PLE_Q8_0_BYTES: u64 = 21_760_487_424; // 20.266 GiB

/// Real `Qwen4-35B-A3B UD-Q6_K` inventory on macOS:
/// - `25_417_482_240` B (`23.672 GiB`) routed experts across 40 layers x 256 experts
/// - `3_118_789_120` B (`2.905 GiB`) fixed weights without MTP (includes resident
///   `Q6_K` `token_embd` + `Q8_0` `output.weight` + trunk dense)
/// - Inline `blk.40` MTP (`905_969_664` B `Q8_0` experts + `62_746_624` B dense)
///   when `with_inline_mtp == true`
/// - `mmproj-BF16` vision weights (`902_822_144` B) when `with_mmproj == true`
/// - Inline `PlePool` + resident `token_embd` row cache = exact `DirectFill`
///   staging ring (`2 * (64 MiB + 16 KiB)`).
fn qwen4_35b_ud_q6_k_inventory(
    c: &Config,
    with_inline_mtp: bool,
    with_mmproj: bool,
) -> LoadInventory {
    const ROUTED_EXPERTS: u64 = 25_417_482_240; // 23.672 GiB
    const FIXED_NO_MTP: u64 = 3_118_789_120; // 2.905 GiB
    const INLINE_MTP_EXPS: u64 = 905_969_664; // 864 MiB (Q8_0)
    const INLINE_MTP_FIXED: u64 = 62_746_624; // 59.84 MiB
    const MMPROJ: u64 = 902_822_144;
    let largest = ROUTED_EXPERTS / 40;
    let minimum = 8 * (ROUTED_EXPERTS + largest) / 256;
    let staging =
        mlx_core::models::qwen4_exp::weights::expert_slots::direct_staging_reserve_bytes();
    LoadInventory {
        store_fixed_bytes: FIXED_NO_MTP
            + if with_inline_mtp {
                INLINE_MTP_EXPS + INLINE_MTP_FIXED
            } else {
                0
            },
        vision_bytes: if with_mmproj { MMPROJ } else { 0 },
        experts: StreamedPart {
            all: ROUTED_EXPERTS,
            minimum,
        },
        rows: row_cache_share_with_options(c, staging, true, true),
    }
}

/// 48 GiB Mac (`ws = 36 GiB`, `Margin::Ledger`) with real `Qwen4-35B-A3B UD-Q6_K`
/// target-only (`DraftPrice::default()`):
/// - Keeping inline `blk.40` MTP achieves `store.whole == true`, yet traps
///   `physical_window < 262_144` (~122K-139K) while `SsdKvPlan::resolve` returns
///   `None` (native MTP disables SSD KV).
/// - `plan_store_with_inline_mtp_policy` soft-skips inline MTP for both
///   `disk = true` and `disk = false` so `store.whole == true` and
///   `plan_engine_with_margin` achieves `physical_window >= 262_144`.
/// - Explicit `auxiliaryModelPath` (`is_inline_mtp = false`), explicit small
///   `max_context = Some(65_536)`, and a 64 GiB Mac (`ws = 48 GiB`) all keep
///   `effective_has_mtp == true`.
#[test]
fn qwen4_35b_ud_q6_k_48gb_target_only_soft_skips_inline_mtp_instead_of_123k_trap() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;
    let c = qwen4_35b_ud_q4_k_xl_config();
    let base_inv = qwen4_35b_ud_q6_k_inventory(&c, true, true);
    let cand_inv = qwen4_35b_ud_q6_k_inventory(&c, false, true);
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
    let _ssd_on = scoped_ssd_kv_override(Some(true));

    memory::with_tiled_metal_prefill_scratch(true, || {
        // 48 GiB Mac (`ws = 36 GiB`).
        {
            let _host_48g = memory::scoped_test_host(memory::HostMemory {
                physical: 48 * GIB,
                free: 4 * GIB,
                ..Default::default()
            });
            let live_48g = LiveMemory {
                working_set_bytes: 36 * GIB,
                active_bytes: 0,
                registered_pool_bytes: 0,
            };

            for disk in [true, false] {
                // 1. Raw plan with inline MTP fits whole store yet traps physical
                //    context < 262,144 with SSD KV disabled.
                let raw_dec = plan_store_with_margin(
                    "Qwen4Exp",
                    &c,
                    &base_inv,
                    live_48g,
                    None,
                    None,
                    true,
                    disk,
                    DraftPrice::default(),
                    margin,
                )
                .expect("48 GiB UD-Q6_K raw store plan with inline MTP must succeed");
                assert!(
                    raw_dec.store.whole,
                    "48 GiB UD-Q6_K with inline MTP must fit whole store (disk={disk})"
                );
                let raw_loaded = LiveMemory {
                    active_bytes: base_inv.store_fixed_bytes,
                    ..live_48g
                };
                let raw_held_back = raw_dec
                    .store
                    .expert_cap_bytes
                    .saturating_add(raw_dec.store.row_cache_bytes)
                    .saturating_add(vision_reserve_bytes(&c, &base_inv));
                let raw_plan = plan_engine_with_margin(
                    "Qwen4Exp",
                    &c,
                    raw_loaded,
                    raw_held_back,
                    None,
                    true,
                    disk,
                    DraftPrice::default(),
                    raw_dec.states,
                    margin,
                )
                .expect("48 GiB UD-Q6_K raw engine plan with inline MTP must succeed");
                let raw_pool = raw_plan.pool.as_ref().expect("raw pool plan");
                let raw_window = raw_pool.lane.window.maximum();
                assert!(
                    (65_536..262_144).contains(&raw_window),
                    "48 GiB UD-Q6_K with inline MTP expected trapped physical_window in 65536..262144 (disk={disk}), got {raw_window}"
                );
                assert_eq!(
                    SsdKvPlan::resolve(&c, raw_pool, true, disk, None, true),
                    None,
                    "SsdKvPlan::resolve must return None while has_mtp == true (disk={disk})"
                );

                // 2. Policy soft-skips inline MTP -> `store.whole == true` and
                //    physical window reaches >= 262,144.
                let (decision, effective_has_mtp) = plan_store_with_inline_mtp_policy(
                    "Qwen4Exp",
                    &c,
                    &base_inv,
                    &cand_inv,
                    live_48g,
                    None,
                    None,
                    true,
                    true,
                    disk,
                    DraftPrice::default(),
                    margin,
                )
                .expect("48 GiB UD-Q6_K inline MTP policy plan must succeed");
                assert!(
                    !effective_has_mtp,
                    "48 GiB UD-Q6_K target-only must soft-skip inline MTP (disk={disk})"
                );
                assert!(
                    decision.store.whole,
                    "48 GiB UD-Q6_K after soft-skipping inline MTP must keep store.whole (disk={disk})"
                );
                assert_eq!(decision.store.expert_cap_bytes, cand_inv.experts.all);

                let loaded = LiveMemory {
                    active_bytes: cand_inv.store_fixed_bytes,
                    ..live_48g
                };
                let held_back = decision
                    .store
                    .expert_cap_bytes
                    .saturating_add(decision.store.row_cache_bytes)
                    .saturating_add(vision_reserve_bytes(&c, &cand_inv));
                let plan = plan_engine_with_margin(
                    "Qwen4Exp",
                    &c,
                    loaded,
                    held_back,
                    None,
                    false,
                    disk,
                    DraftPrice::default(),
                    decision.states,
                    margin,
                )
                .expect("48 GiB UD-Q6_K engine plan without inline MTP must succeed");
                let pool = plan.pool.as_ref().expect("pool plan");
                assert!(
                    pool.lane.window.maximum() >= 262_144,
                    "48 GiB UD-Q6_K after soft-skipping inline MTP expected physical_window >= 262,144 (disk={disk}), got {}",
                    pool.lane.window.maximum()
                );

                // 3. Explicit `auxiliaryModelPath` (`is_inline_mtp = false`) keeps MTP.
                let (explicit_dec, explicit_mtp) = plan_store_with_inline_mtp_policy(
                    "Qwen4Exp",
                    &c,
                    &base_inv,
                    &cand_inv,
                    live_48g,
                    None,
                    None,
                    true,
                    false,
                    disk,
                    DraftPrice::default(),
                    margin,
                )
                .expect("48 GiB UD-Q6_K explicit auxiliary MTP plan must succeed");
                assert!(
                    explicit_mtp,
                    "explicit auxiliaryModelPath must keep effective_has_mtp == true (disk={disk})"
                );
                assert!(explicit_dec.store.whole);

                // 4. Explicit small `max_context = Some(65_536)` keeps inline MTP
                //    since the trapped physical window already covers 65,536.
                let (small_dec, small_mtp) = plan_store_with_inline_mtp_policy(
                    "Qwen4Exp",
                    &c,
                    &base_inv,
                    &cand_inv,
                    live_48g,
                    None,
                    Some(65_536),
                    true,
                    true,
                    disk,
                    DraftPrice::default(),
                    margin,
                )
                .expect("48 GiB UD-Q6_K small max_context inline MTP plan must succeed");
                assert!(
                    small_mtp,
                    "explicit max_context=65536 must keep inline MTP enabled (disk={disk})"
                );
                assert!(small_dec.store.whole);
            }
        }

        // 5. 64 GiB Mac (`ws = 48 GiB`) `UD-Q6_K` target-only keeps inline MTP
        //    since `mtp_window >= 262_144`.
        {
            let _host_64g = memory::scoped_test_host(memory::HostMemory {
                physical: 64 * GIB,
                free: 8 * GIB,
                ..Default::default()
            });
            let live_64g = LiveMemory {
                working_set_bytes: 48 * GIB,
                active_bytes: 0,
                registered_pool_bytes: 0,
            };
            for disk in [true, false] {
                let (dec_64g, mtp_64g) = plan_store_with_inline_mtp_policy(
                    "Qwen4Exp",
                    &c,
                    &base_inv,
                    &cand_inv,
                    live_64g,
                    None,
                    None,
                    true,
                    true,
                    disk,
                    DraftPrice::default(),
                    margin,
                )
                .expect("64 GiB UD-Q6_K target-only inline MTP plan must succeed");
                assert!(
                    mtp_64g,
                    "64 GiB Mac UD-Q6_K target-only must keep inline MTP enabled (disk={disk})"
                );
                assert!(dec_64g.store.whole);
                let loaded_64g = LiveMemory {
                    active_bytes: base_inv.store_fixed_bytes,
                    ..live_64g
                };
                let held_back_64g = dec_64g
                    .store
                    .expert_cap_bytes
                    .saturating_add(dec_64g.store.row_cache_bytes)
                    .saturating_add(vision_reserve_bytes(&c, &base_inv));
                let plan_64g = plan_engine_with_margin(
                    "Qwen4Exp",
                    &c,
                    loaded_64g,
                    held_back_64g,
                    None,
                    true,
                    disk,
                    DraftPrice::default(),
                    dec_64g.states,
                    margin,
                )
                .expect("64 GiB UD-Q6_K engine plan with inline MTP must succeed");
                let pool_64g = plan_64g.pool.as_ref().expect("64 GiB pool plan");
                assert!(
                    pool_64g.lane.window.maximum() >= 262_144,
                    "64 GiB UD-Q6_K with inline MTP expected physical_window >= 262,144 (disk={disk}), got {}",
                    pool_64g.lane.window.maximum()
                );
            }
        }
    });
}

/// `Qwen4-35B-A3B UD-Q6_K` SSD-KV sizing on 36 GiB unified memory and on a
/// 128 GiB host capped with `--max-memory`:
/// - 36 GiB (`ws = 28.125 GiB`) `UD-Q6_K` + DFlash2 (with and without `mmproj`):
///   demotes to partial expert slots (`!store.whole`) with `SsdKvPlan::resolve`
///   active and `hot_slots_per_layer >= 2052` (keeping `PREFETCH=auto` ON).
/// - 128 GiB (`ws = 96 GiB`) capped into the whole-store + SSD-KV band
///   (`--max-memory = 32 GiB`, plus `33 GiB` at the 128 GiB 4096-token prefill
///   chunk): achieves `store.whole == true`, `ssd_kv.is_some()`,
///   `hot_slots_per_layer >= 2052`, and `virtual_window_tokens == 262_144`.
#[test]
fn qwen4_35b_ud_q6_k_36gb_and_capped_memory_ssd_kv_sizing() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::models::qwen4_exp::ssd_kv::{
        SSD_KV_MAX_CONTEXT_TOKENS, SSD_KV_RECORD_BYTES, SSD_KV_WRITE_STAGING_BUDGET_BYTES,
    };

    const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
    const MIN_16H_TILE_HOT_SLOTS: u32 = 2_052; // 4 * (512 + 1)

    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
    let _ssd_on = scoped_ssd_kv_override(Some(true));

    let c = qwen4_35b_ud_q4_k_xl_config();
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;

    let dir = TempDir::new("mlx-qwen4-35b-ud-q6k-ssd-kv");
    let draft_cfg = qwen4_35b_draft_config();
    let fake_file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    fake_file.set_len(800 * MIB).unwrap();
    let resident_draft =
        mlx_core::models::qwen3_5::dflash2::dflash2_resident_bytes(&dir, &draft_cfg)
            .expect("dflash2_resident_bytes");

    memory::with_tiled_metal_prefill_scratch(true, || {
        // 1. 36 GiB (`ws = 28.125 GiB`) `UD-Q6_K` + DFlash2 (with & without mmproj).
        {
            let _host_36g = memory::scoped_test_host(memory::HostMemory {
                physical: 36 * GIB,
                free: 4 * GIB,
                ..Default::default()
            });
            let draft_price = DraftPrice::of(&c, &draft_cfg, resident_draft);
            let live_36g = LiveMemory {
                working_set_bytes: M3_PRO_36G_WS,
                active_bytes: draft_price.weights,
                registered_pool_bytes: 0,
            };

            for with_mmproj in [true, false] {
                let inv = qwen4_35b_ud_q6_k_inventory(&c, false, with_mmproj);
                for max_ctx in [None, Some(SSD_KV_MAX_CONTEXT_TOKENS)] {
                    let decision = plan_store_with_ssd_kv_policy(
                        "Qwen4Exp",
                        &c,
                        &inv,
                        live_36g,
                        None,
                        max_ctx,
                        false,
                        true,
                        draft_price,
                        margin,
                    )
                    .expect("36 GiB UD-Q6_K + DFlash2 store plan must succeed");
                    assert!(
                        !decision.store.whole,
                        "36 GiB UD-Q6_K + DFlash2 must demote to partial slots (mmproj={with_mmproj}, max_ctx={max_ctx:?})"
                    );
                    assert!(decision.store.expert_cap_bytes < inv.experts.all);

                    let loaded = LiveMemory {
                        active_bytes: live_36g.active_bytes.saturating_add(inv.store_fixed_bytes),
                        ..live_36g
                    };
                    let held_back = decision
                        .store
                        .expert_cap_bytes
                        .saturating_add(decision.store.row_cache_bytes)
                        .saturating_add(vision_reserve_bytes(&c, &inv));
                    let plan = plan_engine_with_margin(
                        "Qwen4Exp",
                        &c,
                        loaded,
                        held_back,
                        None,
                        false,
                        true,
                        draft_price,
                        decision.states,
                        margin,
                    )
                    .expect("36 GiB UD-Q6_K + DFlash2 engine plan must succeed");
                    let pool = plan.pool.as_ref().expect("36 GiB pool plan");
                    let ssd_kv = SsdKvPlan::resolve(&c, pool, false, true, max_ctx, true)
                        .expect("SsdKvPlan must activate on 36 GiB UD-Q6_K + DFlash2");
                    assert_eq!(ssd_kv.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
                    assert!(
                        ssd_kv.hot_slots_per_layer >= MIN_16H_TILE_HOT_SLOTS,
                        "36 GiB UD-Q6_K + DFlash2 expected hot_slots_per_layer >= {MIN_16H_TILE_HOT_SLOTS} (mmproj={with_mmproj}), got {}",
                        ssd_kv.hot_slots_per_layer
                    );
                    assert!(
                        ssd_kv.index_bytes
                            + SSD_KV_WRITE_STAGING_BUDGET_BYTES
                            + u64::from(ssd_kv.hot_slots_per_layer)
                                * ssd_kv.num_layers as u64
                                * SSD_KV_RECORD_BYTES as u64
                            <= ssd_kv.budget_bytes,
                        "SSD KV allocations must stay within pool budget"
                    );
                    check_context_with_ssd_kv("Qwen4Exp", &plan, max_ctx, Some(ssd_kv))
                        .expect("check_context_with_ssd_kv must admit 36 GiB UD-Q6_K");
                }
            }
        }

        // 2. 128 GiB host (`ws = 96 GiB`) capped with `--max-memory` into the
        //    `store.whole == true` + `SsdKvPlan` ON band (`32 GiB` universally,
        //    and `33 GiB` at the 128 GiB 4096-token prefill chunk).
        {
            let _host_128g = memory::scoped_test_host(memory::HostMemory {
                physical: 128 * GIB,
                free: 16 * GIB,
                ..Default::default()
            });
            let draft_price = DraftPrice::of(&c, &draft_cfg, resident_draft);
            let inv = qwen4_35b_ud_q6_k_inventory(&c, false, true);
            let live_128g = LiveMemory {
                working_set_bytes: 96 * GIB,
                active_bytes: draft_price.weights,
                registered_pool_bytes: 0,
            };

            let mut caps = vec![32 * GIB];
            if mlx_core::models::qwen4_exp::prefill_chunk_for(&c) >= 2048 {
                caps.push(33 * GIB);
            }

            for cap in caps {
                for max_ctx in [None, Some(SSD_KV_MAX_CONTEXT_TOKENS)] {
                    let decision = plan_store_with_ssd_kv_policy(
                        "Qwen4Exp",
                        &c,
                        &inv,
                        live_128g,
                        Some(cap),
                        max_ctx,
                        false,
                        true,
                        draft_price,
                        margin,
                    )
                    .expect("128 GiB capped UD-Q6_K + DFlash2 + mmproj store plan must succeed");
                    assert!(
                        decision.store.whole,
                        "128 GiB capped ({} GiB) UD-Q6_K + DFlash2 + mmproj must keep store.whole (max_ctx={max_ctx:?})",
                        cap / GIB
                    );
                    assert_eq!(decision.store.expert_cap_bytes, inv.experts.all);

                    let loaded = LiveMemory {
                        active_bytes: live_128g.active_bytes.saturating_add(inv.store_fixed_bytes),
                        ..live_128g
                    };
                    let held_back = decision
                        .store
                        .expert_cap_bytes
                        .saturating_add(decision.store.row_cache_bytes)
                        .saturating_add(vision_reserve_bytes(&c, &inv));
                    let plan = plan_engine_with_margin(
                        "Qwen4Exp",
                        &c,
                        loaded,
                        held_back,
                        Some(cap),
                        false,
                        true,
                        draft_price,
                        decision.states,
                        margin,
                    )
                    .expect("128 GiB capped UD-Q6_K engine plan must succeed");
                    let pool = plan.pool.as_ref().expect("128 GiB capped pool plan");
                    let ssd_kv = SsdKvPlan::resolve(&c, pool, false, true, max_ctx, true)
                        .unwrap_or_else(|| {
                            panic!(
                                "SsdKvPlan must activate on 128 GiB host capped at {} GiB (physical_window={})",
                                cap / GIB,
                                pool.lane.window.maximum()
                            )
                        });
                    assert_eq!(ssd_kv.virtual_window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
                    assert!(
                        ssd_kv.hot_slots_per_layer >= MIN_16H_TILE_HOT_SLOTS,
                        "128 GiB capped ({} GiB) expected hot_slots_per_layer >= {MIN_16H_TILE_HOT_SLOTS}, got {}",
                        cap / GIB,
                        ssd_kv.hot_slots_per_layer
                    );
                    assert!(
                        ssd_kv.index_bytes
                            + SSD_KV_WRITE_STAGING_BUDGET_BYTES
                            + u64::from(ssd_kv.hot_slots_per_layer)
                                * ssd_kv.num_layers as u64
                                * SSD_KV_RECORD_BYTES as u64
                            <= ssd_kv.budget_bytes,
                        "SSD KV allocations must stay within pool budget"
                    );
                    check_context_with_ssd_kv("Qwen4Exp", &plan, max_ctx, Some(ssd_kv))
                        .expect("check_context_with_ssd_kv must admit capped 128 GiB UD-Q6_K");

                    let est = estimate_with_margin(
                        "Qwen4Exp",
                        &c,
                        &inv,
                        LiveMemory {
                            active_bytes: 0,
                            ..live_128g
                        },
                        Some(cap),
                        max_ctx,
                        false,
                        true,
                        draft_price,
                        margin,
                    )
                    .expect("128 GiB capped UD-Q6_K estimate must succeed");
                    assert_eq!(est.window_tokens, SSD_KV_MAX_CONTEXT_TOKENS);
                    assert_eq!(est.bound, "model");
                }
            }
        }
    });
}

/// `ple_pin_fits_engine_plan` guards unified-memory GGUF PLE pinning against
/// starving KV cache or streamed expert slots:
/// - 64 GiB (`ws = 48 GiB`) `UD-Q6_K` with resident weights + `20.266 GiB`
///   unified `Q8_0` PLE -> `false` (both with and without `mmproj`).
/// - 128 GiB (`ws = 96 GiB`) `UD-Q6_K` + `20.266 GiB` unified `Q8_0` PLE -> `true`.
/// - Discrete GPU (`candidate_ple_unified == 0`) -> `true`.
/// - Streamed store (`store_whole = false`) where `candidate_ple_unified`
///   shrinks `dynamic_budget_bytes < allowance` -> `false` (while `store_whole = true`
///   on the same footprint returns `true`).
#[test]
fn ple_pin_fits_engine_plan_rejects_64gb_ud_q6_k_and_allows_128gb_or_discrete() {
    let c = qwen4_35b_ud_q4_k_xl_config();
    let inv = qwen4_35b_ud_q6_k_inventory(&c, false, true);
    let inv_text = qwen4_35b_ud_q6_k_inventory(&c, false, false);
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;
    let states = states_reserve(&c, false, 65_536);
    let resident_active = inv.store_fixed_bytes.saturating_add(inv.experts.all);
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);

    memory::with_tiled_metal_prefill_scratch(true, || {
        // 1. 64 GiB (`ws = 48 GiB`) `UD-Q6_K` + 20.266 GiB unified `Q8_0` PLE -> false.
        let live_64g = LiveMemory {
            working_set_bytes: 48 * GIB,
            active_bytes: resident_active,
            registered_pool_bytes: 0,
        };
        {
            let _host_64g = memory::scoped_test_host(memory::HostMemory {
                physical: 64 * GIB,
                free: 8 * GIB,
                ..Default::default()
            });
            for candidate_inv in [&inv, &inv_text] {
                assert!(
                    !ple_pin_fits_engine_plan(
                        "Qwen4Exp",
                        &c,
                        live_64g,
                        candidate_inv.rows.all,
                        vision_reserve_bytes(&c, candidate_inv),
                        QWEN4_35B_UD_Q6_K_PLE_Q8_0_BYTES,
                        None,
                        None,
                        false,
                        true,
                        DraftPrice::default(),
                        states,
                        margin,
                        true,
                        true,
                        0,
                    ),
                    "64 GiB UD-Q6_K must reject pinning 20.266 GiB unified Q8_0 PLE (vision_bytes={})",
                    candidate_inv.vision_bytes
                );
            }

            // 3. Discrete GPU (`candidate_ple_unified == 0`) -> true even on 64 GiB.
            assert!(
                ple_pin_fits_engine_plan(
                    "Qwen4Exp",
                    &c,
                    live_64g,
                    inv.rows.all,
                    vision_reserve_bytes(&c, &inv),
                    0,
                    None,
                    None,
                    false,
                    true,
                    DraftPrice::default(),
                    states,
                    margin,
                    true,
                    true,
                    0,
                ),
                "discrete GPU (candidate_ple_unified == 0) must allow host-RAM PLE pin"
            );
        }

        // 2. 128 GiB (`ws = 96 GiB`) `UD-Q6_K` + 20.266 GiB unified `Q8_0` PLE -> true.
        {
            let _host_128g = memory::scoped_test_host(memory::HostMemory {
                physical: 128 * GIB,
                free: 16 * GIB,
                ..Default::default()
            });
            let live_128g = LiveMemory {
                working_set_bytes: 96 * GIB,
                active_bytes: resident_active,
                registered_pool_bytes: 0,
            };
            assert!(
                ple_pin_fits_engine_plan(
                    "Qwen4Exp",
                    &c,
                    live_128g,
                    inv.rows.all,
                    vision_reserve_bytes(&c, &inv),
                    QWEN4_35B_UD_Q6_K_PLE_Q8_0_BYTES,
                    None,
                    Some(262_144),
                    false,
                    true,
                    DraftPrice::default(),
                    states,
                    margin,
                    true,
                    true,
                    0,
                ),
                "128 GiB UD-Q6_K must allow pinning 20.266 GiB unified Q8_0 PLE at 262,144 context"
            );
        }

        // 4. Streamed store (`store_whole = false`) where `candidate_ple_unified`
        //    still fits `plan_engine_with_margin` yet shrinks
        //    `dynamic_budget_bytes < allowance` -> false.
        {
            const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
            let _host_36g = memory::scoped_test_host(memory::HostMemory {
                physical: 36 * GIB,
                free: 4 * GIB,
                ..Default::default()
            });
            let live_36g = LiveMemory {
                working_set_bytes: M3_PRO_36G_WS,
                active_bytes: 0,
                registered_pool_bytes: 0,
            };
            let streamed_dec = plan_store_with_margin(
                "Qwen4Exp",
                &c,
                &inv,
                live_36g,
                None,
                None,
                false,
                true,
                DraftPrice::default(),
                margin,
            )
            .expect("36 GiB UD-Q6_K streamed store plan must succeed");
            assert!(
                !streamed_dec.store.whole,
                "36 GiB UD-Q6_K fixture must exercise a streamed store (!store.whole)"
            );
            let streamed_live = LiveMemory {
                active_bytes: inv.store_fixed_bytes,
                ..live_36g
            };
            let streamed_held_back = streamed_dec
                .store
                .expert_cap_bytes
                .saturating_add(streamed_dec.store.row_cache_bytes);
            let small_unified_ple = 128 * MIB;
            // Confirm `plan_engine_with_margin` still succeeds with `small_unified_ple`
            // so the rejection below specifically proves the `dynamic_budget_bytes < allowance` guard.
            assert!(
                ple_pin_fits_engine_plan(
                    "Qwen4Exp",
                    &c,
                    streamed_live,
                    streamed_held_back,
                    vision_reserve_bytes(&c, &inv),
                    small_unified_ple,
                    None,
                    None,
                    false,
                    true,
                    DraftPrice::default(),
                    streamed_dec.states,
                    margin,
                    true,
                    true,
                    streamed_dec.allowance,
                ),
                "small unified PLE must still fit plan_engine_with_margin when store_whole == true"
            );
            assert!(
                !ple_pin_fits_engine_plan(
                    "Qwen4Exp",
                    &c,
                    streamed_live,
                    streamed_held_back,
                    vision_reserve_bytes(&c, &inv),
                    small_unified_ple,
                    None,
                    None,
                    false,
                    true,
                    DraftPrice::default(),
                    streamed_dec.states,
                    margin,
                    true,
                    false,
                    streamed_dec.allowance,
                ),
                "streamed store (store_whole == false) must reject unified PLE when dynamic_budget_bytes < allowance"
            );
        }
    });
}

/// Regression test for post-pin replanning when a sibling grows its KV pool
/// while `pool_growth_lock` is dropped to read a pinned GGUF PLE table:
/// - Pre-pin `ple_pin_fits_engine_plan` passes on a 36 GiB streamed store
///   (`!store.whole`) when slack covers the candidate PLE.
/// - Concurrent sibling growth pushes `live_after_pin` (`ple + sibling`) so
///   `plan_engine_with_margin` still succeeds yet `dynamic_budget_bytes < allowance`:
///   calling `settle` directly would invoke `lower(shortfall)` and permanently
///   shrink the streamed expert cache before fallback.
/// - `ple_pin_fits_current_live_plan(..., extra_ple_unified = 0, ...)` catches
///   the post-pin shortfall, and `release_overbudget_pinned_ple_before_settle`
///   unpins even a non-releasable (`MLX_QWEN4_PLE_PIN=1`) `Store` pin before
///   `settle` runs so `settle` finishes with `lower_called == false` and
///   unchanged `held_back`.
#[test]
fn ple_pin_post_read_sibling_growth_unpins_before_settle_preserves_expert_cap() {
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::models::qwen4_exp::weights::ple_pool::{
        scoped_ple_pin_override, total_pinned_ple_bytes,
    };
    use mlx_core::utils::gguf::GgufTensorType;

    const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
    const INITIAL_SIBLING_SLACK: u64 = 512 * MIB;
    const PLE_BYTES: u64 = 256 * MIB;
    const SIBLING_GROWTH: u64 = 384 * MIB;
    const EXPECTED_SHORTFALL: u64 = (PLE_BYTES + SIBLING_GROWTH) - INITIAL_SIBLING_SLACK;

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _ple_pin_on = scoped_ple_pin_override(Some(true));
    assert_eq!(total_pinned_ple_bytes(), 0);

    let dir = TempDir::new("qwen4-ple-post-read-replan");
    let gguf_path = dir.path().join("ple_q8_0.gguf");
    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const Q8_0_ROW_BYTES: usize = (WIDTH / 32) * 34;
    let raw_table = vec![0u8; ROWS * Q8_0_ROW_BYTES];
    let gguf_bytes = crate::support::qwen4_gguf(
        &[],
        &[(
            "per_layer_token_embd.weight",
            &[WIDTH as u64, ROWS as u64],
            GgufTensorType::Q8_0,
            &raw_table,
        )],
    );
    std::fs::write(&gguf_path, &gguf_bytes).unwrap();
    let mut store = Store::open_fixture(&gguf_path, Some(dir.path())).unwrap();
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    let expected_pin_bytes = ROWS * Q8_0_ROW_BYTES;
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert!(!store.has_releasable_pinned_ple());

    let c = qwen4_35b_ud_q4_k_xl_config();
    let inv = qwen4_35b_ud_q6_k_inventory(&c, false, true);
    let vision_reserve = vision_reserve_bytes(&c, &inv);
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
    let _host_36g = memory::scoped_test_host(memory::HostMemory {
        physical: 36 * GIB,
        free: 4 * GIB,
        ..Default::default()
    });

    memory::with_tiled_metal_prefill_scratch(true, || {
        // Plan the streamed store with `INITIAL_SIBLING_SLACK` occupied so that
        // once that slack frees before PLE pinning, `PLE_BYTES` fits cleanly.
        let live_store_plan = LiveMemory {
            working_set_bytes: M3_PRO_36G_WS,
            active_bytes: 0,
            registered_pool_bytes: INITIAL_SIBLING_SLACK,
        };
        let streamed_dec = plan_store_with_margin(
            "Qwen4Exp",
            &c,
            &inv,
            live_store_plan,
            None,
            None,
            false,
            true,
            DraftPrice::default(),
            margin,
        )
        .expect("36 GiB UD-Q6_K streamed store plan must succeed");
        assert!(
            !streamed_dec.store.whole,
            "fixture must exercise a streamed store (!store.whole)"
        );
        let streamed_held_back = streamed_dec
            .store
            .expert_cap_bytes
            .saturating_add(streamed_dec.store.row_cache_bytes);
        assert!(streamed_held_back > EXPECTED_SHORTFALL);

        let live_pre_pin = LiveMemory {
            working_set_bytes: M3_PRO_36G_WS,
            active_bytes: inv.store_fixed_bytes,
            registered_pool_bytes: 0,
        };
        // 1. Pre-pin dry run passes with unchanged held_back (256 MiB PLE < 512 MiB slack).
        assert!(
            ple_pin_fits_engine_plan(
                "Qwen4Exp",
                &c,
                live_pre_pin,
                streamed_held_back,
                vision_reserve,
                PLE_BYTES,
                None,
                None,
                false,
                true,
                DraftPrice::default(),
                streamed_dec.states,
                margin,
                true,
                false,
                streamed_dec.allowance,
            ),
            "pre-pin dry run must accept PLE when slack preserves dynamic_budget_bytes >= allowance"
        );

        // 2. Without sibling growth (`registered_pool_bytes = PLE_BYTES`), post-pin
        //    revalidation keeps the pinned PLE intact.
        let live_pinned_no_growth = LiveMemory {
            registered_pool_bytes: PLE_BYTES,
            ..live_pre_pin
        };
        assert!(ple_pin_fits_current_live_plan(
            "Qwen4Exp",
            &c,
            live_pinned_no_growth,
            streamed_held_back,
            vision_reserve,
            0,
            None,
            None,
            false,
            true,
            DraftPrice::default(),
            streamed_dec.states,
            margin,
            true,
            false,
            streamed_dec.allowance,
        ));
        assert!(
            !release_overbudget_pinned_ple_before_settle(&mut store, |_| {
                ple_pin_fits_current_live_plan(
                    "Qwen4Exp",
                    &c,
                    live_pinned_no_growth,
                    streamed_held_back,
                    vision_reserve,
                    0,
                    None,
                    None,
                    false,
                    true,
                    DraftPrice::default(),
                    streamed_dec.states,
                    margin,
                    true,
                    false,
                    streamed_dec.allowance,
                )
            }),
            "post-pin revalidation must keep the pinned PLE when no overbudget growth occurred"
        );
        assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

        // 3. Simulate a sibling growing `registered_pool_bytes` by `SIBLING_GROWTH`
        //    while the PLE read ran (`PLE_BYTES + SIBLING_GROWTH = 640 MiB > 512 MiB`).
        let live_after_pin = LiveMemory {
            registered_pool_bytes: PLE_BYTES + SIBLING_GROWTH,
            ..live_pre_pin
        };
        // Prove calling `settle` directly on `live_after_pin` WOULD have lowered
        // the streamed expert cache even though `plan_engine_with_margin` succeeds.
        let mut direct_lowered = 0u64;
        let engine_after_pin = |hb: u64| {
            plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                live_after_pin,
                hb.saturating_add(vision_reserve),
                None,
                false,
                true,
                DraftPrice::default(),
                streamed_dec.states,
                margin,
            )
        };
        let _ = settle(
            &engine_after_pin,
            streamed_held_back,
            streamed_dec.allowance,
            &mut |shortfall| {
                direct_lowered = shortfall;
                Ok(true)
            },
        )
        .expect("direct settle on live_after_pin succeeds only by shrinking expert cap");
        assert_eq!(
            direct_lowered, EXPECTED_SHORTFALL,
            "without pre-settle revalidation, settle shrinks expert cap by the 128 MiB shortfall"
        );

        // 4. `ple_pin_fits_current_live_plan` (with `extra_ple_unified = 0`) rejects
        //    `live_after_pin`, and `release_overbudget_pinned_ple_before_settle`
        //    unpins the real `Store` pin before `settle` runs.
        assert!(
            !ple_pin_fits_current_live_plan(
                "Qwen4Exp",
                &c,
                live_after_pin,
                streamed_held_back,
                vision_reserve,
                0,
                None,
                None,
                false,
                true,
                DraftPrice::default(),
                streamed_dec.states,
                margin,
                true,
                false,
                streamed_dec.allowance,
            ),
            "post-pin live check must reject overbudget pinned PLE when extra_ple_unified == 0"
        );
        assert!(
            release_overbudget_pinned_ple_before_settle(&mut store, |_| {
                ple_pin_fits_current_live_plan(
                    "Qwen4Exp",
                    &c,
                    live_after_pin,
                    streamed_held_back,
                    vision_reserve,
                    0,
                    None,
                    None,
                    false,
                    true,
                    DraftPrice::default(),
                    streamed_dec.states,
                    margin,
                    true,
                    false,
                    streamed_dec.allowance,
                )
            }),
            "release_overbudget_pinned_ple_before_settle must unpin overbudget PLE before settle"
        );
        assert_eq!(store.pinned_ple_bytes(), 0);
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert!(
            !release_overbudget_pinned_ple_before_settle(&mut store, |_| {
                panic!("fits_unchanged must not be called when store has no pinned PLE");
            }),
            "unpinned store must short-circuit without invoking fits_unchanged"
        );

        // 5. After unpinning (`registered_pool_bytes = SIBLING_GROWTH`), `settle`
        //    succeeds with `lower_called == false` and unchanged `streamed_held_back`.
        let live_after_unpin = LiveMemory {
            registered_pool_bytes: SIBLING_GROWTH,
            ..live_pre_pin
        };
        let mut lower_called = false;
        let engine_after_unpin = |hb: u64| {
            plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                live_after_unpin,
                hb.saturating_add(vision_reserve),
                None,
                false,
                true,
                DraftPrice::default(),
                streamed_dec.states,
                margin,
            )
        };
        let settled_plan = settle(
            &engine_after_unpin,
            streamed_held_back,
            streamed_dec.allowance,
            &mut |_| {
                lower_called = true;
                Ok(true)
            },
        )
        .expect("settle after releasing pinned PLE must succeed");
        assert!(
            !lower_called,
            "settle must not lower streamed expert cap after releasing overbudget pinned PLE"
        );
        assert!(settled_plan.dynamic_budget_bytes >= streamed_dec.allowance);
    });
}

/// Regression test for the TOCTOU window between post-pin pre-settle validation
/// (`release_overbudget_pinned_ple_before_settle`) and `settle`:
/// - Pre-settle validation samples `live_ok` (before a concurrent sibling
///   inference increases MLX `active_bytes`) and keeps the non-releasable
///   unified-memory PLE pin.
/// - Between validation and `settle`, sibling inference increases `active_bytes`
///   (`live_jumped`), creating a shortfall that WOULD invoke `lower_store_cap`
///   and permanently shrink streamed expert residency if allowed.
/// - `resolve_post_pin_plan_with_unpin_fallback` + `settle_preserving_unified_ple_pin`
///   refuses the cap reduction while the unified PLE pin is held (returning
///   `Err` without lowering `expert_cap_bytes`), unpins the PLE, and retries
///   with `forbid_cap_reduction == false` — succeeding with `lower_calls == 0`
///   and completely unchanged `expert_cap_bytes` and `held_back_bytes()`.
#[test]
fn ple_pin_active_memory_jump_between_validation_and_settle_unpins_before_cap_reduction() {
    use mlx_core::models::qwen4_exp::weights::Store;
    use mlx_core::models::qwen4_exp::weights::ple_pool::{
        scoped_ple_pin_override, total_pinned_ple_bytes,
    };
    use mlx_core::utils::gguf::GgufTensorType;

    const M3_PRO_36G_WS: u64 = 30_198_988_800; // 28.125 GiB
    const INITIAL_SIBLING_SLACK: u64 = 512 * MIB;
    const PLE_BYTES: u64 = 256 * MIB;
    const ACTIVE_JUMP: u64 = 384 * MIB;
    const EXPECTED_SHORTFALL: u64 = (PLE_BYTES + ACTIVE_JUMP) - INITIAL_SIBLING_SLACK;

    let _pin_lock = crate::support::PINNED_PLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _ple_pin_on = scoped_ple_pin_override(Some(true));
    assert_eq!(total_pinned_ple_bytes(), 0);

    let dir = TempDir::new("qwen4-ple-settle-active-jump-race");
    let gguf_path = dir.path().join("ple_q8_0.gguf");
    const ROWS: usize = 64;
    const WIDTH: usize = 128;
    const Q8_0_ROW_BYTES: usize = (WIDTH / 32) * 34;
    let raw_table = vec![0u8; ROWS * Q8_0_ROW_BYTES];
    let gguf_bytes = crate::support::qwen4_gguf(
        &[],
        &[(
            "per_layer_token_embd.weight",
            &[WIDTH as u64, ROWS as u64],
            GgufTensorType::Q8_0,
            &raw_table,
        )],
    );
    std::fs::write(&gguf_path, &gguf_bytes).unwrap();
    let mut store = Store::open_fixture(&gguf_path, Some(dir.path())).unwrap();
    assert!(!store.can_lower_store_cap(1));
    assert!(store.pin_gguf_ple_with_releasable_for_test(false).unwrap());
    let expected_pin_bytes = ROWS * Q8_0_ROW_BYTES;
    assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);
    assert!(!store.has_releasable_pinned_ple());

    let c = qwen4_35b_ud_q4_k_xl_config();
    let inv = qwen4_35b_ud_q6_k_inventory(&c, false, true);
    let vision_reserve = vision_reserve_bytes(&c, &inv);
    let margin = mlx_core::engine::memory_plan::Margin::Ledger;
    let _ignore = memory::scoped_ignore_other_apps_host_memory(true);
    let _host_36g = memory::scoped_test_host(memory::HostMemory {
        physical: 36 * GIB,
        free: 4 * GIB,
        ..Default::default()
    });

    memory::with_tiled_metal_prefill_scratch(true, || {
        let live_store_plan = LiveMemory {
            working_set_bytes: M3_PRO_36G_WS,
            active_bytes: 0,
            registered_pool_bytes: INITIAL_SIBLING_SLACK,
        };
        let streamed_dec = plan_store_with_margin(
            "Qwen4Exp",
            &c,
            &inv,
            live_store_plan,
            None,
            None,
            false,
            true,
            DraftPrice::default(),
            margin,
        )
        .expect("36 GiB UD-Q6_K streamed store plan must succeed");
        assert!(
            !streamed_dec.store.whole,
            "fixture must exercise a streamed store (!store.whole)"
        );

        store.set_store_plan(streamed_dec.store, 0);
        assert!(!store.plan.direct);
        let initial_expert_cap = store.store_plan.unwrap().expert_cap_bytes;
        let initial_held_back = store.held_back_bytes();
        assert!(initial_expert_cap > EXPECTED_SHORTFALL);
        assert!(store.can_lower_store_cap(EXPECTED_SHORTFALL));
        assert!(!store.can_lower_store_cap(initial_expert_cap + 1));

        // 1. Pre-settle validation sees `live_ok` (pre-jump active bytes) and
        //    keeps the non-releasable PLE pin.
        let live_ok = LiveMemory {
            working_set_bytes: M3_PRO_36G_WS,
            active_bytes: inv.store_fixed_bytes,
            registered_pool_bytes: PLE_BYTES,
        };
        assert!(
            !release_overbudget_pinned_ple_before_settle(&mut store, |w| {
                ple_pin_fits_current_live_plan(
                    "Qwen4Exp",
                    &c,
                    live_ok,
                    w.held_back_bytes(),
                    vision_reserve,
                    0,
                    None,
                    None,
                    false,
                    true,
                    DraftPrice::default(),
                    streamed_dec.states,
                    margin,
                    true,
                    false,
                    streamed_dec.allowance,
                )
            }),
            "pre-settle validation must keep the PLE pin while live_ok fits"
        );
        assert_eq!(store.pinned_ple_bytes(), expected_pin_bytes);

        // 2. Between validation and `settle`, sibling inference jumps
        //    `active_bytes` by `ACTIVE_JUMP`, creating a 128 MiB shortfall.
        let live_jumped = LiveMemory {
            active_bytes: live_ok.active_bytes.saturating_add(ACTIVE_JUMP),
            ..live_ok
        };
        let engine_jumped = |hb: u64| {
            plan_engine_with_margin(
                "Qwen4Exp",
                &c,
                live_jumped,
                hb.saturating_add(vision_reserve),
                None,
                false,
                true,
                DraftPrice::default(),
                streamed_dec.states,
                margin,
            )
        };
        // Prove unprotected `settle` on `live_jumped` WOULD shrink the streamed
        // expert cap by `EXPECTED_SHORTFALL`.
        let mut direct_lowered = 0u64;
        let _ = settle(
            &engine_jumped,
            store.held_back_bytes(),
            streamed_dec.allowance,
            &mut |shortfall| {
                direct_lowered = shortfall;
                Ok(true)
            },
        )
        .expect("unprotected settle on live_jumped succeeds only by shrinking expert cap");
        assert_eq!(direct_lowered, EXPECTED_SHORTFALL);

        // 3. `resolve_post_pin_plan_with_unpin_fallback` + `settle_preserving_unified_ple_pin`:
        //    - Attempt 1 (`forbid_cap_reduction == true`): refuses cap reduction
        //      and returns `Err` without calling `lower_store_cap`.
        //    - Fallback unpins the PLE (`store.pinned_ple_bytes() == 0`) and
        //      retries (`forbid_cap_reduction == false`) with `live_jumped`
        //      minus the released PLE reservation -> succeeds with unchanged
        //      `expert_cap_bytes` and `lower_calls == 0`.
        let mut attempts = Vec::new();
        let mut lower_calls = 0usize;
        let resolved = resolve_post_pin_plan_with_unpin_fallback(
            &mut store,
            PLE_BYTES,
            |w, forbid_cap_reduction| {
                attempts.push((forbid_cap_reduction, w.pinned_ple_bytes()));
                let cur_held_back = w.held_back_bytes();
                let live_now = if w.pinned_ple_bytes() > 0 {
                    live_jumped
                } else {
                    LiveMemory {
                        registered_pool_bytes: 0,
                        ..live_jumped
                    }
                };
                let engine = |hb: u64| {
                    plan_engine_with_margin(
                        "Qwen4Exp",
                        &c,
                        live_now,
                        hb.saturating_add(vision_reserve),
                        None,
                        false,
                        true,
                        DraftPrice::default(),
                        streamed_dec.states,
                        margin,
                    )
                };
                let cap_before = w.store_plan.unwrap().expert_cap_bytes;
                let res = settle_preserving_unified_ple_pin(
                    &engine,
                    cur_held_back,
                    streamed_dec.allowance,
                    forbid_cap_reduction,
                    w,
                );
                if w.store_plan.unwrap().expert_cap_bytes < cap_before {
                    lower_calls += 1;
                }
                res
            },
            |plan| plan.pool.is_none(),
        )
        .expect("resolve_post_pin_plan_with_unpin_fallback must unpin PLE and succeed");

        assert_eq!(
            attempts,
            vec![(true, expected_pin_bytes), (false, 0)],
            "must first forbid cap reduction while pinned, then retry after unpinning PLE"
        );
        assert_eq!(
            lower_calls, 0,
            "lower_store_cap must never be called while a unified PLE pin can be released"
        );
        assert_eq!(store.pinned_ple_bytes(), 0);
        assert_eq!(total_pinned_ple_bytes(), 0);
        assert_eq!(
            store.store_plan.unwrap().expert_cap_bytes,
            initial_expert_cap,
            "streamed expert_cap_bytes must remain unchanged"
        );
        assert_eq!(
            store.held_back_bytes(),
            initial_held_back,
            "streamed held_back_bytes must remain unchanged"
        );
        assert!(resolved.dynamic_budget_bytes >= streamed_dec.allowance);

        // 4. Verify `forbid_cap_reduction == true` does NOT error when
        //    `can_lower_store_cap` is false (direct store), and
        //    `forbid_cap_reduction == false` lowers `expert_cap_bytes` normally.
        store.plan.direct = true;
        assert!(!store.can_lower_store_cap(EXPECTED_SHORTFALL));
        let direct_plan = settle_preserving_unified_ple_pin(
            &engine_jumped,
            store.held_back_bytes(),
            streamed_dec.allowance,
            true,
            &mut store,
        )
        .expect(
            "direct store (can_lower_store_cap == false) must not error under forbid_cap_reduction",
        );
        assert!(direct_plan.dynamic_budget_bytes < streamed_dec.allowance);
        assert_eq!(
            store.store_plan.unwrap().expert_cap_bytes,
            initial_expert_cap
        );

        store.plan.direct = false;
        assert!(store.can_lower_store_cap(EXPECTED_SHORTFALL));
        let lowered_plan = settle_preserving_unified_ple_pin(
            &engine_jumped,
            store.held_back_bytes(),
            streamed_dec.allowance,
            false,
            &mut store,
        )
        .expect("forbid_cap_reduction == false must allow lower_store_cap");
        assert_eq!(
            store.store_plan.unwrap().expert_cap_bytes,
            initial_expert_cap - EXPECTED_SHORTFALL
        );
        assert!(lowered_plan.dynamic_budget_bytes >= streamed_dec.allowance);
    });
}

#[test]
fn fit_initial_pool_plan_scales_by_headroom_when_zero_copy_cuda_vmm_active() {
    use mlx_core::models::qwen4_exp::load_plan::fit_initial_pool_plan_with_zero_copy_vmm;

    let cfn = int8_config();
    let live_128_fn = LiveMemory {
        working_set_bytes: 112 * GIB,
        active_bytes: 65 * GIB,
        registered_pool_bytes: 0,
    };
    let plan = plan_engine(
        "Qwen4Exp",
        &cfn,
        live_128_fn,
        0,
        None,
        false,
        true,
        DraftPrice::default(),
        states_reserve(&cfn, false, 65_536),
    )
    .expect("128 GiB Flash-Next plan must succeed");
    let pool = plan.pool.expect("plan has pool");
    assert!(
        pool.initial_blocks > pool.runway_blocks,
        "MemoryPlan::evaluate must still scale initial_blocks ({}) above runway_blocks ({})",
        pool.initial_blocks,
        pool.runway_blocks
    );
    assert!(
        plan.dynamic_budget_bytes >= 16 * GIB,
        "128 GiB plan should have >= 16 GiB dynamic headroom (got {})",
        plan.dynamic_budget_bytes
    );

    // Non-VMM (Metal / legacy CUDA) keeps scaled `initial_blocks`.
    let non_vmm =
        fit_initial_pool_plan_with_zero_copy_vmm("Qwen4Exp", &cfn, &plan, false).expect("pool");
    assert_eq!(non_vmm.initial_blocks, pool.initial_blocks);

    // Zero-copy CUDA VMM with >= 16 GiB headroom pre-sizes upfront to 4 GiB
    // (capped at dynamic_budget_bytes / 4 and max_blocks) to avoid Windows WDDM
    // mid-run poolGrow freezes.
    let vmm =
        fit_initial_pool_plan_with_zero_copy_vmm("Qwen4Exp", &cfn, &plan, true).expect("pool");
    let bpb = pool.bytes_per_block.max(1);
    let expected_4g = (((4 * GIB).min(plan.dynamic_budget_bytes / 4) / bpb) as u32)
        .max(pool.runway_blocks)
        .min(pool.max_blocks)
        .max(1);
    assert_eq!(vmm.initial_blocks, expected_4g);
    assert_eq!(vmm.runway_blocks, pool.runway_blocks);
    assert_eq!(vmm.max_blocks, pool.max_blocks);

    // Mid headroom (10 GiB -> 2 GiB target, <= 10/4 = 2.5 GiB).
    let mut plan_10g = plan.clone();
    plan_10g.dynamic_budget_bytes = 10 * GIB;
    plan_10g.pool.as_mut().unwrap().lane.minimum_bytes = GIB;
    let vmm_10g =
        fit_initial_pool_plan_with_zero_copy_vmm("Qwen4Exp", &cfn, &plan_10g, true).expect("pool");
    let expected_2g = (((2 * GIB) / bpb) as u32)
        .max(pool.runway_blocks)
        .min(pool.max_blocks)
        .max(1);
    assert_eq!(vmm_10g.initial_blocks, expected_2g);

    // Moderate headroom (6 GiB -> 1 GiB target, <= 6/4 = 1.5 GiB).
    let mut plan_6g = plan.clone();
    plan_6g.dynamic_budget_bytes = 6 * GIB;
    plan_6g.pool.as_mut().unwrap().lane.minimum_bytes = GIB;
    let vmm_6g =
        fit_initial_pool_plan_with_zero_copy_vmm("Qwen4Exp", &cfn, &plan_6g, true).expect("pool");
    let expected_1g = ((GIB / bpb) as u32)
        .max(pool.runway_blocks)
        .min(pool.max_blocks)
        .max(1);
    assert_eq!(vmm_6g.initial_blocks, expected_1g);

    // Tight headroom (< 4 GiB): stays lean at `runway_blocks`.
    let mut plan_tight = plan.clone();
    plan_tight.dynamic_budget_bytes = 3 * GIB;
    let vmm_tight = fit_initial_pool_plan_with_zero_copy_vmm("Qwen4Exp", &cfn, &plan_tight, true)
        .expect("pool");
    assert_eq!(vmm_tight.initial_blocks, pool.runway_blocks);

    // When `projected_initial_pool_resident_bytes` exceeds remaining resident
    // budget, steps back cleanly to `runway_blocks`.
    let mut plan_over_budget = plan.clone();
    plan_over_budget.dynamic_budget_bytes = 20 * GIB;
    plan_over_budget.pool.as_mut().unwrap().lane.minimum_bytes = 19 * GIB;
    let vmm_fallback =
        fit_initial_pool_plan_with_zero_copy_vmm("Qwen4Exp", &cfn, &plan_over_budget, true)
            .expect("pool");
    assert_eq!(vmm_fallback.initial_blocks, pool.runway_blocks);
}

#[test]
fn windows_vmm_growth_max_step_caps_at_512_mib_while_non_windows_keeps_16x() {
    use mlx_core::models::qwen4_exp::paged::effective_vmm_growth_max_step_blocks;

    const MIB: u64 = 1u64 << 20;
    const BPB: u64 = 1_179_648; // ~1.125 MiB/block (Qwen4 35B Flash-Next page)
    let extent_blocks: u32 = 114; // ~128 MiB extent
    let max_blocks: u32 = 16_384; // ~18 GiB pool

    let win_step = effective_vmm_growth_max_step_blocks(extent_blocks, max_blocks, BPB, true, true);
    let expected_cap = ((512 * MIB) / BPB) as u32;
    assert_eq!(win_step, expected_cap);
    assert!(u64::from(win_step) * BPB <= 512 * MIB);
    assert!(win_step >= extent_blocks);

    // Even when extent_blocks itself exceeds 512 MiB, floor stays at extent_blocks.
    let huge_extent = 1024u32;
    let win_huge = effective_vmm_growth_max_step_blocks(huge_extent, max_blocks, BPB, true, true);
    assert_eq!(win_huge, huge_extent);

    // Non-Windows preserves the >= 16 * extent_blocks zero-copy boost.
    let non_win_step =
        effective_vmm_growth_max_step_blocks(extent_blocks, max_blocks, BPB, true, false);
    assert!(non_win_step >= extent_blocks * 16);
}

#[cfg(target_os = "macos")]
#[test]
fn int8_fp8_index_page_pricing_and_pool_creation() {
    use mlx_core::models::qwen4_exp::load_plan::projected_initial_pool_resident_bytes;
    use mlx_core::models::qwen4_exp::paged::{
        create_with_blocks, default_ram_index_dtype, ram_index_fp8_enabled_for_int8,
        scoped_ram_index_fp8_override,
    };
    use mlx_paged_attn::metal::MetalDtype;

    {
        let _off = scoped_ram_index_fp8_override(Some(false));
        assert!(!ram_index_fp8_enabled_for_int8());
        assert_eq!(
            default_ram_index_dtype(KvFormat::Int8),
            MetalDtype::BFloat16
        );
        assert_eq!(
            default_ram_index_dtype(KvFormat::Bf16),
            MetalDtype::BFloat16
        );
        assert_eq!(
            default_ram_index_dtype(KvFormat::Nvfp4),
            MetalDtype::Fp8E4M3
        );
    }

    let _on = scoped_ram_index_fp8_override(Some(true));
    assert!(ram_index_fp8_enabled_for_int8());
    assert_eq!(default_ram_index_dtype(KvFormat::Int8), MetalDtype::Fp8E4M3);
    assert_eq!(
        default_ram_index_dtype(KvFormat::Bf16),
        MetalDtype::BFloat16
    );
    assert_eq!(
        default_ram_index_dtype(KvFormat::Nvfp4),
        MetalDtype::Fp8E4M3
    );

    // Flash Next Int8 + FP8 index: 12 layers * (2 * (16,384 + 256) + 1,024) = 411,648 B/page,
    // 12,864 B/row; 256-page alignment/runway preserved.
    let c = int8_config();
    let layout = flash_next_layout(&c);
    assert!(layout.index_fp8);
    assert_eq!(layout.page_bytes(), 411_648);
    assert_eq!(layout.row_bytes(), 12_864);
    assert_eq!(layout.extent_alignment_pages(), 256);
    assert_eq!(layout.minimum_extent_pages(), 256);
    assert_eq!(layout.runway_pages(), 256);
    assert_eq!(projected_initial_pool_resident_bytes(&c, 2, 4), 2 * 411_648);

    // BF16 config remains unaffected by Int8 FP8 index policy.
    let bf16 = flash_next_config();
    let bf16_layout = flash_next_layout(&bf16);
    assert!(!bf16_layout.index_fp8);
    assert_eq!(bf16_layout.page_bytes(), 811_008);

    // Live Metal pool uses Fp8E4M3 index plane and matches priced page bytes 1-to-1.
    let adapter = create_with_blocks(&c, 2, 4).unwrap();
    assert_eq!(adapter.cache_dtype(), MetalDtype::Int8);
    assert_eq!(adapter.layer_kv_pool().index_dtype(), MetalDtype::Fp8E4M3);
    assert_eq!(adapter.bytes_per_block().unwrap(), 411_648);
    assert_eq!(adapter.layer_kv_pool().resident_bytes(), 2 * 411_648);
}
