use super::*;
use crate::models::qwen4_exp::memory::{
    self, PoolCharge, draft_state_bytes, flash_next_config, row_state_bytes, scheduled_state_budget,
};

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

/// The store plan, then the engine plan of the loaded weights with the
/// store at its cap.
fn load(has_mtp: bool) -> (StoreDecision, MemoryPlan) {
    load_with(&flash_next_config(), has_mtp, STUDIO_WORKING_SET)
}

/// [`load`] of `c` on a `working_set`.
pub(in crate::models::qwen4_exp) fn load_with(
    c: &Config,
    has_mtp: bool,
    working_set: u64,
) -> (StoreDecision, MemoryPlan) {
    let at = |active: u64| LiveMemory {
        working_set_bytes: working_set,
        ..live(active)
    };
    let decision = plan_store(
        "Qwen4Exp",
        c,
        &inventory(),
        at(0),
        None,
        None,
        has_mtp,
        false,
        DraftPrice::default(),
    )
    .unwrap();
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
pub(in crate::models::qwen4_exp) fn int8_config() -> Config {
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
        crate::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks(PHYSICAL_BLOCK),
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
    let transient = memory::prefill_scratch(&c, super::super::MAX_PREFILL_CHUNK, window as usize);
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
#[test]
fn pool_starts_at_the_runway_and_grows_to_the_plan() {
    let c = flash_next_config();
    let (_, plan) = load(false);
    let pool = plan.pool.unwrap();
    let adapter = super::super::paged::create(&c, &pool, plan.ceiling_bytes()).unwrap();
    assert_eq!(adapter.block_capacity(), 96);
    let telemetry = adapter.block_telemetry().unwrap();
    assert_eq!(telemetry.max_total_blocks, 2_080);
    assert_eq!(adapter.extent_growth_blocks(), Some(165));
    assert_eq!(adapter.memory_ceiling(), Some(plan.ceiling_bytes()));
    assert_eq!(adapter.bytes_per_block().unwrap(), PHYSICAL_BLOCK);
}

/// The context limits publish the plan: the one window and the pool's
/// pages, the trained window, the rest-of-window rules and the page format.
/// Mutation: publish the trained window as the effective one in
/// `Qwen4ExpContextLimits::from_plan` → red (262,144).
#[test]
fn context_limits_publish_the_plan() {
    let c = flash_next_config();
    let (_, ar) = load(false);
    let limits = super::super::Qwen4ExpContextLimits::from_plan(&c, &ar, 262_144).unwrap();
    assert_eq!(
        limits,
        super::super::Qwen4ExpContextLimits {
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
    let limits = super::super::Qwen4ExpContextLimits::from_plan(&c, &mtp, 262_144).unwrap();
    assert_eq!(limits.effective_window_tokens, 65_536);
    let int8 = int8_config();
    let (_, plan) = load_with(&int8, false, STUDIO_WORKING_SET);
    let limits = super::super::Qwen4ExpContextLimits::from_plan(&int8, &plan, 262_144).unwrap();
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
    let ar = estimate(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(
        ar,
        Qwen4ExpContextEstimate {
            window_tokens: load(false).1.pool.unwrap().lane.window.maximum(),
            bound: "memory".into(),
        }
    );
    assert_eq!(ar.window_tokens, 65_536);
    let mtp = estimate(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        None,
        None,
        true,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(mtp.window_tokens, 65_536);
    let int8 = estimate(
        "Qwen4Exp",
        &int8_config(),
        &inventory(),
        live(0),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(int8.window_tokens, 65_536);
    let lower = estimate(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        Some(16 << 30),
        None,
        false,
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
    use super::super::weights::{Store, Tensor};
    let c = flash_next_config();
    let mut store = Store::open_descriptors(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/bf16"),
    )
    .unwrap();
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
    let decision = plan_store(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        None,
        Some(102_400),
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(decision.states, states_reserve(&c, false, 102_400));
    assert_eq!(
        decision.allowance,
        allowance_dynamic_bytes(&[&ar], 102_400) + decision.states
    );
    let estimate = estimate(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        None,
        Some(102_400),
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(estimate.window_tokens, 102_400);
    let unset = plan_store(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        None,
        None,
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap();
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
    let error = estimate(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        Some(8 << 30),
        Some(131_072),
        false,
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
    let estimate = estimate(
        "Qwen4Exp",
        &c,
        &inventory(),
        large,
        None,
        Some(409_600),
        false,
        false,
        DraftPrice::default(),
    )
    .unwrap();
    assert_eq!(estimate.window_tokens, 409_600);
}

/// The published window is at most the cap, the trained one stays native.
/// Mutation: no cap in `from_plan` → red (65,536).
#[test]
fn flash_next_limits_publish_the_cap() {
    let c = flash_next_config();
    let (_, mtp) = load(true);
    let limits = super::super::Qwen4ExpContextLimits::from_plan(&c, &mtp, 50_000).unwrap();
    assert_eq!(limits.effective_window_tokens, 50_000);
    assert_eq!(limits.trained_window_tokens, 262_144);
}

/// Splash `engine_memory_plan_test` M3 Pro working set.
const M3_PRO_WORKING_SET: u64 = 28_991_029_248;

/// An int8 load builds an int8 pool: 423,936-byte blocks (K/V, their f32
/// scale planes and the index keys), the 256-page runway, the plan's 2,304
/// pages.
/// Mutation D1: `pool_block` keeps BF16 for an int8 config → red.
#[test]
fn flash_next_pool_follows_kv_format() {
    let c = int8_config();
    let (_, plan) = load_with(&c, false, STUDIO_WORKING_SET);
    let pool = plan.pool.unwrap();
    let adapter = super::super::paged::create(&c, &pool, plan.ceiling_bytes()).unwrap();
    assert_eq!(
        adapter.cache_dtype(),
        mlx_paged_attn::metal::MetalDtype::Int8
    );
    assert_eq!(adapter.bytes_per_block().unwrap(), 423_936);
    assert_eq!(adapter.block_capacity(), 256);
    assert_eq!(adapter.block_telemetry().unwrap().max_total_blocks, 2_304);
}

/// The pool block is the priced page in both formats (Splash
/// `bytesPerModelPage`): K/V, scales and the indexer's pooled keys in the
/// block's index plane, 8 bf16 rows of 128 per layer; K and V token-major.
/// Mutation X1: `page_layout` without the index plane → red (399,360).
#[test]
fn flash_next_pool_block_is_the_priced_page() {
    for (c, page) in [(flash_next_config(), 811_008), (int8_config(), 423_936)] {
        assert_eq!(flash_next_layout(&c).page_bytes(), page);
        let adapter = super::super::paged::create_with_blocks(&c, 1, 1).unwrap();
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
    use crate::models::qwen4_exp::prefix_disk::QUEUE_BYTES;
    let c = flash_next_config();
    let cell = memory::state_cell_bytes(&c);
    let page = super::flash_next_layout(&c).page_bytes();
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
    let decision = plan_store(
        "Qwen4Exp",
        &c,
        &inventory(),
        live(0),
        None,
        None,
        false,
        true,
        DraftPrice::default(),
    )
    .unwrap();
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
    let off = crate::models::qwen4_exp::Qwen4ExpLoadOptions {
        cache_disk: Some("0".to_string()),
        ..Default::default()
    };
    let bare = crate::models::qwen4_exp::Qwen4ExpLoadOptions::default();
    for env in [Some("1"), None] {
        let disk = |options| {
            crate::models::qwen4_exp::disk_plan("Qwen4Exp", options, env)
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
        memory::prefill_scratch(c, super::super::MAX_PREFILL_CHUNK, window as usize),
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
    let c = int8_config();
    let (decision, plan) = logged_load(Some(LOGGED_71G));
    let pool = plan.pool.unwrap();
    let window = pool.lane.window.maximum();
    let one = memory::state_bytes(&c, 65_536, super::super::MAX_PREFILL_CHUNK as u64, false)
        + crate::models::qwen3_5::dflash2_state::store::lineage_bytes(65_536, 2_048);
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
    memory::state_bytes(c, 65_536, super::super::MAX_PREFILL_CHUNK as u64, false)
        + crate::models::qwen3_5::dflash2_state::store::lineage_bytes(65_536, 2_048)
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

/// The released Flash Next DFlash2 config (`config.json` of
/// `incoai/Qwen3.8-Flash-Next-DFlash2`), read by the checkpoint parser.
fn flash_next_draft_config() -> DFlash2Config {
    let dir = std::env::temp_dir().join(format!("mlx-qwen4-draft-price-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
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
        })
        .to_string(),
    )
    .unwrap();
    let config = read_dflash2_config(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    config.unwrap()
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
        let decision = plan_store(
            "Qwen4Exp",
            &c,
            &inventory(),
            live_at(draft.weights),
            None,
            None,
            false,
            false,
            draft,
        )
        .unwrap();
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
    let estimate_of = |draft: DraftPrice| {
        estimate(
            "Qwen4Exp",
            &c,
            &inventory(),
            live_at(0),
            None,
            Some(65_536),
            false,
            false,
            draft,
        )
        .unwrap()
    };
    assert_eq!(estimate_of(price).window_tokens, 65_536);
    let squeezed = DraftPrice {
        weights: 24 * GIB,
        ..price
    };
    assert!(
        estimate(
            "Qwen4Exp",
            &c,
            &inventory(),
            live_at(0),
            None,
            Some(65_536),
            false,
            false,
            squeezed
        )
        .is_err(),
        "an estimate counts the draft's weights"
    );
}

/// The pin: a load with no draft plans what it planned before the draft had
/// a price, on every plan fixture the tests above record (the numbers are
/// theirs): the 36 GB input with and without the MTP head, the logged load at 71G
/// and with no bound.
#[test]
fn a_load_with_no_draft_plans_as_before() {
    let c = flash_next_config();
    let (decision, plan) = load(false);
    let states = states_reserve(&c, false, 65_536);
    assert_eq!(
        (decision.store, decision.allowance, decision.states),
        (
            StorePlan {
                whole: false,
                expert_cap_bytes: 14_459_363_158 - states,
                row_cache_bytes: 1_744_830_464,
            },
            4_468_093_952 + states,
            states
        ),
        "36 GB, no head"
    );
    let pool = plan.pool.unwrap();
    assert_eq!(
        (
            pool.lane.window.maximum(),
            pool.runway_blocks,
            pool.max_blocks
        ),
        (65_536, 96, 2_080),
        "36 GB, no head: the pool"
    );
    assert_eq!(plan.footprint.draft_weights_bytes, 0);
    let (_, mtp_plan) = load(true);
    assert_eq!(
        mtp_plan.pool.unwrap().lane.window.maximum(),
        65_536,
        "36 GB, head"
    );
    let logged = int8_config();
    let (bounded, bounded_plan) = logged_load(Some(LOGGED_71G));
    assert_eq!(
        bounded.store.expert_cap_bytes + bounded.states,
        LOGGED_71G_CAP_WITH_INT8_STAGING,
        "71G"
    );
    assert_eq!(bounded.states, STORED_STATES * logged_state(&logged), "71G");
    assert_eq!(
        bounded_plan.pool.unwrap().lane.window.maximum(),
        65_536,
        "71G"
    );
    let (whole, whole_plan) = logged_load(None);
    assert!(whole.store.whole, "no bound");
    assert_eq!(
        whole_plan.pool.unwrap().lane.window.maximum(),
        262_144,
        "no bound"
    );
    for window in [65_536u32, 262_144] {
        assert_eq!(lane_state(&c, false, DraftPrice::default())(window), 0);
    }
}

/// The released Qwen4-35B-A3B DFlash2 config (`RadixArk/Qwen4-35B-A3B-Dflash2`),
/// with `num_target_layers: null`, `is_causal: true`, `16Q/2KV/128D`.
fn qwen4_35b_draft_config() -> DFlash2Config {
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-35b-draft-price-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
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
        })
        .to_string(),
    )
    .unwrap();
    let config = read_dflash2_config(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    config.unwrap()
}

fn qwen4_35b_config() -> Config {
    let mut c = flash_next_config();
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_attention_heads = 16;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.linear_num_value_heads = 32;
    c.ple_embed_dim = 2048;
    c
}

/// A DFlash2 draft takes precedence over an inline `blk.{L}` or auxiliary MTP
/// head instead of refusing to load: `check_auto_draft_residency` compares the
/// base MTP inventory against the MTP-disabled candidate inventory without
/// double-charging MTP alongside DFlash2.
#[test]
fn the_head_and_a_draft_do_not_load_together() {
    let c = qwen4_35b_config();

    let mut store = super::super::weights::Store::open_descriptors(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/bf16"),
    )
    .unwrap();
    store.tensors.clear();
    store.inline_mtp_block = Some(40);
    for part in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        store.tensors.insert(
            format!("blk.40.{part}.weight"),
            super::super::weights::Tensor::gguf_descriptor(
                vec![256 * 512, 2048],
                crate::utils::gguf::GgufTensorType::Q4K,
            ),
        );
    }
    store.tensors.insert(
        "visual.patch_embed.weight".into(),
        super::super::weights::Tensor::safe_descriptor(vec![1024, 1024], "BF16", 2 << 20),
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
            crate::engine::memory_plan::Margin::Unguarded,
            None,
        )
        .is_ok(),
        "DFlash2 must take precedence over inline blk.40 MTP when residency fits"
    );
}

#[test]
fn auto_draft_discovery_pairs_qwen4_35b_without_cross_pairing_flash_next() {
    let root = std::env::temp_dir().join(format!("mlx-qwen4-disc-{}", uuid::Uuid::new_v4()));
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
    let c = qwen4_35b_config();
    let dir = std::env::temp_dir().join(format!("mlx-qwen4-35b-bad-tap-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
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
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.join("model.safetensors"), "x").unwrap();
    let err = DraftPrice::of_checkpoint("Qwen4Exp", &c, &dir).unwrap_err();
    assert!(
        err.reason.contains("NextAttnMix"),
        "expected NextAttnMix range error, got: {}",
        err.reason
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn metal_prefill_chunk_defaults_2048_for_35b_and_1024_for_flash_next() {
    if std::env::var_os("MLX_QWEN4_PREFILL_CHUNK").is_some() {
        return;
    }
    let flash = flash_next_config();
    let c35b = qwen4_35b_config();
    assert_eq!(
        super::super::prefill_chunk_for(&flash),
        super::super::MAX_PREFILL_CHUNK
    );
    if crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available() {
        let want_35b = super::super::prefill_chunk_for(&c35b);
        assert!(
            matches!(want_35b, 4096 | 2048 | 1024),
            "unexpected 35B chunk {want_35b}"
        );
        // Verify `Decoder::prefill_rows_at` does NOT clamp `4096` back down to `1024`
        // when `host_prefill_scratch` is `None`, and halves cleanly when set.
        let (mut decoder, _) = super::super::tests::tiny_decoder();
        decoder.config = std::sync::Arc::new(c35b.clone());
        decoder.prefill_chunk_size = 4096;
        decoder.host_prefill_scratch = None;
        assert_eq!(decoder.prefill_rows_at(0), 4096);
        assert_eq!(decoder.prefill_rows_at(32_768), 4096);
        let tiny_budget = super::super::memory::prefill_scratch(&c35b, 512, 4096);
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
    let margin = crate::engine::memory_plan::Margin::Unguarded;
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
    c.kv_format = crate::transformer::KvFormat::Bf16;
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

    if !crate::accelerator::cuda_ops_available() || crate::accelerator::host_has_metal() {
        return;
    }

    super::super::memory::with_tiled_cuda_prefill_scratch(true, || {
        super::super::with_cuda_qwen4_fast(true, || {
            super::super::memory::with_cuda_planned_prefill_chunk(Some(4096), || {
                let expected_extra = (super::super::LANES.saturating_sub(1) as u64)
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
                    crate::engine::memory_plan::Margin::Ledger,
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
                let worst_pool = super::super::memory::PoolCharge {
                    total_blocks: worst_total,
                    max_blocks,
                    physical_block_bytes: physical,
                    growth_copy_bytes: worst_total.saturating_mul(physical)
                        / full_attention_layers(&c).max(1) as u64,
                };
                let budget_after_reserved = super::super::memory::scheduled_state_budget(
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
                        margin: crate::engine::memory_plan::Margin::Ledger,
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
                        margin: crate::engine::memory_plan::Margin::Ledger,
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
                    crate::engine::memory_plan::Margin::Ledger,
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
            });
        });
    });
}

#[test]
fn auto_draft_discovery_and_soft_residency_gate_work_across_layouts() {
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

    let root = std::env::temp_dir().join(format!("mlx-qwen4-autodisc-{}", uuid::Uuid::new_v4()));
    let make_draft = |dir: &Path| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("model.safetensors"), "x").unwrap();
    };

    // 1. Configless quant subfolder `qwen3.8-flash-next-gguf/UD-Q4_K_XL/*.gguf`
    //    discovers sibling `qwen3.8-flash-next-dflash2/` beside the repo dir.
    let quant_dir = root.join("qwen3.8-flash-next-gguf").join("UD-Q4_K_XL");
    std::fs::create_dir_all(&quant_dir).unwrap();
    let shard = quant_dir.join("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf");
    std::fs::write(&shard, "gguf").unwrap();
    let sibling = root.join("Qwen3.8-Flash-Next-DFlash2");
    make_draft(&sibling);
    let found = discover_qwen4_dflash2_candidates(&shard, None);
    assert_eq!(found, vec![sibling.clone()]);

    // 2. Colocated `<repoDir>/draft/` outranks sibling `qwen3.8-flash-next-dflash2/`.
    let repo_draft = root.join("qwen3.8-flash-next-gguf").join("draft");
    make_draft(&repo_draft);
    let found = discover_qwen4_dflash2_candidates(&shard, None);
    assert_eq!(found[0], repo_draft);

    // 3. Standalone flat `.gguf` inside a bare store does NOT wander above store root.
    let flat_store = root.join("flat-store");
    std::fs::create_dir_all(&flat_store).unwrap();
    let flat_gguf = flat_store.join("direct.gguf");
    std::fs::write(&flat_gguf, "gguf").unwrap();
    assert!(
        discover_qwen4_dflash2_candidates(&flat_gguf, None).is_empty(),
        "standalone flat gguf must not wander above flat-store to find sibling in parent"
    );

    std::fs::remove_dir_all(&root).unwrap();

    // 4. Soft residency gate rejects auto-draft when `!store.whole` (36 GB Studio)
    //    and when a borderline host `direct_gate` would degrade.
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
            crate::engine::memory_plan::Margin::Unguarded,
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
        super::super::media::vision_feature_cache_budget_bytes(&c),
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
    let margin = crate::engine::memory_plan::Margin::Unguarded;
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
