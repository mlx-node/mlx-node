use mlx_core::array::DType;
use mlx_core::engine::memory_plan::*;
use mlx_core::models::qwen3_5::dflash2_decode::tests::qwen38_27b_cfg;
use mlx_core::models::qwen3_5::dflash2_decode::{
    pool_attention_bytes, pool_lane_transient, pool_verify_cycle_bytes,
};
use mlx_core::transformer::KvFormat;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Splash `dev/tests/engine/status_golden.json` `memory_plan` working set.
const GOLDEN_WORKING_SET: u64 = 25_769_803_776;
/// M3 Pro inputs: a 27 GiB working set with the 27B target and its DFlash2
/// draft resident.
const M3_PRO_WORKING_SET: u64 = 27 * GIB;
const M3_PRO_ACTIVE: u64 = 17_357 * MIB;
const STAGING: u64 = 64 * MIB;
/// Qwen3.8-27B GDN cell (`Qwen3_5Config::recurrent_state_bytes`).
const QWEN38_CELL: u64 = 153_944_064;
/// The 27B draft's lane buffers: the KV ring, 5 layers x 2 x 8 heads x 128 x
/// 2 B x 2,056 rows (2,048 slots and a 7-token block's 8 rows), and the 4-bit
/// context window, 2,048 slots x (5,120 / 2 + 80 x 4) B.
const QWEN38_DRAFT_LANE: u64 = 5 * 2 * 8 * 128 * 2 * 2_056 + 2_048 * (2_560 + 320);
/// The 27B draft taps 5 target layers (`target_layer_ids`).
const QWEN38_DRAFT_TAPS: usize = 5;
/// Splash `family_values_golden.txt` 27B `lane`.
const SPLASH_QWEN38_LANE: u64 = 356_122_624;
/// `qwen35_runway_blocks` on the 27B: 2,048 tokens of 16-token blocks and
/// one GDN cell in 1 MiB blocks.
const QWEN38_RUNWAY_BLOCKS: u32 = 128 + 147;

fn footprint(working_set: u64, active: u64, max_memory: Option<u64>) -> MemoryFootprint {
    MemoryFootprint {
        working_set_bytes: working_set,
        max_memory_bytes: max_memory,
        active_bytes: active,
        other_pool_bytes: 0,
        staging_bytes: STAGING,
        state_staging_bytes: 0,
        draft_weights_bytes: 0,
        held_back_bytes: 0,
        margin: Margin::Unguarded,
    }
}

fn bf16_layout() -> KvLayout {
    KvLayout::of(16, 4, 256, DType::BFloat16, KvFormat::Bf16)
}

fn int8_layout() -> KvLayout {
    KvLayout::of(16, 4, 256, DType::BFloat16, KvFormat::Int8)
}

/// The 27B plan: the draftless bf16 pool lane.
fn qwen38_plan(
    footprint: MemoryFootprint,
    explicit_mib: Option<u32>,
) -> Result<MemoryPlan, PlanError> {
    qwen38_plan_with(footprint, explicit_mib, &|_| 0)
}

/// [`qwen38_plan`] with the lane state `state` beside the cell.
fn qwen38_plan_with(
    footprint: MemoryFootprint,
    explicit_mib: Option<u32>,
    state: &dyn Fn(u32) -> u64,
) -> Result<MemoryPlan, PlanError> {
    let cfg = qwen38_27b_cfg();
    assert_eq!(cfg.recurrent_state_bytes(), QWEN38_CELL);
    let pool_transient = |window| pool_lane_transient(&cfg, None, window, 1);
    let pool = PoolInput {
        shape: LaneShape {
            trained: 262_144,
            lane_bytes: QWEN38_CELL,
            layout: bf16_layout(),
            scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
            transient: &pool_transient,
        },
        bytes_per_block: MIB,
        layers: 16,
        runway_blocks: QWEN38_RUNWAY_BLOCKS,
        explicit_mib,
        lane_in_pool: true,
        state,
    };
    MemoryPlan::evaluate(footprint, Some(pool))
}

fn m3_pro_plan() -> MemoryPlan {
    qwen38_plan(footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, None), None).expect("plan")
}

/// Only a plan the memory governor guards keeps Splash's `max(1 GiB, 2%)`
/// (2% of the golden working set is below 1 GiB); an unguarded one keeps
/// 85% of the working set less 1 GiB, and so does the automatic budget.
/// Mutation M1: swap the two margins in `working_set_margin_bytes` → red
/// (Unguarded hard 24,696,061,952).
#[test]
fn ledger_margin_only_for_the_qwen35_plan() {
    assert_eq!(
        working_set_margin_bytes(GOLDEN_WORKING_SET, Margin::Ledger),
        1_073_741_824
    );
    assert_eq!(
        hard_budget_bytes(GOLDEN_WORKING_SET, None, Margin::Ledger),
        24_696_061_952
    );
    assert_eq!(
        hard_budget_bytes(GOLDEN_WORKING_SET, None, Margin::Unguarded),
        20_830_591_385
    );
}

/// The unguarded margin keeps 85% of the working set less 1 GiB (integer
/// split as Splash's).
#[test]
fn hard_budget_on_the_splash_golden_working_set() {
    assert_eq!(
        working_set_margin_bytes(GOLDEN_WORKING_SET, Margin::Unguarded),
        4_939_212_391
    );
    assert_eq!(
        hard_budget_bytes(GOLDEN_WORKING_SET, None, Margin::Unguarded),
        20_830_591_385
    );
}

/// Mutations: take the flag unconditionally in `hard_budget_bytes` → red
/// (64 GiB); `MemoryBound::of` on `max < hard` instead of `max == hard` →
/// red (a flag equal to the automatic budget reads as this Mac's memory).
#[test]
fn max_memory_only_lowers_the_budget() {
    let automatic = hard_budget_bytes(M3_PRO_WORKING_SET, None, Margin::Unguarded);
    assert_eq!(automatic, 23_568_633_036);
    let lowered = hard_budget_bytes(M3_PRO_WORKING_SET, Some(16 * GIB), Margin::Unguarded);
    assert_eq!(lowered, 16 * GIB);
    assert_eq!(
        MemoryBound::of(Some(16 * GIB), lowered),
        MemoryBound::MaxMemory
    );
    let ignored = hard_budget_bytes(M3_PRO_WORKING_SET, Some(64 * GIB), Margin::Unguarded);
    assert_eq!(ignored, automatic);
    assert_eq!(
        MemoryBound::of(Some(64 * GIB), ignored),
        MemoryBound::DeviceMemory
    );
    let equal = hard_budget_bytes(M3_PRO_WORKING_SET, Some(automatic), Margin::Unguarded);
    assert_eq!(equal, automatic);
    assert_eq!(
        MemoryBound::of(Some(automatic), equal),
        MemoryBound::MaxMemory
    );
    assert_eq!(MemoryBound::of(None, automatic), MemoryBound::DeviceMemory);
}

/// Splash's extent for the 27B int8 target KV: the int8 scales need
/// 128-page alignment, and one aligned unit (130 MiB) is both the smallest
/// and the largest extent; the bf16 layout's extents run 32..96 pages.
/// Mutation: align on the data region alone in `extent_alignment_pages` →
/// red (alignment 2 pages).
#[test]
fn splash_extent_pages_on_qwen38_27b() {
    let layout = int8_layout();
    assert_eq!(layout.page_bytes(), 1_064_960);
    assert_eq!(layout.row_bytes(), 33_280);
    assert_eq!(layout.extent_alignment_pages(), 128);
    for pages in [128, 4_368, 100_000] {
        assert_eq!(layout.extent_pages_for(pages), 128, "{pages} pages");
    }
    assert_eq!(layout.extent_pages_for(127), 0);
    assert_eq!(layout.runway_pages(), 128);
    let bf16 = bf16_layout();
    assert_eq!(bf16.page_bytes(), 2 * MIB);
    assert_eq!(bf16.minimum_extent_pages(), 32);
    assert_eq!(bf16.runway_pages(), 64);
}

/// Splash's golden plan through the lane math: its footprint (4 GiB of
/// weights, the two arenas 734,396,416 + 160,669,696 standing in as a
/// constant transient, lane 350,224,384) at Splash's hard budget gives its
/// fixed bytes, dynamic budget, extent, capacity, resident window and
/// minimum dynamic bytes. Mutations: drop `RUNTIME_OVERHEAD_RESERVE_BYTES`
/// from the fixed bytes → red (5,458,468,864); every page instead of whole
/// extents in `capacity_of` → red (17,231).
#[test]
fn lane_math_reproduces_the_splash_golden_plan() {
    let arenas = 734_396_416 + 160_669_696;
    let transient = |_| arenas;
    let shape = LaneShape {
        trained: 262_144,
        lane_bytes: 350_224_384,
        layout: int8_layout(),
        scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
        transient: &transient,
    };
    let splash_hard = 24_696_061_952;
    let mut golden = footprint(32 * GIB, 4 * GIB, Some(splash_hard));
    golden.staging_bytes = 0;
    let plan = MemoryPlan::evaluate(golden, None).expect("plan");
    assert_eq!(plan.hard_budget_bytes, splash_hard);
    assert_eq!(plan.bound, MemoryBound::MaxMemory);
    let (lane, _) = plan_lane_extents(plan.dynamic_budget_bytes, &shape);
    assert_eq!(plan.fixed_bytes + lane.transient_bytes, 5_995_339_776);
    assert_eq!(
        plan.dynamic_budget_bytes - lane.transient_bytes,
        18_700_722_176
    );
    assert_eq!(lane.extent_pages, 128);
    assert_eq!(lane.capacity_pages, 17_152);
    assert_eq!(lane.capacity_pages * KV_PAGE_TOKENS, 548_864);
    assert_eq!(lane.window.maximum(), 262_144);
    assert_eq!(lane.window.bound(), "model");
    assert_eq!(lane.minimum_bytes - lane.transient_bytes, 486_539_264);
}

/// mlx-node's 27B lane (the pool lane's cell and the DFlash2 state, Splash
/// `CompositeStateLayout::laneBytes`) against Splash's: no 16 KiB alignment
/// of the conv state (−2 x 196,608), a ring of 2,056 rows instead of 2,048
/// slots (+163,840). Mutation: drop the cell from `dflash2_lane_state_bytes`
/// → red (201,949,184).
#[test]
fn qwen38_27b_lane_bytes_against_splash() {
    let lane = QWEN38_CELL + dflash2_lane_state_bytes(QWEN38_CELL, QWEN38_DRAFT_LANE);
    assert_eq!(lane, 355_893_248);
    assert_eq!(SPLASH_QWEN38_LANE - lane, 229_376);
}

/// The M3 Pro plan. hard 23,568,633,036, fixed 17,357 MiB with 64 MiB of
/// staging and the 768 MiB reserves, dynamic 4,496,084,172. Pool lane: the
/// lane state lives outside the pool, the pool keeps 1/17 for its last grow
/// and pays the last prefill chunk's scratch with the in-place attention's
/// workspace bound, query staging, output and K / V rows (386,269,184, no
/// window term), so 3,550 blocks and an AR window of 54,425. Mutations: no
/// grow copy in `LaneKv::Pool` → red (3,772 blocks); drop the attention
/// term from `pool_lane_transient` → red (3,648 blocks); scratch rows 0 in
/// `plan_lane` → red (window 54,432).
#[test]
fn m3_pro_plan_prices_every_term() {
    let plan = m3_pro_plan();
    assert_eq!(plan.hard_budget_bytes, 23_568_633_036);
    assert_eq!(plan.bound, MemoryBound::DeviceMemory);
    assert_eq!(plan.fixed_bytes, M3_PRO_ACTIVE + STAGING + 768 * MIB);
    assert_eq!(plan.dynamic_budget_bytes, 4_496_084_172);
    let pool = plan.pool.expect("pool");
    assert_eq!(pool.max_blocks, 3_550);
    assert_eq!(pool.max_mib(), 3_550);
    assert_eq!(pool.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(pool.lane.transient_bytes, 386_269_184);
    assert_eq!(pool.lane.window.maximum(), 54_425);
    assert_eq!(pool.lane.window.bound(), "memory");
}

/// One request at the pool window fits the dynamic budget with the lane's
/// GDN cell outside the pool (Splash `availableForOneRequestKv = dynamic -
/// laneStateBytes`): the pool at its maximum, its last grow's copy, the cell
/// and the transient at the window. At the lane minimum: 229 blocks, window
/// 1,305, transient 264,622,080; on the M3 Pro: 3,550 / 54,425 /
/// 386,269,184. Mutation: leave `lane_bytes` out of the `LaneKv::Pool`
/// budget → red (153,886,720 over dynamic at the minimum).
#[test]
fn pool_lane_peak_fits_dynamic() {
    let minimum = qwen38_plan(
        footprint(M3_PRO_WORKING_SET, active_for_dynamic(674_430_976), None),
        None,
    )
    .expect("at the lane minimum");
    for (plan, blocks, window, transient) in [
        (minimum, 229, 1_305, 264_622_080),
        (m3_pro_plan(), 3_550, 54_425, 386_269_184),
    ] {
        let pool = plan.pool.expect("pool");
        let pool_bytes = u64::from(pool.max_blocks) * MIB;
        let peak = pool_bytes + pool_bytes.div_ceil(16) + QWEN38_CELL + pool.lane.transient_bytes;
        assert!(
            peak <= plan.dynamic_budget_bytes,
            "peak {peak} over dynamic {}",
            plan.dynamic_budget_bytes
        );
        assert_eq!(pool.max_blocks, blocks);
        assert_eq!(pool.lane.window.maximum(), window);
        assert_eq!(pool.lane.transient_bytes, transient);
    }
}

/// The 27B MTP lane's state at `window` (one MTP layer).
fn qwen38_mtp_state(window: u32) -> u64 {
    let mut cfg = qwen38_27b_cfg();
    cfg.n_mtp_layers = 1;
    mlx_core::models::qwen3_5::scheduled_mtp::ScheduledMtpState::held_bytes(&cfg, window)
}

/// The M3 Pro MTP plan: the state at the window lives beside the pool, so
/// only the cell is taken from the pool's KV: 2,166 blocks hold the 32,249
/// window, and the same pool less the state as well holds 8,729. Mutation
/// TWICE: `LaneKv::Pool` also takes the state from the pool's KV → red
/// (window 13,305).
#[test]
fn mtp_state_is_not_charged_twice() {
    let plan = qwen38_plan_with(
        footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, None),
        None,
        &qwen38_mtp_state,
    )
    .expect("plan");
    let pool = plan.pool.expect("pool");
    let window = pool.lane.window.maximum();
    let pool_bytes = u64::from(pool.max_blocks) * MIB;
    let layout = bf16_layout();
    let scratch = SPECULATIVE_SCRATCH_TOKENS;
    let once = resident_tokens(&layout, pool_bytes - QWEN38_CELL, scratch);
    let twice = resident_tokens(
        &layout,
        pool_bytes - QWEN38_CELL - qwen38_mtp_state(window),
        scratch,
    );
    assert_eq!((window, pool.max_blocks), (32_249, 2_166));
    assert_eq!((once, twice), (32_249, 8_729));
    assert!(twice < u64::from(window), "{twice} >= {window}");
}

/// The M3 Pro MTP plan pays the state at the window once: the pool at its
/// maximum, its last grow's copy, the cell, the state (1,542,488,064 at the
/// 32,249 window) and the transient fit the dynamic budget. Mutation ZERO:
/// `LaneKv::Pool` leaves the state out of the budget → red (peak
/// 6,219,464,704 over 4,496,084,172).
#[test]
fn mtp_state_is_charged_beside_the_pool() {
    let plan = qwen38_plan_with(
        footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, None),
        None,
        &qwen38_mtp_state,
    )
    .expect("plan");
    let pool = plan.pool.expect("pool");
    let window = pool.lane.window.maximum();
    let state = qwen38_mtp_state(window);
    let pool_bytes = u64::from(pool.max_blocks) * MIB;
    let peak =
        pool_bytes + pool_bytes.div_ceil(16) + QWEN38_CELL + state + pool.lane.transient_bytes;
    assert!(
        peak <= plan.dynamic_budget_bytes,
        "peak {peak} over dynamic {}",
        plan.dynamic_budget_bytes
    );
    assert_eq!(state, 1_542_488_064);
    assert_eq!(pool.lane.lane_bytes, QWEN38_CELL + state);
}

/// A planned pool under the config floor still validates (Splash has no
/// pool floor): the 27B pool at the lane minimum is 229 MiB and carries
/// 256; the M3 Pro pool carries its own 3,550. Mutation: `config_mib`
/// returns `max_mib()` → red (229 vs 256).
#[test]
fn pool_below_the_config_floor_validates() {
    let minimum = qwen38_plan(
        footprint(M3_PRO_WORKING_SET, active_for_dynamic(674_430_976), None),
        None,
    )
    .expect("at the lane minimum");
    let cfg = qwen38_27b_cfg();
    for (plan, max_mib, config_mib) in [(minimum, 229, 256), (m3_pro_plan(), 3_550, 3_550)] {
        let pool = plan.pool.expect("pool");
        assert_eq!(pool.max_mib(), max_mib);
        assert_eq!(pool.config_mib(), config_mib);
        mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: pool.config_mib(),
            head_size: cfg.head_dim as u32,
            num_kv_heads: cfg.num_kv_heads as u32,
            num_layers: cfg.full_attention_layer_count() as u32,
            max_seq_len: Some(cfg.max_position_embeddings as u32),
            max_batch_size: Some(32),
        }
        .validate()
        .expect("the planned pool's config validates");
    }
}

/// With a draft the pool lane's transient is the larger of the tapped
/// prefill chunk and the 8-row pool verify cycle with the free pool MLX
/// keeps of it (twice the cycle, `decode_cache_limit`). On the 27B pool at
/// 94,201 keys the chunk wins: scratch 276,824,064, the prefill attention
/// 109,445,120, taps 104,857,600; the cycle is core 43,188,224 and the
/// verify attention 25,886,720. At 512 keys the cycle (the same 69,074,944,
/// no window term) wins: x 3, plus the 25,362,432 the adapter's prefill
/// workspace (50,724,864) holds past the verify bound and the 14,266,368 of
/// the pending GDN tape (48 layers x 297,216). Mutation: drop the
/// `decode_cache_limit` term from `pool_lane_transient` → red (160,825,344
/// at 512: the chunk wins).
#[test]
fn transient_charges_the_decode_free_pool() {
    let cfg = qwen38_27b_cfg();
    let cycle = |window| pool_verify_cycle_bytes(&cfg, window);
    let lane = |window| pool_lane_transient(&cfg, Some(QWEN38_DRAFT_TAPS), window, 1);
    assert_eq!(cycle(94_201), 43_188_224 + 25_886_720);
    assert_eq!(lane(94_201), 276_824_064 + 109_445_120 + 104_857_600);
    assert_eq!(cycle(512), 43_188_224 + 25_886_720);
    assert_eq!(lane(512), 3 * 69_074_944 + 25_362_432 + 14_266_368);
}

/// The 35B-A3B dense view (hidden 2,048, no dense MLP, 16 heads of 256)
/// with a 5-tap draft: its verify term wins at every window. The cycle is
/// core 27,787,264 and verify attention 17,252,352; `decode_cache_limit`
/// keeps its 128 MiB floor; the adapter's prefill workspace (33,816,576)
/// stays live through the verify, 16,908,288 past the verify bound; the
/// pending GDN tape is 30 layers x 8 x (14,336 x 2 + 32 x 6) = 6,927,360.
/// Mutation V1: the verify charges only the verify bound → red
/// (186,184,704).
#[test]
fn verify_transient_charges_the_held_prefill_workspace() {
    let cfg = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        hidden_size: 2048,
        num_layers: 40,
        num_heads: 16,
        num_kv_heads: 2,
        intermediate_size: 0,
        linear_num_value_heads: 32,
        ..qwen38_27b_cfg()
    };
    assert_eq!(pool_verify_cycle_bytes(&cfg, 512), 27_787_264 + 17_252_352);
    for window in [512, 2_048, 262_144] {
        assert_eq!(
            pool_lane_transient(&cfg, Some(QWEN38_DRAFT_TAPS), window, 1),
            27_787_264 + 17_252_352 + 134_217_728 + 16_908_288 + 6_927_360,
            "window {window}"
        );
    }
}

/// One 2,048-row chunk: scratch 276,824,064 and the in-place attention
/// (109,445,120); the draft taps 5 layers of 5,120 bf16 hidden rows
/// (104,857,600), and at 4,000 rows still one chunk of them. Mutations:
/// drop the taps in `pool_lane_transient` → red (2,048 rows); taps of the
/// whole window instead of one chunk → red (204,800,000 at 4,000 rows).
#[test]
fn chunk_transient_counts_one_chunk_of_taps() {
    let cfg = qwen38_27b_cfg();
    let lane = |taps: Option<usize>, window| pool_lane_transient(&cfg, taps, window, 1);
    assert_eq!(lane(None, 2_048), 276_824_064 + 109_445_120);
    assert_eq!(
        lane(Some(QWEN38_DRAFT_TAPS), 2_048),
        276_824_064 + 109_445_120 + 104_857_600
    );
    assert_eq!(
        lane(Some(QWEN38_DRAFT_TAPS), 4_000) - lane(None, 4_000),
        104_857_600
    );
}

/// The pool attention term is Splash's workspace bound with the query
/// staging, the output and the chunk's K / V rows (Splash `ChunkKeys`,
/// `ChunkValues`), for either page format and any window: 109,445,120 for a
/// 2,048-row 27B chunk, 25,886,720 for its 8-row verify, and the tapped
/// prefill chunk past 2,048 rows does not grow with the window. Mutations:
/// X1, the query staging and output dropped → red; K1, the K / V rows
/// dropped → red.
#[test]
fn pool_attention_term_is_the_splash_workspace() {
    use mlx_paged_attn::prefill_plan::Pass;
    let cfg = qwen38_27b_cfg();
    assert_eq!(
        pool_attention_bytes(&cfg, 2_048, Pass::Prefill),
        109_445_120
    );
    assert_eq!(pool_attention_bytes(&cfg, 8, Pass::Verify), 25_886_720);
    let chunk = pool_lane_transient(&cfg, Some(QWEN38_DRAFT_TAPS), 2_048, 1);
    for window in [4_096, 94_201, 262_144] {
        assert_eq!(
            pool_lane_transient(&cfg, Some(QWEN38_DRAFT_TAPS), window, 1),
            chunk,
            "window {window}"
        );
    }
}

/// An explicit pool size is checked in blocks against the plan's, printed
/// as whole MiB of them, and resets the pool window to what it holds.
/// Mutations: skip the `PoolAbovePlan` check → red (`Ok`); keep the plan's
/// lane under an explicit ceiling → red (extent 51 instead of 50).
#[test]
fn explicit_pool_above_the_plan_is_refused() {
    let m3 = footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, None);
    let err = qwen38_plan(m3, Some(16_384)).expect_err("above the plan");
    assert_eq!(
        err,
        PlanError::PoolAbovePlan {
            requested_mib: 16_384,
            plan_mib: 3_550,
            bound: MemoryBound::DeviceMemory,
        }
    );
    let message = err.message("Qwen3.5");
    assert!(message.contains("this Mac's memory"), "{message}");
    assert!(message.contains("at most 3550"), "{message}");

    let lowered = footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, Some(20 * GIB));
    let err = qwen38_plan(lowered, Some(16_384)).expect_err("above the plan");
    assert!(err.message("Qwen3.5").contains("--max-memory"), "{err:?}");

    let ignored = footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, Some(22 * GIB));
    let err = qwen38_plan(ignored, Some(16_384)).expect_err("above the plan");
    assert!(
        err.message("Qwen3.5").contains("this Mac's memory"),
        "{err:?}"
    );
    let plan = qwen38_plan(ignored, None).expect("plan");
    assert!(
        plan.max_memory_ignored()
            .is_some_and(|line| line.contains("22.0 GiB") && line.contains("can only lower")),
        "{:?}",
        plan.max_memory_ignored()
    );

    let at_plan = qwen38_plan(m3, Some(3_550)).expect("at the plan");
    assert_eq!(at_plan.pool.expect("pool").max_blocks, 3_550);

    let plan = qwen38_plan(m3, Some(2_048)).expect("below the plan");
    let pool = plan.pool.expect("pool");
    assert_eq!(pool.max_blocks, 2_048);
    assert_eq!(pool.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(pool.lane.extent_pages, 50);
    assert_eq!(pool.lane.window.maximum(), 30_393);

    assert_eq!(
        qwen38_plan(m3, Some(100)).expect_err("below one lane"),
        PlanError::PoolBelowLane {
            requested_mib: 100,
            minimum_mib: 275,
        }
    );
}

/// Active bytes that leave a dynamic budget of `dynamic` on the M3 Pro.
fn active_for_dynamic(dynamic: u64) -> u64 {
    hard_budget_bytes(M3_PRO_WORKING_SET, None, Margin::Unguarded) - STAGING - 768 * MIB - dynamic
}

/// A draftless load's pool lane needs one cell, Splash's bf16 runway of 64
/// pages (134,217,728) and a 2,048-token turn's transient (386,269,184).
/// Mutation: skip the pool lane's minimum in `evaluate` → red (`Ok` one
/// byte under).
#[test]
fn draftless_plan_checks_the_pool_lane() {
    let pool = qwen38_plan(footprint(M3_PRO_WORKING_SET, M3_PRO_ACTIVE, None), None)
        .expect("plan")
        .pool
        .expect("pool");
    let minimum = pool.lane.minimum_bytes;
    assert_eq!(minimum, QWEN38_CELL + 134_217_728 + 386_269_184);
    let under = footprint(M3_PRO_WORKING_SET, active_for_dynamic(minimum - 1), None);
    assert!(
        matches!(
            qwen38_plan(under, None),
            Err(PlanError::KvPoolDoesNotFit { .. })
        ),
        "one byte under"
    );
    let at = footprint(M3_PRO_WORKING_SET, active_for_dynamic(minimum), None);
    assert!(qwen38_plan(at, None).is_ok());
}

/// Mutations: skip the pool rule in `audit` → red (`Ok` at 3,674 blocks);
/// skip the hard-budget rule → red (`Ok` one byte over).
#[test]
fn audit_refuses_a_footprint_over_hard() {
    let plan = m3_pro_plan();
    let measured = MeasuredMemory {
        active_bytes: M3_PRO_ACTIVE,
        pool_bytes: 275 * MIB,
        other_pool_bytes: 0,
    };
    assert_eq!(audit(&plan, measured), Ok(()));
    let over_pool = MeasuredMemory {
        pool_bytes: 3_674 * MIB,
        ..measured
    };
    let err = audit(&plan, over_pool).expect_err("pool over its plan");
    assert!(err.starts_with("KV actual bytes"), "{err}");
    let at_hard = 23_568_633_036 - 275 * MIB - STAGING - 768 * MIB;
    let fits = MeasuredMemory {
        active_bytes: at_hard,
        ..measured
    };
    assert_eq!(audit(&plan, fits), Ok(()));
    let over = MeasuredMemory {
        active_bytes: at_hard + 1,
        ..measured
    };
    let err = audit(&plan, over).expect_err("over hard");
    assert!(err.contains("exceeds hard budget"), "{err}");
}

/// On a 96 GiB working set the window reaches the trained 262,144 and the
/// bound is the model.
#[test]
fn m5_max_plan_is_bound_by_the_model() {
    let plan = qwen38_plan(footprint(96 * GIB, M3_PRO_ACTIVE, None), None).expect("plan");
    let pool = plan.pool.expect("pool");
    assert_eq!(pool.lane.window.maximum(), 262_144);
    assert_eq!(pool.max_blocks, 60_075);
    assert_eq!(pool.lane.window.bound(), "model");
}

#[test]
fn working_set_within_the_margin_is_refused() {
    let tiny = footprint(GIB, 0, None);
    assert_eq!(
        qwen38_plan(tiny, None),
        Err(PlanError::WorkingSetTooSmall {
            working_set: GIB,
            margin: GIB,
        })
    );
}

/// The breakdown names every term with its bytes, as Splash
/// `EngineMemoryBreakdown::describe` does. Mutation: drop the pool lane
/// line from `describe` → red.
#[test]
fn describe_lists_every_term() {
    let text = m3_pro_plan().describe();
    for line in [
        "hard budget: 23568633036 bytes (22476.80 MiB) (this Mac's memory)",
        "fixed runtime: 19072548864 bytes",
        "elastic state/KV budget: 4496084172 bytes",
        "KV pool: 3550 blocks of 1048576 bytes (1.00 MiB) at most, 275 at the start",
        "pool lane: context 54425 tokens (memory; window 262144, resident 54425)",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
}

/// Splash `engine_memory_plan_test` `kStudio` (M5 Max 36 GB) working set.
const STUDIO_WORKING_SET: u64 = 30_150_672_384;
/// Splash `kFlashNext`: the images that load and the routed experts.
const FLASH_NEXT_LOADED: u64 = 3_076_735_760;
const FLASH_NEXT_EXPERTS: u64 = 33_976_681_712;
/// The top 10 of 512 experts of all 48 routed layers and one layer more.
const FLASH_NEXT_EXPERT_MINIMUM: u64 = 10 * (FLASH_NEXT_EXPERTS + FLASH_NEXT_EXPERTS / 48) / 512;
/// One Flash Next page: the K/V of 12 layers and their block index.
const FLASH_NEXT_PAGE: u64 = 811_008;
/// The row cache's read staging (`MAX_READ_BYTES * 6`).
const ROW_READ_STAGING: u64 = 6 * 64 * MIB;
/// PLE: 16 ids a token (8 heads of each of 2 n-gram orders), rows of 160
/// bf16; token rows of 2,560 bf16 in a 248,320-token vocabulary.
const PLE_IDS_PER_TOKEN: u64 = 16;
const PLE_ROW_BYTES: u64 = 320;
const PLE_ROWS: u64 = 20_000_000;
const TOKEN_ROWS: u64 = 248_320;
const TOKEN_ROW_BYTES: u64 = 5_120;
const FLASH_NEXT_TRAINED: u32 = 262_144;

fn flash_next_layout() -> KvLayout {
    KvLayout::of(12, 2, 256, DType::BFloat16, KvFormat::Bf16).with_index(128)
}

/// The Flash Next pool lane: the cell, 1,024-row prefill chunks priced at
/// the window, 12 layers of priced pages from the 96-page runway.
fn flash_next_pool<'a>(
    transient: &'a dyn Fn(u32) -> u64,
    lane_bytes: u64,
    lane_in_pool: bool,
    state: &'a dyn Fn(u32) -> u64,
) -> PoolInput<'a> {
    let layout = flash_next_layout();
    PoolInput {
        shape: LaneShape {
            trained: FLASH_NEXT_TRAINED,
            lane_bytes,
            layout,
            scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
            transient,
        },
        bytes_per_block: layout.page_bytes(),
        layers: 12,
        runway_blocks: layout.runway_pages() as u32,
        explicit_mib: None,
        lane_in_pool,
        state,
    }
}

fn flash_next_rows() -> StreamedPart {
    StreamedPart {
        all: table_share_bytes(PLE_IDS_PER_TOKEN, PLE_ROWS, PLE_ROW_BYTES)
            + table_share_bytes(1, TOKEN_ROWS, TOKEN_ROW_BYTES)
            + ROW_READ_STAGING,
        minimum: ROW_READ_STAGING,
    }
}

/// What a Flash Next load plans: the store before any read, then the engine
/// plan with the store at its cap, and its one window (with MTP weights the
/// lane holds the draft state).
struct FlashNextLoad {
    allowance: u64,
    minimum_dynamic: u64,
    store: Result<StorePlan, PlanError>,
    plan: Option<MemoryPlan>,
    ar_window: u32,
}

fn flash_next_load(
    working_set: u64,
    max_memory: Option<u64>,
    mtp: bool,
    lane_in_pool: bool,
) -> FlashNextLoad {
    use mlx_core::models::qwen4_exp::{
        draft_state_bytes, flash_next_config, prefill_scratch, row_state_bytes,
    };
    let c = flash_next_config();
    let transient = |window: u32| prefill_scratch(&c, 1024, window as usize);
    let draft = |window: u32| {
        if mtp {
            draft_state_bytes(&c, u64::from(window))
        } else {
            0
        }
    };
    let pool = flash_next_pool(&transient, row_state_bytes(&c), lane_in_pool, &draft);
    let ar = |dynamic: u64| pool.plan_at(dynamic).lane.window.maximum();
    let tokens = pool.shape.trained.min(RESIDENT_ALLOWANCE_TOKENS);
    let allowance = allowance_dynamic_bytes(&[&ar], tokens);
    let minimum_dynamic = pool.plan_at(0).lane.minimum_bytes;
    let hard = hard_budget_bytes(working_set, max_memory, Margin::Unguarded);
    let store = plan_streamed_store(&StreamedInputs {
        hard,
        bound: MemoryBound::of(max_memory, hard),
        fixed: FLASH_NEXT_LOADED,
        allowance,
        minimum_dynamic,
        experts: StreamedPart {
            all: FLASH_NEXT_EXPERTS,
            minimum: FLASH_NEXT_EXPERT_MINIMUM,
        },
        rows: flash_next_rows(),
    });
    let plan = store.as_ref().ok().and_then(|store| {
        let footprint = MemoryFootprint {
            working_set_bytes: working_set,
            max_memory_bytes: max_memory,
            active_bytes: FLASH_NEXT_LOADED,
            other_pool_bytes: 0,
            staging_bytes: 0,
            state_staging_bytes: 0,
            draft_weights_bytes: 0,
            held_back_bytes: store.expert_cap_bytes + store.row_cache_bytes,
            margin: Margin::Unguarded,
        };
        MemoryPlan::evaluate(footprint, Some(pool)).ok()
    });
    let ar_window = plan
        .as_ref()
        .and_then(|plan| plan.pool)
        .map_or(0, |pool| pool.lane.window.maximum());
    FlashNextLoad {
        allowance,
        minimum_dynamic,
        store,
        plan,
        ar_window,
    }
}

fn ar_load(working_set: u64, max_memory: Option<u64>) -> FlashNextLoad {
    flash_next_load(working_set, max_memory, false, false)
}

/// The 36 GB input: hard 24,554,329,702; the floors leave the allowance of
/// a 65,536-token window (4,468,093,952), the row share (1,744,830,464) and
/// a streamed store of 14,459,363,158; the engine plan with the store at
/// its cap gives that window in 2,080 pages, from a 96-page runway.
/// Mutation: trained window `.min(32_768)` in the lane → red (allowance
/// 3,031,544,832).
#[test]
fn flash_next_window_for_a_fixed_plan_input() {
    let load = ar_load(STUDIO_WORKING_SET, None);
    assert_eq!(
        hard_budget_bytes(STUDIO_WORKING_SET, None, Margin::Unguarded),
        24_554_329_702
    );
    assert_eq!(load.allowance, 4_468_093_952);
    let store = load.store.expect("store plan");
    assert_eq!(
        store,
        StorePlan {
            whole: false,
            expert_cap_bytes: 14_459_363_158,
            row_cache_bytes: 1_744_830_464,
        }
    );
    let plan = load.plan.expect("engine plan");
    assert_eq!(plan.dynamic_budget_bytes, 4_468_093_952);
    let pool = plan.pool.expect("pool");
    assert_eq!(pool.lane.window.maximum(), 65_536);
    assert_eq!(pool.lane.window.bound(), "memory");
    assert_eq!(pool.max_blocks, 2_080);
    assert_eq!(pool.runway_blocks, 96);
    assert_eq!(pool.bytes_per_block, FLASH_NEXT_PAGE);
}

/// The 64K allowance holds on Splash's 36 GB Mac and on the M3 Pro inputs
/// (store 13,473,666,492). Mutation: the lane minimum instead of the
/// allowance in `plan_streamed_store` → red (store 17,081,392,982, window
/// 0).
#[test]
fn flash_next_36gb_plan_keeps_64k() {
    for (working_set, cap) in [
        (STUDIO_WORKING_SET, 14_459_363_158),
        (M3_PRO_WORKING_SET, 13_473_666_492),
    ] {
        let load = ar_load(working_set, None);
        assert_eq!(
            load.store.expect("store plan").expert_cap_bytes,
            cap,
            "{working_set}"
        );
        assert!(
            load.ar_window >= 65_536,
            "{working_set}: {}",
            load.ar_window
        );
    }
}

/// The streamed experts take all the allowance leaves: one page less of
/// dynamic budget and the window drops below 64K (65,529). Mutation: the
/// allowance plus one 160-page extent in `plan_streamed_store` → red
/// (68,259 a page under).
#[test]
fn streamed_experts_take_all_the_allowance_leaves() {
    use mlx_core::models::qwen4_exp::{flash_next_config, prefill_scratch, row_state_bytes};
    let load = ar_load(STUDIO_WORKING_SET, None);
    let dynamic = load.plan.expect("engine plan").dynamic_budget_bytes;
    let c = flash_next_config();
    let transient = |window: u32| prefill_scratch(&c, 1024, window as usize);
    let pool = flash_next_pool(&transient, row_state_bytes(&c), false, &|_| 0);
    assert!(pool.plan_at(dynamic).lane.window.maximum() >= 65_536);
    assert_eq!(
        pool.plan_at(dynamic - FLASH_NEXT_PAGE)
            .lane
            .window
            .maximum(),
        65_529
    );
}

/// The experts load whole at hard 44,071,648,256 (the loaded bytes, the
/// reserves, every expert, the row share and the allowance), and the
/// window never shrinks as `--max-memory` grows from 12 GiB to the 128 GiB
/// working set's hard budget in 16 MiB steps. Mutation: no allowance in
/// the whole-experts test of `plan_streamed_store` → red (whole at
/// 39,611,006,976, with no room left for the window).
#[test]
fn flash_next_window_never_shrinks_as_the_budget_grows() {
    const THRESHOLD: u64 = 44_071_648_256;
    let at = ar_load(128 * GIB, Some(THRESHOLD));
    assert!(at.store.expect("store plan").whole);
    assert_eq!(at.ar_window, 65_536);
    let hard = hard_budget_bytes(128 * GIB, None, Margin::Unguarded);
    let (mut previous, mut max_memory) = (0u32, 12 * GIB);
    while max_memory <= hard {
        let load = ar_load(128 * GIB, Some(max_memory));
        let whole = load.store.expect("store plan").whole;
        assert_eq!(whole, max_memory >= THRESHOLD, "{max_memory}");
        assert!(
            load.ar_window >= previous,
            "window {} under {previous} at {max_memory}",
            load.ar_window
        );
        previous = load.ar_window;
        max_memory += 16 * MIB;
    }
    assert_eq!(previous, 262_144);
}

/// The Flash Next page is Splash's: K/V 786,432 and the index plane 24,576
/// (12 layers of 8 blocks of 128 bf16); the 2,048-byte index region needs
/// 32-page alignment, so extents run 96..224 pages and the runway is 96.
/// Mutation: leave the index bytes out of `page_bytes` → red (786,432).
#[test]
fn flash_next_page_prices_the_index_plane() {
    let layout = flash_next_layout();
    assert_eq!(layout.page_bytes(), FLASH_NEXT_PAGE);
    assert_eq!(layout.row_bytes(), 25_344);
    assert_eq!(layout.extent_alignment_pages(), 32);
    assert_eq!(layout.minimum_extent_pages(), 96);
    assert_eq!(layout.maximum_extent_pages(), 224);
    assert_eq!(layout.runway_pages(), 96);
    assert_eq!(layout.extent_pages_for(2_080), 160);
    let bare = KvLayout::of(12, 2, 256, DType::BFloat16, KvFormat::Bf16);
    assert_eq!(bare.page_bytes(), 786_432);
    assert_eq!(bare.extent_alignment_pages(), 2);
    assert_eq!(ar_load(STUDIO_WORKING_SET, None).ar_window, 65_536);
}

/// A cell held beside the pool takes no pool blocks; inside it as well (the
/// Qwen3.5 shape) the same budget holds 61,433. Mutation: subtract the lane
/// from the pool KV whatever `lane_in_pool` says → red (the allowance grows
/// to hold the lane, and the in-pool plan then reads 65,536).
#[test]
fn off_pool_lane_is_not_inside_the_pool() {
    let off = ar_load(STUDIO_WORKING_SET, None);
    assert_eq!(off.ar_window, 65_536);
    let store = off.store.expect("store plan");
    let footprint = off.plan.expect("engine plan").footprint;
    use mlx_core::models::qwen4_exp::{flash_next_config, prefill_scratch, row_state_bytes};
    let c = flash_next_config();
    let transient = |window: u32| prefill_scratch(&c, 1024, window as usize);
    let inside = flash_next_pool(&transient, row_state_bytes(&c), true, &|_| 0);
    let plan = MemoryPlan::evaluate(footprint, Some(inside)).expect("plan");
    assert_eq!(
        footprint.held_back_bytes,
        store.expert_cap_bytes + store.row_cache_bytes
    );
    assert_eq!(plan.pool.expect("pool").lane.window.maximum(), 61_433);
}

/// With MTP weights the one lane holds the cell and the draft state of its
/// window and still 64K: allowance 5,199,135,744, store 13,728,321,366,
/// pool 2,080 pages, every turn 65,536. Mutation: leave `state` out of the
/// pool bytes in `LaneKv::budget` → red (allowance 4,468,093,952).
#[test]
fn mtp_state_holds_the_allowance() {
    let load = flash_next_load(STUDIO_WORKING_SET, None, true, false);
    assert_eq!(load.allowance, 5_199_135_744);
    assert_eq!(
        load.store.expect("store plan").expert_cap_bytes,
        13_728_321_366
    );
    assert_eq!(
        load.plan.expect("plan").pool.expect("pool").max_blocks,
        2_080
    );
    assert_eq!(load.ar_window, 65_536);
}

/// The row share is the rows a 128K-token prompt reads (Splash
/// `kTableShareTokens`): 2,097,152 PLE rows of 320 B, every token row of
/// the 131,072 it can read, and the read staging. A table smaller than the
/// prompt's ids is held whole. Mutation: `TABLE_SHARE_TOKENS` of 256K → red
/// (1,342,177,280 per table).
#[test]
fn row_cache_share_is_a_128k_prompt() {
    assert_eq!(
        table_share_bytes(PLE_IDS_PER_TOKEN, PLE_ROWS, PLE_ROW_BYTES),
        671_088_640
    );
    assert_eq!(
        table_share_bytes(1, TOKEN_ROWS, TOKEN_ROW_BYTES),
        671_088_640
    );
    assert_eq!(table_share_bytes(1, 100_000, TOKEN_ROW_BYTES), 512_000_000);
    assert_eq!(ROW_READ_STAGING, 402_653_184);
    assert_eq!(flash_next_rows().all, 1_744_830_464);
}

/// On a 128 GiB working set the experts load whole and the window is the
/// trained one (dynamic 76,145,814,323); at the exact whole threshold the
/// experts load whole, a byte under they stream. Mutation: `>` for `>=` in
/// the whole-experts test of `plan_streamed_store` → red at the threshold.
#[test]
fn whole_experts_on_128g() {
    let load = ar_load(128 * GIB, None);
    assert!(load.store.expect("store plan").whole);
    let plan = load.plan.expect("plan");
    assert_eq!(plan.dynamic_budget_bytes, 76_145_814_323);
    let pool = plan.pool.expect("pool");
    assert_eq!(pool.lane.window.maximum(), 262_144);
    assert_eq!(pool.lane.window.bound(), "model");
    let threshold = 44_071_648_256;
    assert!(
        ar_load(128 * GIB, Some(threshold))
            .store
            .expect("at the threshold")
            .whole
    );
    let under = ar_load(128 * GIB, Some(threshold - 1))
        .store
        .expect("a byte under");
    assert!(!under.whole);
    assert_eq!(under.expert_cap_bytes, FLASH_NEXT_EXPERTS - 1);
}

/// One byte under the floors (the loaded bytes, the reserves, the expert
/// and row-cache minimums, the lane minimum) the plan refuses before any
/// read, by that byte, with the bound's advice. Mutation: skip the floors
/// check in `plan_streamed_store` → red (`Ok`).
#[test]
fn floors_over_hard_refuse_before_reading() {
    let probe = ar_load(STUDIO_WORKING_SET, None);
    let floors = FLASH_NEXT_LOADED
        + PIPELINE_RESERVE_BYTES
        + RUNTIME_OVERHEAD_RESERVE_BYTES
        + FLASH_NEXT_EXPERT_MINIMUM
        + ROW_READ_STAGING
        + probe.minimum_dynamic;
    let under = ar_load(STUDIO_WORKING_SET, Some(floors - 1));
    let err = under.store.expect_err("under the floors");
    match err {
        PlanError::FloorsDoNotFit {
            required,
            budget,
            bound,
        } => {
            assert_eq!(required - budget, 1);
            assert_eq!(bound, MemoryBound::MaxMemory);
        }
        ref other => panic!("{other:?}"),
    }
    let message = err.message("Qwen4Exp");
    assert!(
        message.contains("the floors of the memory plan require")
            && message.ends_with("raise --max-memory"),
        "{message}"
    );
    assert!(ar_load(STUDIO_WORKING_SET, Some(floors)).store.is_ok());
}

/// The engine plan counts the expert store at its cap: a GiB less live with
/// a GiB more held back plans the same window. Mutation: leave
/// `held_back_bytes` out of the fixed bytes in `evaluate` → red (dynamic
/// 21,746,029,398).
#[test]
fn held_back_counts_the_store_at_its_cap() {
    use mlx_core::models::qwen4_exp::{flash_next_config, prefill_scratch, row_state_bytes};
    let load = ar_load(STUDIO_WORKING_SET, None);
    let mut footprint = load.plan.expect("plan").footprint;
    footprint.active_bytes -= GIB;
    footprint.held_back_bytes += GIB;
    let c = flash_next_config();
    let transient = |window: u32| prefill_scratch(&c, 1024, window as usize);
    let pool = flash_next_pool(&transient, row_state_bytes(&c), false, &|_| 0);
    let plan = MemoryPlan::evaluate(footprint, Some(pool)).expect("plan");
    assert_eq!(plan.dynamic_budget_bytes, 4_468_093_952);
    assert_eq!(plan.pool.expect("pool").lane.window.maximum(), 65_536);
    let text = plan.describe();
    assert!(
        text.contains("expert store and row cache above what is live: 17277935446 bytes"),
        "{text}"
    );
}

/// The int8 pool block is the Splash page in 16-token blocks, and 5,051 MiB
/// rounds to whole extents (`kvCapacityPagesFor`). Mutation M7: the int8
/// scale term of `profile::bytes_per_block` is 0.
#[test]
fn int8_block_bytes_match_the_memory_plan() {
    use mlx_paged_attn::metal::MetalDtype;
    let block = mlx_paged_attn::profile::bytes_per_block(16, 4, 256, 16, MetalDtype::Int8).unwrap();
    assert_eq!(block, int8_layout().page_bytes() * 16 / KV_PAGE_TOKENS);
    assert_eq!(block, 532_480);
    let page = mlx_paged_attn::profile::bytes_per_block(16, 4, 256, 32, MetalDtype::Int8).unwrap();
    assert_eq!(page, int8_layout().page_bytes());
    let (_, pages) = int8_layout().capacity_of(5_051 * MIB);
    assert_eq!(pages, 4_864);
}

/// On a 64 GiB Mac (~48 GiB Metal working set) with ample pool capacity,
/// `initial_blocks` scales up to 1,024 aligned blocks while `runway_blocks`
/// stays at the minimum shrink floor; lowering `--max-memory` below 44 GiB
/// keeps `initial_blocks` at the base runway.
#[test]
fn high_ram_64g_scales_initial_runway_unless_max_memory_caps_it() {
    use mlx_core::models::qwen4_exp::{flash_next_config, prefill_scratch, row_state_bytes};
    let c = flash_next_config();
    let transient = |window: u32| prefill_scratch(&c, 1024, window as usize);
    let make_pool = || flash_next_pool(&transient, row_state_bytes(&c), false, &|_| 0);
    let make_footprint = |working_set: u64, max_memory: Option<u64>| MemoryFootprint {
        staging_bytes: 0,
        ..footprint(working_set, FLASH_NEXT_LOADED, max_memory)
    };

    // 48 GiB working set (~64 GiB Mac): Flash Next layout (32-page alignment,
    // 96-page base runway) scales `initial_blocks` up to 1,024 while keeping
    // `runway_blocks` (minimum shrink/restore floor) at 96.
    let scaled = MemoryPlan::evaluate(make_footprint(48 * GIB, None), Some(make_pool()))
        .expect("64 GiB plan")
        .pool
        .expect("pool");
    assert_eq!(scaled.runway_blocks, 96);
    assert_eq!(scaled.initial_blocks, 1_024);
    assert_eq!(
        u64::from(scaled.initial_blocks) % flash_next_layout().extent_alignment_pages(),
        0
    );

    // Lowering `--max-memory` to 24 GiB drops the effective working set below
    // 44 GiB and keeps both `runway_blocks` and `initial_blocks` at 96.
    let capped = MemoryPlan::evaluate(make_footprint(48 * GIB, Some(24 * GIB)), Some(make_pool()))
        .expect("capped 64 GiB plan")
        .pool
        .expect("pool");
    assert_eq!(capped.runway_blocks, 96);
    assert_eq!(capped.initial_blocks, 96);

    // Threshold boundary: 44 GiB - 1 keeps base runway; 44 GiB scales `initial_blocks` to 1,024.
    let below = qwen38_plan(footprint(44 * GIB - 1, M3_PRO_ACTIVE, None), None)
        .expect("below 44 GiB")
        .pool
        .expect("pool");
    assert_eq!(below.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(below.initial_blocks, QWEN38_RUNWAY_BLOCKS);
    let at = qwen38_plan(footprint(44 * GIB, M3_PRO_ACTIVE, None), None)
        .expect("at 44 GiB")
        .pool
        .expect("pool");
    assert_eq!(at.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(at.initial_blocks, 1_024);
}

/// On a 128 GiB Mac (~96 GiB Metal working set), `initial_blocks` scales up
/// to a byte-bounded ~3 GiB target (aligned down) while `runway_blocks` stays
/// at the minimum shrink floor, clamps to `max_blocks / 4` (aligned down) under
/// a tight dynamic budget, and stays at the base runway when `explicit_mib` is
/// set.
#[test]
fn high_ram_128g_scales_initial_runway_with_cap_alignment_and_explicit_mib() {
    use mlx_core::models::qwen4_exp::{flash_next_config, prefill_scratch, row_state_bytes};
    let c = flash_next_config();
    let transient = |window: u32| prefill_scratch(&c, 1024, window as usize);
    let make_pool = || flash_next_pool(&transient, row_state_bytes(&c), false, &|_| 0);
    let make_footprint = |working_set: u64, active: u64| MemoryFootprint {
        staging_bytes: 0,
        ..footprint(working_set, active, None)
    };

    // 96 GiB working set (~128 GiB Mac) with large max_blocks scales
    // `initial_blocks` up to the byte-bounded ~3 GiB target for 811,008-byte
    // Flash Next pages (3,971 -> 3,968 aligned to 32 pages) while keeping
    // `runway_blocks` at 96.
    let scaled = MemoryPlan::evaluate(
        make_footprint(96 * GIB, FLASH_NEXT_LOADED),
        Some(make_pool()),
    )
    .expect("128 GiB plan")
    .pool
    .expect("pool");
    assert_eq!(scaled.runway_blocks, 96);
    assert_eq!(scaled.initial_blocks, 3_968);
    assert!(u64::from(scaled.initial_blocks) * scaled.bytes_per_block <= 3 * GIB);
    assert_eq!(
        u64::from(scaled.initial_blocks) % flash_next_layout().extent_alignment_pages(),
        0
    );

    // Threshold boundary: 96 GiB - 1 keeps the 96 GiB-host 2,048 target;
    // 72 GiB - 1 targets 1,024; 72 GiB targets 2,048.
    let below_96 = MemoryPlan::evaluate(
        make_footprint(96 * GIB - 1, FLASH_NEXT_LOADED),
        Some(make_pool()),
    )
    .expect("below 96 GiB")
    .pool
    .expect("pool");
    assert_eq!(below_96.runway_blocks, 96);
    assert_eq!(below_96.initial_blocks, 2_048);

    let below_72 = qwen38_plan(footprint(72 * GIB - 1, M3_PRO_ACTIVE, None), None)
        .expect("below 72 GiB")
        .pool
        .expect("pool");
    assert_eq!(below_72.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(below_72.initial_blocks, 1_024);
    let at_72 = qwen38_plan(footprint(72 * GIB, M3_PRO_ACTIVE, None), None)
        .expect("at 72 GiB")
        .pool
        .expect("pool");
    assert_eq!(at_72.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(at_72.initial_blocks, 2_048);

    // Tight dynamic budget (4,468,093,952 bytes -> max_blocks = 2,080 < 12,288,
    // cap = max_blocks / 4 = 520, aligned down to 32-page alignment = 512).
    let hard = hard_budget_bytes(96 * GIB, None, Margin::Unguarded);
    let tight_dynamic = 4_468_093_952;
    let tight_active =
        hard - PIPELINE_RESERVE_BYTES - RUNTIME_OVERHEAD_RESERVE_BYTES - tight_dynamic;
    let tight = MemoryPlan::evaluate(make_footprint(96 * GIB, tight_active), Some(make_pool()))
        .expect("tight 128 GiB plan")
        .pool
        .expect("pool");
    assert_eq!(tight.max_blocks, 2_080);
    assert_eq!(tight.runway_blocks, 96);
    assert_eq!(tight.initial_blocks, 512);
    assert!(tight.initial_blocks <= tight.max_blocks / 4);
    assert_eq!(
        u64::from(tight.initial_blocks) % flash_next_layout().extent_alignment_pages(),
        0
    );

    // Explicit `paged_cache_memory_mb` never inflates `initial_blocks`.
    let explicit = qwen38_plan(footprint(96 * GIB, M3_PRO_ACTIVE, None), Some(16_384))
        .expect("explicit mib on 128 GiB")
        .pool
        .expect("pool");
    assert_eq!(explicit.max_blocks, 16_384);
    assert_eq!(explicit.runway_blocks, QWEN38_RUNWAY_BLOCKS);
    assert_eq!(explicit.initial_blocks, QWEN38_RUNWAY_BLOCKS);
}

/// On `>= 96 GiB` working sets, byte-bounded upfront pool scaling caps dense
/// models with large `bytes_per_block` at 2,048 blocks, scales hybrid
/// low-`bytes_per_block` models (e.g. 10 full-attention int8 layers) up to the
/// ~3 GiB / 8,192-block target when `max_blocks >= 12,288`, and keeps tight
/// pools (`max_blocks < 12,288`) bounded to `<= max_blocks / 4`.
#[test]
fn high_ram_128g_byte_bounded_scaling_for_hybrid_vs_dense_models() {
    let zero_fn = |_: u32| 0u64;
    let make_footprint = |working_set: u64, active: u64| MemoryFootprint {
        staging_bytes: 0,
        ..footprint(working_set, active, None)
    };
    let hard_96 = hard_budget_bytes(96 * GIB, None, Margin::Unguarded);

    // 1. Dense model with large per-block KV (32 full-attention bf16 layers,
    //    4 MiB/page) stays bounded at 2,048 blocks on 96 GiB working set.
    let dense_layout = KvLayout::of(32, 4, 256, DType::BFloat16, KvFormat::Bf16);
    assert_eq!(dense_layout.page_bytes(), 4 * MIB);
    let dense_pool = PoolInput {
        shape: LaneShape {
            trained: 262_144,
            lane_bytes: 0,
            layout: dense_layout,
            scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
            transient: &zero_fn,
        },
        bytes_per_block: dense_layout.page_bytes(),
        layers: 32,
        runway_blocks: dense_layout.runway_pages() as u32,
        explicit_mib: None,
        lane_in_pool: false,
        state: &zero_fn,
    };
    let dense = MemoryPlan::evaluate(make_footprint(96 * GIB, 8 * GIB), Some(dense_pool))
        .expect("dense 128 GiB plan")
        .pool
        .expect("pool");
    assert!(dense.max_blocks >= 12_288);
    assert_eq!(dense.initial_blocks, 2_048);

    // 2. Hybrid low-`block_bytes` model (10 full-attention int8 layers + index,
    //    353,280 B/page) with max_blocks = 18,008 (>= 12,288) scales up to the
    //    8,192-block cap (~2.70 GiB <= 3 GiB), using the max_blocks / 2 ceiling.
    let hybrid_layout = KvLayout::of(10, 2, 256, DType::BFloat16, KvFormat::Int8).with_index(128);
    assert_eq!(hybrid_layout.page_bytes(), 353_280);
    assert_eq!(hybrid_layout.extent_alignment_pages(), 256);
    let make_hybrid_pool = || PoolInput {
        shape: LaneShape {
            trained: 262_144,
            lane_bytes: 0,
            layout: hybrid_layout,
            scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
            transient: &zero_fn,
        },
        bytes_per_block: hybrid_layout.page_bytes(),
        layers: 10,
        runway_blocks: hybrid_layout.runway_pages() as u32,
        explicit_mib: None,
        lane_in_pool: false,
        state: &zero_fn,
    };
    let dynamic_for_blocks = |blocks: u64| (blocks * hybrid_layout.page_bytes() * 11).div_ceil(10);
    let hybrid_dynamic = dynamic_for_blocks(18_008);
    let hybrid_active =
        hard_96 - PIPELINE_RESERVE_BYTES - RUNTIME_OVERHEAD_RESERVE_BYTES - hybrid_dynamic;
    let hybrid = MemoryPlan::evaluate(
        make_footprint(96 * GIB, hybrid_active),
        Some(make_hybrid_pool()),
    )
    .expect("hybrid 128 GiB plan")
    .pool
    .expect("pool");
    assert_eq!(hybrid.max_blocks, 18_008);
    assert_eq!(hybrid.runway_blocks, 256);
    assert_eq!(hybrid.initial_blocks, 8_192);
    assert!(u64::from(hybrid.initial_blocks) * hybrid.bytes_per_block <= 3 * GIB);
    assert!(hybrid.initial_blocks <= hybrid.max_blocks / 2);
    assert_eq!(
        u64::from(hybrid.initial_blocks) % hybrid_layout.extent_alignment_pages(),
        0
    );

    // 3. Same hybrid model on a tight dynamic budget (`max_blocks = 8,192 < 12,288`)
    //    stays bounded to `<= max_blocks / 4` (2,048 blocks).
    let tight_hybrid_dynamic = dynamic_for_blocks(8_192);
    let tight_hybrid_active =
        hard_96 - PIPELINE_RESERVE_BYTES - RUNTIME_OVERHEAD_RESERVE_BYTES - tight_hybrid_dynamic;
    let tight_hybrid = MemoryPlan::evaluate(
        make_footprint(96 * GIB, tight_hybrid_active),
        Some(make_hybrid_pool()),
    )
    .expect("tight hybrid 128 GiB plan")
    .pool
    .expect("pool");
    assert_eq!(tight_hybrid.max_blocks, 8_192);
    assert_eq!(tight_hybrid.initial_blocks, 2_048);
    assert!(tight_hybrid.initial_blocks <= tight_hybrid.max_blocks / 4);
}
