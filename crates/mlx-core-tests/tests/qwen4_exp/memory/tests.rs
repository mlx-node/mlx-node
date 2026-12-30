use mlx_core::models::qwen4_exp::memory::*;
use mlx_core::utils::host::HostMemory;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn workspace_reuse_scales_down_and_stays_within_working_reserve() {
    assert_eq!(
        mlx_core::models::qwen4_exp::memory::workspace_cache_bytes(Some(16 << 30)),
        256 << 20
    );
    assert_eq!(
        mlx_core::models::qwen4_exp::memory::workspace_cache_bytes(Some(32 << 30)),
        512 << 20
    );
    assert_eq!(
        mlx_core::models::qwen4_exp::memory::workspace_cache_bytes(Some(128 << 30)),
        2 << 30
    );
    assert_eq!(
        mlx_core::models::qwen4_exp::memory::workspace_cache_bytes(Some(512 << 30)),
        2 << 30
    );
    assert_eq!(
        mlx_core::models::qwen4_exp::memory::workspace_cache_bytes(None),
        mlx_core::models::qwen4_exp::memory::FREE_CACHE_BYTES
    );
}

#[test]
fn admission_keeps_headroom_and_rejects_overflow() {
    assert!(fits_with_headroom(16 << 30, 32 << 30, 16 << 30));
    assert!(!fits_with_headroom(16 << 30, (32 << 30) - 1, 16 << 30));
    assert!(!fits_with_headroom(32 << 30, 40 << 30, 16 << 30));
    assert!(!fits_with_headroom(u64::MAX, u64::MAX, 16 << 30));
}

#[cfg(target_os = "macos")]
#[test]
fn constrained_fixture_host_preserves_real_memory_gates() {
    let busy = coherent(HostMemory {
        physical: 8 << 30,
        free: 4 << 30,
        file: 0,
        anonymous: 1 << 30,
        purgeable: 0,
        wired: 2 << 30,
        compressor: 1 << 30,
        ..HostMemory::default()
    });
    let fixture = coherent(fixture_host());
    let tiny = 256 << 20;
    let _fixture = scoped_test_host(fixture);
    let mut planned = plan_without_snapshot();
    host_snapshot(&mut planned).unwrap();
    assert_eq!(planned.available_bytes, Some(12 << 30));
    assert_eq!(planned.physical_bytes, Some(16 << 30));
    let mut direct = planned.clone();
    direct_gate(&mut direct, 1 << 30, tiny).unwrap();
    assert_eq!(direct.bank_budget, 7 << 30);
    admit_direct(tiny).unwrap();

    {
        let _busy = scoped_test_host(busy);
        let mut refused = plan_without_snapshot();
        refused.physical_bytes = Some(busy.physical);
        let error = direct_gate(&mut refused, 1 << 30, tiny).unwrap_err();
        assert!(error.reason.contains("host leaves 0.0 GiB"));
        let error = admit_direct(tiny).unwrap_err();
        assert!(error.reason.contains("host leaves 0.0 GiB"));
    }
    admit_direct(tiny).unwrap();
}

fn gib(n: f64) -> u64 {
    (n * (1u64 << 30) as f64) as u64
}

fn coherent(host: HostMemory) -> HostMemory {
    let sum = host.free + host.file + host.anonymous + host.wired + host.compressor;
    assert!(sum <= host.physical + (1 << 30), "incoherent host fixture");
    assert!(host.purgeable <= host.anonymous);
    host
}

#[test]
fn bank_gate_reads_live_memory_not_free() {
    let banks = gib(73.15);
    let need = gib(13.0);
    let quiet = coherent(HostMemory {
        physical: 128 << 30,
        free: gib(77.3),
        file: gib(10.0),
        anonymous: gib(20.1),
        purgeable: gib(0.7),
        wired: gib(13.2),
        compressor: gib(7.5),
        ..HostMemory::default()
    });
    let gate = bank_gate(&quiet, need, 0);
    assert_eq!(
        gate.non_reclaimable,
        gib(13.2) + gib(7.5) + gib(20.1) - gib(0.7)
    );
    assert_eq!(
        gate.bank_budget,
        (128u64 << 30) - gate.non_reclaimable - need
    );
    assert!(gate.bank_budget >= banks);
    assert!(bank_gate(&quiet, need, DIRECT_MARGIN).bank_budget < banks);
    let hog = coherent(HostMemory {
        free: gib(37.3),
        anonymous: gib(20.1) + gib(40.0),
        ..quiet
    });
    assert!(bank_gate(&hog, need, 0).bank_budget < banks);
    assert!(bank_gate(&hog, need, 0).bank_budget < gate.bank_budget - gib(39.0));
    let hog20 = coherent(HostMemory {
        free: gib(57.3),
        anonymous: gib(20.1) + gib(20.0),
        ..quiet
    });
    assert!(bank_gate(&hog20, need, 0).bank_budget < banks);
    let purgeable = coherent(HostMemory {
        purgeable: gib(30.0),
        ..hog20
    });
    assert!(bank_gate(&purgeable, need, 0).bank_budget >= banks);
    let wired = coherent(HostMemory {
        free: gib(57.3),
        wired: gib(13.2) + gib(20.0),
        ..quiet
    });
    assert!(bank_gate(&wired, need, 0).bank_budget < banks);
    assert_eq!(bank_gate(&quiet, u64::MAX, 0).bank_budget, 0);
}

pub(super) fn plan_without_snapshot() -> Plan {
    Plan {
        budget: 73 << 30,
        hot_bytes: 83_631_869_440,
        available_bytes: None,
        physical_bytes: None,
        resident_bank_bytes: Arc::default(),
        partial_expert_slots: 442,
        direct: false,
        partial_direct_gate: false,
        direct_bytes: 0,
        direct_layers: 0,
        bank_budget: 0,
        live_non_reclaimable: 0,
        host: None,
        anonymous_need: 0,
        self_mlx_bytes: 0,
    }
}

#[test]
fn active_budget_passes_at_the_ceiling_without_touching_the_cache() {
    let touched = Cell::new(0);
    mlx_core::models::qwen4_exp::memory::check_active_memory_budget(
        32 << 30,
        || 32.0 * (1 << 30) as f64,
        || {
            touched.set(touched.get() + 1);
            1 << 30
        },
        |_| {
            touched.set(touched.get() + 1);
            0
        },
        |_| touched.set(touched.get() + 1),
    )
    .unwrap();
    assert_eq!(touched.get(), 0);
}

#[test]
fn active_budget_trims_only_the_shortfall_and_bounds_it_to_the_cache() {
    // 1,600 B active over a 1,000 B ceiling against a 900 B freelist: trim
    // only the 600 B shortfall and leave 300 B of the warm cache.
    let readings = RefCell::new(VecDeque::from([1_600.0, 900.0]));
    let target = Cell::new(u64::MAX);
    mlx_core::models::qwen4_exp::memory::check_active_memory_budget(
        1_000,
        || readings.borrow_mut().pop_front().unwrap(),
        || 900,
        |bytes| {
            target.set(bytes);
            0
        },
        |_| panic!("the reading is under the ceiling after the trim"),
    )
    .unwrap();
    assert_eq!(target.get(), 300);

    // A shortfall larger than the freelist evicts the whole 900 B, never below 0.
    let readings = RefCell::new(VecDeque::from([3_000.0, 500.0]));
    let target = Cell::new(u64::MAX);
    mlx_core::models::qwen4_exp::memory::check_active_memory_budget(
        1_000,
        || readings.borrow_mut().pop_front().unwrap(),
        || 900,
        |bytes| {
            target.set(bytes);
            0
        },
        |_| panic!("the reading is under the ceiling after the trim"),
    )
    .unwrap();
    assert_eq!(target.get(), 0);
}

#[test]
fn active_budget_polls_a_falling_reading_at_30ms_until_success() {
    // The cache trim cannot lower MLX active memory; these readings model
    // another thread releasing live arrays while still over the ceiling.
    let readings = RefCell::new(VecDeque::from([1_600.0, 1_500.0, 1_400.0, 900.0]));
    let sleeps = RefCell::new(Vec::new());
    mlx_core::models::qwen4_exp::memory::check_active_memory_budget(
        1_000,
        || readings.borrow_mut().pop_front().unwrap(),
        || 900,
        |_| 0,
        |duration| sleeps.borrow_mut().push(duration),
    )
    .unwrap();
    assert_eq!(
        *sleeps.borrow(),
        vec![Duration::from_millis(30), Duration::from_millis(30)]
    );
}

#[test]
fn active_budget_bounds_falling_polls_at_three_and_refuses() {
    let readings = RefCell::new(VecDeque::from([
        1_600.0, 1_500.0, 1_400.0, 1_300.0, 1_200.0,
    ]));
    let sleeps = RefCell::new(Vec::new());
    let err = mlx_core::models::qwen4_exp::memory::check_active_memory_budget(
        1_000,
        || readings.borrow_mut().pop_front().unwrap(),
        || 900,
        |_| 0,
        |duration| sleeps.borrow_mut().push(duration),
    )
    .unwrap_err();
    assert_eq!(sleeps.borrow().len(), 3);
    assert!(
        sleeps
            .borrow()
            .iter()
            .all(|duration| *duration == Duration::from_millis(30))
    );
    assert!(err.reason.contains("SSD safety limit"));
}

#[test]
fn active_budget_refuses_a_flat_reading_without_sleeping() {
    let trims = Cell::new(0);
    let sleeps = Cell::new(0);
    let err = mlx_core::models::qwen4_exp::memory::check_active_memory_budget(
        8 << 30,
        || 40.0 * (1 << 30) as f64,
        || 4 << 30,
        |_| {
            trims.set(trims.get() + 1);
            0
        },
        |_| sleeps.set(sleeps.get() + 1),
    )
    .unwrap_err();
    assert_eq!(trims.get(), 1);
    assert_eq!(sleeps.get(), 0);
    assert!(err.reason.contains("SSD safety limit"));
}

/// Without a refused gate every pass is the whole chunk. With one, a pass
/// keeps the chunk up to the context the gate priced, one byte less halves
/// it, and a pass at a longer context halves until its scratch fits the
/// reservation.
#[test]
fn prefill_window_halves_only_past_the_scratch_a_refused_gate_reserved() {
    let c = flash_next_config();
    let chunk = mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK;
    assert_eq!(prefill_window(&c, None, 262_144), chunk);
    for context in [65_536, 262_144] {
        let priced = prefill_scratch(&c, chunk, context);
        assert_eq!(prefill_window(&c, Some(priced), context), chunk);
        assert_eq!(prefill_window(&c, Some(priced - 1), context), chunk / 2);
    }
    let reserved = prefill_scratch(&c, chunk, 65_536);
    let long = prefill_window(&c, Some(reserved), 262_144);
    assert!((2..chunk).contains(&long), "{long} rows");
    assert!(prefill_scratch(&c, long, 262_144) <= reserved);
    assert!(prefill_scratch(&c, long * 2, 262_144) > reserved);
    assert_eq!(prefill_window(&c, Some(0), 262_144), 1);
}

/// Two Flash Next owners parked right after a 1024-row prefill slice, with
/// 1023 trusted rows and the seed waiting and nothing drafted: each keeps
/// 1024 BF16 hidden rows of 20,480 B beside its recurrent row and no draft
/// K/V. A budget sized to the draft-K/V figure for those rows admits a third
/// owner only after reclaim.
/// MUTATION: charge waiting rows as draft K/V in
/// `draft_owner_bytes`; `held` falls to the K/V figure, the third owner fits
/// and the AfterReclaim assertion fails.
#[test]
fn flash_next_parked_owners_charge_their_waiting_hidden_rows() {
    use mlx_core::engine::hybrid_scheduler::{
        ScheduledStateCapacity, ScheduledStateFit, scheduled_state_fit,
    };
    let c = flash_next_config();
    assert_eq!(draft_hidden_row_bytes(&c), 20_480);
    let row = row_state_bytes(&c);
    let parked = draft_owner_bytes(&c, 0, 1024, false);
    assert_eq!(parked, 1024 * 20_480);
    let kv_figure = 1024 * draft_kv_bytes_per_token(&c);
    assert!(parked > kv_figure);
    assert_eq!(
        draft_owner_bytes(&c, 7, 1, true),
        4 * row + 7 * (4096 + 64) + 20_480,
        "cached rows pay K/V, the seed pays its hidden row, a tracked owner its snapshots"
    );
    let candidate = row + draft_state_bytes(&c, 256);
    let budget = 2 * (row + kv_figure) + candidate;
    let held = 2 * (row + parked);
    assert_eq!(
        scheduled_state_fit(Some(ScheduledStateCapacity { budget, held }), 0, candidate),
        ScheduledStateFit::AfterReclaim,
        "the retained hidden rows overcommit a budget sized to their K/V figure"
    );
    assert_eq!(
        scheduled_state_fit(
            Some(ScheduledStateCapacity {
                budget,
                held: 2 * (row + kv_figure),
            }),
            0,
            candidate
        ),
        ScheduledStateFit::Fits
    );
}

/// A Flash Next cached state at a grid line uses per-32 INT8 recurrent storage
/// without pending index keys: 2,211,840 + 30,081,024 + 184,320 = 32,477,184 B
/// (30.97 MiB, 3.56x smaller than FP32 live rows), plus 4 B per lineage token
/// and 8 B per lineage block. On the plan numbers of a busy host (dynamic
/// 10,724,034,662 B, transient 5,746,196,480 B, a pool of 8,192 int8 pages of
/// 423,936 B, one FP32 live row held) the room holds 42 states of 4,096-token
/// or 61,440-token lineages.
/// Mutation: `state_room` charges the pool only as it is now (64 pages) -> red.
#[test]
fn flash_next_states_fit_the_room_the_plan_leaves() {
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let c = flash_next_config();
    assert_eq!(state_cell_bytes(&c), 32_477_184);
    let state = |tokens: usize| state_cell_bytes(&c) + lineage_bytes(tokens, tokens / 32);
    let pool = |total_blocks: u64| PoolCharge {
        total_blocks,
        max_blocks: 8_192,
        physical_block_bytes: 423_936,
        growth_copy_bytes: total_blocks * 423_936 / 12,
    };
    let room =
        |pool: &PoolCharge| state_room(10_724_034_662, 5_746_196_480, pool, row_state_bytes(&c));
    assert_eq!(room(&pool(8_192)), 1_389_302_886);
    assert_eq!(room(&pool(64)), room(&pool(8_192)));
    assert_eq!(room(&pool(8_192)) / state(4_096), 42);
    assert_eq!(room(&pool(8_192)) / state(61_440), 42);
}

/// Live running rows stay FP32 (115,651,584 B), cached prefix cells shrink to
/// 32,477,184 B (INT8 block=32), `STORED_STATES = 10` reserves <= 330 MiB
/// while guaranteeing 10 cached states, and tiny `kd=8` fixtures keep FP32
/// fallback sizing.
/// The live cell on its storage: 36 linear layers of 3 bf16 conv
/// rows of 10,240 (2,211,840) and F32 recurrent matrices (113,246,208), 9
/// bf16 PLE history rows of 10,240 (184,320), and 3 pending bf16 index keys
/// of 128 in 12 attention layers (9,216). Splash `cellBytes` aligns each part
/// to 16 KiB: 115,802,112. Mutation: the F32 formula with 32,768 tokens of
/// pooled index keys in `row_state_bytes` → red (169,967,616).
#[test]
fn flash_next_cached_cell_bytes_and_ten_state_reserve() {
    let c = flash_next_config();
    assert_eq!(
        row_state_parts(&c),
        [2_211_840, 113_246_208, 184_320, 9_216]
    );
    assert_eq!(row_state_bytes(&c), 115_651_584);
    const SPLASH_FLASH_NEXT_CELL: u64 = 115_802_112;
    assert_eq!(SPLASH_FLASH_NEXT_CELL - row_state_bytes(&c), 150_528);
    assert_eq!(cached_recurrent_bytes(&c), 30_081_024);
    assert_eq!(state_cell_bytes(&c), 32_477_184);
    assert_eq!(mlx_core::models::qwen4_exp::load_plan::STORED_STATES, 10);
    let reserve = mlx_core::models::qwen4_exp::load_plan::states_reserve(&c, false, 65_536);
    assert!(
        reserve <= 330 << 20,
        "10-state INT8 reserve {reserve} B must stay <= old 3-state 330 MiB budget"
    );
    assert!(
        reserve >= 10 * state_cell_bytes(&c),
        "reserve {reserve} B must cover 10 cached cells"
    );

    // Tiny fixture with kd = 8 (% 32 != 0) falls back to FP32 recurrent bytes.
    let mut tiny = c;
    tiny.linear_key_head_dim = 8;
    let [conv, fp32_rec, ple, _] = row_state_parts(&tiny);
    assert_eq!(cached_recurrent_bytes(&tiny), fp32_rec);
    assert_eq!(state_cell_bytes(&tiny), conv + fp32_rec + ple);
}

/// Host-gate spare compression credit admits `direct` on a 128 GiB Mac with
/// compressible idle anonymous pages under `Pressure::Normal`, while strictly
/// refusing Warning/Critical pressure, incompressible compressor ratios
/// (`compressed <= compressor`), heavy hogs, and never double-crediting `own`.
#[test]
fn bank_gate_normal_pressure_spare_credit_and_safety_refusals() {
    let banks = gib(73.1);
    let need = gib(10.0);
    // Live 128 GiB Mac scenario: 45.5 GiB idle desktop anon, 5.5 GiB wired + compressor
    // -> raw non_reclaimable = 51.1 GiB -> without credit: 128 - 4 - 51.1 - 10 = 62.9 GiB (< 73.1).
    let desktop = HostMemory {
        physical: 128 << 30,
        free: gib(40.0),
        file: gib(36.9),
        anonymous: gib(45.5),
        purgeable: 0,
        wired: gib(3.6),
        compressor: gib(2.0),
        compressed: gib(4.0), // 2:1 compression ratio
        pressure_normal: true,
    };
    // (a) Normal pressure + 2:1 ratio -> +25% spare credit (~11.375 GiB) -> ~74.3 >= 73.1 GiB.
    let admitted = bank_gate(&desktop, need, DIRECT_MARGIN);
    assert!(
        admitted.bank_budget >= banks,
        "normal pressure compressible desktop should admit direct: {:?}",
        admitted
    );

    // (b) Warning/Critical or unreadable (`pressure_normal = false`) -> 0 credit -> refused.
    let pressured = HostMemory {
        pressure_normal: false,
        ..desktop
    };
    assert!(
        bank_gate(&pressured, need, DIRECT_MARGIN).bank_budget < banks,
        "non-normal pressure must grant 0 compression credit"
    );

    // (c) Incompressible workload (`compressed == compressor`) -> 0 credit -> refused.
    let incompressible = HostMemory {
        compressed: desktop.compressor,
        ..desktop
    };
    assert!(
        bank_gate(&incompressible, need, DIRECT_MARGIN).bank_budget < banks,
        "incompressible ratio <= 1:1 must grant 0 compression credit"
    );

    // (d) 20 GiB extra hog still refuses even under Normal pressure + 2:1 ratio.
    let hog20 = HostMemory {
        physical: 128 << 30,
        free: gib(57.3),
        file: gib(10.0),
        anonymous: gib(40.1),
        purgeable: gib(0.7),
        wired: gib(13.2),
        compressor: gib(7.5),
        compressed: gib(15.0),
        pressure_normal: true,
    };
    assert!(
        bank_gate(&hog20, gib(13.0), 0).bank_budget < gib(73.15),
        "20 GiB hog must still refuse even with spare compression credit"
    );

    // (e) `bank_gate_beside` deducts `own` from `other_anon` so `own` is never double-credited.
    let own = gib(30.0);
    let beside = bank_gate_beside(&desktop, own, need, DIRECT_MARGIN);
    let expected_other_anon = desktop.anonymous - own;
    let expected_credit = desktop.compressible_spare_credit_for(expected_other_anon);
    assert_eq!(
        beside.non_reclaimable,
        desktop
            .non_reclaimable()
            .saturating_sub(own)
            .saturating_sub(expected_credit)
    );
}

/// A state is refused when it would leave the host less than the pass
/// gate's floor, or MLX's active memory past the SSD read limit.
/// Mutation: `state_fits_live` drops the state's bytes from the host check
/// → red.
#[test]
fn a_state_keeps_the_live_headroom_a_pass_checks() {
    let host = HostMemory {
        physical: 128 << 30,
        free: 10 << 30,
        file: 6 << 30,
        ..HostMemory::default()
    };
    let floor = system_reserve(host.physical);
    assert_eq!(floor, 16 << 30);
    assert!(!state_fits_live(&host, 0.0, None, 1, false));
    assert!(state_fits_live(&host, 0.0, None, 0, false));
    assert!(state_fits_live(&host, 0.0, None, 14 << 30, true));
    assert!(!state_fits_live(&host, 0.0, None, (14 << 30) + 1, true));
    assert!(state_fits_live(
        &host,
        1e9,
        Some(2_000_000_000),
        1_000_000_000,
        true
    ));
    assert!(!state_fits_live(
        &host,
        1e9,
        Some(2_000_000_000),
        1_000_000_001,
        true
    ));
}

/// Codex #4 regression: long-context CUDA `prefill_scratch` must price the
/// full flat MLX-graph QSA scratch whenever `MLX_QWEN4_CUDA_FAST=0` or any
/// tiled paged-QSA precondition (`kv_format`, `head_dim`, `indexer_*`) fails,
/// and only use the compact tiled estimate when `cuda_qwen4_fast_enabled()`
/// and all kernel preconditions hold.
#[test]
fn cuda_memory_planner_prefill_scratch_respects_cuda_fast_and_geometry() {
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let mut c = flash_next_config();
    c.kv_format = mlx_core::transformer::KvFormat::Bf16;

    // Baseline flat MLX-graph scratch (without tiled CUDA QSA).
    let flat_baseline = prefill_scratch(&c, 1024, 32_768);

    with_tiled_cuda_prefill_scratch(true, || {
        let fast_tiled = mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
            prefill_scratch(&c, 1024, 32_768)
        });
        let fast_off = mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(false, || {
            prefill_scratch(&c, 1024, 32_768)
        });
        assert_eq!(
            fast_off, flat_baseline,
            "MLX_QWEN4_CUDA_FAST=0 must price full flat MLX-graph QSA scratch"
        );
        assert!(
            fast_off > fast_tiled.saturating_add(256 << 20),
            "full flat graph QSA scratch at 32k ({fast_off}) must exceed tiled CUDA QSA estimate ({fast_tiled}) by >256 MiB"
        );
        let fast_tiled_256k = mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
            prefill_scratch(&c, 1024, 262_144)
        });
        let fast_off_256k = mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(false, || {
            prefill_scratch(&c, 1024, 262_144)
        });
        assert!(
            fast_off_256k > fast_tiled_256k.saturating_mul(3),
            "full flat graph QSA scratch at 256k ({fast_off_256k}) must be >3x tiled CUDA QSA estimate ({fast_tiled_256k})"
        );

        // Unsupported geometry / KV format must also fall back to full flat scratch.
        let mut int8_cfg = c.clone();
        int8_cfg.kv_format = mlx_core::transformer::KvFormat::Int8;
        assert_eq!(
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || prefill_scratch(
                &int8_cfg, 1024, 32_768
            )),
            flat_baseline,
            "Int8 kv_format must price full flat graph QSA scratch"
        );

        let mut bad_head_dim = c.clone();
        bad_head_dim.head_dim = 128;
        let expected_bad_head_dim =
            with_tiled_cuda_prefill_scratch(false, || prefill_scratch(&bad_head_dim, 1024, 32_768));
        assert_eq!(
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || prefill_scratch(
                &bad_head_dim,
                1024,
                32_768
            )),
            expected_bad_head_dim,
            "head_dim=128 must price full flat graph QSA scratch"
        );

        let mut bad_budget = c.clone();
        bad_budget.indexer_budget = 4096; // topk = 1024 > 512
        let expected_bad_budget =
            with_tiled_cuda_prefill_scratch(false, || prefill_scratch(&bad_budget, 1024, 32_768));
        assert_eq!(
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || prefill_scratch(
                &bad_budget,
                1024,
                32_768
            )),
            expected_bad_budget,
            "indexer_budget=4096 (topk > 512) must price full flat graph QSA scratch"
        );

        // Round-3 #3: with MLX_QWEN4_PAGED=0 (flat CUDA), flat sparse QSA requires
        // indexer_budget == 2048; indexer_budget=1024 must price full flat graph scratch
        // when paged is off, while still using tiled scratch when paged is on.
        let mut budget_1024 = c.clone();
        budget_1024.indexer_budget = 1024;
        let expected_flat_1024 =
            with_tiled_cuda_prefill_scratch(false, || prefill_scratch(&budget_1024, 1024, 32_768));
        let paged_on_1024 = mlx_core::models::qwen4_exp::with_paged_cuda_enabled(true, || {
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
                prefill_scratch(&budget_1024, 1024, 32_768)
            })
        });
        let paged_off_1024 = mlx_core::models::qwen4_exp::with_paged_cuda_enabled(false, || {
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
                prefill_scratch(&budget_1024, 1024, 32_768)
            })
        });
        assert_eq!(
            paged_off_1024, expected_flat_1024,
            "MLX_QWEN4_PAGED=0 with indexer_budget=1024 must price full flat graph QSA scratch"
        );
        assert!(
            paged_off_1024 > paged_on_1024.saturating_add(256 << 20),
            "paged-off budget=1024 ({paged_off_1024}) must exceed paged-on tiled ({paged_on_1024}) by >256 MiB"
        );

        // Round-5 #1: non-BF16 activations (FP16/FP32 checkpoint) must price
        // full flat graph QSA scratch even with BF16 KV and CUDA fast enabled.
        let mut fp16_act = c.clone();
        fp16_act.activation_bf16 = false;
        assert_eq!(
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || prefill_scratch(
                &fp16_act, 1024, 32_768
            )),
            flat_baseline,
            "FP16/FP32 activation checkpoint must price full flat graph QSA scratch"
        );
        assert_eq!(
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || planned_prefill_chunk(
                &fp16_act
            )),
            mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK,
            "FP16/FP32 activation checkpoint must keep MAX_PREFILL_CHUNK"
        );

        // Round-5 #2 & Round-6 #3: incompatible paged pool geometries
        // (`indexer_compress_ratio=3` or `head_dim=160` rejected by
        // `PagedAttentionConfig::validate`) must fall back cleanly to flat KV.
        let mut ratio3 = c.clone();
        ratio3.indexer_compress_ratio = 3;
        ratio3.indexer_budget = 1536;
        assert!(
            !mlx_core::models::qwen4_exp::paged_backend_enabled_for_config(&ratio3),
            "CUDA must keep indexer_compress_ratio=3 on flat KV"
        );
        let mut hd160 = c.clone();
        hd160.head_dim = 160;
        assert!(
            !mlx_core::models::qwen4_exp::paged_backend_enabled_for_config(&hd160),
            "CUDA must keep unsupported pool head_dim=160 on flat KV"
        );

        // Round-6 #2: media/MRoPE turns (`allow_tiled=false`) must price full
        // graph QSA scratch even on flat CUDA with BF16 activations.
        assert_eq!(
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
                prefill_scratch_with_tiled(&c, 1024, 32_768, false)
            }),
            flat_baseline,
            "media turn (allow_tiled=false) must price full graph QSA scratch"
        );
    });
}

/// Round-2 High #1 regression: `load_plan::transient`, `planned_prefill_chunk`,
/// `Decoder::adopt_plan`, and `Decoder::prefill_rows_at` share one unified
/// chunk limit (default 4096 paged CUDA, override up to 8192), and runtime
/// `prefill_rows_at` strictly caps execution within `planned_scratch` even
/// under a tight ceiling or when `MLX_QWEN4_CUDA_FAST=0` triggers flat graph
/// fallback scratch.
#[test]
fn cuda_unified_prefill_chunk_respects_planned_scratch_ceiling() {
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let mut c = flash_next_config();
    c.kv_format = mlx_core::transformer::KvFormat::Bf16;

    with_tiled_cuda_prefill_scratch(true, || {
        // 1. Default paged CUDA chunk (4096) matches load_plan::transient and adopt_plan.
        let expected_default = if mlx_core::models::qwen4_exp::paged_backend_enabled_for_config(&c)
        {
            4096
        } else {
            8192
        };
        mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
            with_cuda_planned_prefill_chunk(None, || {
                assert_eq!(planned_prefill_chunk(&c), expected_default);
                let priced = mlx_core::models::qwen4_exp::load_plan::transient(&c, 65_536);
                assert_eq!(priced, prefill_scratch(&c, expected_default, 65_536));

                let (mut decoder, _) = super::super::tests::tiny_decoder();
                decoder.config = std::sync::Arc::new(c.clone());
                decoder.weights.plan.direct = true;
                decoder.adopt_plan(65_536, 65_536);
                assert_eq!(decoder.prefill_chunk_size, expected_default);
                assert_eq!(decoder.prefill_rows_at(0), expected_default);
                assert_eq!(decoder.planned_scratch, Some(priced));
            });

            // 2. Max chunk override (8192): load_plan and decoder stay unified,
            //    and a tight planned_scratch caps prefill_rows_at within budget.
            with_cuda_planned_prefill_chunk(Some(8192), || {
                assert_eq!(planned_prefill_chunk(&c), 8192);
                let priced_8k = mlx_core::models::qwen4_exp::load_plan::transient(&c, 65_536);
                assert_eq!(priced_8k, prefill_scratch(&c, 8192, 65_536));

                let (mut decoder, _) = super::super::tests::tiny_decoder();
                decoder.config = std::sync::Arc::new(c.clone());
                decoder.weights.plan.direct = true;
                decoder.adopt_plan(65_536, 65_536);
                assert_eq!(decoder.prefill_chunk_size, 8192);
                assert_eq!(decoder.prefill_rows_at(0), 8192);
                assert_eq!(decoder.planned_scratch, Some(priced_8k));

                let history = 32_768;
                let tight_budget = prefill_scratch(&c, 2048, history + 8192);
                decoder.planned_scratch = Some(tight_budget);
                let capped = decoder.prefill_rows_at(history);
                assert!(
                    (2048..8192).contains(&capped),
                    "expected 2048 <= capped < 8192, got {capped}"
                );
                assert_eq!(
                    capped % mlx_core::models::qwen4_exp::prefix_state::BLOCK_ROWS,
                    0
                );
                assert!(
                    prefill_scratch(&c, capped, history + capped) <= tight_budget,
                    "capped rows ({capped}) must stay within tight_budget ({tight_budget})"
                );
            });
        });

        // 3. Flat graph fallback (`MLX_QWEN4_CUDA_FAST=0`): a decoder whose
        //    planned_scratch was reserved for tiled 4096-row CUDA scratch must
        //    shrink prefill_rows_at so flat fallback scratch stays <= budget.
        let (decoder, tiled_budget) =
            mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
                with_cuda_planned_prefill_chunk(Some(4096), || {
                    let (mut d, _) = super::super::tests::tiny_decoder();
                    d.config = std::sync::Arc::new(c.clone());
                    d.weights.plan.direct = true;
                    d.adopt_plan(65_536, 65_536);
                    let budget = d.planned_scratch.unwrap();
                    assert_eq!(d.prefill_chunk_size, 4096);
                    (d, budget)
                })
            });
        mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(false, || {
            assert_eq!(
                planned_prefill_chunk(&c),
                mlx_core::models::qwen4_exp::MAX_PREFILL_CHUNK
            );
            let history = 65_536;
            assert!(
                prefill_scratch(&c, 4096, history + 4096) > tiled_budget,
                "flat fallback 4096-row scratch at 65k must exceed tiled 4096-row budget"
            );
            let capped = decoder.prefill_rows_at(history);
            assert!(
                capped < 4096,
                "prefill_rows_at must cap below 4096 under flat fallback scratch, got {capped}"
            );
            assert!(
                prefill_scratch(&c, capped, history + capped) <= tiled_budget,
                "flat fallback scratch at capped rows ({capped}) must fit planned_scratch ({tiled_budget})"
            );
        });
    });
}

/// Regression for RTX Spark N1X 118.49 GiB unified host: tiled CUDA BF16/INT8
/// 4096-row prefill scratch must not overcount Metal FP32/dense-SDPA scratch
/// (~6.16 GiB) and force `select_residency` out of 512/512 Direct mode into
/// Partial slots when DFlash2 + SSD cache are active beside 28.2 GiB live RAM.
#[test]
fn cuda_tiled_bf16_prefill_scratch_admits_direct_residency_on_spark_128gb() {
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let mut c = flash_next_config();
    c.kv_format = mlx_core::transformer::KvFormat::Bf16;
    c.activation_bf16 = true;

    with_tiled_cuda_prefill_scratch(true, || {
        mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
            with_cuda_planned_prefill_chunk(Some(4096), || {
                let scratch_64k = prefill_scratch(&c, 4096, 65_536);
                let scratch_256k = prefill_scratch(&c, 4096, 262_144);
                // Real peak is ~1.05 GiB; tiled estimate caps at `kTargetScratchFloats`
                // (64M floats = 256 MiB) by 64k and stays bounded through 256k
                // (vs ~6.16 GiB Metal FP32 overcount).
                assert!(
                    scratch_64k > gib(1.1) && scratch_64k < gib(1.75),
                    "expected tiled 4096-row scratch at 64k in 1.1..1.75 GiB, got {} MiB",
                    scratch_64k >> 20
                );
                assert!(
                    scratch_256k >= scratch_64k && scratch_256k < gib(1.75),
                    "expected tiled 4096-row scratch at 256k in [scratch_64k, 1.75 GiB), got {} MiB (64k={} MiB)",
                    scratch_256k >> 20,
                    scratch_64k >> 20
                );

                // Verify RTX Spark 118.49 GiB host with 28.2 GiB live memory,
                // DFlash2 draft (~1.08 GiB weights + lane), SSD staging (~0.25 GiB),
                // and 4 GiB margin still clears 73.1 GiB direct expert banks.
                let spark = HostMemory {
                    physical: gib(118.49),
                    free: gib(90.29),
                    anonymous: gib(28.2),
                    ..HostMemory::default()
                };
                // store_fixed (5.42) + draft_weights (0.50) + row_cache (1.62)
                // + disk_staging (0.24) + KV(64K) (1.55) + lane_state (1.01)
                // + states_reserve (0.33) + transient(4096, 64K) (~1.46)
                let anonymous_need =
                    gib(5.42 + 0.50 + 1.62 + 0.24 + 1.55 + 1.01 + 0.33) + scratch_64k;
                let gate = bank_gate(&spark, anonymous_need, DIRECT_MARGIN);
                assert!(
                    gate.bank_budget >= gib(73.15),
                    "Spark Direct residency bank_budget {:.2} GiB must clear 73.15 GiB banks (need {:.2} GiB)",
                    gate.bank_budget as f64 / (1u64 << 30) as f64,
                    anonymous_need as f64 / (1u64 << 30) as f64,
                );
            });
        });
    });
}

/// Fix 3 regression: at `total_blocks >= max_blocks`, `PoolCharge::bytes()`
/// omits `growth_copy_bytes` (`total * P / L`), so shrinking below `max_blocks`
/// re-enables the growth copy and can *increase* `PoolCharge::bytes()`.
/// `pool_release_requirements` must compute the exact `min_positive` release
/// to strictly beat `before` and `effective_want` to clear `shortfall`.
#[test]
fn pool_release_requirements_guards_max_blocks_growth_copy_cliff() {
    let full_layers = 12usize;
    let physical = 768 * 1024u64; // 768 KiB BF16 Flash Next block
    let max_blocks = 19_642u64;
    let shortfall = 500 * (1u64 << 20);

    // Off-cliff (`total < max`): shrinking monotonically lowers `PoolCharge::bytes()`.
    let off_cliff = PoolCharge {
        total_blocks: max_blocks - 1,
        max_blocks,
        physical_block_bytes: physical,
        growth_copy_bytes: (max_blocks - 1) * physical / full_layers as u64,
    };
    assert_eq!(
        pool_release_requirements(&off_cliff, full_layers, shortfall),
        (shortfall, 1)
    );
    assert_eq!(
        pool_release_requirements(&off_cliff, full_layers, 0),
        (0, 1)
    );

    // On-cliff (`total == max`): releasing `< min_positive` increases `PoolCharge::bytes()`,
    // releasing `min_positive` strictly decreases it, and releasing `effective_want`
    // clears the full `shortfall`.
    let on_cliff = PoolCharge {
        total_blocks: max_blocks,
        max_blocks,
        physical_block_bytes: physical,
        growth_copy_bytes: max_blocks * physical / full_layers as u64,
    };
    let before = on_cliff.bytes();
    assert_eq!(before, max_blocks * physical);
    assert_eq!(pool_release_requirements(&on_cliff, full_layers, 0), (0, 1));

    let (effective_want, min_positive) =
        pool_release_requirements(&on_cliff, full_layers, shortfall);
    assert!(
        min_positive > (1100 << 20),
        "expected Spark cliff min_positive > 1100 MiB, got {} MiB",
        min_positive >> 20
    );
    assert!(effective_want >= min_positive && effective_want > shortfall);

    let post_charge = |released: u64| {
        let new_pool = before.saturating_sub(released);
        new_pool.saturating_add(new_pool / full_layers as u64)
    };
    assert!(
        post_charge(min_positive - 1) >= before,
        "releasing min_positive - 1 must NOT beat the pre-shrink cliff charge"
    );
    assert!(
        post_charge(min_positive) < before,
        "releasing min_positive must strictly beat the pre-shrink cliff charge"
    );
    assert!(
        post_charge(effective_want) <= before.saturating_sub(shortfall),
        "releasing effective_want must reduce pool charge by at least shortfall"
    );
}

/// Codex Fix 1 regression: native CUDA BF16 paged QSA kernels (`qwen4_qsa_paged.cu.inc`)
/// rely on Ampere+ `cp.async` and BF16 Tensor Core instructions (SM 8.0+), so the SM
/// capability predicate must reject unknown / pre-Ampere GPUs (e.g. SM 7.5 Turing) and
/// accept SM 8.0+ (Ampere, Ada, Hopper, Blackwell).
#[test]
fn cuda_sm_supports_paged_qsa_requires_ampere_or_newer() {
    use mlx_core::models::qwen4_exp::cuda_sm_supports_paged_qsa;

    assert!(!cuda_sm_supports_paged_qsa(None));
    assert!(!cuda_sm_supports_paged_qsa(Some((6, 1))));
    assert!(!cuda_sm_supports_paged_qsa(Some((7, 0))));
    assert!(!cuda_sm_supports_paged_qsa(Some((7, 5))));
    assert!(cuda_sm_supports_paged_qsa(Some((8, 0))));
    assert!(cuda_sm_supports_paged_qsa(Some((8, 6))));
    assert!(cuda_sm_supports_paged_qsa(Some((8, 9))));
    assert!(cuda_sm_supports_paged_qsa(Some((9, 0))));
    assert!(cuda_sm_supports_paged_qsa(Some((12, 1))));
}

/// On Metal, compact Qwen4-35B-A3B (`H=2048, num_experts=256`) uses a 2048- or
/// 4096-token prefill window (`LaneShape.grid`). With native MTP enabled, the
/// encoded checkpoint `DraftCell` can carry up to `window` waiting BF16 hidden
/// rows plus 1 seed row. `encoded_state_bytes_for(c, window, true)` must cover
/// that full encoded `Cell` without overflowing `span` (unlike the legacy fixed
/// 1024-row span).
#[test]
fn encoded_state_bytes_for_covers_compact_2048_and_4096_mtp_draft_cells() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen4_exp::prefix_disk;
    use mlx_core::models::qwen4_exp::prefix_state::{Cell, DraftCell, LayerCell, RecurrentCell};

    let mut c = flash_next_config();
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.ple_layer_ids = vec![1];

    let width = (c.hc_count * c.hidden_size) as i64;
    let qkv_width = (2 * c.linear_num_key_heads * c.linear_key_head_dim
        + c.linear_num_value_heads * c.linear_value_head_dim) as i64;
    let conv_hist = (c.linear_conv_kernel_dim.saturating_sub(1)) as i64;
    let nh = c.linear_num_value_heads as i64;
    let vd = c.linear_value_head_dim as i64;
    let kd = c.linear_key_head_dim as i64;
    let block = mlx_core::array::state_codec::STATE_CODEC_BLOCK as i64;
    let ple_hist = (c.ple_conv_kernel_size.saturating_sub(1)) as i64;

    let conv_template = MxArray::zeros(&[conv_hist, qkv_width], Some(DType::BFloat16)).unwrap();
    let rec_template = if !mlx_core::models::qwen4_exp::decoder::prefix_state_fp32_enabled()
        && c.linear_key_head_dim > 0
        && c.linear_key_head_dim
            .is_multiple_of(mlx_core::array::state_codec::STATE_CODEC_BLOCK)
    {
        RecurrentCell::Int8 {
            codes: MxArray::zeros(&[1, nh, vd, kd], Some(DType::Int8)).unwrap(),
            scales: MxArray::zeros(&[1, nh, vd, kd / block], Some(DType::BFloat16)).unwrap(),
        }
    } else {
        RecurrentCell::F32(MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32)).unwrap())
    };
    let ple_template = MxArray::zeros(&[ple_hist, width], Some(DType::BFloat16)).unwrap();
    let seed = MxArray::zeros(&[1, 1, width], Some(DType::BFloat16)).unwrap();

    let span_1024 = encoded_state_bytes_for(&c, 1024, true) as usize;
    let staging_1024 = disk_staging_bytes_for(&c, 1024, true);

    for window in [2048usize, 4096usize] {
        let layers: Vec<LayerCell> = (0..c.num_hidden_layers)
            .map(|i| LayerCell {
                conv: c.linear(i).then(|| conv_template.clone()),
                recurrent: c.linear(i).then(|| rec_template.clone()),
                ple_conv: c.ple_layer_ids.contains(&i).then(|| ple_template.clone()),
                index_blocks: if c.linear(i) {
                    0
                } else {
                    window / c.indexer_compress_ratio
                },
            })
            .collect();
        let waiting = MxArray::zeros(&[1, window as i64, width], Some(DType::BFloat16)).unwrap();
        let cell = Cell {
            grid: window,
            layers,
            draft: Some(DraftCell {
                segments: Vec::new(),
                waiting: Some(waiting),
                seed: seed.clone(),
            }),
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };

        let encoded = prefix_disk::encoded_len(&cell);
        let span = encoded_state_bytes_for(&c, window, true) as usize;
        assert!(
            encoded > span_1024,
            "window={window} MTP DraftCell ({encoded} B) must exceed legacy 1024-row span ({span_1024} B)"
        );
        assert!(
            encoded <= span,
            "window={window} MTP DraftCell ({encoded} B) must fit inside encoded_state_bytes_for ({span} B)"
        );
        let mut legacy_buf = vec![0u8; span_1024];
        assert!(
            !prefix_disk::encode_cell_into(&cell, &mut legacy_buf).unwrap(),
            "legacy 1024-row span must overflow on window={window} MTP DraftCell"
        );
        let mut sized_buf = vec![0u8; span];
        assert!(
            prefix_disk::encode_cell_into(&cell, &mut sized_buf).unwrap(),
            "encoded_state_bytes_for span ({span} B) must encode window={window} MTP DraftCell without overflow"
        );
        assert!(
            disk_staging_bytes_for(&c, window, true) > staging_1024,
            "disk_staging_bytes_for must scale up for window={window} MTP"
        );
    }
}

/// On BF16 paged Metal configs, `prefill_scratch` uses the bounded Metal paged
/// QSA formula (`kMaxScoreFloats = 64 MiB` cap), staying constant at ~344 MiB
/// across 64K, 256K, and 1M context lengths while still falling back to legacy
/// graph scratch when `allow_tiled = false` or `activation_bf16 = false`.
#[test]
fn metal_tiled_prefill_scratch_is_bounded_across_64k_to_1m_context() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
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
    c.ple_layer_ids = vec![1];
    c.kv_format = mlx_core::transformer::KvFormat::Int8;
    c.activation_bf16 = true;

    let legacy_64k = prefill_scratch(&c, 1024, 65_536);
    let legacy_256k = prefill_scratch(&c, 1024, 262_144);
    assert!(legacy_256k > legacy_64k * 2);

    with_tiled_metal_prefill_scratch(true, || {
        let s_64k = prefill_scratch(&c, 1024, 65_536);
        let s_256k = prefill_scratch(&c, 1024, 262_144);
        let s_1m = prefill_scratch(&c, 1024, 1_048_576);
        assert_eq!(
            s_64k, s_256k,
            "Metal tiled QSA scratch must not grow from 64K to 256K"
        );
        assert_eq!(
            s_64k, s_1m,
            "Metal tiled QSA scratch must not grow from 64K to 1M"
        );
        assert!(
            ((330 << 20)..=(370 << 20)).contains(&s_64k),
            "expected ~344 MiB Metal tiled scratch at T=1024, got {} MiB",
            s_64k >> 20
        );
        // `allow_tiled = false` (non-tiled / CUDA M-RoPE fallback) and non-BF16 activations keep legacy formula.
        assert_eq!(
            prefill_scratch_with_tiled(&c, 1024, 65_536, false),
            legacy_64k
        );
        let mut fp16 = c.clone();
        fp16.activation_bf16 = false;
        assert_eq!(prefill_scratch(&fp16, 1024, 65_536), legacy_64k);
    });
}

/// Codex #1 regression: on Metal with a 32-token paged pool, media/M-RoPE turns
/// stay on the tiled QSA prefill path (explicit rotary tables support M-RoPE),
/// so `prefill_window_within_mode(..., allow_tiled = true)` and
/// `Decoder::prefill_rows_at` keep the full 1024-row chunk instead of collapsing
/// to 64 rows under the ~344 MiB tiled budget, while `allow_tiled = false`
/// (non-tiled / CUDA M-RoPE fallback) drops to 64 rows.
#[test]
fn metal_media_mrope_keeps_tiled_prefill_window_within_planned_scratch() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let mut c = flash_next_config();
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 2;
    c.head_dim = 256;
    c.indexer_compress_ratio = 4;
    c.indexer_n_heads = 4;
    c.indexer_head_dim = 128;
    c.indexer_budget = 2048;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.linear_num_value_heads = 32;
    c.ple_embed_dim = 2048;
    c.ple_layer_ids = vec![1];
    c.kv_format = mlx_core::transformer::KvFormat::Int8;
    c.activation_bf16 = true;

    with_tiled_metal_prefill_scratch(true, || {
        let planned = prefill_scratch_with_tiled(&c, 1024, 65_536, true);
        assert!(
            ((330 << 20)..=(370 << 20)).contains(&planned),
            "expected ~344 MiB planned Metal tiled scratch, got {} MiB",
            planned >> 20
        );
        assert_eq!(
            prefill_window_within_mode(&c, 1024, planned, 65_536, true),
            1024,
            "Metal media/M-RoPE (`allow_tiled = true`) must keep full 1024-row chunk"
        );
        assert_eq!(
            prefill_window_within_mode(&c, 1024, planned, 65_536, false),
            64,
            "non-tiled / CUDA M-RoPE fallback (`allow_tiled = false`) must shrink to 64 rows"
        );

        let (mut decoder, _) = super::super::tests::tiny_decoder();
        decoder.config = std::sync::Arc::new(c.clone());
        decoder.weights.plan.direct = true;
        decoder.prefill_window_pin = Some(1024);
        decoder.adopt_plan(65_536, 65_536);
        decoder.planned_scratch = Some(planned);
        decoder.rope_delta = -8;
        assert!(decoder.has_media_rope());
        assert!(
            decoder.metal_media_tiled_qsa_eligible(),
            "Metal paged decoder with block_size == 32 must be eligible for tiled media QSA"
        );
        assert_eq!(
            decoder.prefill_rows_at(64_512),
            1024,
            "Metal decoder with M-RoPE must keep 1024-row chunks in prefill_rows_at"
        );

        decoder.paged = None;
        assert!(
            !decoder.metal_media_tiled_qsa_eligible(),
            "decoder without a 32-row paged adapter must not claim Metal tiled media QSA"
        );
        assert_eq!(
            decoder.prefill_rows_at(64_512),
            64,
            "without a paged adapter, M-RoPE falls back to legacy scratch and shrinks to 64 rows"
        );
    });
}

/// Codex #2 regression: Metal tiled QSA scratch must price uncapped `topk`
/// (`indexer_budget / ratio`), `scores` (`max(64 MiB, 8 * score_stride * 4)`),
/// and the `entries` block-list workspace (`total_tiles * block_stride * 4`)
/// so wide `indexer_budget` configs never underreserve.
#[test]
fn metal_tiled_prefill_scratch_prices_uncapped_topk_and_entries_workspace() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let mut base = flash_next_config();
    base.hidden_size = 2048;
    base.num_hidden_layers = 40;
    base.num_key_value_heads = 2;
    base.head_dim = 256;
    base.indexer_compress_ratio = 4;
    base.indexer_n_heads = 4;
    base.indexer_head_dim = 128;
    base.num_experts = 256;
    base.num_experts_per_tok = 8;
    base.moe_intermediate_size = 512;
    base.shared_expert_intermediate_size = 512;
    base.linear_num_value_heads = 32;
    base.ple_embed_dim = 2048;
    base.ple_layer_ids = vec![1];
    base.kv_format = mlx_core::transformer::KvFormat::Int8;
    base.activation_bf16 = true;

    with_tiled_metal_prefill_scratch(true, || {
        for (num_heads, tile_rows) in [(16usize, 4u64), (24usize, 8u64)] {
            for (budget, tokens, context) in [
                (2_048usize, 1024usize, 65_536usize),
                (16_384usize, 1024usize, 262_144usize),
                (524_288usize, 4096usize, 1_048_576usize),
            ] {
                let mut c = base.clone();
                c.num_attention_heads = num_heads;
                c.indexer_budget = budget;

                let scratch = prefill_scratch_with_tiled(&c, tokens, context, true);
                let ratio = c.indexer_compress_ratio as u64;
                let t = tokens as u64;
                let topk = (budget as u64 / ratio).max(1);
                let total_tiles = t.div_ceil(tile_rows);
                let total_blocks = (context as u64).div_ceil(ratio);
                let score_stride = total_blocks.max(1).next_multiple_of(32);
                let scores_bytes = (64u64 << 20).max(8 * score_stride * 4);
                let selected_bytes = t * topk * 4;
                let block_stride = total_blocks.min(tile_rows * (topk + 1));
                let entries_bytes = total_tiles * block_stride.max(1) * 4;
                let kernel_floor = scores_bytes + selected_bytes + entries_bytes;

                assert!(
                    scratch >= kernel_floor,
                    "heads={num_heads} budget={budget} T={tokens} ctx={context}: scratch ({scratch}) must cover scores+selected+entries ({kernel_floor})"
                );
                if budget == 524_288 && tokens == 4096 && context == 1_048_576 {
                    // `selected` alone is 2 GiB (4096 * 131072 * 4) and `entries` adds
                    // 1 GiB (heads=16) or 512 MiB (heads=24) on top of 64 MiB `scores`.
                    assert!(
                        scratch > (2u64 << 30) + entries_bytes,
                        "wide budget={budget} must reserve > 2 GiB selected + entries, got {} MiB",
                        scratch >> 20
                    );
                }
            }
        }
    });
}

/// macOS Metal "ignore other apps" policy: on a 36 GiB M3 Pro with 17.71 GiB
/// of other apps open, `direct_gate`, `admit_direct`, `admit`, and
/// `check_growth_headroom` guard only against our own process/device budget
/// while still recording `host.non_reclaimable()` for telemetry and refusing
/// allocations that exceed our own `physical - DIRECT_MARGIN` budget.
#[test]
fn macos_metal_policy_ignores_other_apps_and_guards_own_budget() {
    let busy_m3_pro = HostMemory {
        physical: 36 << 30,
        free: 512 << 20,
        file: 512 << 20,
        anonymous: 12_000_000_000,
        purgeable: 0,
        wired: 5_000_000_000,
        compressor: 2_015_000_000, // ~17.71 GiB non-reclaimable
        ..HostMemory::default()
    };
    let _host = scoped_test_host(busy_m3_pro);
    let _ignore = scoped_ignore_other_apps_host_memory(true);

    assert!(ignores_other_apps_host_memory());

    // `direct_gate` ignores other apps' 17.71 GiB, keeps physical - 4 GiB - anon.
    let mut plan = plan_without_snapshot();
    plan.physical_bytes = Some(busy_m3_pro.physical);
    let anon_need = 6 << 30;
    let banks = 20 << 30;
    direct_gate(&mut plan, anon_need, banks).expect("direct_gate must pass ignoring other apps");
    assert_eq!(plan.bank_budget, (36 << 30) - DIRECT_MARGIN - anon_need);
    assert_eq!(plan.live_non_reclaimable, busy_m3_pro.non_reclaimable());

    // Still refuses when banks exceed `physical - DIRECT_MARGIN - anon_need`.
    assert!(direct_gate(&mut plan, anon_need, 27 << 30).is_err());

    // `admit_direct` and `admit` pass despite `host.available() == 1 GiB`
    // and still refuse requests exceeding `physical - DIRECT_MARGIN`.
    admit_direct(20 << 30).expect("admit_direct must ignore other apps' RAM");
    admit(2 << 30).expect("admit must ignore other apps' RAM");
    assert!(admit_direct(33 << 30).is_err());
    assert!(admit(33 << 30).is_err());

    // `check_growth_headroom` returns Ok despite low `host.available()`.
    check_growth_headroom(true).unwrap();
    check_growth_headroom(false).unwrap();
}

/// Codex Round 2 Finding 2 regression: native Metal tiled QSA prefill capability
/// check must confirm all required `paged_attn.metallib` symbols on a real Metal
/// host for both 16-head and 24-head Int8/BF16 configs, reject unsupported head
/// counts, and force full graph QSA scratch + `metal_media_tiled_qsa_eligible() == false`
/// whenever the loaded metallib lacks the required tiled QSA symbols.
#[cfg(target_os = "macos")]
#[test]
fn metal_sparse_qsa_prefill_supported_matches_metallib_and_gates_scratch() {
    if !mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }

    // Real `paged_attn.metallib` exports every tiled QSA prefill symbol for
    // both 16-head (g8) and 24-head (g12) in both Int8 and BF16 KV modes.
    for heads in [16i32, 24] {
        for is_int8 in [true, false] {
            assert!(
                mlx_core::kernels::qwen4::metal::sparse_qsa_prefill_supported(heads, is_int8),
                "paged_attn.metallib must support tiled QSA prefill for heads={heads} is_int8={is_int8}"
            );
        }
    }
    assert!(
        !mlx_core::kernels::qwen4::metal::sparse_qsa_prefill_supported(8, true),
        "unsupported head count must report unsupported"
    );
    assert!(
        !mlx_core::kernels::qwen4::metal::sparse_qsa_prefill_supported(32, false),
        "unsupported head count must report unsupported"
    );

    let mut c = flash_next_config();
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 2;
    c.head_dim = 256;
    c.indexer_compress_ratio = 4;
    c.indexer_n_heads = 4;
    c.indexer_head_dim = 128;
    c.indexer_budget = 2048;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.linear_num_value_heads = 32;
    c.ple_embed_dim = 2048;
    c.ple_layer_ids = vec![1];
    c.kv_format = mlx_core::transformer::KvFormat::Int8;
    c.activation_bf16 = true;

    let legacy_256k = prefill_scratch_with_tiled(&c, 1024, 262_144, false);
    assert!(
        legacy_256k >= (1u64 << 30),
        "full graph QSA scratch at 256K must be >= 1 GiB, got {} MiB",
        legacy_256k >> 20
    );

    with_tiled_metal_prefill_scratch(true, || {
        let tiled_256k = prefill_scratch_with_tiled(&c, 1024, 262_144, true);
        assert!(
            tiled_256k < (400u64 << 20),
            "tiled Metal QSA scratch should stay bounded (< 400 MiB), got {} MiB",
            tiled_256k >> 20
        );

        // Simulate a stale/mismatched metallib missing tiled QSA symbols.
        with_metal_qsa_native_supported(Some(false), || {
            let fallback_256k = prefill_scratch_with_tiled(&c, 1024, 262_144, true);
            assert_eq!(
                fallback_256k, legacy_256k,
                "mismatched metallib must reserve full graph QSA scratch"
            );
            assert!(
                fallback_256k >= (1u64 << 30),
                "mismatched metallib scratch must be >= 1 GiB, got {} MiB",
                fallback_256k >> 20
            );

            let (mut decoder, _) = super::super::tests::tiny_decoder();
            decoder.config = std::sync::Arc::new(c.clone());
            decoder.weights.plan.direct = true;
            decoder.prefill_window_pin = Some(1024);
            decoder.adopt_plan(65_536, 65_536);
            decoder.planned_scratch = Some(tiled_256k);
            decoder.rope_delta = -8;
            assert!(decoder.has_media_rope());
            assert!(
                !decoder.metal_media_tiled_qsa_eligible(),
                "mismatched metallib must mark Metal media tiled QSA ineligible"
            );
            assert_eq!(
                decoder.prefill_rows_at(64_512),
                64,
                "mismatched metallib must shrink prefill_rows_at to fit legacy graph scratch"
            );
        });
    });
}

/// `live_state_room` stays positive under 4+ active subagents while the live
/// KV pool is small, preserves 1:1 linearity in `dynamic_budget_bytes` and
/// `-held`, and leaves static `memory::state_room` unchanged.
#[test]
fn live_state_room_stays_positive_under_four_subagents_with_small_live_pool() {
    let c = flash_next_config();
    let pool_small = PoolCharge {
        total_blocks: 64,
        max_blocks: 8_192,
        physical_block_bytes: 423_936,
        growth_copy_bytes: 64 * 423_936 / 12,
    };
    let pool_full = PoolCharge {
        total_blocks: 8_192,
        max_blocks: 8_192,
        physical_block_bytes: 423_936,
        growth_copy_bytes: 0,
    };
    let held_4_rows = 4 * row_state_bytes(&c);
    let transient = 5_746_196_480u64;
    let tight_dynamic = transient + pool_full.bytes() + 2 * row_state_bytes(&c);
    assert_eq!(
        state_room(tight_dynamic, transient, &pool_small, held_4_rows),
        0,
        "legacy static state_room must remain unchanged and charge max_blocks"
    );
    let live_room = live_state_room(tight_dynamic, transient, &pool_small, held_4_rows);
    assert!(
        live_room > 2u64 << 30,
        "live_state_room with small live pool must stay generously positive under 4 subagents (got {live_room} B)"
    );
    let delta = 123_456_789u64;
    assert_eq!(
        live_state_room(tight_dynamic + delta, transient, &pool_small, held_4_rows),
        live_room + delta,
        "live_state_room must remain 1:1 linear in dynamic_budget_bytes"
    );
    assert_eq!(
        live_state_room(tight_dynamic, transient, &pool_small, held_4_rows + delta),
        live_room - delta,
        "live_state_room must remain 1:1 linear in -held"
    );
    assert_eq!(
        live_state_room(tight_dynamic, transient, &pool_full, row_state_bytes(&c)),
        state_room(tight_dynamic, transient, &pool_full, row_state_bytes(&c)),
        "at total_blocks == max_blocks, live_state_room matches state_room"
    );
}
