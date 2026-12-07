// Store v1 gates.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::super::test_fixture::{Npz, TinyGguf, fixture, read};
use super::super::tests::{case_ids, mode_of, run, split, tiny};
use mlx_core::array::alloc::OutLayout;
use mlx_core::array::{DType, MxArray, get_active_memory, get_cache_memory, set_cache_limit};
use mlx_core::models::deepseek_v41::attention::FakeQuant;
use mlx_core::models::deepseek_v41::block::{set_test_chunk_rows, set_test_read_ahead_rows};
use mlx_core::models::deepseek_v41::config::DeepseekV41Config;
use mlx_core::models::deepseek_v41::engram::{EngramRows, ResidentTable};
use mlx_core::models::deepseek_v41::engram_hash::EngramHasher;
use mlx_core::models::deepseek_v41::model::{Model, Session, Trace};
use mlx_core::models::deepseek_v41::moe::ExpertBank;
use mlx_core::models::deepseek_v41::rows::PreadTable;
use mlx_core::models::deepseek_v41::store::*;
use mlx_core::utils::gguf_cpu_repack::decode_affine_band_into;
use mlx_core::utils::gguf_gpu::RepackDst;

struct ReadAheadGuard;
impl ReadAheadGuard {
    fn set(rows: usize) -> Self {
        set_test_read_ahead_rows(rows);
        Self
    }
}
impl Drop for ReadAheadGuard {
    fn drop(&mut self) {
        set_test_read_ahead_rows(0);
    }
}

struct ChunkRowsGuard;
impl ChunkRowsGuard {
    fn set(rows: usize) -> Self {
        set_test_chunk_rows(rows);
        Self
    }
}
impl Drop for ChunkRowsGuard {
    fn drop(&mut self) {
        set_test_chunk_rows(0);
    }
}

struct ResidentRefs {
    c1: Vec<u32>,
    c2: Vec<u32>,
    c3: Vec<u32>,
}

/// Bitwise resident reference logits (`tiny(..., affine=true)`) cached once
/// per mode across store tests.
fn resident_ref_bits(mode: &str, case: &str) -> &'static [u32] {
    static FP32_ON: OnceLock<ResidentRefs> = OnceLock::new();
    static BF16_ON: OnceLock<ResidentRefs> = OnceLock::new();
    let cell = match mode {
        "fp32_on" => &FP32_ON,
        "bf16_on" => &BF16_ON,
        other => panic!("unexpected cached resident mode {other}"),
    };
    let refs = cell.get_or_init(|| {
        let g = TinyGguf::open();
        let npz = Npz::oracle();
        let (act, fq) = mode_of(mode);
        let resident = tiny(&g, act, fq, true);
        let eval = |c: &str| bits(&run(&resident, &case_ids(npz, c), &split(c)).0);
        ResidentRefs {
            c1: eval("c1"),
            c2: eval("c2"),
            c3: eval("c3"),
        }
    });
    match case {
        "c1" => &refs.c1,
        "c2" => &refs.c2,
        "c3" => &refs.c3,
        other => panic!("unexpected case {other}"),
    }
}

struct LiveCacheRun {
    slots: usize,
    n_layers: usize,
    n_routed_experts: usize,
    steps: Vec<mlx_core::moe_stream::replay::Step>,
    uses: usize,
    hits: usize,
    reads: usize,
}

fn collect_steps(traces: &[Trace], steps: &mut Vec<mlx_core::moe_stream::replay::Step>) {
    for t in traces {
        for (layer, r) in t.routes.iter().enumerate() {
            steps.push(mlx_core::moe_stream::replay::Step {
                layer,
                rows: r.rows(),
                ids: r.ids.clone(),
            });
        }
    }
}

/// Runs `fp32_on` across `S in {0, 1, 6, 16, 64}` on `c1` + `c2` once and
/// shares the verified live traces with `tiny_cache_replay_matches_live`.
fn fp32_cache_runs() -> &'static [LiveCacheRun] {
    static RUNS: OnceLock<Vec<LiveCacheRun>> = OnceLock::new();
    RUNS.get_or_init(|| {
        let npz = Npz::oracle();
        let mut out = Vec::new();
        for slots in [0usize, 1, 6, 16, 64] {
            let store = cached_store("fp32_on", slots);
            assert_eq!(store.cache_slots(), slots);
            let mut steps = Vec::new();
            for case in ["c1", "c2"] {
                let before = store.bank.stats();
                let (got, traces) = run(&store.model, &case_ids(npz, case), &split(case));
                let st = store.bank.stats();
                assert_eq!(
                    bits(&got),
                    resident_ref_bits("fp32_on", case),
                    "fp32_on S={slots} {case}: cache != staging-only"
                );
                store.bank.with_cache_dir(|c| c.check()).unwrap();
                pool_ok(case);
                println!(
                    "fp32_on S={slots} {case}: bitwise; uses {} hits {} reads {} occupied {}",
                    st.uses - before.uses,
                    st.hits - before.hits,
                    st.slots - before.slots,
                    store.bank.with_cache_dir(|c| c.occupied())
                );
                collect_steps(&traces, &mut steps);
            }
            let st = store.bank.stats();
            // one decode token wants up to 6 experts x 8 layers = 48 slots:
            // smaller LRU caches thrash (0 hits), 64 must hit
            if slots == 64 {
                assert!(st.hits > 0, "fp32_on S={slots}: decode never hit the cache");
            }
            assert_eq!(store.bank.with_cache_dir(|c| c.occupied()), slots.min(96));
            let cfg = &store.model.cfg;
            out.push(LiveCacheRun {
                slots,
                n_layers: cfg.n_layers,
                n_routed_experts: cfg.n_routed_experts,
                steps,
                uses: st.uses,
                hits: st.hits,
                reads: st.slots,
            });
        }
        out
    })
}

struct LivePrefetchRun {
    slots: usize,
    pm: bool,
    n_layers: usize,
    n_routed_experts: usize,
    steps: Vec<mlx_core::moe_stream::replay::Step>,
    uses: usize,
    hits: usize,
    reads: usize,
    prefetch_unused: usize,
}

fn run_prefetch_case(mode: &str, slots: usize, pm: bool) -> LivePrefetchRun {
    let _ra = ReadAheadGuard::set(2);
    let npz = Npz::oracle();
    let s = cached_store(mode, slots);
    s.bank.rebuild_staging(slots, 2).unwrap();
    s.bank.set_prefetch(pm);
    assert_eq!(s.bank.staging_layers(), 2);

    let mut steps = Vec::new();
    let c1 = case_ids(npz, "c1");
    let (got_c1, tr_c1) = run(&s.model, &c1, &split("c1"));
    let st_c1 = s.bank.stats();
    let used: usize = tr_c1[0]
        .routes
        .iter()
        .map(|r| r.ids.iter().collect::<BTreeSet<_>>().len())
        .sum();
    assert_eq!(
        st_c1.slots,
        used + st_c1.prefetch_unused,
        "{mode} S={slots} prefetch {pm}: reads {} != used {used} + unused prefetch {}",
        st_c1.slots,
        st_c1.prefetch_unused
    );
    assert!(st_c1.prefetch_unused <= st_c1.prefetch_slots);
    assert_eq!(st_c1.prefetch_slots > 0, pm, "prefetch {pm}");
    assert_eq!(
        bits(&got_c1),
        resident_ref_bits(mode, "c1"),
        "{mode} S={slots} prefetch {pm} c1: 2 staging layers != 1"
    );
    collect_steps(&tr_c1, &mut steps);

    let (got_c2, tr_c2) = run(&s.model, &case_ids(npz, "c2"), &split("c2"));
    assert_eq!(
        bits(&got_c2),
        resident_ref_bits(mode, "c2"),
        "{mode} S={slots} prefetch {pm} c2: 2 staging layers != 1"
    );
    collect_steps(&tr_c2, &mut steps);

    s.bank.with_cache_dir(|c| c.check()).unwrap();
    assert_eq!(s.bank.reads_in_flight(), 0);
    pool_ok(mode);
    println!(
        "{mode} S={slots} prefetch {pm}: bitwise; cold c1 reads {} = used {used} + unused {} (prefetched {}, copied {})",
        st_c1.slots, st_c1.prefetch_unused, st_c1.prefetch_slots, st_c1.promoted
    );
    let st = s.bank.stats();
    let cfg = &s.model.cfg;
    LivePrefetchRun {
        slots,
        pm,
        n_layers: cfg.n_layers,
        n_routed_experts: cfg.n_routed_experts,
        steps,
        uses: st.uses,
        hits: st.hits,
        reads: st.slots,
        prefetch_unused: st.prefetch_unused,
    }
}

/// Runs `fp32_on` across `S in {0, 6, 64}` x `pm in {false, true}` on `c1` +
/// `c2` once and shares the verified live traces with
/// `tiny_replay_two_staging_layers`.
fn fp32_prefetch_runs() -> &'static [LivePrefetchRun] {
    static RUNS: OnceLock<Vec<LivePrefetchRun>> = OnceLock::new();
    RUNS.get_or_init(|| {
        let mut out = Vec::new();
        for slots in [0usize, 6, 64] {
            for pm in [false, true] {
                out.push(run_prefetch_case("fp32_on", slots, pm));
            }
        }
        out
    })
}

fn tiny_store(mode: &str) -> Store {
    tiny_dense(mode, DenseMode::Exact)
}

fn tiny_dense(mode: &str, dense: DenseMode) -> Store {
    let (act, fq) = mode_of(mode);
    Store::open_dense(&[fixture("tiny-q8_0.gguf")], act, fq, CachePlan::Off, dense).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Store (pread dense, streamed experts, pread engram rows) == the
/// resident model on the same affine dense values: bitwise logits for a
/// prefill (c1), a decode (c3) and a chunked split (c2).
#[test]
fn tiny_store_matches_resident() {
    let npz = Npz::oracle();
    for mode in ["fp32_on", "bf16_on"] {
        let store = tiny_store(mode);
        for case in ["c1", "c2", "c3"] {
            let ids = case_ids(npz, case);
            let want = resident_ref_bits(mode, case);
            let before = store.bank.stats();
            let (got, traces) = run(&store.model, &ids, &split(case));
            let after = store.bank.stats();
            assert_eq!(bits(&got), want, "{case} {mode}: store != resident");
            let used: usize = traces
                .iter()
                .flat_map(|t| t.routes.iter())
                .map(|r| r.ids.iter().collect::<BTreeSet<_>>().len())
                .sum();
            assert!(after.slots > before.slots && after.slots - before.slots <= used);
            println!(
                "{case} {mode}: bitwise; {} slot reads, {} B",
                after.slots - before.slots,
                after.bytes - before.bytes
            );
        }
    }
}

/// A gather whose slot holds another layer's expert panics (`assert!`).
#[test]
fn stale_tag_panics() {
    let npz = Npz::oracle();
    let store = tiny_store("fp32_on");
    run(&store.model, &case_ids(npz, "c1"), &[24]);
    let last = store.model.cfg.n_layers - 1;
    assert!(store.bank.tags().iter().flatten().all(|&(l, _)| l == last));
    store.bank.skip_fill.store(true, Ordering::Relaxed);
    let mut sess = store.model.new_session();
    let out = catch_unwind(AssertUnwindSafe(|| {
        store.model.forward(&mut sess, &[5], None, None)
    }));
    let Err(msg) = out else {
        panic!("stale gather must panic");
    };
    let msg = msg.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(msg.contains("stale slot"), "{msg}");
}

/// Outputs evaluated before a refill keep their values; the refilled slots
/// give the new layer's experts, both bitwise to whole-tensor banks.
#[test]
fn refill_after_eval_is_safe() {
    let g = TinyGguf::open();
    let store = tiny_store("fp32_on");
    let (w, s) = store.bank.arrays(0).unwrap();
    let streamed = ExpertBank {
        weight: w,
        scales: s,
    };
    let k = g.raw("blk.0.ffn_gate_exps.weight").0.mlx_shape()[2];
    let x: Vec<f32> = (0..3 * k)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
        .collect();
    let x = MxArray::from_float32(&x, &[3, 1, 1, k]).unwrap();
    let ids = MxArray::from_uint32(&[0, 5, 11], &[3, 1]).unwrap();
    let resident = |l: usize| {
        let (info, raw) = g.raw(&format!("blk.{l}.ffn_gate_exps.weight"));
        read(
            &ExpertBank::from_mxfp4(info, &raw)
                .unwrap()
                .gather(&x, &ids)
                .unwrap(),
        )
    };
    store.bank.fill(0, &[0, 5, 11]).unwrap();
    let out0 = streamed.gather(&x, &ids).unwrap();
    out0.eval();
    let first = read(&out0);
    store.bank.fill(1, &[0, 5, 11]).unwrap();
    store.bank.assert_tags(1, &[0, 5, 11]);
    let out1 = read(&streamed.gather(&x, &ids).unwrap());
    assert_eq!(bits(&first), bits(&resident(0)));
    assert_eq!(bits(&read(&out0)), bits(&first), "evaluated output changed");
    assert_eq!(bits(&out1), bits(&resident(1)));
    assert_ne!(bits(&out1), bits(&first));
}

/// Engram rows by pread == the resident table; a row outside its column's
/// `[offset, offset + prime)` is refused.
#[test]
fn row_range_checked() {
    let (g, npz) = (TinyGguf::open(), Npz::oracle());
    let cfg = DeepseekV41Config::from_gguf(&g.gguf).unwrap();
    let ec = cfg.engram.as_ref().unwrap();
    let (info, raw) = g.raw(ENGRAM_TABLE);
    let info = info.clone();
    let path = fixture("tiny-q8_0.gguf");
    let t = PreadTable::open(&path, g.gguf.data_offset, &info, ec).unwrap();
    let resident = ResidentTable::new(raw, ec.head_dim).unwrap();
    let h = EngramHasher::new(ec).unwrap();
    let (n, cols) = (h.n_layers(), h.n_cols());
    let rows = h.rows(&case_ids(npz, "c1"), 0);
    for e in 0..n {
        let ids: Vec<u32> = rows
            .chunks(n * cols)
            .flat_map(|p| p[e * cols..(e + 1) * cols].iter().copied())
            .collect();
        let got = t.rows(e, &ids).unwrap();
        assert_eq!(bits(&got), bits(&resident.rows(e, &ids).unwrap()));
        let mut bad = ids[..cols].to_vec();
        bad[0] = ec.head_offsets[e * cols + 1] as u32;
        assert!(t.rows(e, &bad).is_err(), "row of column 1 in column 0");
        bad[0] = ec.head_offsets[e * cols] as u32 - u32::from(e > 0);
        if e > 0 {
            assert!(t.rows(e, &bad).is_err(), "row below column 0");
        }
        assert!(t.rows(e, &ids[..cols - 1]).is_err(), "partial position");
    }
}

fn cached_store(mode: &str, slots: usize) -> Store {
    let (act, fq) = mode_of(mode);
    Store::open_dense(
        &[fixture("tiny-q8_0.gguf")],
        act,
        fq,
        CachePlan::Slots {
            cache: slots,
            staging: 1,
        },
        DenseMode::Exact,
    )
    .unwrap()
}

/// Logits of `ids` fed in calls of `sizes` on `sess`.
fn calls(store: &Store, sess: &mut Session, ids: &[u32], sizes: &[usize]) -> Vec<f32> {
    let (mut out, mut at) = (Vec::new(), 0);
    for &n in sizes {
        out.extend(read(
            &store
                .model
                .forward(sess, &ids[at..at + n], None, None)
                .unwrap(),
        ));
        at += n;
    }
    out
}

fn pool_ok(what: &str) {
    let c = get_cache_memory();
    assert!(
        c <= 2.0 * (1u64 << 30) as f64,
        "{what}: MLX cache {c} B > 2 GiB"
    );
}

/// Cache sizes 1 / 6 / 16 / 64 slots (12 experts x 8 layers = 96 pairs;
/// 1-16 exercise victims and the staging fallback, 64 hits):
/// logits bitwise == the staging-only store for c1, c2 run one
/// after another on one store (later cases start from a warm cache).
#[test]
fn tiny_cache_bitwise_any_size() {
    let _ = fp32_cache_runs();
    let npz = Npz::oracle();
    let slots = 64usize;
    let store = cached_store("bf16_on", slots);
    assert_eq!(store.cache_slots(), slots);
    for case in ["c1", "c2"] {
        let before = store.bank.stats();
        let (got, _) = run(&store.model, &case_ids(npz, case), &split(case));
        let st = store.bank.stats();
        assert_eq!(
            bits(&got),
            resident_ref_bits("bf16_on", case),
            "bf16_on S={slots} {case}: cache != staging-only"
        );
        store.bank.with_cache_dir(|c| c.check()).unwrap();
        pool_ok(case);
        println!(
            "bf16_on S={slots} {case}: bitwise; uses {} hits {} reads {} occupied {}",
            st.uses - before.uses,
            st.hits - before.hits,
            st.slots - before.slots,
            store.bank.with_cache_dir(|c| c.occupied())
        );
    }
    let st = store.bank.stats();
    assert!(st.hits > 0, "bf16_on S={slots}: decode never hit the cache");
    assert_eq!(store.bank.with_cache_dir(|c| c.occupied()), slots.min(96));
}

/// Decode steps that overlap their reads with pass A (shared
/// expert + ready experts) give logits bitwise equal to the unsplit step,
/// for staging only and cache sizes 6 / 64 under both cache rules; the
/// split path ran with ready experts in pass A (S = 64) and without (S = 0).
#[test]
fn tiny_cache_split_bitwise() {
    use mlx_core::moe_stream::replay::replay;
    let npz = Npz::oracle();
    for (mode, slot_list) in [
        ("fp32_on", &[0usize, 6, 64][..]),
        ("bf16_on", &[64usize][..]),
    ] {
        for &slots in slot_list {
            let on = cached_store(mode, slots);
            on.bank.set_split(true);
            let mut steps = Vec::new();
            for case in ["c1", "c2"] {
                let ids = case_ids(npz, case);
                let (b, traces) = run(&on.model, &ids, &split(case));
                assert_eq!(
                    bits(&b),
                    resident_ref_bits(mode, case),
                    "{mode} S={slots} {case}: split != unsplit"
                );
                collect_steps(&traces, &mut steps);
            }
            let sn = on.bank.stats();
            let cfg = &on.model.cfg;
            let mut c =
                mlx_core::moe_stream::cache::Cache::lru(slots, cfg.n_layers, cfg.n_routed_experts);
            let r = replay(&mut c, cfg.n_routed_experts, &steps);
            assert_eq!(
                (r.uses, r.hits, r.reads),
                (sn.uses as u64, sn.hits as u64, sn.slots as u64),
                "{mode} S={slots}: split changed the cache decisions"
            );
            if mode == "fp32_on" && slots == 6 {
                let off = cached_store(mode, slots);
                off.bank.set_split(false);
                for case in ["c1", "c2"] {
                    let ids = case_ids(npz, case);
                    let (a, _) = run(&off.model, &ids, &split(case));
                    assert_eq!(
                        bits(&a),
                        resident_ref_bits(mode, case),
                        "{mode} S={slots} {case}: unsplit != resident"
                    );
                }
                let so = off.bank.stats();
                assert_eq!(so.split_steps, 0, "{mode} S={slots}: split off still split");
                assert_eq!(
                    (so.uses, so.hits, so.slots),
                    (sn.uses, sn.hits, sn.slots),
                    "{mode} S={slots}: split changed the cache decisions"
                );
            }
            assert!(sn.split_steps > 0, "{mode} S={slots}: no split step");
            if slots == 64 {
                assert!(
                    sn.split_mixed > 0,
                    "{mode} S=64: pass A never had ready experts"
                );
            }
            on.bank.with_cache_dir(|c| c.check()).unwrap();
            pool_ok(mode);
            println!(
                "{mode} S={slots}: bitwise; split steps {} (mixed {}), reads {}, wait {} us of io {} us",
                sn.split_steps,
                sn.split_mixed,
                sn.slots,
                sn.wait_ns / 1000,
                sn.ns / 1000
            );
        }
    }
}

/// `test_force_empty` hook: the bank is `Empty` between turn 1
/// and turn 2; turn 2 forgets every slot, re-reads, and its logits are
/// bitwise those of a store whose bank stayed (volatile, not purged).
#[test]
fn tiny_cache_forced_empty_between_turns() {
    let npz = Npz::oracle();
    let ids = case_ids(npz, "c2");
    let (t1, t2): (Vec<usize>, Vec<usize>) = (
        std::iter::once(12)
            .chain(std::iter::repeat_n(1, 6))
            .collect(),
        vec![1; 6],
    );
    let turns = |store: &Store, empty: bool| {
        store.bank.test_force_empty(empty);
        let mut sess = store.model.new_session();
        store.begin_turn().unwrap();
        let a = calls(store, &mut sess, &ids, &t1);
        store.end_turn().unwrap();
        let occupied = store.bank.with_cache_dir(|c| c.occupied());
        store.begin_turn().unwrap();
        let after_begin = (
            store.bank.with_cache_dir(|c| c.occupied()),
            store.bank.tags().iter().flatten().count(),
        );
        let before = store.bank.stats();
        let b = calls(store, &mut sess, &ids[18..], &t2);
        let reads = store.bank.stats().slots - before.slots;
        store.end_turn().unwrap();
        (a, b, occupied, after_begin, reads)
    };
    let want = resident_ref_bits("fp32_on", "c2");
    let (a0, b0, occ0, begin0, reads0) = turns(&cached_store("fp32_on", 64), false);
    let (a1, b1, occ1, begin1, reads1) = turns(&cached_store("fp32_on", 64), true);
    assert_eq!(bits(&[a0.clone(), b0.clone()].concat()), want);
    assert_eq!(bits(&a1), bits(&a0));
    assert_eq!(
        bits(&b1),
        bits(&b0),
        "turn 2 after Empty != turn 2 of a kept bank"
    );
    assert!(occ0 > 0 && occ1 > 0);
    assert_eq!(begin1, (0, 0), "Empty bank kept directory entries or tags");
    assert!(
        begin0.0 > 0,
        "a volatile bank lost its directory without being purged"
    );
    assert!(
        reads1 > reads0,
        "turn 2 after Empty did not re-read ({reads1} vs {reads0})"
    );
    println!(
        "Empty: turn-2 reads {reads1} vs {reads0} kept; directory {occ1} -> {}",
        begin1.0
    );
}

/// Drop to staging-only mid-session, then back to a cache: logits bitwise
/// == staging-only throughout; the MLX pool stays <= 2 GiB after every
/// switch; a rebuild is refused while an array holds the old bank.
#[test]
fn tiny_cache_bank_switch_mid_session() {
    let npz = Npz::oracle();
    let ids = case_ids(npz, "c2");
    let turns: [Vec<usize>; 3] = [
        std::iter::once(12)
            .chain(std::iter::repeat_n(1, 4))
            .collect(),
        vec![1; 4],
        vec![1; 4],
    ];
    let want = resident_ref_bits("fp32_on", "c2");
    let store = cached_store("fp32_on", 64);
    let full = store.bank.nbytes();
    let mut sess = store.model.new_session();
    let (mut got, mut at) = (Vec::new(), 0);
    for (i, sizes) in turns.iter().enumerate() {
        let n: usize = sizes.iter().sum();
        store.begin_turn().unwrap();
        got.extend(calls(&store, &mut sess, &ids[at..at + n], sizes));
        store.end_turn().unwrap();
        at += n;
        match i {
            0 => {
                store.set_cache_slots(0).unwrap();
                assert_eq!(store.cache_slots(), 0);
                assert!(store.bank.nbytes() < full);
            }
            1 => {
                store.set_cache_slots(64).unwrap();
                assert_eq!(store.bank.nbytes(), full);
            }
            _ => {}
        }
        pool_ok(&format!("switch after turn {i}"));
    }
    assert_eq!(bits(&got), want, "bank switches changed the logits");
    assert_eq!(store.switches().len(), 2);

    let held = store.bank.arrays(0).unwrap();
    let err = store.set_cache_slots(8).unwrap_err().to_string();
    assert!(err.contains("still holds the old bank"), "{err}");
    // a retry while the old buffers are still held is refused too
    let err = store.set_cache_slots(8).unwrap_err().to_string();
    assert!(err.contains("still holds the old bank"), "retry: {err}");
    let mut s2 = store.model.new_session();
    assert!(
        store.model.forward(&mut s2, &ids[..1], None, None).is_err(),
        "no bank, yet a forward ran"
    );
    drop(held);
    store.set_cache_slots(8).unwrap();
    pool_ok("rebuild after the refused one");
    let mut s3 = store.model.new_session();
    let again = calls(&store, &mut s3, &ids, &split("c2"));
    assert_eq!(bits(&again), want);
}

/// A call past the admitted context (session + ids) is refused before the
/// session changes (the admission budgets KV / compute for the context
/// limit only).
#[test]
fn tiny_store_refuses_past_context_limit() {
    let npz = Npz::oracle();
    let ids = case_ids(npz, "c1");
    let mut store = cached_store("fp32_on", 0);
    let cfg_ctx = store.model.cfg.context_length;
    assert_eq!(store.model.ctx_limit, Some(cfg_ctx.min(CTX_LIMIT)));
    store.model.ctx_limit = Some(4);
    let mut sess = store.model.new_session();
    store
        .model
        .forward(&mut sess, &ids[..3], None, None)
        .unwrap();
    let Err(err) = store.model.forward(&mut sess, &ids[3..5], None, None) else {
        panic!("a call past the context limit ran");
    };
    let err = err.to_string();
    assert!(err.contains("context limit"), "{err}");
    assert!(
        store
            .model
            .forward_last(&mut sess, &ids[3..5], None, None)
            .is_err()
    );
    assert_eq!(sess.tokens.len(), 3, "refused call changed the session");
    store
        .model
        .forward(&mut sess, &ids[3..4], None, None)
        .unwrap();
    assert!(
        store
            .model
            .forward(&mut sess, &ids[4..5], None, None)
            .is_err()
    );
}

/// The admission's `own` is this store's dense + bank bytes only (bank
/// volatile between turns), not the process-wide MLX count: another
/// model's arrays stay `others`.
#[test]
fn tiny_cache_own_is_this_model_only() {
    let store = cached_store("fp32_on", 16);
    let (dense, bank) = (store.dense_bytes, store.bank.nbytes());
    let npz = Npz::oracle();
    let ids = case_ids(npz, "c1");
    store.begin_turn().unwrap();
    let mut sess = store.model.new_session();
    store.model.forward(&mut sess, &ids, None, None).unwrap();
    let in_turn = store.own().unwrap();
    let other = MxArray::zeros(&[16 << 20], Some(DType::Float32)).unwrap();
    other.eval();
    assert_eq!(
        store.own().unwrap(),
        in_turn,
        "another model's arrays counted as own"
    );
    // own = dense + the bank's resident pages, not its size
    let resident = store.bank.resident_bytes().unwrap();
    assert!(resident > 0 && resident <= bank, "{resident} of {bank}");
    assert_eq!(in_turn.bytes(), dense + resident);
    store.end_turn().unwrap();
    assert_eq!(
        store.own().unwrap().bytes(),
        dense,
        "a volatile bank counted as own"
    );
    drop(other);
}

/// `replay` on a run's own routes gives the live bank's hits and reads.
#[test]
fn tiny_cache_replay_matches_live() {
    use mlx_core::moe_stream::replay::replay;
    for rec in fp32_cache_runs() {
        let mut c =
            mlx_core::moe_stream::cache::Cache::lru(rec.slots, rec.n_layers, rec.n_routed_experts);
        let r = replay(&mut c, rec.n_routed_experts, &rec.steps);
        assert_eq!(
            (r.uses, r.hits, r.reads),
            (rec.uses as u64, rec.hits as u64, rec.reads as u64),
            "S={}: replay != live",
            rec.slots
        );
        println!(
            "S={}: uses {} hits {} reads {} (h {:.3}, decode h {:.3})",
            rec.slots,
            r.uses,
            r.hits,
            r.reads,
            r.h(),
            r.decode_h()
        );
    }
}

fn dsv41_shards() -> Vec<PathBuf> {
    let dir = PathBuf::from(std::env::var("DSV41_DIR").expect("DSV41_DIR"));
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with("-of-00009.gguf"))
        .collect();
    v.sort();
    assert_eq!(v.len(), 9, "{v:?}");
    v
}

/// Real file: open 9 shards, load dense, run layers 0-2 for 4 tokens.
#[test]
#[ignore = "needs DSV41_DIR with all 9 real DeepSeek-V4.1 shards (~18 GiB, ~10.5 GB read)"]
fn real_load_smoke() {
    const GIB: f64 = (1u64 << 30) as f64;
    set_cache_limit(POOL_LIMIT as f64).unwrap();
    let paths = dsv41_shards();
    let t0 = Instant::now();
    let store = Store::open(&paths, DType::BFloat16, FakeQuant::ON).unwrap();
    let load_s = t0.elapsed().as_secs_f64();
    let held = (store.dense_bytes + store.bank.nbytes()) as f64;
    let active = get_active_memory();
    println!(
        "load {load_s:.1} s: dense read {} B, dense arrays {:.3} GiB, bank {:.3} GiB, active {:.3} GiB, cache {:.3} GiB",
        store.dense_read,
        store.dense_bytes as f64 / GIB,
        store.bank.nbytes() as f64 / GIB,
        active / GIB,
        get_cache_memory() / GIB
    );
    // shard 9 data minus the 40 vision-only `exp_probs_b_vl` biases (384 f32)
    assert_eq!(store.dense_read, 9_165_865_408 - 40 * 384 * 4);
    assert!(
        (active - held).abs() <= 0.02 * held,
        "active {active} vs held {held}"
    );

    let ids = [0u32, 6_000, 20_000, 100_000];
    let mut trace = Trace {
        keep_out: true,
        ..Default::default()
    };
    let max_cache = std::cell::Cell::new(0f64);
    let cancel = |l: usize| {
        max_cache.set(max_cache.get().max(get_cache_memory()));
        l == 3
    };
    let t1 = Instant::now();
    let mut sess = store.model.new_session();
    let Err(err) = store
        .model
        .forward(&mut sess, &ids, Some(&cancel), Some(&mut trace))
    else {
        panic!("not cancelled before layer 3");
    };
    println!("layers 0-2 in {:.2} s ({err})", t1.elapsed().as_secs_f64());
    assert!(sess.tokens.is_empty());
    assert_eq!((trace.out.len(), trace.routes.len()), (3, 3));
    for (l, o) in trace.out.iter().enumerate() {
        let v = read(&o.astype(DType::Float32).unwrap());
        assert!(v.iter().all(|x| x.is_finite()), "layer {l}: NaN/Inf");
    }
    let unions: Vec<BTreeSet<u32>> = trace
        .routes
        .iter()
        .map(|r| r.ids.iter().copied().collect())
        .collect();
    let st = store.bank.stats();
    let tagged: BTreeSet<u32> = store
        .bank
        .tags()
        .iter()
        .flatten()
        .filter(|t| t.0 == 2)
        .map(|t| t.1)
        .collect();
    println!(
        "unions {:?}; slots read {} ({} B in {:.2} s); max cache {:.3} GiB; peak active {:.3} GiB",
        unions.iter().map(BTreeSet::len).collect::<Vec<_>>(),
        st.slots,
        st.bytes,
        st.ns as f64 / 1e9,
        max_cache.get() / GIB,
        mlx_core::array::get_peak_memory() / GIB
    );
    assert_eq!(tagged, unions[2]);
    assert_eq!(st.slots, unions.iter().map(BTreeSet::len).sum::<usize>());
    assert!(max_cache.get() <= 2.0 * GIB && get_cache_memory() <= 2.0 * GIB);

    let vm = std::process::Command::new("/usr/bin/vmmap")
        .arg(std::process::id().to_string())
        .output()
        .unwrap();
    let vm = String::from_utf8_lossy(&vm.stdout);
    assert!(vm.len() > 1000, "vmmap gave no output");
    assert!(!vm.contains("00008-of-00009"), "shard 8 is mapped");
    println!("vmmap: {} bytes, no mapping of shard 8", vm.len());

    store.bank.skip_fill.store(true, Ordering::Relaxed);
    let mut s2 = store.model.new_session();
    let stale = catch_unwind(AssertUnwindSafe(|| {
        store.model.forward(&mut s2, &ids[..1], None, None)
    }));
    assert!(stale.is_err(), "stale gather did not panic");
    println!("stale gather panicked as expected");
}

/// `CachePlan::Admit`: the re-admission at a turn start runs with the bank
/// non-volatile and counts its resident pages as own (a bank the GPU
/// used stays wired while volatile, so `host_used` keeps it); a forced
/// `Empty` between turns keeps the admission (no switch) and clears the
/// directory.
#[test]
fn tiny_cache_admit_turns() {
    let npz = Npz::oracle();
    let ids = case_ids(npz, "c1");
    let (act, fq) = mode_of("fp32_on");
    // a quiet 128 GiB host: the tiny admission must not depend on how much
    // memory the test host has free
    let quiet = mlx_core::utils::host::HostMemory {
        physical: 128 << 30,
        wired: 24 << 30,
        ..Default::default()
    };
    TEST_HOST.with(|h| h.set(Some((quiet, 100 << 30))));
    let limits = mlx_core::moe_stream::budget::Limits {
        cache_cap: Some(1 << 30),
        ..Default::default()
    };
    let store = Store::open_dense(
        &[fixture("tiny-q8_0.gguf")],
        act,
        fq,
        CachePlan::Admit(limits),
        DenseMode::Exact,
    )
    .unwrap();
    assert!(store.cache_slots() > 0, "{:?}", store.admission());
    let mut sess = store.model.new_session();
    store.bank.test_force_empty(true);
    store.begin_turn().unwrap();
    store
        .model
        .forward(&mut sess, &ids[..4], None, None)
        .unwrap();
    store.end_turn().unwrap();
    store.bank.test_force_empty(false);
    store.begin_turn().unwrap();
    assert!(store.bank.in_turn());
    assert_eq!(store.bank.with_cache_dir(|c| c.occupied()), 0);
    assert!(store.switches().is_empty(), "{:?}", store.switches());
    store
        .model
        .forward(&mut sess, &ids[4..5], None, None)
        .unwrap();
    let own = store.own().unwrap();
    assert_eq!(
        own.bytes(),
        store.dense_bytes + store.bank.resident_bytes().unwrap()
    );
    store.end_turn().unwrap();
}

/// `Q8` within the fake-quant-off bound of the oracle (1e-4) and not bitwise
/// `Exact` (the quantized matmul runs); fq on is printed only (a 1e-6 change
/// flips near-edge fp8 codes); resident dense bytes == the scan's
/// prediction.
#[test]
fn tiny_dense_modes() {
    let npz = Npz::oracle();
    let (st_off, exact_off) = (
        tiny_dense("fp32_off", DenseMode::Q8),
        tiny_dense("fp32_off", DenseMode::Exact),
    );
    let mut differs_off = false;
    for case in ["c1", "c2"] {
        let ids = case_ids(npz, case);
        let (got, _) = run(&st_off.model, &ids, &split(case));
        let (ex, _) = run(&exact_off.model, &ids, &split(case));
        differs_off |= bits(&got) != bits(&ex);
        let want = &npz.get(&format!("{case}.fp32_off.logits")).1;
        let d = got
            .iter()
            .zip(want)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        println!(
            "Q8 {case} fp32_off: max|dlogit| vs oracle {d:e} (gate {:e})",
            1e-4f32
        );
        assert!(d < 1e-4f32, "Q8 {case} fp32_off: max|dlogit| {d:e}");
    }
    assert!(
        differs_off,
        "Q8 fp32_off: bitwise Exact, quantized matmul not used"
    );
    for (dense, dense_bytes) in [
        (DenseMode::Exact, exact_off.dense_bytes),
        (DenseMode::Q8, st_off.dense_bytes),
    ] {
        let size = model_size(&[fixture("tiny-q8_0.gguf")], dense).unwrap();
        println!("{dense:?}: dense resident {dense_bytes} B");
        assert_eq!(dense_bytes, size.dense, "{dense:?}");
    }

    let st_on = tiny_dense("fp32_on", DenseMode::Q8);
    let ids = case_ids(npz, "c1");
    let (got, _) = run(&st_on.model, &ids, &split("c1"));
    let want = &npz.get("c1.fp32_on.logits").1;
    let d = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    println!("Q8 c1 fp32_on: max|dlogit| vs oracle {d:e} (gate inf)");
    assert_ne!(
        bits(&got),
        resident_ref_bits("fp32_on", "c1"),
        "Q8 fp32_on: bitwise Exact, quantized matmul not used"
    );
}

/// `Dense::Qmm`: `mm_t` == x @ f32()^T within f32 accumulation noise, the
/// f32 form == the exact dequantization bitwise, grouped == per group.
#[test]
fn tiny_qmm_dense_ops() {
    let g = TinyGguf::open();
    let name = "blk.0.attn_output_a.weight";
    let (info, raw) = g.raw(name);
    let (dst, ptrs) = RepackDst::alloc(info, OutLayout::RowMajor).unwrap();
    decode_affine_band_into(info.tensor_type, &raw, 0, ptrs.rows, ptrs.k, &ptrs).unwrap();
    let (w, scales) = (dst.weight, dst.scales.unwrap());
    let s = scales.astype(DType::Float32).unwrap();
    let b = s.mul_scalar(-128.0).unwrap();
    let q8 = Dense::Q8 {
        w: w.clone(),
        scales: scales.clone(),
    };
    let qmm = Dense::Qmm {
        w,
        scales: s,
        biases: b,
    };
    let (f_ex, f_q) = (q8.f32().unwrap(), qmm.f32().unwrap());
    assert_eq!(
        bits(&read(&f_ex)),
        bits(&read(&f_q)),
        "Qmm f32 form != exact dequant"
    );
    let (rows, k) = (qmm.shape_at(0).unwrap(), qmm.shape_at(1).unwrap());
    let xs: Vec<f32> = (0..3 * k)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
        .collect();
    let x = MxArray::from_float32(&xs, &[3, k]).unwrap();
    let want = read(&q8.mm_t(&x).unwrap());
    let got = read(&qmm.mm_t(&x).unwrap());
    let (num, den) = got.iter().zip(&want).fold((0f64, 0f64), |(n, d), (a, b)| {
        (n + f64::from(a - b).powi(2), d + f64::from(*b).powi(2))
    });
    let rel = (num / den).sqrt();
    println!("Qmm mm_t relL2 vs f32 {rel:e} ({rows} x {k})");
    assert!(rel < 1e-5, "{rel}");
    let ng = 2;
    let xg = MxArray::from_float32(
        &xs.iter().chain(&xs).copied().collect::<Vec<_>>(),
        &[ng, 3, k],
    )
    .unwrap();
    let grouped = read(&qmm.grouped_qmm_t(&xg, ng).unwrap().unwrap());
    let per = rows / ng;
    for i in 0..ng {
        let part = read(
            &qmm.row_range(i * per, (i + 1) * per)
                .unwrap()
                .mm_t(&x)
                .unwrap(),
        );
        let n = part.len();
        assert_eq!(
            bits(&grouped[i as usize * n..(i as usize + 1) * n]),
            bits(&part),
            "group {i}"
        );
    }
    assert!(q8.grouped_qmm_t(&xg, ng).unwrap().is_none());
    // bf16 activations round wo_a to bf16 (reference) on every form;
    // f32 activations take the Qmm product
    use mlx_core::models::deepseek_v41::attention::grouped_wo_a;
    let width = k;
    let lora = per;
    let bf = grouped_wo_a(&qmm, &xg, ng, lora, width, DType::BFloat16).unwrap();
    let bf_exact = grouped_wo_a(&q8, &xg, ng, lora, width, DType::BFloat16).unwrap();
    assert_eq!(
        bits(&read(&bf)),
        bits(&read(&bf_exact)),
        "bf16 wo_a rounding"
    );
    let f = grouped_wo_a(&qmm, &xg, ng, lora, width, DType::Float32).unwrap();
    assert_eq!(bits(&read(&f)), bits(&grouped), "f32 Qmm wo_a");
    // header-derived resident sizes are checked
    let mut huge = info.clone();
    huge.dims = vec![32, 1u64 << 59];
    for mode in [DenseMode::Exact, DenseMode::Q8] {
        assert!(mode.resident(&huge).is_err(), "{mode:?} overflow");
    }
}

/// A bank with two staging layers, with and without the next-layer read
/// ahead, gives the one-staging-layer store's logits bitwise (c1-c2,
/// S in {0, 6, 64}); a cold one-call prefill reads
/// every used (layer, expert) once plus the prefetched ones no route used,
/// never twice (a prefill seed of a staged expert is copied, not re-read).
#[test]
fn tiny_prefetch_bitwise() {
    let _ = fp32_prefetch_runs();
    for pm in [false, true] {
        let _ = run_prefetch_case("bf16_on", 6, pm);
    }
}

/// A call shorter than the product's read-ahead row floor reads nothing
/// ahead on a two-layer bank (its predicted union would mostly go unused).
#[test]
fn tiny_short_call_reads_nothing_ahead() {
    let npz = Npz::oracle();
    let c1 = case_ids(npz, "c1");
    let s = cached_store("fp32_on", 6);
    s.bank.rebuild_staging(6, 2).unwrap();
    s.bank.set_prefetch(true);
    let mut sess = s.model.new_session();
    s.model.forward(&mut sess, &c1, None, None).unwrap();
    assert!(c1.len() > 1);
    assert_eq!(
        s.bank.stats().prefetch_slots,
        0,
        "{} rows read ahead",
        c1.len()
    );
}

/// `replay_turns_staged` with two staging layers gives the live
/// bank's (uses, hits, reads) without prefetch. With prefetch only the uses
/// are equal: a read ahead overwrites a same-half staging copy of layer
/// `l - 2` that a later decode step could have reused, so that step takes
/// a cache victim and the cache evolves differently (not modelled).
#[test]
fn tiny_replay_two_staging_layers() {
    use mlx_core::moe_stream::replay::{Replayed, replay_turns_staged};
    for rec in fp32_prefetch_runs() {
        let mut c =
            mlx_core::moe_stream::cache::Cache::lru(rec.slots, rec.n_layers, rec.n_routed_experts);
        let r = replay_turns_staged(&mut c, rec.n_routed_experts, 2, &[&rec.steps])
            .into_iter()
            .fold(Replayed::default(), Replayed::plus);
        let net = (rec.reads - rec.prefetch_unused) as u64;
        assert_eq!(
            r.uses, rec.uses as u64,
            "S={} prefetch {}: uses",
            rec.slots, rec.pm
        );
        if !rec.pm {
            assert_eq!(
                (r.hits, r.reads),
                (rec.hits as u64, net),
                "S={}: replay != live",
                rec.slots
            );
        }
        println!(
            "S={} prefetch {}: uses {} hits replay {} live {} reads replay {} live net {net} (+{} unused prefetch)",
            rec.slots, rec.pm, r.uses, r.hits, rec.hits, r.reads, rec.prefetch_unused
        );
    }
}

/// A `Pending` kept past its step (its `Prepared` dropped) must
/// not let a rebuild free the slots its reads still write: the rebuild
/// waits for every read in flight.
#[test]
fn tiny_rebuild_waits_for_reads_in_flight() {
    let s = cached_store("fp32_on", 0);
    s.bank.test_delay_reads(300);
    let (p, pending) = s.bank.prepare_split(0, &[0, 1, 2], &[], false).unwrap();
    assert!(pending.is_some() && s.bank.reads_in_flight() == 1);
    drop(p);
    let t0 = Instant::now();
    s.bank.rebuild(0).unwrap();
    let waited = t0.elapsed();
    assert_eq!(s.bank.reads_in_flight(), 0, "rebuild left a read in flight");
    assert!(
        waited.as_millis() >= 250,
        "rebuild returned after {waited:?}, before the delayed reads"
    );
    drop(pending);
    s.bank.test_delay_reads(0);
    let npz = Npz::oracle();
    let case = "c2";
    let (got, _) = run(&s.model, &case_ids(npz, case), &split(case));
    assert_eq!(bits(&got), resident_ref_bits("fp32_on", case));
}

/// A forward cancelled before layer 2 leaves layer 2's read
/// ahead (staging half 0) unsettled; the retry's layer-0 step writes the same
/// half. Every step now settles every read ahead but the next layer's
/// before it writes, so the retry's logits equal a clean store's bitwise
/// (old rule `l <= layer`: layer 2 tagged slots that layer 0 had refilled).
#[test]
fn tiny_cancel_retry_settles_read_ahead() {
    let _ra = ReadAheadGuard::set(2);
    let npz = Npz::oracle();
    let c1 = case_ids(npz, "c1");
    let want = resident_ref_bits("fp32_on", "c1");
    {
        let s = cached_store("fp32_on", 0);
        s.bank.rebuild_staging(0, 2).unwrap();
        s.bank.set_prefetch(true);
        let mut sess = s.model.new_session();
        let cancel = |l: usize| l == 2;
        assert!(
            s.model
                .forward(&mut sess, &c1, Some(&cancel), None)
                .is_err()
        );
        assert!(
            sess.tokens.is_empty(),
            "cancelled call restores the session"
        );
        // let the orphaned read ahead land before the retry refills half 0
        std::thread::sleep(std::time::Duration::from_millis(200));
        let got = bits(&read(&s.model.forward(&mut sess, &c1, None, None).unwrap()));
        assert_eq!(got, want, "retry after a cancel != clean store");
        assert_eq!(s.bank.reads_in_flight(), 0);
    }
}

/// Bits of a session's state: window rows, compressed KV / index keys.
fn session_bits(sess: &Session) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for w in &sess.wins {
        out.push(w.rows().map(|r| bits(&read(r))).unwrap_or_default());
    }
    for c in sess.sources.iter().flatten() {
        out.push(vec![c.len as u32]);
        for a in [&c.kv, &c.index_k] {
            out.push(a.as_ref().map(|r| bits(&read(r))).unwrap_or_default());
        }
    }
    out
}

/// The last-row prefill with the long-prompt layer skip gives
/// the unskipped call's last logits row, the session state after it and
/// three decode steps bitwise, on the resident model and on the streamed
/// store (S in {0, 64}, two staging layers + read-ahead), fp32 / bf16. Row
/// chunks are capped at 1 and 4 rows on this thread so the 24-row prompt
/// has chunks to skip (tiny: zone from layer 5, rows needed 15 / 8 / 1).
#[test]
fn tiny_layer_skip_bitwise() {
    let _ra = ReadAheadGuard::set(2);
    let _cr = ChunkRowsGuard::set(0);
    let (g, npz) = (TinyGguf::open(), Npz::oracle());
    let c1 = case_ids(npz, "c1");
    let s = c1.len();
    struct SkipRun {
        last: Vec<u32>,
        after: Vec<Vec<u32>>,
        dec: Vec<Vec<u32>>,
        rows: usize,
        final_state: Vec<Vec<u32>>,
    }
    let eval_skip = |m: &mut Model, skip: bool| -> SkipRun {
        m.layer_skip = skip;
        let mut sess = m.new_session();
        let mut tr = Trace::default();
        let last = bits(&read(
            &m.forward_last(&mut sess, &c1, None, Some(&mut tr)).unwrap(),
        ));
        let after = session_bits(&sess);
        let rows: usize = tr.routes.iter().map(|r| r.rows()).sum();
        let dec: Vec<Vec<u32>> = [5u32, 77, 300]
            .iter()
            .map(|&id| {
                bits(&read(
                    &m.forward_last(&mut sess, &[id], None, None).unwrap(),
                ))
            })
            .collect();
        SkipRun {
            last,
            after,
            dec,
            rows,
            final_state: session_bits(&sess),
        }
    };
    let verify_against = |m: &mut Model, base: &SkipRun, what: &str| {
        let n = m.cfg.n_layers;
        let froms: Vec<usize> = (0..n).map(|l| m.skip_from(l, s)).collect();
        assert_eq!(froms[n - 1], s - 1, "{what}: last layer needs one row");
        let b = eval_skip(m, true);
        assert_eq!(base.last, b.last, "{what}: prefill last row");
        assert_eq!(base.after, b.after, "{what}: state after the prefill");
        assert_eq!(base.dec, b.dec, "{what}: decode steps");
        assert_eq!(
            base.final_state, b.final_state,
            "{what}: state after decode"
        );
        assert!(
            b.rows < base.rows,
            "{what}: skip ran {} FFN rows, unskipped {}",
            b.rows,
            base.rows
        );
        println!(
            "{what}: bitwise; FFN rows {} -> {}, from {froms:?}",
            base.rows, b.rows
        );
    };

    // fp32_on, cap = 4: resident + streamed (S=0, S=64) share one unskipped baseline
    set_test_chunk_rows(4);
    let (act, fq) = mode_of("fp32_on");
    let mut resident = tiny(&g, act, fq, true);
    let base_fp32_c4 = eval_skip(&mut resident, false);
    verify_against(&mut resident, &base_fp32_c4, "fp32_on cap 4 resident");
    for slots in [0usize, 64] {
        let mut st = cached_store("fp32_on", slots);
        st.bank.rebuild_staging(slots, 2).unwrap();
        st.bank.set_prefetch(true);
        verify_against(
            &mut st.model,
            &base_fp32_c4,
            &format!("fp32_on cap 4 S={slots} 2 staging pred"),
        );
        assert_eq!(st.bank.reads_in_flight(), 0);
    }

    // fp32_on, cap = 1: verify 1-row chunking on S=64 2 staging + read-ahead
    set_test_chunk_rows(1);
    let mut st = cached_store("fp32_on", 64);
    st.bank.rebuild_staging(64, 2).unwrap();
    st.bank.set_prefetch(true);
    let base_fp32_c1 = eval_skip(&mut st.model, false);
    verify_against(
        &mut st.model,
        &base_fp32_c1,
        "fp32_on cap 1 S=64 2 staging pred",
    );
    assert_eq!(st.bank.reads_in_flight(), 0);
    pool_ok("fp32_on");

    // bf16_on, cap = 4: verify bf16 activation skip on S=64 2 staging + read-ahead
    set_test_chunk_rows(4);
    let mut st = cached_store("bf16_on", 64);
    st.bank.rebuild_staging(64, 2).unwrap();
    st.bank.set_prefetch(true);
    let base_bf16_c4 = eval_skip(&mut st.model, false);
    verify_against(
        &mut st.model,
        &base_bf16_c4,
        "bf16_on cap 4 S=64 2 staging pred",
    );
    assert_eq!(st.bank.reads_in_flight(), 0);
    set_test_chunk_rows(0);
    pool_ok("bf16_on");
}
