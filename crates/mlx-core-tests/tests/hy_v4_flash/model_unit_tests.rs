use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use napi::Result;

use crate::test_support::{
    Rng, TINY_CLASSES, TINY_CTX, TINY_V, Temp, TinyWeightsOpts, bank_fixture, read_bits, tiny_cfg,
    tiny_weights_opts,
};
use mlx_core::models::hy_v4_flash::bank::KqBank;
use mlx_core::models::hy_v4_flash::f8::is_nan_code;
use mlx_core::models::hy_v4_flash::model::*;
use mlx_core::models::hy_v4_flash::moe::{ExpertSource, RowKind};
use mlx_core::models::hy_v4_flash::rows::{EngramRows, F8Table, PrefetchHandle};
use mlx_core::models::hy_v4_flash::scan::Located;
use mlx_core::moe_stream::io::ShardSet;
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};

#[derive(Clone, Debug, PartialEq, Eq)]
enum SpyEv {
    Prefetch(usize, usize),
    Take,
    SyncRows(usize),
}

struct SpyTable {
    inner: Arc<F8Table>,
    events: Arc<Mutex<Vec<SpyEv>>>,
}

impl EngramRows for SpyTable {
    fn rows(&self, layer: usize, ids: &[u32]) -> Result<Vec<f32>> {
        self.events.lock().unwrap().push(SpyEv::SyncRows(layer));
        self.inner.rows(layer, ids)
    }

    fn prefetch(&self, layer: usize, ids: &[u32]) -> Result<Option<PrefetchHandle>> {
        self.events
            .lock()
            .unwrap()
            .push(SpyEv::Prefetch(layer, ids.len()));
        self.inner.prefetch(layer, ids)
    }

    fn take_prefetched(&self, handle: PrefetchHandle) -> Result<Vec<f32>> {
        self.events.lock().unwrap().push(SpyEv::Take);
        self.inner.take_prefetched(handle)
    }

    fn cache_enabled(&self) -> bool {
        self.inner.cache_enabled()
    }
}

struct DecodeTestRig {
    _bank_dir: Temp,
    _table_dir: Temp,
    bank: Arc<KqBank>,
    shards: Arc<ShardSet>,
    table: Arc<F8Table>,
    events: Arc<Mutex<Vec<SpyEv>>>,
    model: Model,
}

impl Drop for DecodeTestRig {
    fn drop(&mut self) {
        let _ = self.bank.end_turn();
    }
}

fn decode_rig(seed: u64, cache_rows: usize) -> DecodeTestRig {
    let cfg = tiny_cfg();
    let (bank, _, bank_dir, _) = bank_fixture(&cfg.moe, &TINY_CLASSES, [4, 4], 0, seed);
    let head_dim = cfg.engram.head_dim;
    let total_rows = cfg
        .engram
        .head_offsets
        .iter()
        .zip(&cfg.engram.head_vocab_sizes)
        .map(|(&o, &n)| o + n)
        .max()
        .unwrap();
    let raw_f8: Vec<u8> = Rng::new(seed + 17)
        .bytes(total_rows as usize * head_dim)
        .into_iter()
        .map(|b| if is_nan_code(b) { b ^ 1 } else { b })
        .collect();
    let table_dir = Temp::new("decode-engram");
    let path = table_dir.write("engram.bin", &raw_f8);
    let loc = Located {
        shard: 0,
        data_offset: 0,
        info: GgufTensorInfo {
            name: "per_layer_token_embd.weight".into(),
            n_dims: 2,
            dims: vec![head_dim as u64, total_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        },
    };
    let shards = Arc::new(ShardSet::open(&[path.as_path()]).unwrap());
    let table = Arc::new(
        F8Table::open_with_options(Arc::clone(&shards), 0, &loc, &cfg.engram, 4, cache_rows)
            .unwrap(),
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let b = Arc::clone(&bank);
    let opts = TinyWeightsOpts {
        seed: seed + 3,
        ..Default::default()
    };
    let model = Model::new(
        cfg.clone(),
        Box::new(tiny_weights_opts(&cfg, opts)),
        move |_| Ok(ExpertSource::Bank(Arc::clone(&b))),
        Box::new(SpyTable {
            inner: Arc::clone(&table),
            events: Arc::clone(&events),
        }),
    )
    .unwrap();
    DecodeTestRig {
        _bank_dir: bank_dir,
        _table_dir: table_dir,
        bank,
        shards,
        table,
        events,
        model,
    }
}

fn prefilled(model: &Model, ids: &[u32]) -> Session {
    let mut s = model.new_session(TINY_CTX).unwrap();
    model
        .forward(&mut s, ids, RowKind::Prefill, Want::STATE, None, None)
        .unwrap();
    s
}

#[test]
fn arm_decode_engram_hit_reuses_handles_and_matches_unarmed_bitwise() {
    let rig = decode_rig(41, 0);
    let p0 = Rng::new(1).ids(10, TINY_V);
    let p1 = Rng::new(2).ids(14, TINY_V);
    let d0: &[u32] = &[7, 13];
    let d1: &[u32] = &[21];

    // Reference unarmed decode wave.
    let mut r0 = prefilled(&rig.model, &p0);
    let mut r1 = prefilled(&rig.model, &p1);
    let mut ref_trace = Trace::default();
    let ref_outs = {
        let mut owners = [
            OwnerRows {
                sess: &mut r0,
                ids: d0,
                want: Want::ALL,
            },
            OwnerRows {
                sess: &mut r1,
                ids: d1,
                want: Want::ALL,
            },
        ];
        rig.model
            .step(&mut owners, RowKind::Decode, None, Some(&mut ref_trace))
            .unwrap()
    };

    // Armed decode wave: prefetch_engram_tokens -> arm_decode_engram -> step.
    let mut s0 = prefilled(&rig.model, &p0);
    let mut s1 = prefilled(&rig.model, &p1);
    rig.events.lock().unwrap().clear();

    let pre = rig
        .model
        .prefetch_engram_tokens(&[(s0.tokens(), d0), (s1.tokens(), d1)])
        .unwrap()
        .expect("F8Table supports async prefetch");
    let n_engram = rig.model.hasher().n_layers();
    let n_cols = rig.model.hasher().n_cols();
    let want_prefetches: Vec<SpyEv> = (0..n_engram)
        .map(|e| SpyEv::Prefetch(e, (d0.len() + d1.len()) * n_cols))
        .collect();
    assert_eq!(*rig.events.lock().unwrap(), want_prefetches);

    rig.model.arm_decode_engram(pre);
    let mut armed_trace = Trace::default();
    let armed_outs = {
        let mut owners = [
            OwnerRows {
                sess: &mut s0,
                ids: d0,
                want: Want::ALL,
            },
            OwnerRows {
                sess: &mut s1,
                ids: d1,
                want: Want::ALL,
            },
        ];
        rig.model
            .step(&mut owners, RowKind::Decode, None, Some(&mut armed_trace))
            .unwrap()
    };

    // Zero additional Prefetch or SyncRows calls inside wave_layers.
    let mut expected_events = want_prefetches;
    expected_events.extend(std::iter::repeat_n(SpyEv::Take, n_engram));
    assert_eq!(*rig.events.lock().unwrap(), expected_events);
    assert_eq!(armed_trace.engram_rows, ref_trace.engram_rows);
    for (a, r) in armed_outs.iter().zip(&ref_outs) {
        assert_eq!(
            read_bits(a.logits.as_ref().unwrap()),
            read_bits(r.logits.as_ref().unwrap())
        );
    }
    assert!(
        !rig.model.has_armed_decode_engram_for_test(),
        "armed prefetch must be consumed one-shot"
    );
}

#[test]
fn arm_decode_engram_mismatch_drops_and_falls_back_cleanly() {
    let rig = decode_rig(59, 0);
    let p0 = Rng::new(11).ids(12, TINY_V);
    let p1 = Rng::new(12).ids(12, TINY_V);
    let actual_ids: &[u32] = &[9, 17];

    // Reference wave for actual_ids on p0.
    let mut s_ref = prefilled(&rig.model, &p0);
    let ref_bits = read_bits(
        rig.model
            .forward(
                &mut s_ref,
                actual_ids,
                RowKind::Decode,
                Want::ALL,
                None,
                None,
            )
            .unwrap()
            .logits
            .as_ref()
            .unwrap(),
    );

    let n_engram = rig.model.hasher().n_layers();
    let n_cols = rig.model.hasher().n_cols();

    // Case 1: token ids mismatch.
    let mut s1 = prefilled(&rig.model, &p0);
    rig.events.lock().unwrap().clear();
    let bad_ids = rig
        .model
        .prefetch_engram_tokens(&[(s1.tokens(), &[5, 6])])
        .unwrap()
        .unwrap();
    rig.model.arm_decode_engram(bad_ids);
    let out1 = rig
        .model
        .forward(&mut s1, actual_ids, RowKind::Decode, Want::ALL, None, None)
        .unwrap();
    assert_eq!(read_bits(out1.logits.as_ref().unwrap()), ref_bits);
    // Must have fallen back to fresh prefetch (2x n_engram prefetches: armed + fallback).
    let prefetches = rig
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|ev| matches!(ev, SpyEv::Prefetch(_, n) if *n == 2 * n_cols))
        .count();
    assert_eq!(prefetches, 2 * n_engram);
    assert!(!rig.model.has_armed_decode_engram_for_test());

    // Case 2: owner count mismatch.
    let mut s2 = prefilled(&rig.model, &p0);
    let wrong_owners = rig
        .model
        .prefetch_engram_tokens(&[(s2.tokens(), actual_ids), (&p1, &[3])])
        .unwrap()
        .unwrap();
    rig.model.arm_decode_engram(wrong_owners);
    let out2 = rig
        .model
        .forward(&mut s2, actual_ids, RowKind::Decode, Want::ALL, None, None)
        .unwrap();
    assert_eq!(read_bits(out2.logits.as_ref().unwrap()), ref_bits);
    assert!(!rig.model.has_armed_decode_engram_for_test());

    // Case 3: same history length but different history tail.
    let mut altered_hist = p0.clone();
    *altered_hist.last_mut().unwrap() = (altered_hist.last().unwrap() + 1) % TINY_V as u32;
    let mut s3 = prefilled(&rig.model, &p0);
    let wrong_hist = rig
        .model
        .prefetch_engram_tokens(&[(&altered_hist, actual_ids)])
        .unwrap()
        .unwrap();
    rig.model.arm_decode_engram(wrong_hist);
    let out3 = rig
        .model
        .forward(&mut s3, actual_ids, RowKind::Decode, Want::ALL, None, None)
        .unwrap();
    assert_eq!(read_bits(out3.logits.as_ref().unwrap()), ref_bits);

    // Case 4: different span start length.
    let mut s4 = prefilled(&rig.model, &p0);
    let wrong_start = rig
        .model
        .prefetch_engram_tokens(&[(&p0[..p0.len() - 1], actual_ids)])
        .unwrap()
        .unwrap();
    rig.model.arm_decode_engram(wrong_start);
    let out4 = rig
        .model
        .forward(&mut s4, actual_ids, RowKind::Decode, Want::ALL, None, None)
        .unwrap();
    assert_eq!(read_bits(out4.logits.as_ref().unwrap()), ref_bits);
}

#[test]
fn warm_engram_anchors_populates_lru_cache_for_subsequent_prefetch() {
    let rig = decode_rig(71, 256);
    let p0 = Rng::new(21).ids(10, TINY_V);
    let p1 = Rng::new(22).ids(12, TINY_V);
    let (a0, a1) = (5u32, 19u32);

    assert_eq!(rig.table.cache_stats(), (0, 0));
    let warm = rig
        .model
        .warm_engram_anchors(&[(&p0, a0), (&p1, a1)])
        .unwrap();
    assert_eq!(warm.len(), rig.model.hasher().n_layers());

    // Wait until worker pool finishes caching all anchor rows, then drop without wait().
    let deadline = Instant::now() + Duration::from_secs(5);
    while !warm.iter().all(PrefetchHandle::is_ready) {
        assert!(Instant::now() < deadline, "anchor warm timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
    let (_, misses_after_warm) = rig.table.cache_stats();
    assert!(misses_after_warm > 0);
    drop(warm);

    // Full verify prefetch with the same anchors + new drafts hits cache for all anchor rows.
    let pre = rig
        .model
        .prefetch_engram_tokens(&[(&p0, &[a0, 31, 42]), (&p1, &[a1, 7, 11])])
        .unwrap()
        .unwrap();
    let (hits_after_full, _) = rig.table.cache_stats();
    assert!(
        hits_after_full >= misses_after_warm,
        "expected anchor rows ({misses_after_warm}) to hit cache, got {hits_after_full}"
    );
    drop(pre);
}

#[test]
fn warm_engram_anchors_skips_io_when_cache_disabled() {
    let rig = decode_rig(72, 0);
    assert!(!rig.table.cache_enabled());
    let p0 = Rng::new(23).ids(10, TINY_V);
    let p1 = Rng::new(24).ids(12, TINY_V);
    let (a0, a1) = (5u32, 19u32);

    rig.events.lock().unwrap().clear();
    let warm = rig
        .model
        .warm_engram_anchors(&[(&p0, a0), (&p1, a1)])
        .unwrap();
    assert!(
        warm.is_empty(),
        "warm_engram_anchors must return no handles when cache is disabled"
    );
    assert!(
        rig.events.lock().unwrap().is_empty(),
        "warm_engram_anchors must issue zero table prefetches/reads when cache is disabled"
    );
    assert_eq!(
        rig.table.read_stats().0,
        0,
        "warm_engram_anchors must read 0 bytes from disk when cache is disabled"
    );
    assert_eq!(rig.table.cache_stats(), (0, 0));
}

#[test]
fn decode_wave_with_pending_engram_flushes_and_matches_ready_bitwise() {
    let rig = decode_rig(83, 0);
    let p0 = Rng::new(31).ids(12, TINY_V);
    let ids: &[u32] = &[11, 23];

    // Ready reference (0 ms delay, pre-waited).
    let mut s_ready = prefilled(&rig.model, &p0);
    let pre = rig
        .model
        .prefetch_engram_tokens(&[(s_ready.tokens(), ids)])
        .unwrap()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !pre.is_ready() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    rig.model.arm_decode_engram(pre);
    let want_bits = read_bits(
        rig.model
            .forward(&mut s_ready, ids, RowKind::Decode, Want::ALL, None, None)
            .unwrap()
            .logits
            .as_ref()
            .unwrap(),
    );

    // Delayed SSD reads: `!h.is_ready()` triggers GPU carry async_eval before blocking.
    let mut s_delayed = prefilled(&rig.model, &p0);
    rig.shards.delay_ms.store(25, Ordering::Relaxed);
    let got_bits = read_bits(
        rig.model
            .forward(&mut s_delayed, ids, RowKind::Decode, Want::ALL, None, None)
            .unwrap()
            .logits
            .as_ref()
            .unwrap(),
    );
    rig.shards.delay_ms.store(0, Ordering::Relaxed);
    assert_eq!(got_bits, want_bits);
}
