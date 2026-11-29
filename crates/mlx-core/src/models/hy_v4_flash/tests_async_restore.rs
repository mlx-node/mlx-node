//! End-to-end tests for Step 6: Async `WaitingForSsd` SSD restore for `hy_v4_flash`,
//! `PrefixDisk::attach_state_only`, PR `#413` transient `ObjectRead::Io` preservation,
//! and shared AR -> SSD -> DFly2-B6 restore parity.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use mlx_paged_attn::{
    ColdGroup, ColdObject, ColdSidecar, ColdStateLabel, ColdStateObject, MakeRoom,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::chat::Inner;
use super::config::HyV4FlashConfig;
use super::ladder::Kind;
use super::paged::PageGeometry;
use super::persist::{
    Disk, Identity, PoolBlocks, Read, SEGMENT_BOUND, config_digest, fingerprint, identity_text,
};
use super::persist_codec::{
    StateShape, TestEvalFaultGuard, test_decode_state_calls, test_decode_state_phase2_calls,
    try_decode_state,
};
use super::persist_writer::Telemetry;
use super::prefix_state::{Key, PrefixState};
use super::restore::{MAX_INFLIGHT_STATE_READS, TestHoldStateReadGuard};
use super::sched::{pass_keys, resume_from_disk};
use super::test_support::Temp;
use super::tests_dfly2_integration::{
    TestStream, build_tiny_hy4_inner, build_tiny_hy4_native_mtp_inner, chat_cfg, metal_available,
    msg_from_ids, run_scheduled_sync,
};
use crate::disk_tier::binary_codec::segment_sidecar_layout;
use crate::disk_tier::prefix_disk::PrefixCodec;
use crate::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity, open_disk_tier};
use crate::engine::backend::ChatBackend;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, HybridSchedulerState, ScheduledPrefixAdmission,
};
use crate::model_thread::LoopControl;
use crate::stream::Stream;
use crate::transformer::cold_tier::sync_restore_blocks;
use crate::transformer::paged_kv_cache_adapter::{RestoreUploadBudget, SeqId};

/// Opens a persistent `Disk` over `cache_root` using the shared AR/DFly2 (`mtp off`)
/// `identity_text()` and sets `minimum = 32`, `delay = 0` so synthetic 40-token turns
/// persist immediately to SSD.
fn open_shared_ssd_disk(
    cache_root: &Temp,
    cfg: &HyV4FlashConfig,
    telemetry: Arc<Telemetry>,
    shard_tag: &str,
) -> Disk {
    let page = PageGeometry::of(cfg).expect("page geometry");
    let shape = StateShape::of(cfg, false).expect("state shape (mtp off)");
    let shards = vec![shard_tag.to_string()];
    let id_text = identity_text(&Identity {
        shards: &shards,
        config: config_digest(cfg),
        page,
        window: cfg.window,
        mtp: false,
        gpu: 0,
        vision_identity: None,
    });
    assert!(id_text.contains("window 8 slack 6\n"));
    assert!(id_text.contains("mtp off\n"));
    let (namespace, fp) = fingerprint(&id_text).expect("fingerprint");
    let tmp = cache_root.join("tmp");
    std::fs::create_dir_all(&tmp).expect("create tmp dir");
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(512 << 20),
        persistent: true,
        cache_dir: Some(cache_root.join("cache")),
        temp_root: Some(tmp),
    };
    let pid = PersistentIdentity {
        namespace,
        state: fp,
        kv: fp,
    };
    let tier = open_disk_tier(&opts, || Some(pid), shape.span_bytes()).expect("open disk tier");
    assert!(tier.persistent);
    let mut disk = Disk::open(tier, telemetry, shape, page).expect("open Hy4 Disk");
    disk.minimum = 32;
    disk.delay = Duration::ZERO;
    disk
}

/// Attaches the shared persistent SSD `Disk` to `inner` (verifying `StateOnly`
/// cold-tier backing) and returns the number of adopted disk-only states.
fn attach_shared_ssd(
    inner: &mut Inner,
    cfg: &HyV4FlashConfig,
    cache_root: &Temp,
    shard_tag: &str,
) -> u64 {
    let telem = Arc::clone(&inner.telemetry);
    let disk = open_shared_ssd_disk(cache_root, cfg, telem, shard_tag);
    let adopted = inner
        .paged_mut()
        .expect("paged mode")
        .attach_disk(disk)
        .expect("attach disk");
    let cold = inner
        .paged()
        .expect("paged")
        .adapter
        .cold_tier()
        .expect("cold tier attached");
    assert!(
        cold.state_only(),
        "Hy4 Disk::attach must use ColdContextBacking::StateOnly"
    );
    adopted
}

/// Flushes all pending KV blocks and `HY4S` state blobs on `inner` to SSD.
fn flush_ssd(inner: &mut Inner) {
    let p = inner.paged_mut().expect("paged");
    let super::sched::Paged {
        disk,
        states,
        adapter,
        ..
    } = p;
    let disk = disk.as_mut().expect("disk attached");
    let ok = disk.flush_points(
        states.store_mut(),
        &mut PoolBlocks(adapter),
        Instant::now() + Duration::from_secs(30),
    );
    assert!(ok, "flush_points must land all KV blocks and HY4S states");
}

/// Populates `cache_root` by running Turn 1 in AR mode on `prompt1` and flushing
/// to SSD, then drops the AR model completely to simulate a clean restart.
fn populate_ssd_from_ar(cache_root: &Temp, prompt1: &[u32], shard_tag: &str) {
    let (mut ar_inner, cfg, _model_tmp) = build_tiny_hy4_inner(false, true, 2);
    assert_eq!(
        attach_shared_ssd(&mut ar_inner, &cfg, cache_root, shard_tag),
        0
    );
    let mut ar_sched = HybridSchedulerState::new(ar_inner).expect("scheduler");
    let (_, ar_t1) = run_scheduled_sync(
        &mut ar_sched,
        msg_from_ids(prompt1),
        chat_cfg("ar-writer", 8, false, 0.0),
    );
    assert_eq!(ar_t1.len(), 8);
    assert!(
        ar_sched.inner.paged().unwrap().published >= 1,
        "AR Turn 1 must publish a prefix state at row 32"
    );
    flush_ssd(&mut ar_sched.inner);
    assert!(
        ar_sched.inner.telemetry.durable.load(Ordering::Relaxed) >= 1,
        "AR Turn 1 must persist at least one durable HY4S state to SSD"
    );
    drop(ar_sched);
}

fn render_prompt(inner: &Inner, ids: &[u32], enable_mtp: bool) -> Vec<u32> {
    let msgs = msg_from_ids(ids);
    let cfg = chat_cfg("render", 8, enable_mtp, 0.0);
    inner
        .tokenizer()
        .expect("tokenizer")
        .apply_chat_template_with_config(&msgs, true, &cfg, false)
        .expect("render prompt")
}

/// Drives a `Hy4RestoreTicket` to completion through `poll_scheduled_restore`
/// and `land_scheduled_restore`.
fn poll_and_land(
    inner: &mut Inner,
    seq: SeqId,
    restore: &mut super::restore::Hy4RestoreTicket,
    prompt_tokens: &[u32],
) -> crate::engine::hybrid_scheduler::ScheduledRestoreResult<super::sched::Prefix> {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !Inner::scheduled_restore_lands(restore) {
        assert!(
            Instant::now() < deadline,
            "async Hy4RestoreTicket did not finish within 10s"
        );
        let mut uploads = RestoreUploadBudget::per_pass();
        let polled = inner
            .poll_scheduled_restore(seq, restore, &mut uploads, prompt_tokens, &[], false)
            .expect("poll_scheduled_restore");
        assert!(polled.is_none());
        if !Inner::scheduled_restore_lands(restore) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    inner.activate_paged_seq(seq).expect("activate seq");
    inner
        .land_scheduled_restore(seq, restore, prompt_tokens, &[], false)
        .expect("land_scheduled_restore")
        .expect("landed result")
}

// ============================================================================
// Test 1: Shared AR -> SSD -> Restart -> Async DFly2-B6 Restore Round-Trip
// ============================================================================

#[test]
fn ar_ssd_restart_async_dfly2_restore_round_trip() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-ar-to-dfly2-ssd");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt2_branch = prefix32.clone();
    prompt2_branch.extend((0..10u32).map(|i| 50 + i));

    // 1. Run Turn 1 in AR mode, flush KV + HY4S state to SSD, drop AR model.
    const TAG: &str = "hy4-test1-ar-dfly2";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    // Compute cold AR ground truth on `prompt2_branch` for bit-exact comparison.
    let ar_branch_gt = {
        let (ar_ref, _, _tmp) = build_tiny_hy4_inner(false, true, 2);
        let mut sched = HybridSchedulerState::new(ar_ref).unwrap();
        let (_, toks) = run_scheduled_sync(
            &mut sched,
            msg_from_ids(&prompt2_branch),
            chat_cfg("ar-gt", 12, false, 0.0),
        );
        assert_eq!(toks.len(), 12);
        toks
    };

    // 2. Direct ticket lifecycle on fresh DFly2-B6 model:
    //    `prepare_scheduled_prefix` -> `Waiting` -> `poll` -> `land` -> suffix prefill ->
    //    `Dfly2Seed` seeded -> step-0 DFly2 proposal of 5 drafts -> 0 sync SSD block restores!
    {
        let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        let adopted = attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG);
        assert!(
            adopted >= 1,
            "fresh DFly2-B6 model must adopt AR-written SSD state"
        );
        let rendered = render_prompt(&dfly, &prompt2_branch, true);
        let sync_before = sync_restore_blocks();

        let seq: SeqId = 10;
        let admission = dfly
            .prepare_scheduled_prefix(seq, &rendered, &[], true, 0, 32)
            .expect("prepare_scheduled_prefix");
        let ScheduledPrefixAdmission::Waiting {
            provisional,
            mut restore,
        } = admission
        else {
            panic!("expected ScheduledPrefixAdmission::Waiting for cold SSD-backed DFly2 turn");
        };
        assert_eq!(provisional.cached, 0);
        assert_eq!(provisional.suffix, rendered.len());
        assert_eq!(restore.depth(), 32);
        assert!(restore.reserved_blocks() >= 1);

        let landed = poll_and_land(&mut dfly, seq, &mut restore, &rendered);
        drop(restore);

        assert!(
            landed.bytes_restored > 0,
            "async SSD restore must report bytes_restored > 0"
        );
        assert_eq!(landed.prefix.cached, 32);
        assert!(landed.prefix.suffix >= 1);
        assert_eq!(
            sync_restore_blocks(),
            sync_before,
            "async SSD restore must perform zero synchronous KV block walks on model thread"
        );
        assert!(
            !dfly.paged().unwrap().adapter.aux_prefix_unbacked(),
            "land_scheduled_restore must confirm_aux_prefix_primed on StateOnly tier"
        );

        // Begin DFly2 speculation at restored boundary `32`, run suffix prefill,
        // verify `Dfly2Seed` is captured, and confirm step-0 DFly2 drafts!
        assert!(dfly.begin_scheduled_speculation(seq, 32).unwrap());
        let logits = dfly
            .run_scheduled_prefill_slice(
                seq,
                &rendered,
                &landed.prefix,
                32,
                rendered.len(),
                Stream::generation(),
                true,
            )
            .unwrap()
            .expect("final suffix chunk logits");
        let anchor = {
            let id = logits.argmax(-1, Some(false)).unwrap();
            id.eval();
            id.to_int32().unwrap()[0] as u32
        };
        assert_eq!(
            anchor, ar_branch_gt[0],
            "first token after SSD restore matches AR"
        );
        {
            let lane = dfly
                .paged()
                .unwrap()
                .spec
                .dfly2_lanes
                .get(&seq)
                .expect("dfly2 lane registered");
            let seed = lane
                .seed
                .as_ref()
                .expect("suffix prefill must capture Dfly2Seed");
            assert_eq!(seed.pos, rendered.len());
        }
        assert!(dfly.reserve_scheduled_speculation(seq, 6).unwrap());
        let params = dfly.resolve_params(&chat_cfg("step0", 12, true, 0.0));
        let mut rng = StdRng::seed_from_u64(42);
        let proposal = dfly
            .propose_scheduled(seq, anchor, 5, &params, &mut rng, false)
            .expect("step-0 DFly2 proposal after SSD restore");
        assert_eq!(
            proposal.draft_ids.len(),
            5,
            "DFly2-B6 must draft 5 tokens on step 0 immediately after async SSD restore"
        );
    }

    // 3. Full end-to-end `HybridSchedulerState` run on a second fresh DFly2-B6 model:
    //    verifies `WaitingForSsd` -> poll -> land -> DFly2 decode -> bit-exact AR parity!
    {
        let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG) >= 1);
        let sync_before = sync_restore_blocks();
        let mut sched = HybridSchedulerState::new(dfly).unwrap();
        let (res, dfly_tokens) = run_scheduled_sync(
            &mut sched,
            msg_from_ids(&prompt2_branch),
            chat_cfg("dfly-restored", 12, true, 0.0),
        );
        assert_eq!(
            dfly_tokens, ar_branch_gt,
            "async SSD-restored DFly2-B6 output must match AR bit-for-bit"
        );
        assert!(
            res.cached_tokens >= 32,
            "expected cached_tokens >= 32, got {}",
            res.cached_tokens
        );
        assert!(
            sched.scheduler_stats().ssd_restore_bytes > 0,
            "scheduler stats must record ssd_restore_bytes > 0"
        );
        assert_eq!(sched.scheduler_stats().ssd_restore_waiting, 0);
        assert_eq!(
            sync_restore_blocks(),
            sync_before,
            "HybridScheduler SSD restore must perform zero synchronous model-thread KV restores"
        );
    }
}

// ============================================================================
// Test 2: Concurrent Non-Blocking DFly2 Decode While Peer Parks in WaitingForSsd
// ============================================================================

#[test]
fn concurrent_non_blocking_dfly2_decode_during_ssd_restore() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-concurrent-ssd-restore");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));
    let prompt_a: Vec<u32> = (0..24u32).map(|i| 2 + ((i * 7 + 3) % 80)).collect();

    // Populate SSD from AR Turn 1 and drop AR model.
    const TAG: &str = "hy4-test2-concurrent";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    // Cold AR ground truth for both Lane A and Lane B.
    let (gt_a, gt_b) = {
        let (ar_ref, _, _tmp) = build_tiny_hy4_inner(false, true, 2);
        let mut sched = HybridSchedulerState::new(ar_ref).unwrap();
        let (_, a) = run_scheduled_sync(
            &mut sched,
            msg_from_ids(&prompt_a),
            chat_cfg("gt-a", 18, false, 0.0),
        );
        let (_, b) = run_scheduled_sync(
            &mut sched,
            msg_from_ids(&prompt_b),
            chat_cfg("gt-b", 12, false, 0.0),
        );
        (a, b)
    };

    // Open fresh 2-lane DFly2-B6 model adopting the SSD state.
    let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
    assert!(attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG) >= 1);
    let fp = dfly.paged().unwrap().disk.as_ref().unwrap().fingerprint();
    let mut sched = HybridSchedulerState::new(dfly).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // Start Lane A (cold prompt, DFly2 enabled) and drive until it is actively decoding.
    let mut stream_a = TestStream::new(msg_from_ids(&prompt_a), chat_cfg("lane-a", 18, true, 0.0));
    stream_a.send(&tx);
    for _ in 0..64 {
        let _ = sched.drive(&mut rx);
        stream_a.poll();
        if !stream_a.chunks.is_empty() {
            break;
        }
    }
    assert!(
        !stream_a.chunks.is_empty() && stream_a.done.is_none(),
        "Lane A must be actively decoding before Lane B arrives"
    );

    // Hold Track B so Lane B deterministically stays parked in `WaitingForSsd`.
    let gate = TestHoldStateReadGuard::arm(fp);
    let mut stream_b = TestStream::new(msg_from_ids(&prompt_b), chat_cfg("lane-b", 12, true, 0.0));
    stream_b.send(&tx);

    // Drive until Lane B parks in `WaitingForSsd` and Track B enters the gate.
    for _ in 0..64 {
        let _ = sched.drive(&mut rx);
        stream_a.poll();
        stream_b.poll();
        if sched.scheduler_stats().ssd_restore_waiting == 1 {
            break;
        }
    }
    assert_eq!(
        sched.scheduler_stats().ssd_restore_waiting,
        1,
        "Lane B must be parked in TurnStatus::WaitingForSsd"
    );
    assert!(
        gate.wait_entered(Duration::from_secs(5)),
        "Track B reader thread must enter the state read gate"
    );

    // While Lane B is STILL parked in `WaitingForSsd`, verify Lane A keeps completing
    // real DFly2 decode steps without blocking!
    let a_chunks_while_b_parked_start = stream_a.chunks.len();
    let mut a_progressed = false;
    for _ in 0..32 {
        assert_eq!(
            sched.scheduler_stats().ssd_restore_waiting,
            1,
            "Lane B must stay parked while gate is held"
        );
        assert!(
            stream_b.chunks.is_empty(),
            "Lane B must not decode while parked"
        );
        let _ = sched.drive(&mut rx);
        stream_a.poll();
        stream_b.poll();
        if stream_a.chunks.len() > a_chunks_while_b_parked_start {
            a_progressed = true;
            break;
        }
    }
    assert!(
        a_progressed,
        "Lane A must advance DFly2 decode steps while Lane B is parked in WaitingForSsd"
    );

    // Release Track B gate so Lane B lands and both lanes finish.
    gate.release();
    drop(gate);
    drop(tx);
    for _ in 0..512 {
        let a_done = stream_a.poll();
        let b_done = stream_b.poll();
        if a_done && b_done {
            break;
        }
        if matches!(sched.drive(&mut rx), LoopControl::Break) {
            stream_a.poll();
            stream_b.poll();
            break;
        }
    }

    assert!(stream_a.done.is_some(), "Lane A must finish cleanly");
    assert!(stream_b.done.is_some(), "Lane B must finish cleanly");
    assert_eq!(
        stream_a.collected_ids(&sched.inner),
        gt_a,
        "Lane A DFly2 tokens must match AR bit-for-bit"
    );
    assert_eq!(
        stream_b.collected_ids(&sched.inner),
        gt_b,
        "Lane B SSD-restored DFly2 tokens must match AR bit-for-bit"
    );
    assert!(
        sched.scheduler_stats().ssd_restore_bytes > 0,
        "Lane B must restore bytes from SSD"
    );
    assert_eq!(sched.scheduler_stats().ssd_restore_waiting, 0);
    assert!(
        stream_b.done.as_ref().unwrap().cached_tokens.unwrap_or(0) >= 32,
        "Lane B must report >= 32 cached tokens"
    );
    assert_eq!(
        sched
            .inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .read_waiters(),
        0,
        "read_waiters must return to 0 after restore completes"
    );
}

// ============================================================================
// Test 3: Mid-Restore Cancellation Cleanup (Direct Ticket Drop + Scheduler Cancel)
// ============================================================================

#[test]
fn mid_restore_cancellation_restores_pool_and_clears_holds() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-cancel-ssd-restore");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));

    const TAG: &str = "hy4-test3-cancel";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    // Part A: Direct `Hy4RestoreTicket` drop mid-restore.
    {
        let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG) >= 1);
        let fp = dfly.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let rendered = render_prompt(&dfly, &prompt_b, true);

        let initial_tel = dfly.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;
        assert_eq!(initial_tel.allocated_blocks, 0);
        assert_eq!(
            dfly.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
            0
        );

        let gate = TestHoldStateReadGuard::arm(fp);
        let admission = dfly
            .prepare_scheduled_prefix(55, &rendered, &[], true, 0, 32)
            .expect("prepare_scheduled_prefix");
        let ScheduledPrefixAdmission::Waiting { restore, .. } = admission else {
            panic!("expected Waiting ticket");
        };
        assert!(gate.wait_entered(Duration::from_secs(5)));
        assert!(restore.reserved_blocks() >= 1);
        assert!(dfly.paged().unwrap().disk.as_ref().unwrap().read_waiters() >= 1);
        let during_tel = dfly.paged().unwrap().adapter.block_telemetry().unwrap();
        assert!(
            during_tel.free_blocks + during_tel.evictable_blocks < initial_avail,
            "active ticket must reserve KV pool blocks"
        );

        // Cancel by dropping the ticket mid-restore while Track B is still paused!
        drop(restore);

        let after_tel = dfly.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(
            after_tel.allocated_blocks, initial_tel.allocated_blocks,
            "dropping ticket mid-restore must release all allocated/reserved blocks immediately"
        );
        assert_eq!(
            after_tel.free_blocks + after_tel.evictable_blocks,
            initial_avail,
            "KV pool available blocks must return to exact initial count"
        );

        // Release gate so Track B observes cancel flag and exits cleanly.
        drop(gate);
        let deadline = Instant::now() + Duration::from_secs(5);
        while dfly.paged().unwrap().disk.as_ref().unwrap().read_waiters() > 0 {
            assert!(
                Instant::now() < deadline,
                "Track B failed to release ReadWait after ticket drop"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // Part B: Mid-restore cancellation through `HybridSchedulerState::reap_cancelled_waiters`,
    // followed by a healthy restore on the same model proving zero leaked holds/blocks!
    {
        let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG) >= 1);
        let fp = dfly.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let initial_tel = dfly.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;

        let mut sched = HybridSchedulerState::new(dfly).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let gate = TestHoldStateReadGuard::arm(fp);
        let mut stream =
            TestStream::new(msg_from_ids(&prompt_b), chat_cfg("cancel-me", 8, true, 0.0));
        stream.send(&tx);
        for _ in 0..64 {
            let _ = sched.drive(&mut rx);
            if sched.scheduler_stats().ssd_restore_waiting == 1 {
                break;
            }
        }
        assert_eq!(sched.scheduler_stats().ssd_restore_waiting, 1);
        assert!(gate.wait_entered(Duration::from_secs(5)));

        // Cancel parked turn and drive scheduler to reap it.
        stream.cancelled.store(true, Ordering::Relaxed);
        for _ in 0..32 {
            let _ = sched.drive(&mut rx);
            if stream.poll() {
                break;
            }
        }
        assert!(
            stream.cancelled_err,
            "cancelled WaitingForSsd turn must deliver cancellation error"
        );
        assert_eq!(sched.scheduler_stats().ssd_restore_waiting, 0);
        drop(gate);

        let deadline = Instant::now() + Duration::from_secs(5);
        while sched
            .inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .read_waiters()
            > 0
        {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }

        let after_tel = sched
            .inner
            .paged()
            .unwrap()
            .adapter
            .block_telemetry()
            .unwrap();
        assert_eq!(after_tel.allocated_blocks, 0);
        assert_eq!(
            after_tel.free_blocks + after_tel.evictable_blocks,
            initial_avail
        );
        drop(tx);

        // Subsequent normal restore on the same model still succeeds cleanly!
        let (res, toks) = run_scheduled_sync(
            &mut sched,
            msg_from_ids(&prompt_b),
            chat_cfg("after-cancel", 8, true, 0.0),
        );
        assert_eq!(toks.len(), 8);
        assert!(res.cached_tokens >= 32);
        assert!(sched.scheduler_stats().ssd_restore_bytes > 0);
    }
}

// ============================================================================
// Test 4: PR #413 Transient `ObjectRead::Io` Preservation vs Confirmed Corrupt
// ============================================================================

#[cfg(unix)]
struct ChmodGuard {
    path: std::path::PathBuf,
    restore_mode: u32,
}

#[cfg(unix)]
impl ChmodGuard {
    fn lock_dir(path: &Path) -> Self {
        use std::os::unix::fs::PermissionsExt;
        let restore_mode = std::fs::metadata(path).unwrap().permissions().mode();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        Self {
            path: path.to_path_buf(),
            restore_mode,
        }
    }
}

#[cfg(unix)]
impl Drop for ChmodGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(
            &self.path,
            std::fs::Permissions::from_mode(self.restore_mode),
        );
    }
}

#[cfg(unix)]
#[test]
fn transient_object_read_io_preserves_ssd_entry_and_corrupt_prunes() {
    if !metal_available() {
        return;
    }
    // `chmod 000` does not deny root; skip only if running as uid 0.
    // SAFETY: pure POSIX uid query.
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-transient-io-pr413");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));

    const TAG: &str = "hy4-test4-pr413-io";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    // Part A: Sync `PrefixDisk::read_state` and `resume_from_disk` preserve on `ObjectRead::Io`.
    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let rendered = render_prompt(&inner, &prompt_b, true);
        let ends = inner.grid.ends(0, &rendered);
        let pass = pass_keys(&rendered, &ends, inner.grid.chunk());
        let key = Key {
            tokens: &rendered,
            keys: &pass,
            salt: 0,
        };
        let (entry_id, row, state_key, extra, root_dir) = {
            let p = inner.paged().unwrap();
            let found = p.states.disk_only_above(key, 0);
            assert_eq!(found.len(), 1);
            let (id, row) = found[0];
            let entry = p.states.store().get(id).unwrap();
            (
                id,
                row,
                entry.disk().unwrap().key,
                entry.extra_keys().to_vec(),
                p.disk.as_ref().unwrap().manager().root().to_path_buf(),
            )
        };

        // Inject real transient OS open/stat error (`ObjectRead::Io`) via `chmod 000` on cache root.
        {
            let _lock = ChmodGuard::lock_dir(&root_dir);
            let p = inner.paged_mut().unwrap();
            let super::sched::Paged { disk, states, .. } = p;
            let read = disk.as_mut().unwrap().read_state(
                states.store_mut(),
                state_key,
                row,
                &extra,
                &[],
                SEGMENT_BOUND,
            );
            assert!(
                matches!(read, Read::Io),
                "transient ObjectRead::Io must return Read::Io"
            );
            assert!(
                disk.as_ref()
                    .unwrap()
                    .manager()
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "transient ObjectRead::Io must NOT remove state key from ColdCacheManager"
            );
            assert_eq!(
                inner.telemetry.dropped_chain.load(Ordering::Relaxed),
                0,
                "transient ObjectRead::Io must NOT bump dropped_chain"
            );

            // `resume_from_disk` must also return None WITHOUT removing `entry_id`.
            let budget = inner.restore_budget();
            let resumed = resume_from_disk(inner.paged_mut().unwrap(), 1, key, None, budget, false);
            assert!(resumed.is_none());
            assert!(
                inner
                    .paged()
                    .unwrap()
                    .states
                    .store()
                    .get(entry_id)
                    .is_some(),
                "resume_from_disk must preserve store entry on Read::Io"
            );
        }

        // After permissions recover, immediate `read_state` succeeds!
        let p = inner.paged_mut().unwrap();
        let super::sched::Paged { disk, states, .. } = p;
        let recovered = disk.as_mut().unwrap().read_state(
            states.store_mut(),
            state_key,
            row,
            &extra,
            &[],
            SEGMENT_BOUND,
        );
        assert!(
            matches!(recovered, Read::State(s) if s.row == row),
            "SSD state must still read back cleanly once transient I/O clears"
        );
    }

    // Part B: Async `Hy4RestoreTicket` preserves on transient `ObjectRead::Io` and recovers!
    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let fp = inner.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let rendered = render_prompt(&inner, &prompt_b, true);
        let (entry_id, state_key, root_dir) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (
                entry.id(),
                entry.disk().unwrap().key,
                p.disk.as_ref().unwrap().manager().root().to_path_buf(),
            )
        };

        let gate = TestHoldStateReadGuard::arm(fp);
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(81, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket");
        };
        assert!(gate.wait_entered(Duration::from_secs(5)));

        // Let Track A land KV blocks while directory is still readable.
        let kv_deadline = Instant::now() + Duration::from_secs(5);
        while !restore.is_kv_landed_or_hot() {
            assert!(Instant::now() < kv_deadline);
            let mut uploads = RestoreUploadBudget::per_pass();
            inner
                .poll_scheduled_restore(81, &mut restore, &mut uploads, &rendered, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }

        // Lock dir right before Track B reads `HY4S`, so Track B hits real `ObjectRead::Io`.
        {
            let _lock = ChmodGuard::lock_dir(&root_dir);
            gate.release();
            let st_deadline = Instant::now() + Duration::from_secs(5);
            while !Inner::scheduled_restore_lands(&restore) {
                assert!(Instant::now() < st_deadline);
                let mut uploads = RestoreUploadBudget::per_pass();
                inner
                    .poll_scheduled_restore(81, &mut restore, &mut uploads, &rendered, &[], false)
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(
                restore.is_state_io(),
                "Track B must classify transient ObjectRead::Io as StatePhase::Io"
            );
        }
        drop(gate);

        inner.activate_paged_seq(81).unwrap();
        let fallback = inner
            .land_scheduled_restore(81, &mut restore, &rendered, &[], false)
            .unwrap()
            .unwrap();
        drop(restore);

        assert_eq!(fallback.bytes_restored, 0);
        assert!(
            inner
                .paged()
                .unwrap()
                .states
                .store()
                .get(entry_id)
                .is_some(),
            "async StatePhase::Io landing must NOT remove store entry"
        );
        assert!(
            inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .manager()
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "async StatePhase::Io landing must NOT prune SSD state object"
        );
        assert_eq!(inner.telemetry.dropped_chain.load(Ordering::Relaxed), 0);

        // Drop `inner` first to release the persistent namespace file lock before
        // reopening a fresh model over the same `cache_dir`!
        drop(inner);

        // Fresh retry on a new model over the same `cache_dir` succeeds with bytes_restored > 0!
        let (mut inner2, cfg2, _tmp2) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner2, &cfg2, &cache_root, TAG) >= 1);
        let rendered2 = render_prompt(&inner2, &prompt_b, true);
        let ScheduledPrefixAdmission::Waiting {
            restore: mut restore2,
            ..
        } = inner2
            .prepare_scheduled_prefix(82, &rendered2, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket on recovery retry");
        };
        let landed2 = poll_and_land(&mut inner2, 82, &mut restore2, &rendered2);
        drop(restore2);
        assert!(landed2.bytes_restored > 0);
        assert_eq!(landed2.prefix.cached, 32);
    }

    // Part C: Confirmed corrupt state file on SSD MUST prune store entry & SSD index!
    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let rendered = render_prompt(&inner, &prompt_b, true);
        let (entry_id, state_key, root_dir) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (
                entry.id(),
                entry.disk().unwrap().key,
                p.disk.as_ref().unwrap().manager().root().to_path_buf(),
            )
        };

        // Locate and corrupt the on-disk state file (flipping payload bytes triggers SHA-256
        // checksum mismatch -> `ObjectRead::Corrupt` -> ColdCacheManager prunes it!).
        let key_hex = state_key.to_hex();
        let state_file = std::fs::read_dir(&root_dir)
            .unwrap()
            .filter_map(std::result::Result::ok)
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&key_hex))
            })
            .expect("find on-disk state file");
        let mut data = std::fs::read(&state_file).unwrap();
        let last = data.len() - 1;
        data[last] ^= 0xFF;
        std::fs::write(&state_file, &data).unwrap();

        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(83, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket before corrupt read");
        };
        let landed = poll_and_land(&mut inner, 83, &mut restore, &rendered);
        assert!(
            restore.is_state_failed(),
            "corrupted state file must land as StatePhase::Failed"
        );
        drop(restore);

        assert_eq!(landed.bytes_restored, 0);
        assert!(
            inner
                .paged()
                .unwrap()
                .states
                .store()
                .get(entry_id)
                .is_none(),
            "confirmed corrupt state must be removed from states store"
        );
        assert!(
            !inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .manager()
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "confirmed corrupt state must be pruned from ColdCacheManager"
        );
        assert!(
            inner.telemetry.dropped_chain.load(Ordering::Relaxed) >= 1,
            "confirmed corrupt state must bump dropped_chain"
        );
    }
}

// ============================================================================
// Test 5: Early Abandonment on Unusable Track & Restore Deadline Expiry
// ============================================================================

#[test]
fn unusable_track_abandons_ticket_immediately_and_releases_holds() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));

    // Subtest A: Track A fails (corrupt KV block on SSD) while Track B is
    // held indefinitely by `TestHoldStateReadGuard`. Ticket MUST abandon
    // immediately without waiting for Track B, release KV block reservations
    // & ReadWait immediately, and fall back cleanly!
    {
        let cache_root = Temp::new("hy4-abandon-track-a-fail");
        const TAG_A: &str = "hy4-test5-track-a";
        populate_ssd_from_ar(&cache_root, &prompt1, TAG_A);

        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG_A) >= 1);
        let fp = inner.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let rendered = render_prompt(&inner, &prompt_b, true);
        let (state_key, root_dir) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (
                entry.disk().unwrap().key,
                p.disk.as_ref().unwrap().manager().root().to_path_buf(),
            )
        };
        let initial_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;

        // Corrupt all on-disk KV block object files (not the state file) so
        // Track A hits checksum mismatch -> `ChainPrefetchPoll::Lost`.
        let state_hex = state_key.to_hex();
        let mut corrupted_kv = 0usize;
        for entry in std::fs::read_dir(&root_dir).unwrap().flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".safetensors") && !name.starts_with(&state_hex) {
                let mut data = std::fs::read(&p).unwrap();
                if let Some(last) = data.last_mut() {
                    *last ^= 0xFF;
                    std::fs::write(&p, &data).unwrap();
                    corrupted_kv += 1;
                }
            }
        }
        assert!(
            corrupted_kv >= 1,
            "expected at least 1 on-disk KV .safetensors file"
        );

        // Hold Track B so it would otherwise stall forever.
        let gate = TestHoldStateReadGuard::arm(fp);
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(91, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket");
        };
        assert!(gate.wait_entered(Duration::from_secs(5)));
        assert!(restore.reserved_blocks() >= 1);
        assert!(inner.paged().unwrap().disk.as_ref().unwrap().read_waiters() >= 1);

        // Poll while Track B is STILL HELD by `gate` — Track A failure must
        // immediately mark the ticket landable and drop all holds/reservations!
        let deadline = Instant::now() + Duration::from_secs(5);
        while !Inner::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "ticket must abandon immediately when Track A fails while Track B is held"
            );
            let mut uploads = RestoreUploadBudget::per_pass();
            inner
                .poll_scheduled_restore(91, &mut restore, &mut uploads, &rendered, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(Inner::scheduled_restore_lands(&restore));
        assert_eq!(
            restore.reserved_blocks(),
            0,
            "abandoned ticket must immediately release KV block reservations"
        );
        let after_abandon_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(after_abandon_tel.allocated_blocks, 0);
        assert_eq!(
            after_abandon_tel.free_blocks + after_abandon_tel.evictable_blocks,
            initial_avail
        );

        // Cancel flag wakes Track B out of `maybe_wait` EVEN WHILE `gate` IS STILL HELD!
        let rw_deadline = Instant::now() + Duration::from_secs(5);
        while inner.paged().unwrap().disk.as_ref().unwrap().read_waiters() > 0 {
            assert!(
                Instant::now() < rw_deadline,
                "read_waiters must drop to 0 without waiting for stalled Track B gate"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(gate);

        // Landing falls back cleanly and allows full prefill + decode!
        inner.activate_paged_seq(91).unwrap();
        let fallback = inner
            .land_scheduled_restore(91, &mut restore, &rendered, &[], false)
            .unwrap()
            .unwrap();
        drop(restore);
        assert_eq!(fallback.bytes_restored, 0);
        assert_eq!(fallback.prefix.cached, 0);
        let logits = inner
            .run_scheduled_prefill_slice(
                91,
                &rendered,
                &fallback.prefix,
                0,
                rendered.len(),
                Stream::generation(),
                true,
            )
            .unwrap();
        assert!(logits.is_some(), "fallback prefill must complete cleanly");
    }

    // Subtest B: Track B fails (corrupt HY4S state on SSD) while Track A is
    // stalled at 0 upload budget (`RestoreUploadBudget::chunks(0)`). Ticket MUST
    // abandon immediately without advancing Track A!
    {
        let cache_root = Temp::new("hy4-abandon-track-b-fail");
        const TAG_B: &str = "hy4-test5-track-b";
        populate_ssd_from_ar(&cache_root, &prompt1, TAG_B);

        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG_B) >= 1);
        let rendered = render_prompt(&inner, &prompt_b, true);
        let (entry_id, state_key, root_dir) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (
                entry.id(),
                entry.disk().unwrap().key,
                p.disk.as_ref().unwrap().manager().root().to_path_buf(),
            )
        };
        let initial_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;

        // Corrupt ONLY the on-disk state file.
        let key_hex = state_key.to_hex();
        let state_file = std::fs::read_dir(&root_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&key_hex))
            })
            .expect("find on-disk state file");
        let mut data = std::fs::read(&state_file).unwrap();
        let last = data.len() - 1;
        data[last] ^= 0xFF;
        std::fs::write(&state_file, &data).unwrap();

        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(92, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket");
        };
        assert!(restore.reserved_blocks() >= 1);

        // Poll with ZERO upload budget so Track A stays `Reading` forever!
        let deadline = Instant::now() + Duration::from_secs(5);
        while !Inner::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "ticket must abandon immediately when Track B fails while Track A is stalled"
            );
            let mut zero_uploads = RestoreUploadBudget::chunks(0);
            inner
                .poll_scheduled_restore(92, &mut restore, &mut zero_uploads, &rendered, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(restore.is_state_failed());
        assert!(
            !restore.is_kv_landed_or_hot(),
            "Track A must have been abandoned without completing"
        );
        assert_eq!(restore.reserved_blocks(), 0);
        let after_abandon_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(after_abandon_tel.allocated_blocks, 0);
        assert_eq!(
            after_abandon_tel.free_blocks + after_abandon_tel.evictable_blocks,
            initial_avail
        );
        assert_eq!(
            inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
            0
        );

        inner.activate_paged_seq(92).unwrap();
        let fallback = inner
            .land_scheduled_restore(92, &mut restore, &rendered, &[], false)
            .unwrap()
            .unwrap();
        drop(restore);
        assert_eq!(fallback.bytes_restored, 0);
        assert!(
            inner
                .paged()
                .unwrap()
                .states
                .store()
                .get(entry_id)
                .is_none(),
            "corrupt state entry must still be pruned on fallback landing"
        );
    }
}

#[test]
fn restore_deadline_expiry_abandons_preserves_ssd_and_allows_retry() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-restore-deadline");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));

    const TAG: &str = "hy4-test5-deadline";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let fp = inner.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let rendered = render_prompt(&inner, &prompt_b, true);
        let (entry_id, state_key) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (entry.id(), entry.disk().unwrap().key)
        };
        let initial_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;

        let gate = TestHoldStateReadGuard::arm(fp);
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(93, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket");
        };
        assert!(gate.wait_entered(Duration::from_secs(5)));
        assert!(restore.reserved_blocks() >= 1);
        assert!(!Inner::scheduled_restore_lands(&restore));

        // Shorten deadline in test so we don't sleep 30s.
        restore.set_deadline_for_test(Duration::from_millis(5));
        std::thread::sleep(Duration::from_millis(15));
        assert!(
            Inner::scheduled_restore_lands(&restore),
            "expired deadline must immediately make scheduled_restore_lands return true"
        );

        // Polling after deadline expiry immediately abandons holds & reservations.
        let mut uploads = RestoreUploadBudget::per_pass();
        inner
            .poll_scheduled_restore(93, &mut restore, &mut uploads, &rendered, &[], false)
            .unwrap();
        assert!(restore.is_state_cancelled());
        assert_eq!(restore.reserved_blocks(), 0);
        let after_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(after_tel.allocated_blocks, 0);
        assert_eq!(
            after_tel.free_blocks + after_tel.evictable_blocks,
            initial_avail
        );

        // Even while `gate` is still held, cancel wakes Track B and read_waiters drops to 0.
        let rw_deadline = Instant::now() + Duration::from_secs(5);
        while inner.paged().unwrap().disk.as_ref().unwrap().read_waiters() > 0 {
            assert!(Instant::now() < rw_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(gate);

        // Landing falls back cleanly and PRESERVES the healthy SSD entry on disk!
        inner.activate_paged_seq(93).unwrap();
        let fallback = inner
            .land_scheduled_restore(93, &mut restore, &rendered, &[], false)
            .unwrap()
            .unwrap();
        drop(restore);
        assert_eq!(fallback.bytes_restored, 0);
        assert_eq!(fallback.prefix.cached, 0);
        assert!(
            inner
                .paged()
                .unwrap()
                .states
                .store()
                .get(entry_id)
                .is_some(),
            "deadline timeout must NOT remove SSD state entry from store"
        );
        assert!(
            inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .manager()
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "deadline timeout must NOT prune healthy SSD object"
        );
        assert_eq!(inner.telemetry.dropped_chain.load(Ordering::Relaxed), 0);
    }

    // Reopen fresh model over the same SSD dir — healthy entry still restores cleanly!
    {
        let (mut inner2, cfg2, _tmp2) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner2, &cfg2, &cache_root, TAG) >= 1);
        let rendered2 = render_prompt(&inner2, &prompt_b, true);
        let ScheduledPrefixAdmission::Waiting {
            restore: mut restore2,
            ..
        } = inner2
            .prepare_scheduled_prefix(94, &rendered2, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket on post-timeout retry");
        };
        let landed = poll_and_land(&mut inner2, 94, &mut restore2, &rendered2);
        drop(restore2);
        assert!(landed.bytes_restored > 0);
        assert_eq!(landed.prefix.cached, 32);
    }
}

// ============================================================================
// Test 6: Preemption Async SSD Restore Deeper Than Original Prompt (Finding 1)
// ============================================================================

#[cfg(unix)]
#[test]
fn preemption_async_restore_deeper_than_original_prompt_lands_and_preserves_on_kv_io() {
    if !metal_available() {
        return;
    }
    // `chmod 000` does not deny root; skip only if running as uid 0.
    // SAFETY: pure POSIX uid query.
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-preempt-deep-ssd-restore");
    let prompt_ids: Vec<u32> = (0..36u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    const GEN_TOKENS: i32 = 40;
    const TAG: &str = "hy4-test6-preempt-deep";

    // 1. Run AR reference turn on `prompt_ids` generating 40 tokens (total sequence
    //    length >= 76 > 64), flush both prompt (row 32) and turn (row 64) states to SSD,
    //    and capture the bit-exact ground-truth token sequence.
    let (ar_gt, original_prompt_len) = {
        let (mut ar_inner, cfg, _tmp) = build_tiny_hy4_inner(false, true, 2);
        let rendered_len = render_prompt(&ar_inner, &prompt_ids, false).len();
        assert!(
            rendered_len > 32 && rendered_len < 64,
            "expected original prompt length in (32, 64), got {rendered_len}"
        );
        assert_eq!(attach_shared_ssd(&mut ar_inner, &cfg, &cache_root, TAG), 0);
        let mut ar_sched = HybridSchedulerState::new(ar_inner).expect("scheduler");
        let (_, toks) = run_scheduled_sync(
            &mut ar_sched,
            msg_from_ids(&prompt_ids),
            chat_cfg("ar-deep-writer", GEN_TOKENS, false, 0.0),
        );
        assert_eq!(toks.len(), GEN_TOKENS as usize);
        flush_ssd(&mut ar_sched.inner);
        let has_depth_64 = ar_sched
            .inner
            .paged()
            .unwrap()
            .states
            .store()
            .entries()
            .any(|e| e.depth() == 64 && e.disk().is_some_and(|d| d.landed && !d.chain_owed));
        assert!(
            has_depth_64,
            "AR turn generating {GEN_TOKENS} tokens must persist a durable SSD checkpoint at depth 64 > original prompt ({rendered_len})"
        );
        (toks, rendered_len)
    };

    // Helper: drive a scheduled DFly2 turn until `num_computed_tokens >= 68`
    // (strictly past depth 64 > original_prompt_len, while still generating),
    // then return `(seq_id, replay_len)`.
    let drive_past_64_and_preempt = |sched: &mut HybridSchedulerState<Inner>,
                                     tx: &tokio::sync::mpsc::UnboundedSender<
        crate::engine::model_command::ModelCommand<std::convert::Infallible>,
    >,
                                     rx: &mut tokio::sync::mpsc::UnboundedReceiver<
        crate::engine::model_command::ModelCommand<std::convert::Infallible>,
    >,
                                     owner: &str|
     -> (TestStream, SeqId, usize) {
        let mut stream = TestStream::new(
            msg_from_ids(&prompt_ids),
            chat_cfg(owner, GEN_TOKENS, true, 0.0),
        );
        stream.send(tx);
        let mut seq_opt: Option<SeqId> = None;
        for _ in 0..256 {
            let _ = sched.drive(rx);
            stream.poll();
            if seq_opt.is_none() {
                seq_opt = sched.inner.paged().unwrap().turns.keys().next().copied();
            }
            if let Some(seq) = seq_opt
                && let Some(turn) = sched.turn_mut(seq)
                && turn.num_computed_tokens >= 68
            {
                break;
            }
        }
        let seq = seq_opt.expect("scheduled turn must be admitted");
        assert!(
            stream.done.is_none(),
            "turn must still be generating when preempted past row 64"
        );
        let computed_before = sched
            .turn_mut(seq)
            .expect("running turn")
            .num_computed_tokens;
        assert!(
            computed_before >= 68,
            "expected turn to decode past row 64 (>= 68), got {computed_before}"
        );
        assert!(
            sched.preempt_running(seq),
            "preempt_running must move active turn to preempted queue"
        );
        (stream, seq, computed_before as usize)
    };

    // Case A: Healthy preemption SSD restore lands at depth 64 > original_prompt_len
    // with `cached == 64`, `cached + suffix == replay_len`, and bit-exact output!
    {
        let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        let adopted = attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG);
        assert!(
            adopted >= 2,
            "must adopt both depth-32 and depth-64 SSD states"
        );
        let fp = dfly.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let mut sched = HybridSchedulerState::new(dfly).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (mut stream, seq, replay_len) =
            drive_past_64_and_preempt(&mut sched, &tx, &mut rx, "preempt-healthy");
        assert!(
            replay_len > 64 && 64 > original_prompt_len,
            "preemption replay length ({replay_len}) must exceed depth 64 > original prompt ({original_prompt_len})"
        );

        let sync_before = sync_restore_blocks();
        let bytes_before = sched.scheduler_stats().ssd_restore_bytes;

        // Hold Track B briefly so we deterministically observe `WaitingForSsd` on resume.
        let gate = TestHoldStateReadGuard::arm(fp);
        sched.resume_preempted();
        assert_eq!(
            sched.scheduler_stats().ssd_restore_waiting,
            1,
            "preemption resume must park in WaitingForSsd for depth-64 SSD checkpoint"
        );
        assert!(gate.wait_entered(Duration::from_secs(5)));
        gate.release();
        drop(gate);

        // Drive until the parked preemption restore lands and wakes.
        let land_deadline = Instant::now() + Duration::from_secs(10);
        while sched.scheduler_stats().ssd_restore_waiting > 0 {
            assert!(
                Instant::now() < land_deadline,
                "preemption SSD restore did not land in time"
            );
            let _ = sched.drive(&mut rx);
            stream.poll();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            sched.scheduler_stats().ssd_restore_bytes > bytes_before,
            "preemption restore must report SSD bytes restored at depth 64"
        );
        assert_eq!(
            sync_restore_blocks(),
            sync_before,
            "preemption async SSD restore must perform zero sync KV block walks"
        );
        if let Some(turn) = sched.turn_mut(seq) {
            assert_eq!(
                turn.payload.prefix.cached, 64,
                "preemption restore must land at depth 64 > original prompt ({original_prompt_len})"
            );
            assert_eq!(
                turn.payload.prefix.cached + turn.payload.prefix.suffix,
                replay_len,
                "restored Prefix accounting (cached + suffix) must equal replay_tokens.len()"
            );
        }

        // Finish generation and verify bit-exact parity with unpreempted AR!
        drop(tx);
        for _ in 0..512 {
            if stream.poll() {
                break;
            }
            if matches!(sched.drive(&mut rx), LoopControl::Break) {
                stream.poll();
                break;
            }
        }
        assert!(stream.done.is_some(), "preempted turn must finish cleanly");
        assert_eq!(
            stream.collected_ids(&sched.inner),
            ar_gt,
            "preemption SSD-restored DFly2 output must match AR bit-for-bit"
        );
        assert_eq!(
            sched
                .inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            0
        );
    }

    // Case B: Transient KV read failure (`KvPhase::Lost` via `ObjectRead::Io`) during
    // preemption restore at depth 64 > original_prompt_len MUST preserve the healthy
    // row-64 SSD checkpoint (NOT discard/delete it) and fall back cleanly bit-exact!
    {
        let (mut dfly, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut dfly, &cfg, &cache_root, TAG) >= 2);
        let (entry64_id, state64_key, fp, root_dir) = {
            let p = dfly.paged().unwrap();
            let entry = p
                .states
                .store()
                .entries()
                .find(|e| e.depth() == 64)
                .expect("adopted depth-64 SSD entry");
            let disk = p.disk.as_ref().unwrap();
            (
                entry.id(),
                entry.disk().unwrap().key,
                disk.fingerprint(),
                disk.manager().root().to_path_buf(),
            )
        };
        let mut sched = HybridSchedulerState::new(dfly).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (mut stream, seq, replay_len) =
            drive_past_64_and_preempt(&mut sched, &tx, &mut rx, "preempt-transient-kv-io");
        assert!(replay_len > 64 && 64 > original_prompt_len);

        // Hold Track B so Track A fails FIRST with transient `ObjectRead::Io` (`KvPhase::Lost`),
        // exercising `land_hy4_scheduled_restore`'s `KvPhase::Lost` -> `chain_whole` path!
        let gate = TestHoldStateReadGuard::arm(fp);
        {
            let _lock = ChmodGuard::lock_dir(&root_dir);
            sched.resume_preempted();
            assert_eq!(
                sched.scheduler_stats().ssd_restore_waiting,
                1,
                "preemption resume must park in WaitingForSsd before KV read fails"
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while sched.scheduler_stats().ssd_restore_waiting > 0 {
                assert!(
                    Instant::now() < deadline,
                    "preemption restore did not fail over on transient KV I/O in time"
                );
                let _ = sched.drive(&mut rx);
                stream.poll();
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        drop(gate);

        // Verify the healthy depth-64 SSD checkpoint was PRESERVED (NOT discarded)!
        {
            let p = sched.inner.paged().unwrap();
            assert!(
                p.states.store().get(entry64_id).is_some(),
                "transient KV read failure on preemption restore must NOT remove depth-64 entry from store"
            );
            assert!(
                p.disk
                    .as_ref()
                    .unwrap()
                    .manager()
                    .contains_in(&state64_key, ColdGroup::DFlash2State),
                "transient KV read failure on preemption restore must NOT delete depth-64 SSD object"
            );
            assert_eq!(
                sched.inner.telemetry.dropped_chain.load(Ordering::Relaxed),
                0,
                "transient KV read failure must NOT bump dropped_chain"
            );
        }
        if let Some(turn) = sched.turn_mut(seq) {
            assert_eq!(
                turn.payload.prefix.cached + turn.payload.prefix.suffix,
                replay_len,
                "fallback Prefix accounting (cached + suffix) must equal replay_tokens.len()"
            );
        }

        // Finish generation and verify bit-exact fallback output!
        drop(tx);
        for _ in 0..512 {
            if stream.poll() {
                break;
            }
            if matches!(sched.drive(&mut rx), LoopControl::Break) {
                stream.poll();
                break;
            }
        }
        assert!(
            stream.done.is_some(),
            "fallback preempted turn must finish cleanly"
        );
        assert_eq!(
            stream.collected_ids(&sched.inner),
            ar_gt,
            "fallback preemption DFly2 output must match AR bit-for-bit"
        );
        drop(sched);

        // Confirm the preserved depth-64 SSD checkpoint is still intact on disk after reopen!
        let (mut reopened, cfg2, _tmp2) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut reopened, &cfg2, &cache_root, TAG) >= 2);
        assert!(
            reopened
                .paged()
                .unwrap()
                .states
                .store()
                .entries()
                .any(|e| e.depth() == 64),
            "reopened model must still adopt the preserved depth-64 SSD checkpoint"
        );
    }
}

// ============================================================================
// Test 7: Blocked State Reader Releases ReadWait & Bounds Detached Threads (Finding 2)
// ============================================================================

#[test]
fn blocked_state_reader_releases_read_wait_and_bounds_inflight_threads() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-blocked-reader-bounds");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));
    // Distinct prompt for verifying SSD write-behind resumes while a reader thread stays blocked.
    let prompt_c: Vec<u32> = (0..40u32).map(|i| 3 + ((i * 7 + 11) % 80)).collect();

    const TAG: &str = "hy4-test7-blocked-reader";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
    assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
    let fp = inner.paged().unwrap().disk.as_ref().unwrap().fingerprint();
    let rendered_b = render_prompt(&inner, &prompt_b, true);
    let rendered_c = render_prompt(&inner, &prompt_c, true);
    let (entry_id, state_key) = {
        let p = inner.paged().unwrap();
        let entry = p.states.store().entries().next().unwrap();
        (entry.id(), entry.disk().unwrap().key)
    };

    // Arm an UNINTERRUPTIBLE gate (ignores `cancel` until `release()`), simulating
    // worker threads blocked inside OS filesystem syscalls past deadline expiry.
    let gate = TestHoldStateReadGuard::arm_uninterruptible(fp);

    // 1. Start worker #1, expire its ticket deadline, and abandon via poll while worker #1
    //    remains blocked inside the uninterruptible gate.
    let ScheduledPrefixAdmission::Waiting {
        restore: mut restore1,
        ..
    } = inner
        .prepare_scheduled_prefix(101, &rendered_b, &[], true, 0, 32)
        .unwrap()
    else {
        panic!("expected Waiting ticket for blocked reader #1");
    };
    assert!(gate.wait_entered_count(1, Duration::from_secs(5)));
    assert_eq!(
        inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
        1
    );
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count(),
        1
    );

    restore1.set_deadline_for_test(Duration::from_millis(5));
    std::thread::sleep(Duration::from_millis(15));
    let mut uploads = RestoreUploadBudget::per_pass();
    inner
        .poll_scheduled_restore(101, &mut restore1, &mut uploads, &rendered_b, &[], false)
        .unwrap();
    assert!(Inner::scheduled_restore_lands(&restore1));
    // `read_waiters` MUST drop to 0 IMMEDIATELY (synchronously, zero wait) even though
    // worker #1 is STILL blocked inside the uninterruptible gate!
    assert_eq!(
        inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
        0,
        "read_waiters must drop immediately to 0 on abandonment while worker remains blocked"
    );
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count(),
        1,
        "worker #1 must still be blocked inside the uninterruptible gate"
    );
    drop(restore1);

    // 2. Verify SSD write-behind (`due_points` / `top_up_disk`) IMMEDIATELY resumes and
    //    lands a newly published state while worker #1 is STILL blocked!
    let landed_before = inner
        .paged()
        .unwrap()
        .disk
        .as_ref()
        .unwrap()
        .landed_states
        .len();
    inner.activate_paged_seq(200).unwrap();
    let prefix_c = inner.prime_with_disk(&rendered_c, true, 0, false).unwrap();
    assert_eq!(prefix_c.cached, 0);
    let _ = inner
        .run_scheduled_prefill_slice(
            200,
            &rendered_c,
            &prefix_c,
            0,
            rendered_c.len(),
            Stream::generation(),
            true,
        )
        .unwrap();
    let wb_deadline = Instant::now() + Duration::from_secs(10);
    while inner
        .paged()
        .unwrap()
        .disk
        .as_ref()
        .unwrap()
        .landed_states
        .len()
        <= landed_before
    {
        assert!(
            Instant::now() < wb_deadline,
            "SSD write-behind must resume and land new states while a timed-out reader thread is still blocked"
        );
        {
            let p = inner.paged_mut().unwrap();
            let super::sched::Paged {
                disk,
                states,
                adapter,
                ..
            } = p;
            disk.as_mut()
                .unwrap()
                .step_now(states.store_mut(), &mut PoolBlocks(adapter));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count(),
        1,
        "worker #1 was still blocked when SSD write-behind landed the new state"
    );

    // 3. Occupy remaining slots up to MAX_INFLIGHT_STATE_READS (4), abandoning each ticket.
    for slot in 2..=MAX_INFLIGHT_STATE_READS {
        let seq = 100 + slot as SeqId;
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(seq, &rendered_b, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket for blocked reader #{slot}");
        };
        assert!(gate.wait_entered_count(slot, Duration::from_secs(5)));
        assert_eq!(
            inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
            1
        );
        restore.abandon();
        assert_eq!(
            inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
            0,
            "abandoning ticket #{slot} must immediately clear read_waiters"
        );
        drop(restore);
    }
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count(),
        MAX_INFLIGHT_STATE_READS
    );

    // 4. Retrying restores while all MAX_INFLIGHT_STATE_READS workers remain blocked MUST NOT
    //    spawn unbounded threads — falls back cleanly to `Ready` with 0 sync KV walks!
    let sync_before = sync_restore_blocks();
    for seq in [110 as SeqId, 111 as SeqId] {
        let admission = inner
            .prepare_scheduled_prefix(seq, &rendered_b, &[], true, 0, 32)
            .expect("saturated state-reader fallback must not error");
        let ScheduledPrefixAdmission::Ready(prefix) = admission else {
            panic!(
                "saturated state-reader slots must fall back to Ready without spawning another thread"
            );
        };
        assert_eq!(prefix.cached, 0);
        assert_eq!(prefix.suffix, rendered_b.len());
    }
    assert_eq!(
        sync_restore_blocks(),
        sync_before,
        "saturated fallback must NOT perform a synchronous SSD walk"
    );
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count(),
        MAX_INFLIGHT_STATE_READS,
        "inflight state reader count must remain strictly bounded at MAX_INFLIGHT_STATE_READS"
    );
    assert_eq!(
        inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
        0
    );
    assert!(
        inner
            .paged()
            .unwrap()
            .states
            .store()
            .get(entry_id)
            .is_some()
            && inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .manager()
                .contains_in(&state_key, ColdGroup::DFlash2State),
        "saturated fallback must preserve healthy SSD entry on disk"
    );

    // 5. Release the uninterruptible gate: all 4 slots must return cleanly to 0, and
    //    subsequent async SSD restores must work normally again!
    gate.release();
    drop(gate);
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while inner
        .paged()
        .unwrap()
        .disk
        .as_ref()
        .unwrap()
        .inflight_state_read_count()
        > 0
    {
        assert!(
            Instant::now() < drain_deadline,
            "inflight_state_reads must drain back to 0 once blocked workers unblock"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
        0
    );

    let ScheduledPrefixAdmission::Waiting {
        restore: mut recovered,
        ..
    } = inner
        .prepare_scheduled_prefix(120, &rendered_b, &[], true, 0, 32)
        .unwrap()
    else {
        panic!("expected Waiting ticket once blocked workers unblocked");
    };
    let landed = poll_and_land(&mut inner, 120, &mut recovered, &rendered_b);
    drop(recovered);
    assert!(landed.bytes_restored > 0);
    assert_eq!(landed.prefix.cached, 32);
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count(),
        0
    );
    assert_eq!(
        inner.paged().unwrap().disk.as_ref().unwrap().read_waiters(),
        0
    );
}

// ============================================================================
// Test 8: Landing RAM Headroom Recheck Falls Back BEFORE Decode (Codex R4 #1)
// ============================================================================

#[test]
fn landing_ram_budget_exhausted_falls_back_before_decode_and_preserves_ssd() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-landing-ram-headroom");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));

    const TAG: &str = "hy4-test8-ram-headroom";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let fp = inner.paged().unwrap().disk.as_ref().unwrap().fingerprint();
        let rendered_b = render_prompt(&inner, &prompt_b, true);
        let (entry_id, state_key) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (entry.id(), entry.disk().unwrap().key)
        };
        let initial_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;
        assert_eq!(initial_tel.allocated_blocks, 0);

        // 1. Park a Hy4RestoreTicket after preflight passes `reserve_for_promote`.
        let gate = TestHoldStateReadGuard::arm(fp);
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(131, &rendered_b, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket after preflight passes reserve_for_promote");
        };
        assert!(gate.wait_entered(Duration::from_secs(5)));
        assert!(restore.reserved_blocks() >= 1);

        // 2. While parked in WaitingForSsd, publish and pin `ram_cap` distinct RAM
        //    prefix states consuming all headroom so `reserve_for_promote` fails
        //    at landing time.
        let mut pinned_marks = Vec::new();
        {
            let p = inner.paged_mut().unwrap();
            let cap = p.states.ram_cap();
            for slot in 0..cap {
                let mut toks = vec![1000u32 + slot as u32; 32];
                toks[0] = 2000u32 + slot as u32;
                let id = p
                    .states
                    .publish(
                        Key::text(&toks, 99),
                        PrefixState {
                            row: 32,
                            layers: Vec::new(),
                            draft: None,
                            rope_delta: 0,
                            media_digests: Vec::new(),
                            media_prompt_len: 0,
                        },
                        Kind::Prompt,
                    )
                    .expect("publish synthetic pinned RAM state")
                    .expect("synthetic RAM state must fit within ram_cap");
                let mark = p.states.store().get(id).expect("published entry").mark();
                p.states.store_mut().use_state(mark);
                pinned_marks.push(mark);
            }
            assert_eq!(p.states.ram_len(), cap);
        }

        // 3. Release Track B gate and poll both tracks to completion so the ticket
        //    enters `land_hy4_scheduled_restore` with `StatePhase::Ready`.
        gate.release();
        drop(gate);
        let poll_deadline = Instant::now() + Duration::from_secs(10);
        while !Inner::scheduled_restore_lands(&restore) {
            assert!(Instant::now() < poll_deadline);
            let mut uploads = RestoreUploadBudget::per_pass();
            let polled = inner
                .poll_scheduled_restore(131, &mut restore, &mut uploads, &rendered_b, &[], false)
                .unwrap();
            assert!(polled.is_none());
            if !Inner::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(restore.is_kv_landed_or_hot());
        assert!(!restore.is_state_failed());
        assert!(!restore.is_state_io());
        assert!(!restore.is_state_cancelled());

        // 4. Land while RAM headroom is exhausted: MUST fall back BEFORE calling
        //    `try_decode_state` (zero MLX array decode/allocation) and preserve the
        //    SSD object + store entry!
        let decode_calls_before = test_decode_state_calls();
        inner.activate_paged_seq(131).unwrap();
        let fallback = inner
            .land_scheduled_restore(131, &mut restore, &rendered_b, &[], false)
            .expect("land_scheduled_restore must succeed with clean fallback")
            .expect("landed fallback result");
        assert_eq!(
            test_decode_state_calls(),
            decode_calls_before,
            "exhausted RAM headroom at landing must fall back BEFORE decoding MLX state"
        );
        assert_eq!(fallback.bytes_restored, 0);
        assert_eq!(fallback.prefix.cached, 0);
        assert_eq!(fallback.prefix.suffix, rendered_b.len());
        assert_eq!(
            restore.reserved_blocks(),
            0,
            "fallback landing must abandon ticket and drop KV block reservations"
        );
        drop(restore);

        {
            let p = inner.paged().unwrap();
            assert!(
                p.states.store().get(entry_id).is_some(),
                "RAM headroom fallback must preserve store entry"
            );
            assert!(
                p.states.get(entry_id).is_none(),
                "RAM headroom fallback must leave entry disk-only"
            );
            assert!(
                p.disk
                    .as_ref()
                    .unwrap()
                    .manager()
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "RAM headroom fallback must preserve SSD object on disk"
            );
            assert_eq!(inner.telemetry.dropped_chain.load(Ordering::Relaxed), 0);
            assert_eq!(p.disk.as_ref().unwrap().read_waiters(), 0);
            assert_eq!(p.disk.as_ref().unwrap().inflight_state_read_count(), 0);
        }

        // 5. Complete the fallback turn cleanly and verify zero leaked KV blocks!
        let logits = inner
            .run_scheduled_prefill_slice(
                131,
                &rendered_b,
                &fallback.prefix,
                0,
                rendered_b.len(),
                Stream::generation(),
                true,
            )
            .expect("fallback prefill slice");
        assert!(
            logits.is_some(),
            "fallback turn must complete prefill cleanly"
        );

        inner.release_scheduled_cache(131).unwrap();
        {
            let p = inner.paged_mut().unwrap();
            for mark in pinned_marks {
                p.states.store_mut().end_use(mark);
            }
        }
        let after_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(
            after_tel.allocated_blocks, after_tel.evictable_blocks,
            "fallback turn release must leave zero pinned/leaked KV blocks (allocated={}, evictable={})",
            after_tel.allocated_blocks, after_tel.evictable_blocks,
        );
        assert_eq!(
            after_tel.free_blocks + after_tel.evictable_blocks,
            initial_avail,
            "KV pool available blocks must return to exact initial count"
        );
    }

    // 6. Reopen a fresh model over the same SSD cache — preserved entry restores cleanly!
    {
        let (mut inner2, cfg2, _tmp2) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner2, &cfg2, &cache_root, TAG) >= 1);
        let rendered_b2 = render_prompt(&inner2, &prompt_b, true);
        let ScheduledPrefixAdmission::Waiting {
            restore: mut restore2,
            ..
        } = inner2
            .prepare_scheduled_prefix(132, &rendered_b2, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket on fresh reopen after RAM-headroom fallback");
        };
        let landed = poll_and_land(&mut inner2, 132, &mut restore2, &rendered_b2);
        drop(restore2);
        assert!(landed.bytes_restored > 0);
        assert_eq!(landed.prefix.cached, 32);
    }
}

// ============================================================================
// Test 9: Transient MLX Eval Failure Preserves SSD Entry & Retry Succeeds (Codex R4 #2)
// ============================================================================

#[test]
fn transient_eval_failure_preserves_ssd_entry_and_retry_succeeds() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-transient-eval-failure");
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix32.clone();
    prompt_b.extend((0..10u32).map(|i| 50 + i));

    const TAG: &str = "hy4-test9-transient-eval";
    populate_ssd_from_ar(&cache_root, &prompt1, TAG);

    // Part A: Sync `PrefixDisk::read_state` and `resume_from_disk` treat transient
    // MLX evaluation errors as `Read::Io` (preserving SSD object + store entry),
    // and recover cleanly once the transient fault clears!
    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let rendered = render_prompt(&inner, &prompt_b, true);
        let ends = inner.grid.ends(0, &rendered);
        let pass = pass_keys(&rendered, &ends, inner.grid.chunk());
        let key = Key {
            tokens: &rendered,
            keys: &pass,
            salt: 0,
        };
        let (entry_id, row, state_key, extra) = {
            let p = inner.paged().unwrap();
            let found = p.states.disk_only_above(key, 0);
            assert_eq!(found.len(), 1);
            let (id, row) = found[0];
            let entry = p.states.store().get(id).unwrap();
            (
                id,
                row,
                entry.disk().unwrap().key,
                entry.extra_keys().to_vec(),
            )
        };

        // Confirm corrupt bytes return `Ok(None)` even while eval fault is armed
        // (Phase 1 host validation rejects corruption before any MLX call).
        let shape = StateShape::of(&cfg, false).unwrap();
        {
            let _fault = TestEvalFaultGuard::arm("injected transient MLX eval error");
            let corrupt = try_decode_state(b"NOPE_CORRUPT_HEADER", &shape, Vec::new())
                .expect("corrupt payload must return Ok(None), not Err");
            assert!(corrupt.is_none());

            let p = inner.paged_mut().unwrap();
            let super::sched::Paged { disk, states, .. } = p;
            let read = disk.as_mut().unwrap().read_state(
                states.store_mut(),
                state_key,
                row,
                &extra,
                &[],
                SEGMENT_BOUND,
            );
            assert!(
                matches!(read, Read::Io),
                "transient MLX eval error in PrefixDisk::read_state must return Read::Io"
            );
            assert!(
                disk.as_ref()
                    .unwrap()
                    .manager()
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "transient MLX eval error must NOT prune SSD state object"
            );
            assert_eq!(
                inner.telemetry.dropped_chain.load(Ordering::Relaxed),
                0,
                "transient MLX eval error must NOT bump dropped_chain"
            );

            let budget = inner.restore_budget();
            let resumed = resume_from_disk(inner.paged_mut().unwrap(), 1, key, None, budget, false);
            assert!(resumed.is_none());
            assert!(
                inner
                    .paged()
                    .unwrap()
                    .states
                    .store()
                    .get(entry_id)
                    .is_some(),
                "resume_from_disk must preserve store entry on transient MLX eval error"
            );
            assert_eq!(inner.telemetry.dropped_chain.load(Ordering::Relaxed), 0);
        }

        // Once transient fault clears, immediate sync `read_state` succeeds!
        let p = inner.paged_mut().unwrap();
        let super::sched::Paged { disk, states, .. } = p;
        let recovered = disk.as_mut().unwrap().read_state(
            states.store_mut(),
            state_key,
            row,
            &extra,
            &[],
            SEGMENT_BOUND,
        );
        assert!(
            matches!(recovered, Read::State(s) if s.row == row),
            "SSD state must still decode cleanly once transient MLX eval fault clears"
        );
    }

    // Part B: Async `land_hy4_scheduled_restore` preserves SSD object & store entry
    // on transient MLX eval failure after a checksum-verified SSD read, and retry succeeds!
    {
        let (mut inner, cfg, _tmp) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
        let rendered = render_prompt(&inner, &prompt_b, true);
        let (entry_id, state_key) = {
            let p = inner.paged().unwrap();
            let entry = p.states.store().entries().next().unwrap();
            (entry.id(), entry.disk().unwrap().key)
        };
        let initial_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        let initial_avail = initial_tel.free_blocks + initial_tel.evictable_blocks;

        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(141, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket for transient eval test");
        };

        // Drive Track A + Track B to completion so checksum-verified bytes are ready.
        let poll_deadline = Instant::now() + Duration::from_secs(10);
        while !Inner::scheduled_restore_lands(&restore) {
            assert!(Instant::now() < poll_deadline);
            let mut uploads = RestoreUploadBudget::per_pass();
            let polled = inner
                .poll_scheduled_restore(141, &mut restore, &mut uploads, &rendered, &[], false)
                .unwrap();
            assert!(polled.is_none());
            if !Inner::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(restore.is_kv_landed_or_hot());
        assert!(!restore.is_state_failed());
        assert!(!restore.is_state_io());

        // Inject transient MLX eval failure right at landing time!
        let fallback = {
            let _fault = TestEvalFaultGuard::arm("injected transient MLX eval failure");
            inner.activate_paged_seq(141).unwrap();
            inner
                .land_scheduled_restore(141, &mut restore, &rendered, &[], false)
                .expect("transient MLX eval failure must fall back cleanly without erroring")
                .expect("fallback ScheduledRestoreResult")
        };
        assert_eq!(fallback.bytes_restored, 0);
        assert_eq!(fallback.prefix.cached, 0);
        assert_eq!(fallback.prefix.suffix, rendered.len());
        assert_eq!(restore.reserved_blocks(), 0);
        drop(restore);

        // Verify SSD object AND store entry were PRESERVED (`dropped_chain == 0`)!
        {
            let p = inner.paged().unwrap();
            assert!(
                p.states.store().get(entry_id).is_some(),
                "transient MLX eval failure must NOT remove store entry"
            );
            assert!(
                p.disk
                    .as_ref()
                    .unwrap()
                    .manager()
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "transient MLX eval failure must NOT prune SSD state object"
            );
            assert_eq!(
                inner.telemetry.dropped_chain.load(Ordering::Relaxed),
                0,
                "transient MLX eval failure must NOT bump dropped_chain"
            );
            assert_eq!(p.disk.as_ref().unwrap().read_waiters(), 0);
            assert_eq!(p.disk.as_ref().unwrap().inflight_state_read_count(), 0);
        }

        // Complete fallback prefill cleanly and verify zero leaked KV blocks.
        let logits = inner
            .run_scheduled_prefill_slice(
                141,
                &rendered,
                &fallback.prefix,
                0,
                rendered.len(),
                Stream::generation(),
                true,
            )
            .expect("fallback prefill after transient eval error");
        assert!(logits.is_some());
        inner.release_scheduled_cache(141).unwrap();
        let after_tel = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(
            after_tel.allocated_blocks, after_tel.evictable_blocks,
            "fallback turn release must leave zero pinned/leaked KV blocks (allocated={}, evictable={})",
            after_tel.allocated_blocks, after_tel.evictable_blocks,
        );
        assert_eq!(
            after_tel.free_blocks + after_tel.evictable_blocks,
            initial_avail
        );
    }

    // Subsequent retry without injected fault on a fresh model succeeds from SSD!
    {
        let (mut inner2, cfg2, _tmp2) = build_tiny_hy4_inner(true, true, 2);
        assert!(attach_shared_ssd(&mut inner2, &cfg2, &cache_root, TAG) >= 1);
        let rendered2 = render_prompt(&inner2, &prompt_b, true);
        let ScheduledPrefixAdmission::Waiting {
            restore: mut restore2,
            ..
        } = inner2
            .prepare_scheduled_prefix(142, &rendered2, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket on post-eval-fault retry");
        };
        let landed = poll_and_land(&mut inner2, 142, &mut restore2, &rendered2);
        drop(restore2);
        assert!(
            landed.bytes_restored > 0,
            "retry after transient MLX eval fault must restore from preserved SSD object"
        );
        assert_eq!(landed.prefix.cached, 32);
        assert_eq!(inner2.telemetry.dropped_chain.load(Ordering::Relaxed), 0);
    }
}

// ============================================================================
// NativeMTP SSD Helpers (Tests 10-12: Codex R5 Fixes 2, 3, and 4)
// ============================================================================

fn open_native_mtp_ssd_disk(
    cache_root: &Temp,
    cfg: &HyV4FlashConfig,
    telemetry: Arc<Telemetry>,
    shard_tag: &str,
) -> Disk {
    let page = PageGeometry::of(cfg).expect("page geometry");
    let shape = StateShape::of(cfg, true).expect("state shape (mtp on)");
    let shards = vec![shard_tag.to_string()];
    let id_text = identity_text(&Identity {
        shards: &shards,
        config: config_digest(cfg),
        page,
        window: cfg.window,
        mtp: true,
        gpu: 0,
        vision_identity: None,
    });
    assert!(id_text.contains("mtp on\n"));
    let (namespace, fp) = fingerprint(&id_text).expect("fingerprint");
    let tmp = cache_root.join("tmp");
    std::fs::create_dir_all(&tmp).expect("create tmp dir");
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(512 << 20),
        persistent: true,
        cache_dir: Some(cache_root.join("cache")),
        temp_root: Some(tmp),
    };
    let pid = PersistentIdentity {
        namespace,
        state: fp,
        kv: fp,
    };
    let tier = open_disk_tier(&opts, || Some(pid), shape.span_bytes()).expect("open disk tier");
    assert!(tier.persistent);
    let mut disk = Disk::open(tier, telemetry, shape, page).expect("open Hy4 MTP Disk");
    disk.minimum = 32;
    disk.delay = Duration::ZERO;
    disk
}

fn attach_native_mtp_ssd(
    inner: &mut Inner,
    cfg: &HyV4FlashConfig,
    cache_root: &Temp,
    shard_tag: &str,
) -> u64 {
    let telem = Arc::clone(&inner.telemetry);
    let disk = open_native_mtp_ssd_disk(cache_root, cfg, telem, shard_tag);
    inner
        .paged_mut()
        .expect("paged mode")
        .attach_disk(disk)
        .expect("attach native MTP disk")
}

/// Runs a NativeMTP turn on `prompt1` (long enough to publish row 64 with 1
/// whole `HybridDraft` segment), flushes to SSD, and drops the model.
fn populate_ssd_from_native_mtp(cache_root: &Temp, prompt1: &[u32], shard_tag: &str) {
    let (mut inner, cfg, _tmp) = build_tiny_hy4_native_mtp_inner(2);
    assert_eq!(
        attach_native_mtp_ssd(&mut inner, &cfg, cache_root, shard_tag),
        0
    );
    let mut sched = HybridSchedulerState::new(inner).expect("scheduler");
    let (_, toks) = run_scheduled_sync(
        &mut sched,
        msg_from_ids(prompt1),
        chat_cfg("mtp-writer", 4, true, 0.0),
    );
    assert_eq!(toks.len(), 4);
    flush_ssd(&mut sched.inner);
    let has_row_64 = sched
        .inner
        .paged()
        .unwrap()
        .states
        .store()
        .entries()
        .any(|e| e.depth() == 64 && e.disk().is_some_and(|d| d.landed && !d.chain_owed));
    assert!(
        has_row_64,
        "NativeMTP writer must persist a durable HY4S state + HY4G segment at row 64"
    );
    drop(sched);
}

// ============================================================================
// Test 10: Concurrent NativeMTP Restores Budget Inflight Raw Bytes (Codex R5 #2)
// ============================================================================

#[test]
fn concurrent_native_mtp_restores_budget_inflight_bytes_and_release_cleanly() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-mtp-inflight-bytes-budget");
    let prefix64: Vec<u32> = (0..64u32).map(|i| 1 + ((i * 5 + 3) % 85)).collect();
    let mut prompt1 = prefix64.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt_b = prefix64.clone();
    prompt_b.extend((0..10u32).map(|i| 40 + i));

    const TAG: &str = "hy4-test10-mtp-raw-budget";
    populate_ssd_from_native_mtp(&cache_root, &prompt1, TAG);

    let (mut inner, cfg, _tmp) = build_tiny_hy4_native_mtp_inner(2);
    assert!(attach_native_mtp_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
    let rendered = render_prompt(&inner, &prompt_b, true);
    assert!(rendered.len() > 64);

    let (fp, raw_bytes, need, owner_extra) = {
        let rb = inner.restore_budget();
        let p = inner.paged().unwrap();
        let disk = p.disk.as_ref().unwrap();
        let layout = disk.lane_layout(64).expect("lane layout at 64");
        let payload = layout.payload_bytes().expect("payload bytes");
        let raw = disk
            .raw_restore_bytes(payload, 1)
            .expect("raw restore bytes for 1 segment");
        let need = disk.state_bytes_at(64);
        let owner_extra = rb.owner_base.saturating_add(rb.mtp_row.saturating_mul(64));
        (disk.fingerprint(), raw, need, owner_extra)
    };
    assert!(raw_bytes > 0 && need > 0);
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_bytes_count(),
        0
    );

    // Choose a tight state budget that fits ONE NativeMTP restore ticket
    // (`max(raw_bytes, owner_extra) + need + 1024`), while TWO concurrent
    // tickets (`2 * raw_bytes + need` and `raw_bytes + owner_extra + need`)
    // strictly exceed it!
    let tight_budget = raw_bytes.max(owner_extra) + need + 1024;
    assert!(tight_budget < raw_bytes + raw_bytes.max(owner_extra) + need);
    inner.paged_mut().unwrap().test_state_budget = Some(tight_budget);

    // 1. Hold Track B: Ticket 1 parks in `Waiting` and reserves `raw_bytes`;
    //    concurrent Ticket 2 MUST be rejected BEFORE spawning Track B!
    {
        let gate = TestHoldStateReadGuard::arm(fp);
        let ScheduledPrefixAdmission::Waiting {
            restore: mut restore1,
            ..
        } = inner
            .prepare_scheduled_prefix(151, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("first NativeMTP ticket must fit tight single-ticket budget");
        };
        assert_eq!(restore1.depth(), 64);
        assert!(gate.wait_entered(Duration::from_secs(5)));
        {
            let disk = inner.paged().unwrap().disk.as_ref().unwrap();
            assert_eq!(disk.inflight_state_read_count(), 1);
            assert_eq!(
                disk.inflight_state_bytes_count(),
                raw_bytes,
                "parked NativeMTP ticket must account for its raw state + segment payload bytes"
            );
        }

        // Second concurrent ticket must NOT spawn a 2nd Track B worker or exceed budget!
        let second = inner
            .prepare_scheduled_prefix(152, &rendered, &[], true, 0, 32)
            .expect("budget-rejected concurrent ticket must fall back cleanly");
        assert!(
            matches!(second, ScheduledPrefixAdmission::Ready(p) if p.cached == 0),
            "second concurrent NativeMTP ticket must fall back to Ready under tight budget"
        );
        {
            let disk = inner.paged().unwrap().disk.as_ref().unwrap();
            assert_eq!(
                disk.inflight_state_read_count(),
                1,
                "rejected concurrent ticket must NOT spawn Track B"
            );
            assert_eq!(
                disk.inflight_state_bytes_count(),
                raw_bytes,
                "inflight_state_bytes must stay bounded at single-ticket reservation"
            );
        }

        // Abandon & drop Ticket 1: once Track B exits, `inflight_state_bytes` returns to 0!
        restore1.abandon();
        drop(restore1);
        drop(gate);
        // The byte reservation and the read slot are separate guards; the slot drops only
        // when the Track B thread exits, which can be after the bytes reach 0.
        let drain_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let disk = inner.paged().unwrap().disk.as_ref().unwrap();
            let (bytes, reads) = (
                disk.inflight_state_bytes_count(),
                disk.inflight_state_read_count(),
            );
            if bytes == 0 && reads == 0 {
                break;
            }
            assert!(
                Instant::now() < drain_deadline,
                "inflight_state_bytes ({bytes}) and inflight_state_reads ({reads}) must return to 0 after ticket abandon/drop"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // 2. Ticket reaches `StatePhase::Ready` (Track B worker exited -> read count == 0,
    //    but raw buffers still live in `StatePhase::Ready` -> `inflight_state_bytes == raw_bytes`!).
    //    Exhausting budget before landing falls back BEFORE decode AND immediately drops
    //    `inflight_state_bytes` back to 0!
    {
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(153, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("ticket must enter Waiting once prior reservation drained");
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !Inner::scheduled_restore_lands(&restore) {
            assert!(Instant::now() < deadline);
            let mut uploads = RestoreUploadBudget::per_pass();
            inner
                .poll_scheduled_restore(153, &mut restore, &mut uploads, &rendered, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        // Wait briefly for Track B thread to finish dropping its read-slot guard.
        let slot_deadline = Instant::now() + Duration::from_secs(5);
        while inner
            .paged()
            .unwrap()
            .disk
            .as_ref()
            .unwrap()
            .inflight_state_read_count()
            > 0
        {
            assert!(Instant::now() < slot_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .inflight_state_bytes_count(),
            raw_bytes,
            "StatePhase::Ready must keep inflight_state_bytes reserved even after Track B thread exits"
        );

        // Shrink budget right before landing -> must fall back BEFORE decode and free raw bytes!
        inner.paged_mut().unwrap().test_state_budget = Some(1);
        let decode_before = test_decode_state_calls();
        inner.activate_paged_seq(153).unwrap();
        let fallback = inner
            .land_scheduled_restore(153, &mut restore, &rendered, &[], false)
            .unwrap()
            .unwrap();
        assert_eq!(test_decode_state_calls(), decode_before);
        assert_eq!(fallback.bytes_restored, 0);
        assert_eq!(
            inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .inflight_state_bytes_count(),
            0,
            "fallback landing must immediately release raw buffers and inflight_state_bytes"
        );
        drop(restore);
        inner.release_scheduled_cache(153).unwrap();
    }

    // 3. Successful landing under `tight_budget` restores row 64 and releases
    //    `inflight_state_bytes` to 0 BEFORE returning!
    {
        inner.paged_mut().unwrap().test_state_budget = Some(tight_budget);
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(154, &rendered, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("ticket must enter Waiting under restored tight_budget");
        };
        let landed = poll_and_land(&mut inner, 154, &mut restore, &rendered);
        assert_eq!(landed.prefix.cached, 64);
        assert!(landed.bytes_restored > 0);
        assert_eq!(
            inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .inflight_state_bytes_count(),
            0,
            "successful landing must release raw buffers and inflight_state_bytes immediately"
        );
        drop(restore);
    }
}

// ============================================================================
// Test 11: Corrupt HybridDraft Segment Invalidates & Self-Repairs (Codex R5 #3)
// ============================================================================

#[test]
fn corrupt_hybrid_draft_segment_invalidates_and_repairs_on_async_and_sync() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let prefix64: Vec<u32> = (0..64u32).map(|i| 1 + ((i * 7 + 5) % 85)).collect();
    let mut prompt1 = prefix64.clone();
    prompt1.extend((0..8u32).map(|i| 12 + i));
    let mut prompt_b = prefix64.clone();
    prompt_b.extend((0..10u32).map(|i| 44 + i));

    // Subtest A: Async path — checksum-valid segment with corrupt `HY4G` payload
    // (passes `load_object` & `segment_sidecar_fits`, fails `try_decode_segment`).
    // Landing must remove BOTH the bad `HybridDraft` segment AND parent `HY4S` state,
    // allowing recomputation to rewrite the segment so the next restore succeeds!
    {
        let cache_root = Temp::new("hy4-corrupt-seg-async-decode");
        const TAG_A: &str = "hy4-test11-corrupt-seg-decode";
        populate_ssd_from_native_mtp(&cache_root, &prompt1, TAG_A);

        let (mut inner, cfg, _tmp) = build_tiny_hy4_native_mtp_inner(2);
        assert!(attach_native_mtp_ssd(&mut inner, &cfg, &cache_root, TAG_A) >= 1);
        let rendered1 = render_prompt(&inner, &prompt1, true);
        let rendered_b = render_prompt(&inner, &prompt_b, true);

        let (entry_id, state_key, seg_key) = {
            let p = inner.paged().unwrap();
            let disk = p.disk.as_ref().unwrap();
            let entry = p
                .states
                .store()
                .entries()
                .find(|e| e.depth() == 64)
                .expect("adopted row-64 entry");
            let segs = disk
                .chain_whole(&rendered_b, entry.extra_keys(), 0, 64, &|_| false)
                .expect("whole chain at row 64");
            assert_eq!(segs.len(), 1);
            let seg_key = segs[0];
            let fp = disk.fingerprint();
            let stride = disk.codec().segment_stride();
            let format = disk.codec().segment_format();
            let seg_len = disk.segment_encoded_bytes().expect("MTP segment bytes") as usize;

            // Replace `seg_key` with a checksum-valid sidecar of the exact expected
            // layout & byte length whose `HY4G` magic bytes are corrupted.
            assert!(disk.manager().remove(&seg_key));
            let mut bad_payload = vec![0u8; seg_len];
            bad_payload[..4].copy_from_slice(b"NOPE");
            let bad_sidecar = ColdSidecar {
                key: seg_key,
                fingerprint: fp,
                layout: segment_sidecar_layout(
                    ColdGroup::HybridDraft,
                    stride,
                    format,
                    1,
                    stride,
                    bad_payload.len(),
                )
                .expect("sidecar layout"),
                tensors: vec![bad_payload],
            };
            assert!(
                disk.manager()
                    .offer(
                        ColdObject::Sidecar(bad_sidecar),
                        Instant::now() + Duration::from_secs(5),
                    )
                    .unwrap()
                    .is_none()
            );
            assert!(disk.manager().drain(Duration::from_secs(5)));
            assert!(disk.manager().contains_in(&seg_key, ColdGroup::HybridDraft));
            (entry.id(), entry.disk().unwrap().key, seg_key)
        };

        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(161, &rendered_b, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket before corrupt segment decode");
        };
        let fallback = poll_and_land(&mut inner, 161, &mut restore, &rendered_b);
        assert!(restore.is_state_corrupt_segment());
        assert_eq!(fallback.bytes_restored, 0);
        assert_eq!(fallback.prefix.cached, 0);
        drop(restore);

        {
            let p = inner.paged().unwrap();
            let disk = p.disk.as_ref().unwrap();
            assert!(
                !disk.manager().contains_in(&seg_key, ColdGroup::HybridDraft),
                "corrupt HybridDraft segment MUST be removed from ColdCacheManager"
            );
            assert!(
                !disk
                    .manager()
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "parent HY4S state MUST be removed from ColdCacheManager"
            );
            assert!(p.states.store().get(entry_id).is_none());
            assert!(inner.telemetry.dropped_chain.load(Ordering::Relaxed) >= 1);
            assert_eq!(disk.inflight_state_bytes_count(), 0);
        }

        // Recompute `prompt1` and flush: because `seg_key` was invalidated,
        // write-behind MUST rewrite it cleanly and repair the SSD cache!
        inner.release_scheduled_cache(161).unwrap();
        let mut sched = HybridSchedulerState::new(inner).expect("scheduler");
        let (_, toks) = run_scheduled_sync(
            &mut sched,
            msg_from_ids(&prompt1),
            chat_cfg("mtp-repair", 4, true, 0.0),
        );
        assert_eq!(toks.len(), 4);
        flush_ssd(&mut sched.inner);
        assert!(
            sched
                .inner
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .manager()
                .contains_in(&seg_key, ColdGroup::HybridDraft),
            "recomputing prefix must rewrite invalidated HybridDraft segment"
        );
        drop(sched);

        // Fresh reopen restores cleanly from the repaired SSD cache!
        let (mut reopened, cfg2, _tmp2) = build_tiny_hy4_native_mtp_inner(2);
        assert!(attach_native_mtp_ssd(&mut reopened, &cfg2, &cache_root, TAG_A) >= 1);
        let ScheduledPrefixAdmission::Waiting {
            restore: mut restore2,
            ..
        } = reopened
            .prepare_scheduled_prefix(162, &rendered_b, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket on repaired SSD cache");
        };
        let landed = poll_and_land(&mut reopened, 162, &mut restore2, &rendered_b);
        drop(restore2);
        assert_eq!(landed.prefix.cached, 64);
        assert!(landed.bytes_restored > 0);
        assert_eq!(
            reopened
                .paged()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .inflight_state_bytes_count(),
            0
        );
        let _ = rendered1;
    }

    // Subtest B: Async path — checksum-valid segment failing `segment_sidecar_fits`
    // in Track B (`RawStateOutcome::CorruptSegment`) must also remove BOTH segment
    // and parent state and allow self-repair!
    {
        let cache_root = Temp::new("hy4-corrupt-seg-async-sidecar");
        const TAG_B: &str = "hy4-test11-corrupt-seg-sidecar";
        populate_ssd_from_native_mtp(&cache_root, &prompt1, TAG_B);

        let (mut inner, cfg, _tmp) = build_tiny_hy4_native_mtp_inner(2);
        assert!(attach_native_mtp_ssd(&mut inner, &cfg, &cache_root, TAG_B) >= 1);
        let rendered_b = render_prompt(&inner, &prompt_b, true);

        let (entry_id, state_key, seg_key) = {
            let p = inner.paged().unwrap();
            let disk = p.disk.as_ref().unwrap();
            let entry = p
                .states
                .store()
                .entries()
                .find(|e| e.depth() == 64)
                .expect("adopted row-64 entry");
            let segs = disk
                .chain_whole(&rendered_b, entry.extra_keys(), 0, 64, &|_| false)
                .expect("whole chain at row 64");
            let seg_key = segs[0];
            let fp = disk.fingerprint();
            let stride = disk.codec().segment_stride();
            let bad_format = disk.codec().segment_format() + 99;

            assert!(disk.manager().remove(&seg_key));
            let bad_payload = vec![0xAAu8; 64];
            let bad_sidecar = ColdSidecar {
                key: seg_key,
                fingerprint: fp,
                layout: segment_sidecar_layout(
                    ColdGroup::HybridDraft,
                    stride,
                    bad_format,
                    1,
                    stride,
                    bad_payload.len(),
                )
                .expect("sidecar layout"),
                tensors: vec![bad_payload],
            };
            assert!(
                disk.manager()
                    .offer(
                        ColdObject::Sidecar(bad_sidecar),
                        Instant::now() + Duration::from_secs(5),
                    )
                    .unwrap()
                    .is_none()
            );
            assert!(disk.manager().drain(Duration::from_secs(5)));
            (entry.id(), entry.disk().unwrap().key, seg_key)
        };

        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
            .prepare_scheduled_prefix(163, &rendered_b, &[], true, 0, 32)
            .unwrap()
        else {
            panic!("expected Waiting ticket before sidecar-mismatch segment");
        };
        let fallback = poll_and_land(&mut inner, 163, &mut restore, &rendered_b);
        assert!(restore.is_state_corrupt_segment());
        assert_eq!(fallback.bytes_restored, 0);
        drop(restore);

        {
            let p = inner.paged().unwrap();
            let disk = p.disk.as_ref().unwrap();
            assert!(!disk.manager().contains_in(&seg_key, ColdGroup::HybridDraft));
            assert!(
                !disk
                    .manager()
                    .contains_in(&state_key, ColdGroup::DFlash2State)
            );
            assert!(p.states.store().get(entry_id).is_none());
            assert_eq!(disk.inflight_state_bytes_count(), 0);
        }
    }

    // Subtest C: Sync path (`PrefixDisk::read_state`) removes BOTH corrupt
    // `HybridDraft` segment AND parent `HY4S` state!
    {
        let cache_root = Temp::new("hy4-corrupt-seg-sync");
        const TAG_C: &str = "hy4-test11-corrupt-seg-sync";
        populate_ssd_from_native_mtp(&cache_root, &prompt1, TAG_C);

        let (mut inner, cfg, _tmp) = build_tiny_hy4_native_mtp_inner(2);
        assert!(attach_native_mtp_ssd(&mut inner, &cfg, &cache_root, TAG_C) >= 1);
        let rendered_b = render_prompt(&inner, &prompt_b, true);

        let (state_key, extra, seg_key) = {
            let p = inner.paged().unwrap();
            let disk = p.disk.as_ref().unwrap();
            let entry = p
                .states
                .store()
                .entries()
                .find(|e| e.depth() == 64)
                .expect("adopted row-64 entry");
            let segs = disk
                .chain_whole(&rendered_b, entry.extra_keys(), 0, 64, &|_| false)
                .expect("whole chain at row 64");
            let seg_key = segs[0];
            let fp = disk.fingerprint();
            let stride = disk.codec().segment_stride();
            let format = disk.codec().segment_format();
            let seg_len = disk.segment_encoded_bytes().expect("MTP segment bytes") as usize;

            assert!(disk.manager().remove(&seg_key));
            let mut bad_payload = vec![0u8; seg_len];
            bad_payload[..4].copy_from_slice(b"BAD!");
            let bad_sidecar = ColdSidecar {
                key: seg_key,
                fingerprint: fp,
                layout: segment_sidecar_layout(
                    ColdGroup::HybridDraft,
                    stride,
                    format,
                    1,
                    stride,
                    bad_payload.len(),
                )
                .expect("sidecar layout"),
                tensors: vec![bad_payload],
            };
            assert!(
                disk.manager()
                    .offer(
                        ColdObject::Sidecar(bad_sidecar),
                        Instant::now() + Duration::from_secs(5),
                    )
                    .unwrap()
                    .is_none()
            );
            assert!(disk.manager().drain(Duration::from_secs(5)));
            (
                entry.disk().unwrap().key,
                entry.extra_keys().to_vec(),
                seg_key,
            )
        };

        let p = inner.paged_mut().unwrap();
        let super::sched::Paged { disk, states, .. } = p;
        let disk = disk.as_mut().unwrap();
        let read = disk.read_state(
            states.store_mut(),
            state_key,
            64,
            &extra,
            &[seg_key],
            SEGMENT_BOUND,
        );
        assert!(matches!(read, Read::Failed));
        assert!(
            !disk.manager().contains_in(&seg_key, ColdGroup::HybridDraft),
            "sync PrefixDisk::read_state must remove corrupt HybridDraft segment"
        );
        assert!(
            !disk
                .manager()
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "sync PrefixDisk::read_state must remove parent HY4S state"
        );
    }
}

// ============================================================================
// Test 12: Malformed Checksummed MTP HY4S Rejected in Phase 1 (Codex R5 #4)
// ============================================================================

#[test]
fn malformed_checksummed_mtp_hy4s_rejected_in_phase1_and_prunes_ssd() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cache_root = Temp::new("hy4-malformed-mtp-hy4s");
    let prefix64: Vec<u32> = (0..64u32).map(|i| 1 + ((i * 5 + 7) % 85)).collect();
    let mut prompt1 = prefix64.clone();
    prompt1.extend((0..8u32).map(|i| 15 + i));
    let mut prompt_b = prefix64.clone();
    prompt_b.extend((0..10u32).map(|i| 48 + i));

    const TAG: &str = "hy4-test12-malformed-mtp-hy4s";
    populate_ssd_from_native_mtp(&cache_root, &prompt1, TAG);

    let (mut inner, cfg, _tmp) = build_tiny_hy4_native_mtp_inner(2);
    assert!(attach_native_mtp_ssd(&mut inner, &cfg, &cache_root, TAG) >= 1);
    let rendered_b = render_prompt(&inner, &prompt_b, true);

    // Read the valid row-64 `HY4S` payload, corrupt the MTP `open.kv` descriptor
    // (wrong dtype `DTYPE_F32` AND bad column width `width - 1`) while keeping
    // the exact span length, then re-sign it into `ColdCacheManager` via
    // `enqueue_state` so the outer `.safetensors` SHA-256 checksum PASSES!
    let (entry_id, state_key) = {
        let p = inner.paged().unwrap();
        let disk = p.disk.as_ref().unwrap();
        let entry = p
            .states
            .store()
            .entries()
            .find(|e| e.depth() == 64)
            .expect("adopted row-64 entry");
        let state_key = entry.disk().unwrap().key;
        let fp = disk.fingerprint();
        let layout = disk.lane_layout(64).expect("lane layout at 64");
        let payload_len = layout.payload_bytes().unwrap() as usize;
        let mut payload = vec![0u8; payload_len];
        assert!(
            disk.manager()
                .load_state(state_key, fp, &layout, entry.extra_keys(), &mut payload)
                .is_some(),
            "must load valid row-64 HY4S payload before mutating"
        );

        // Locate the MTP `open.kv` array descriptor (`n_layers`-th array, all 6
        // trunk arrays are present 2D tensors of 19 descriptor bytes each).
        // HY4S v3 header layout (non-media, no open_pos, empty recent_group_pos):
        // magic(4) + format(4) + row(8) + n_layers(4)
        // + media_hdr(is_media:1 + rope_delta:8 + media_prompt_len:8 + digests_len:4 = 21)
        // + layers(n_layers * 9 + n_indexed * (1 + 4)) + draft_hdr(1 + 8 + 8) + array_count(4).
        let n_layers = cfg.trunk().len();
        let n_indexed = cfg
            .trunk()
            .iter()
            .filter(|l| l.attn == super::config::Attn::Indexed)
            .count();
        let arrays_off = 4 + 4 + 8 + 4 + 21 + n_layers * 9 + n_indexed * 5 + 1 + 8 + 8 + 4;
        let open_kv_desc = arrays_off + n_layers * 19;
        assert_eq!(payload[open_kv_desc], 1, "open.kv must be present");
        // Shrink column width by 1 (keeping valid F16 dtype and `open_rows`) so
        // `Reader::raw_arrays` parses cleanly within `span_bytes`, while Phase 1
        // must reject the wrong `open.kv` width before Phase 2 / `OwnerCell::from_state`.
        let bad_width = (cfg.mla.kv_row() as u64) - 1;
        payload[open_kv_desc + 11..open_kv_desc + 19].copy_from_slice(&bad_width.to_le_bytes());

        // Re-write the mutated payload with a VALID outer SHA-256 checksum.
        assert!(disk.manager().remove(&state_key));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        disk.manager()
            .enqueue_state(
                ColdStateObject {
                    key: state_key,
                    fingerprint: fp,
                    layout,
                    label: ColdStateLabel {
                        tokens: entry.tokens().to_vec(),
                        extra_keys: entry.extra_keys().to_vec(),
                        salt: entry.salt(),
                        last_used: entry.last_used(),
                        checkpoint: entry.checkpoint(),
                    },
                    payload,
                },
                MakeRoom::Evict,
                done_tx,
            )
            .expect("re-enqueue checksummed malformed HY4S state");
        let landed = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("malformed checksummed HY4S must finish writing");
        assert!(matches!(
            landed,
            mlx_paged_attn::Landed::State { ok: true, .. }
        ));
        assert!(
            disk.manager()
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        (entry.id(), state_key)
    };

    let ScheduledPrefixAdmission::Waiting { mut restore, .. } = inner
        .prepare_scheduled_prefix(171, &rendered_b, &[], true, 0, 32)
        .unwrap()
    else {
        panic!("expected Waiting ticket for checksummed malformed MTP HY4S");
    };

    // Drive to Ready, then land and assert Phase-1 rejection BEFORE ANY MLX
    // allocation (`test_decode_state_phase2_calls()` unchanged), zero error
    // propagation, SSD pruning, and clean fallback prefill!
    let poll_deadline = Instant::now() + Duration::from_secs(10);
    while !Inner::scheduled_restore_lands(&restore) {
        assert!(Instant::now() < poll_deadline);
        let mut uploads = RestoreUploadBudget::per_pass();
        inner
            .poll_scheduled_restore(171, &mut restore, &mut uploads, &rendered_b, &[], false)
            .unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }

    let phase2_before = test_decode_state_phase2_calls();
    inner.activate_paged_seq(171).unwrap();
    let fallback = inner
        .land_scheduled_restore(171, &mut restore, &rendered_b, &[], false)
        .expect("malformed checksummed MTP HY4S must fall back cleanly without erroring")
        .expect("fallback result");
    assert_eq!(
        test_decode_state_phase2_calls(),
        phase2_before,
        "malformed checksummed MTP HY4S must be rejected in Phase 1 before MLX allocation"
    );
    assert!(restore.is_state_failed());
    assert_eq!(fallback.bytes_restored, 0);
    assert_eq!(fallback.prefix.cached, 0);
    drop(restore);

    {
        let p = inner.paged().unwrap();
        let disk = p.disk.as_ref().unwrap();
        assert!(
            !disk
                .manager()
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "malformed checksummed MTP HY4S must be pruned from ColdCacheManager"
        );
        assert!(
            p.states.store().get(entry_id).is_none(),
            "malformed checksummed MTP HY4S must be pruned from states store"
        );
        assert!(inner.telemetry.dropped_chain.load(Ordering::Relaxed) >= 1);
        assert_eq!(disk.inflight_state_bytes_count(), 0);
    }

    let logits = inner
        .run_scheduled_prefill_slice(
            171,
            &rendered_b,
            &fallback.prefix,
            0,
            rendered_b.len(),
            Stream::generation(),
            true,
        )
        .expect("fallback prefill after malformed HY4S");
    assert!(logits.is_some());
}
