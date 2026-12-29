use std::time::Instant;

use mlx_core::engine::governor::metrics::*;
use mlx_core::transformer::paged_kv_cache_adapter::SeqId;

fn pass(prefill: &[SeqId], decode: bool) -> PassWork {
    PassWork {
        prefill: prefill.to_vec(),
        prefill_lane_seconds: Vec::new(),
        decode,
        prefill_seconds: 0.0,
        decode_seconds: 0.0,
    }
}

/// Splash's batch completion adds a prefill command's wall to every lane
/// outside it, and `Engine::decodeGap` names such a gap PrefillUnit with
/// that wall: a 650 ms gap around a 600 ms prefill phase another lane ran is
/// PrefillUnit with prefill_ms 600; the lane whose own row ran adds nothing.
/// Mutation G1: the step's wall is not added to the lane → red (Other, 0).
#[test]
fn prefill_inside_a_gap_is_counted() {
    let work = PassWork {
        prefill: vec![9],
        prefill_lane_seconds: Vec::new(),
        decode: true,
        prefill_seconds: 0.6,
        decode_seconds: 0.0,
    };
    let mut metrics = Metrics::default();
    let mut lane = GapClock::default();
    assert_eq!(lane.token(10.0, 0, 0), None);
    lane.worked(work.prefill_beside(4), false);
    let gap = lane.token(10.65, 0, 0).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::PrefillUnit), "{gap:?}");
    metrics.gap(&gap);
    assert!(
        (metrics.gap_prefill_seconds * 1000.0 - 600.0).abs() < 1e-9,
        "prefill_ms {}",
        metrics.gap_prefill_seconds * 1000.0
    );

    let mut own = GapClock::default();
    assert_eq!(own.token(10.0, 0, 0), None);
    own.worked(work.prefill_beside(9), false);
    let gap = own.token(10.65, 0, 0).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::Other), "its own row: {gap:?}");
}

/// Splash `Engine::holds` / `holderOf` over one request's passes: its claim
/// waits through 2 passes in which another lane decodes (ClaimWait), then
/// another's prefill runs (OtherPrefill), then a pass runs nothing (Rest,
/// not counted), then its own prefill runs, and its first tokens go out.
/// The parts sum to its TTFT less the idle pass. A request deferred for a
/// lane, with no claim waiting, is held by the command, not ClaimWait.
/// Mutation Z1: decode ranked above the claim's wait → red (the waiting
/// passes count as Decode).
#[test]
fn ttft_parts_follow_holder_precedence() {
    let me: SeqId = 4;
    let passes = [
        (pass(&[], true), true, 0.25),
        (pass(&[], true), true, 0.25),
        (pass(&[9], false), false, 0.5),
        (pass(&[], false), false, 1.0),
        (pass(&[me], true), false, 2.0),
    ];
    let mut clock = TtftClock::queued([0.0, 0.0, 0.0, 0.1]);
    let mut ttft = 0.1;
    for (work, waits, seconds) in &passes {
        clock.hold(*seconds, work.holder_of(Some(me), *waits));
        ttft += seconds;
    }
    let parts = clock.first_tokens().expect("first tokens");
    assert_eq!(
        parts[TtftPart::ClaimWait as usize],
        0.5,
        "the claim's wait: {parts:?}"
    );
    assert_eq!(parts[TtftPart::Decode as usize], 0.0, "{parts:?}");
    assert_eq!(parts[TtftPart::OtherPrefill as usize], 0.6, "{parts:?}");
    assert_eq!(parts[TtftPart::OwnPrefill as usize], 2.0, "{parts:?}");
    let sum: f64 = parts.iter().sum();
    assert!((sum - (ttft - 1.0)).abs() < 1e-9, "{sum} vs {ttft}");
    assert!(clock.first_tokens().is_none(), "the parts go out once");
    clock.hold(1.0, Some(TtftPart::Decode));
    assert_eq!(clock.held, parts, "nothing accrues after the first tokens");

    // Deferred for a lane: no claim waits, so the command holds it.
    assert_eq!(
        pass(&[], true).holder_of(Some(me), false),
        Some(TtftPart::Decode)
    );
    assert_eq!(pass(&[], false).holder_of(Some(me), false), None);
}

/// Splash `Engine::decodeGap`: a gap past 500 ms counts against the first
/// cause that held in it, in Splash's order; a shorter one counts none.
/// Every gap feeds the histogram.
/// Mutation Z2: Replan checked first → red (the gap with a prefill and a
/// replan reads Replan).
#[test]
fn decode_gap_names_its_first_cause() {
    let mut clock = GapClock::default();
    assert_eq!(clock.token(0.0, 0, 0), None, "the first token has no gap");

    clock.worked(0.2, false);
    let gap = clock.token(0.6, 0, 1).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::PrefillUnit));
    assert_eq!(gap.prefill_seconds, 0.2);

    let gap = clock.token(1.2, 0, 2).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::Replan));

    clock.worked(0.0, true);
    let gap = clock.token(1.8, 1, 2).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::ClaimWait));

    let gap = clock.token(2.4, 2, 2).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::PoolRelease));

    clock.read_ssd();
    let gap = clock.token(3.0, 3, 3).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::SsdRead));

    let gap = clock.token(3.6, 3, 3).expect("a gap");
    assert_eq!(gap.cause, Some(GapCause::Other));

    clock.worked(0.1, true);
    let gap = clock.token(4.0, 4, 4).expect("a gap");
    assert_eq!(gap.cause, None, "400 ms is within the target");

    let mut metrics = Metrics::default();
    metrics.gap(&gap);
    metrics.gap(&Gap {
        seconds: 0.6,
        cause: Some(GapCause::PrefillUnit),
        prefill_seconds: 0.2,
    });
    assert_eq!(metrics.gaps[GapCause::PrefillUnit as usize], 1);
    assert_eq!(metrics.gaps.iter().sum::<u64>(), 1);
    assert_eq!(metrics.gap_histogram.maximum_ms(), 600.0);
    // 400 ms = 400,000 us has bit width 19: below 2^19 us = 524.288 ms.
    assert_eq!(metrics.gap_histogram.quantile_ms(0.5), 524.288);
    assert_eq!(metrics.gap_histogram.quantile_ms(1.0), 1048.576);
}

#[test]
fn queued_parts_are_the_timeline_since_arrival() {
    let mut timeline = Timeline::default();
    timeline.hold(1.0, Some(TtftPart::Decode));
    let mark = timeline;
    timeline.hold(0.5, Some(TtftPart::OtherPrefill));
    timeline.hold(2.0, None);
    timeline.hold(0.25, Some(TtftPart::Decode));
    assert_eq!(timeline.since(&mark), [0.0, 0.0, 0.25, 0.5]);
}

/// Splash `holderOf` over a whole turn alone on its model: the seconds its
/// claim waited before its first token are ClaimWait, the rest of its run
/// its own prefill; waits after the first token are not TTFT.
/// Mutation TW1 (the waits counted as own prefill) → red.
#[test]
fn whole_turn_waits_are_claim_wait() {
    let scope = WholeTurnScope::enter(Instant::now());
    whole_turn_claim_waited(0.25);
    whole_turn_claim_waited(0.25);
    whole_turn_first_token(Instant::now());
    whole_turn_claim_waited(5.0);
    let (_, waited) = scope.finish().expect("a first token");
    assert!((waited - 0.5).abs() < 1e-9, "{waited}");
    let mut queued = TtftParts::default();
    queued[TtftPart::Decode as usize] = 0.125;
    let parts = whole_turn_ttft(queued, 2.0, waited)
        .first_tokens()
        .expect("parts");
    assert_eq!(parts[TtftPart::ClaimWait as usize], 0.5);
    assert_eq!(parts[TtftPart::OwnPrefill as usize], 1.5);
    assert_eq!(parts[TtftPart::Decode as usize], 0.125);
}

#[test]
fn split_holds_attributes_mixed_decode_and_prefill_phases_and_conserves_total() {
    let assert_holds_close = |got: [(f64, Option<TtftPart>); 3],
                              want: [(f64, Option<TtftPart>); 3]| {
        for i in 0..3 {
            assert_eq!(got[i].1, want[i].1, "part[{i}]: got={got:?} want={want:?}");
            assert!(
                (got[i].0 - want[i].0).abs() < 1e-12,
                "secs[{i}]: got={got:?} want={want:?}"
            );
        }
    };

    let leader: SeqId = 7;
    let peer: SeqId = 8;
    let work = PassWork {
        prefill: vec![leader],
        prefill_lane_seconds: Vec::new(),
        decode: true,
        decode_seconds: 0.040,
        prefill_seconds: 0.110,
    };

    // Exact match (d + p == seconds): leader gets Decode + OwnPrefill,
    // held peer & queued timeline get Decode + OtherPrefill.
    assert_holds_close(
        work.split_holds(0.150, Some(leader), false),
        [
            (0.040, Some(TtftPart::Decode)),
            (0.110, Some(TtftPart::OwnPrefill)),
            (0.0, None),
        ],
    );
    let peer_holds = work.split_holds(0.150, Some(peer), false);
    assert_holds_close(
        peer_holds,
        [
            (0.040, Some(TtftPart::Decode)),
            (0.110, Some(TtftPart::OtherPrefill)),
            (0.0, None),
        ],
    );
    assert_holds_close(work.split_holds(0.150, None, false), peer_holds);

    // Claim wait precedence is preserved: a waiting peer attributes both
    // sub-intervals to ClaimWait; a prefill leader whose claim waited gets
    // ClaimWait for decode and OwnPrefill for its own prefill phase.
    let mut waiting_clock = TtftClock::default();
    for (s, part) in work.split_holds(0.150, Some(peer), true) {
        waiting_clock.hold(s, part);
    }
    assert!(
        (waiting_clock.held[TtftPart::ClaimWait as usize] - 0.150).abs() < 1e-12,
        "{:?}",
        waiting_clock.held
    );
    assert_holds_close(
        work.split_holds(0.150, Some(leader), true),
        [
            (0.040, Some(TtftPart::ClaimWait)),
            (0.110, Some(TtftPart::OwnPrefill)),
            (0.0, None),
        ],
    );

    // Overhead remainder (`seconds > d + p`) folds into the longer phase:
    // prefill-dominant folds into prefill; decode-dominant folds into decode.
    assert_holds_close(
        work.split_holds(0.165, Some(leader), false),
        [
            (0.040, Some(TtftPart::Decode)),
            (0.125, Some(TtftPart::OwnPrefill)),
            (0.0, None),
        ],
    );

    let decode_dom_work = PassWork {
        prefill: vec![leader],
        prefill_lane_seconds: Vec::new(),
        decode: true,
        decode_seconds: 0.110,
        prefill_seconds: 0.040,
    };
    assert_holds_close(
        decode_dom_work.split_holds(0.165, Some(leader), false),
        [
            (0.125, Some(TtftPart::Decode)),
            (0.040, Some(TtftPart::OwnPrefill)),
            (0.0, None),
        ],
    );

    // Oversized measured sub-walls (`d + p > seconds`) scale proportionally
    // and strictly conserve `seconds`.
    let clamped = work.split_holds(0.075, Some(peer), false);
    assert_holds_close(
        clamped,
        [
            (0.020, Some(TtftPart::Decode)),
            (0.055, Some(TtftPart::OtherPrefill)),
            (0.0, None),
        ],
    );
    assert!(((clamped[0].0 + clamped[1].0 + clamped[2].0) - 0.075).abs() < 1e-12);

    // When either phase duration is zero, falls back to single-interval `holder_of`.
    let unmeasured = pass(&[leader], true);
    assert_holds_close(
        unmeasured.split_holds(0.150, Some(leader), false),
        [
            (0.150, Some(TtftPart::OwnPrefill)),
            (0.0, None),
            (0.0, None),
        ],
    );
    assert_holds_close(
        unmeasured.split_holds(0.150, Some(peer), false),
        [(0.150, Some(TtftPart::Decode)), (0.0, None), (0.0, None)],
    );
}

#[test]
fn split_holds_splits_multi_lane_serial_prefill_into_own_and_other_prefill() {
    let lane_a: SeqId = 1;
    let lane_b: SeqId = 2;
    let waiter: SeqId = 3;

    // Pure prefill step where A ran 1.0 s and B ran 2.0 s serially (3.0 s wall).
    let serial = PassWork {
        prefill: vec![lane_a, lane_b],
        prefill_lane_seconds: vec![(lane_a, 1.0), (lane_b, 2.0)],
        decode: false,
        prefill_seconds: 3.0,
        decode_seconds: 0.0,
    };
    let a_holds = serial.split_holds(3.0, Some(lane_a), false);
    assert_eq!(a_holds[0].1, Some(TtftPart::OwnPrefill));
    assert!((a_holds[0].0 - 1.0).abs() < 1e-12, "{a_holds:?}");
    assert_eq!(a_holds[1].1, Some(TtftPart::OtherPrefill));
    assert!((a_holds[1].0 - 2.0).abs() < 1e-12, "{a_holds:?}");
    assert_eq!(a_holds[2], (0.0, None));

    let b_holds = serial.split_holds(3.0, Some(lane_b), false);
    assert_eq!(b_holds[0].1, Some(TtftPart::OwnPrefill));
    assert!((b_holds[0].0 - 2.0).abs() < 1e-12, "{b_holds:?}");
    assert_eq!(b_holds[1].1, Some(TtftPart::OtherPrefill));
    assert!((b_holds[1].0 - 1.0).abs() < 1e-12, "{b_holds:?}");

    let w_holds = serial.split_holds(3.0, Some(waiter), false);
    assert_eq!(w_holds[0].1, Some(TtftPart::OtherPrefill));
    assert!((w_holds[0].0 - 3.0).abs() < 1e-12, "{w_holds:?}");

    assert!((serial.prefill_beside(lane_a) - 2.0).abs() < 1e-12);
    assert!((serial.prefill_beside(lane_b) - 1.0).abs() < 1e-12);
    assert!((serial.prefill_beside(waiter) - 3.0).abs() < 1e-12);

    // Mixed decode + multi-lane serial prefill conserves total across 3 slots.
    let mixed = PassWork {
        prefill: vec![lane_a, lane_b],
        prefill_lane_seconds: vec![(lane_a, 0.2), (lane_b, 0.6)],
        decode: true,
        decode_seconds: 0.1,
        prefill_seconds: 0.8,
    };
    let a_mixed = mixed.split_holds(0.9, Some(lane_a), false);
    assert_eq!(a_mixed[0].1, Some(TtftPart::Decode));
    assert!((a_mixed[0].0 - 0.1).abs() < 1e-12, "{a_mixed:?}");
    assert_eq!(a_mixed[1].1, Some(TtftPart::OwnPrefill));
    assert!((a_mixed[1].0 - 0.2).abs() < 1e-12, "{a_mixed:?}");
    assert_eq!(a_mixed[2].1, Some(TtftPart::OtherPrefill));
    assert!((a_mixed[2].0 - 0.6).abs() < 1e-12, "{a_mixed:?}");
}
