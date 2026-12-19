mod tests {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use mlx_core::engine::progress::{
        TurnProgress, Waiting, install_prepare_progress, install_turn_progress,
        turn_progress_installed, with_turn_progress,
    };

    #[test]
    fn fresh_progress_is_queued_with_nothing_known() {
        let p = TurnProgress::new();
        let s = p.snapshot();
        assert_eq!(s.phase, "queued");
        assert_eq!(s.prefill_total, None);
        assert_eq!(s.prefill_done, None);
        assert_eq!(s.cached_tokens, None);
        assert_eq!(s.generated_tokens, None);
        assert_eq!(s.prefill_elapsed_ms, None);
        assert_eq!(s.prefill_own_ms, None);
        assert_eq!(s.decode_elapsed_ms, None);
    }

    fn sleep_ms(ms: u64) {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }

    /// P-T1: queued -> slot -> prepare -> queued -> prepare -> prefill ->
    /// decode. The wait freezes at pickup, each kind sums its own spans (the
    /// open one included), nothing after `prefill` moves the phase or the
    /// sums back, and a second `begin_prefill` keeps the first start.
    /// Mutation P1 (`enter` adds the span to the new phase's sum) -> red.
    #[test]
    fn waiting_phases_sum_their_own_spans_and_prefill_is_final() {
        let p = TurnProgress::new();
        sleep_ms(5);
        let s = p.snapshot();
        assert_eq!(s.phase, "queued");
        assert_eq!((s.slot_ms, s.prepare_ms), (None, None), "not picked up");
        assert!(s.wait_ms >= 5.0, "{}", s.wait_ms);

        p.picked_up();
        let wait = p.snapshot().wait_ms;
        sleep_ms(10);
        let s = p.snapshot();
        assert_eq!(s.wait_ms, wait, "the wait is frozen at pickup");
        assert_eq!((s.slot_ms, s.prepare_ms), (Some(0.0), Some(0.0)));
        p.picked_up();
        assert_eq!(p.snapshot().wait_ms, wait, "only the first pickup counts");

        p.enter(Waiting::Slot);
        sleep_ms(30);
        let open = p.snapshot();
        assert_eq!(open.phase, "slot");
        assert!(open.slot_ms.is_some_and(|ms| ms >= 30.0), "{open:?}");
        sleep_ms(30);
        let first_prepare = std::time::Instant::now();
        p.enter(Waiting::Prepare);
        sleep_ms(10);
        p.enter(Waiting::Queued);
        let mut prepare_wall = first_prepare.elapsed();
        assert_eq!(p.snapshot().phase, "queued");
        sleep_ms(40);
        let second_prepare = std::time::Instant::now();
        p.enter(Waiting::Prepare);
        sleep_ms(10);
        p.restoring(48);
        let s = p.snapshot();
        assert_eq!(s.phase, "prepare");
        assert_eq!(s.cached_tokens, Some(48), "restoring is kept in prepare");
        p.begin_prefill(100, 48);
        prepare_wall += second_prepare.elapsed();

        let s = p.snapshot();
        assert_eq!(s.phase, "prefill");
        let slot = s.slot_ms.expect("picked up");
        let prepare = s.prepare_ms.expect("picked up");
        assert!(slot >= 60.0, "slot holds its own span: {s:?}");
        assert!(prepare >= 20.0, "two prepare spans add up: {s:?}");
        // A sleep can run long on a loaded machine, so the bound is this test's own clock around the two
        // prepare spans, not the length of another span. 1 ms covers the microsecond rounding of the sums.
        assert!(
            prepare <= prepare_wall.as_secs_f64() * 1000.0 + 1.0,
            "the queued span and the slot span are not prepare time: {s:?}"
        );
        assert_eq!(s.wait_ms, wait);

        p.enter(Waiting::Slot);
        sleep_ms(5);
        p.enter(Waiting::Prepare);
        p.restoring(7);
        p.enter(Waiting::Queued);
        let after = p.snapshot();
        assert_eq!(after.phase, "prefill", "never back from prefill");
        assert_eq!(
            (after.slot_ms, after.prepare_ms),
            (Some(slot), Some(prepare))
        );
        assert_eq!(after.cached_tokens, Some(48));

        let first = after.prefill_elapsed_ms.expect("prefill started");
        sleep_ms(10);
        p.begin_prefill(80, 20);
        let replay = p.snapshot();
        assert!(
            replay
                .prefill_elapsed_ms
                .is_some_and(|ms| ms >= first + 10.0),
            "a second begin_prefill keeps the first start: {first} vs {replay:?}"
        );
        assert_eq!(
            (replay.prefill_total, replay.cached_tokens),
            (Some(80), Some(20))
        );

        p.first_token();
        p.finish();
        let done = p.snapshot();
        assert_eq!(done.phase, "done");
        assert_eq!((done.slot_ms, done.prepare_ms), (Some(slot), Some(prepare)));
    }

    /// A turn that ends before the thread took it reads `done` with its
    /// wait frozen at the end. Mutation pf (`finish` marks no pickup) -> red.
    #[test]
    fn a_turn_ended_before_pickup_freezes_its_wait() {
        let p = TurnProgress::new();
        sleep_ms(5);
        p.finish();
        let done = p.snapshot();
        assert_eq!(done.phase, "done");
        sleep_ms(10);
        assert_eq!(p.snapshot().wait_ms, done.wait_ms);
    }

    /// A reader on another thread never counts a span twice: while the
    /// model thread moves between slot, prepare and queued as fast as it
    /// can, the slot and prepare time read stays within the turn's life.
    /// Mutation pt (a close writes the new sum before it clears the open
    /// mark) -> red.
    #[test]
    fn a_reader_never_counts_a_span_twice() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;
        let p = Arc::new(TurnProgress::new());
        p.picked_up();
        let stop = Arc::new(AtomicBool::new(false));
        let writer = {
            let p = Arc::clone(&p);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let kinds = [Waiting::Slot, Waiting::Prepare, Waiting::Queued];
                let mut i = 0;
                while !stop.load(Ordering::Relaxed) {
                    p.enter(kinds[i % 3]);
                    i += 1;
                }
            })
        };
        let started = Instant::now();
        let mut reads = 0u64;
        while started.elapsed() < Duration::from_millis(300) {
            let s = p.snapshot();
            let life = p.elapsed_since_created_for_test().as_secs_f64() * 1000.0;
            let waited = s.slot_ms.unwrap_or(0.0) + s.prepare_ms.unwrap_or(0.0);
            if life > 50.0 {
                reads += 1;
                assert!(
                    waited <= life + 5.0,
                    "slot + prepare {waited} ms in a life of {life} ms: {s:?}"
                );
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().expect("writer");
        assert!(reads > 0);
    }

    /// P-T7 (progress half): a whole turn whose core never calls
    /// `begin_prefill` reads `prefill` from pickup and no prepare time.
    /// Mutation P7 (`begin_turn` enters `prepare`) -> red.
    #[test]
    fn a_whole_turn_goes_from_queued_to_prefill() {
        let p = Arc::new(TurnProgress::new());
        sleep_ms(5);
        let _installed = install_turn_progress(Some(Arc::clone(&p)));
        let mut inside = None;
        with_turn_progress(|p| inside = Some(p.snapshot()));
        let inside = inside.expect("installed");
        assert_eq!(inside.phase, "prefill");
        assert!(inside.wait_ms >= 5.0);
        sleep_ms(5);
        let s = p.snapshot();
        assert_eq!(s.phase, "prefill");
        assert_eq!((s.slot_ms, s.prepare_ms), (Some(0.0), Some(0.0)));
        assert!(s.prefill_elapsed_ms.is_some_and(|ms| ms >= 5.0), "{s:?}");
        assert_eq!(s.wait_ms, inside.wait_ms);
    }

    /// The prepare install marks nothing: the phase is the scheduler's.
    #[test]
    fn the_prepare_install_starts_no_turn() {
        let p = Arc::new(TurnProgress::new());
        p.enter(Waiting::Prepare);
        {
            let _installed = install_prepare_progress(Some(Arc::clone(&p)));
            with_turn_progress(|p| p.restoring(32));
            assert_eq!(p.snapshot().phase, "prepare");
        }
        assert!(!turn_progress_installed());
        assert_eq!(p.snapshot().cached_tokens, Some(32));
    }

    #[test]
    fn begin_turn_starts_prefill_without_totals() {
        let p = TurnProgress::new();
        p.begin_turn();
        let s = p.snapshot();
        assert_eq!(s.phase, "prefill");
        assert_eq!(s.prefill_total, None);
        assert!(s.prefill_elapsed_ms.is_some());
    }

    /// The time `begin_prefill` takes out of a whole turn's prefill clock
    /// reads as `setup_ms`, so setup + prefill is one clock that never moves
    /// back. A scheduled lane has no setup. Mutation ps (`begin_turn` sets
    /// the prefill start, which `begin_prefill` then moves) -> red.
    #[test]
    fn setup_and_prefill_are_one_clock_across_begin_prefill() {
        let p = TurnProgress::new();
        p.begin_turn();
        sleep_ms(20);
        let before = p.snapshot();
        assert_eq!(before.setup_ms, None);
        let provisional = before.prefill_elapsed_ms.expect("whole turn");
        assert!(provisional >= 20.0, "{before:?}");
        p.begin_prefill(512, 0);
        let after = p.snapshot();
        let setup = after.setup_ms.expect("the prefill start moved");
        let window = after.prefill_elapsed_ms.expect("prefill");
        assert!(setup >= 20.0, "{after:?}");
        assert!(
            window < setup,
            "the window restarts at begin_prefill: {after:?}"
        );
        assert!(setup + window >= provisional, "{before:?} then {after:?}");
        sleep_ms(10);
        p.first_token();
        let decoding = p.snapshot();
        assert_eq!(decoding.setup_ms, Some(setup), "frozen at begin_prefill");

        let scheduled = TurnProgress::new();
        scheduled.enter(Waiting::Prepare);
        scheduled.begin_prefill(512, 0);
        assert_eq!(scheduled.snapshot().setup_ms, None);
    }

    /// `finish` stops both elapsed clocks; `since_done_ms` keeps running.
    /// Mutation pd (the snapshot reads the elapsed clocks at now) -> red.
    #[test]
    fn finish_stops_the_elapsed_clocks() {
        let decoded = TurnProgress::new();
        decoded.begin_prefill(100, 0);
        sleep_ms(5);
        decoded.first_token();
        sleep_ms(10);
        decoded.finish();
        let done = decoded.snapshot();
        sleep_ms(30);
        let later = decoded.snapshot();
        assert_eq!(later.phase, "done");
        assert_eq!(later.decode_elapsed_ms, done.decode_elapsed_ms);
        assert_eq!(later.prefill_elapsed_ms, done.prefill_elapsed_ms);
        assert!(
            later.since_done_ms.expect("done") >= done.since_done_ms.expect("done") + 30.0,
            "{done:?} then {later:?}"
        );

        let cancelled = TurnProgress::new();
        cancelled.begin_prefill(100, 0);
        sleep_ms(5);
        assert_eq!(cancelled.snapshot().since_done_ms, None);
        cancelled.finish();
        let done = cancelled.snapshot();
        sleep_ms(30);
        let later = cancelled.snapshot();
        assert_eq!(later.decode_elapsed_ms, None);
        assert_eq!(later.prefill_elapsed_ms, done.prefill_elapsed_ms);
    }

    #[test]
    fn prefill_then_decode_lifecycle() {
        let p = TurnProgress::new();
        // No totals yet: an advance has nothing to clamp against.
        p.prefill_advanced(5);
        assert_eq!(p.snapshot().prefill_done, None);

        p.begin_prefill(100, 40);
        let s = p.snapshot();
        assert_eq!(s.phase, "prefill");
        assert_eq!(
            (s.prefill_total, s.prefill_done, s.cached_tokens),
            (Some(100), Some(0), Some(40))
        );

        p.prefill_advanced(64);
        assert_eq!(p.snapshot().prefill_done, Some(64));
        p.prefill_advanced(500);
        assert_eq!(p.snapshot().prefill_done, Some(100), "clamped to total");
        p.prefill_advanced(32);
        assert_eq!(p.snapshot().prefill_done, Some(32), "may move back");

        p.first_token();
        let s = p.snapshot();
        assert_eq!(s.phase, "decode");
        assert_eq!(s.prefill_done, Some(100), "first token completes prefill");
        assert_eq!(s.generated_tokens, Some(0));
        assert!(s.decode_elapsed_ms.is_some());

        p.add_generated(1);
        p.add_generated(2);
        assert_eq!(p.snapshot().generated_tokens, Some(3));

        // Decode freezes the prefill counters.
        p.begin_prefill(7, 0);
        p.prefill_advanced(1);
        let s = p.snapshot();
        assert_eq!(s.phase, "decode");
        assert_eq!((s.prefill_total, s.prefill_done), (Some(100), Some(100)));

        p.finish();
        let s = p.snapshot();
        assert_eq!(s.phase, "done");
        assert_eq!(s.generated_tokens, Some(3));
    }

    #[test]
    fn add_generated_without_first_token_switches_to_decode() {
        let p = TurnProgress::new();
        p.begin_turn();
        p.add_generated(1);
        let s = p.snapshot();
        assert_eq!(s.phase, "decode");
        assert_eq!(s.generated_tokens, Some(1));
        assert!(s.decode_elapsed_ms.is_some());
    }

    #[test]
    fn snapshot_never_reports_done_above_total() {
        let p = TurnProgress::new();
        p.begin_prefill(100, 0);
        // A reader racing a second `begin_prefill` can see this pair.
        p.set_prefill_done_for_test(500);
        assert_eq!(p.snapshot().prefill_done, Some(100));
    }

    #[test]
    fn first_text_chunk_moves_a_silent_core_to_decode() {
        use mlx_core::engine::backend::ChunkSink;
        use mlx_core::engine::types::ChatStreamChunk;
        let chunk = |text: &str, done: bool| ChatStreamChunk {
            text: text.to_string(),
            done,
            finish_reason: None,
            tool_calls: None,
            thinking: None,
            thinking_enabled: None,
            num_tokens: None,
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: None,
            prompt_parts: None,
        };
        let p = Arc::new(TurnProgress::new());
        let (tx, mut rx) = mlx_core::model_thread::stream_channel_with_progress::<ChatStreamChunk>(
            4,
            Arc::clone(&p),
        );
        p.begin_turn();
        ChunkSink::send(&tx, Ok(chunk("", false)));
        assert_eq!(
            p.snapshot().phase,
            "prefill",
            "an empty chunk is not a token"
        );
        ChunkSink::send(&tx, Ok(chunk("hi", false)));
        let s = p.snapshot();
        assert_eq!(s.phase, "decode");
        assert!(s.decode_elapsed_ms.is_some());
        ChunkSink::send(&tx, Ok(chunk("", true)));
        assert_eq!(p.snapshot().phase, "done");
        drop(tx);
        while rx.blocking_recv().is_some() {}
    }

    #[test]
    fn guard_restores_previous_install_on_drop() {
        assert!(!turn_progress_installed());
        let outer = Arc::new(TurnProgress::new());
        {
            let _outer = install_turn_progress(Some(Arc::clone(&outer)));
            assert_eq!(outer.snapshot().phase, "prefill");
            {
                let _none = install_turn_progress(None);
                assert!(!turn_progress_installed());
            }
            assert!(turn_progress_installed());
            with_turn_progress(|p| p.begin_prefill(9, 1));
        }
        assert!(!turn_progress_installed());
        assert_eq!(outer.snapshot().prefill_total, Some(9));
        // Nothing installed: a write is a no-op.
        with_turn_progress(|_| panic!("no progress may be installed"));
    }

    #[test]
    fn drain_shares_slot_clock_sets_exclusive_reason_and_clears_on_advance() {
        let p = TurnProgress::new();
        assert_eq!(p.snapshot().slot_reason, None);

        p.enter(Waiting::Drain);
        sleep_ms(20);
        let draining = p.snapshot();
        assert_eq!(draining.phase, "slot");
        assert_eq!(draining.slot_reason.as_deref(), Some("exclusive"));
        let drain_ms = draining.slot_ms.expect("picked up");
        assert!(drain_ms >= 20.0, "{draining:?}");

        // Transition Drain -> Slot -> Drain ticks `slot_ms` continuously without resetting.
        p.enter(Waiting::Slot);
        sleep_ms(20);
        let regular_slot = p.snapshot();
        assert_eq!(regular_slot.phase, "slot");
        assert_eq!(regular_slot.slot_reason, None);
        assert_eq!(regular_slot.last_slot_reason.as_deref(), Some("exclusive"));
        let mid_ms = regular_slot.slot_ms.expect("picked up");
        assert!(
            mid_ms >= drain_ms + 15.0,
            "Slot must continue the same slot_ms clock: {drain_ms} -> {mid_ms}"
        );

        p.enter(Waiting::Drain);
        sleep_ms(20);
        let draining_again = p.snapshot();
        assert_eq!(draining_again.phase, "slot");
        assert_eq!(draining_again.slot_reason.as_deref(), Some("exclusive"));
        let total_slot_ms = draining_again.slot_ms.expect("picked up");
        assert!(
            total_slot_ms >= mid_ms + 15.0,
            "Drain must continue the same slot_ms clock: {mid_ms} -> {total_slot_ms}"
        );

        // Entering prepare clears slot_reason and freezes slot_ms.
        p.enter(Waiting::Prepare);
        let prep = p.snapshot();
        assert_eq!(prep.phase, "prepare");
        assert_eq!(prep.slot_reason, None);
        assert_eq!(prep.last_slot_reason.as_deref(), Some("exclusive"));
        let frozen_slot_ms = prep.slot_ms.expect("picked up");
        assert!(frozen_slot_ms >= total_slot_ms);

        // Re-entering Drain then advancing directly to prefill clears slot_reason.
        p.enter(Waiting::Drain);
        assert_eq!(p.snapshot().slot_reason.as_deref(), Some("exclusive"));
        p.begin_turn();
        let prefill = p.snapshot();
        assert_eq!(prefill.phase, "prefill");
        assert_eq!(prefill.slot_reason, None);
        assert_eq!(prefill.last_slot_reason.as_deref(), Some("exclusive"));

        // Post-prefill Waiting::Drain is a no-op.
        p.enter(Waiting::Drain);
        assert_eq!(p.snapshot().phase, "prefill");
        assert_eq!(p.snapshot().slot_reason, None);

        p.finish();
        let done = p.snapshot();
        assert_eq!(done.phase, "done");
        assert_eq!(done.slot_reason, None);
        assert_eq!(done.last_slot_reason.as_deref(), Some("exclusive"));

        // Direct Drain -> finish also clears slot_reason.
        let cancelled = TurnProgress::new();
        cancelled.enter(Waiting::Drain);
        assert_eq!(
            cancelled.snapshot().slot_reason.as_deref(),
            Some("exclusive")
        );
        cancelled.finish();
        let done = cancelled.snapshot();
        assert_eq!(done.phase, "done");
        assert_eq!(done.slot_reason, None);
        assert_eq!(done.last_slot_reason.as_deref(), Some("exclusive"));
    }

    #[test]
    fn last_slot_reason_keeps_the_latest_specific_reason_after_slot_exits() {
        let p = TurnProgress::new();
        assert_eq!(p.snapshot().last_slot_reason, None);

        p.enter(Waiting::SlotPrefillOrder);
        let waiting = p.snapshot();
        assert_eq!(waiting.slot_reason.as_deref(), Some("prefill_order"));
        assert_eq!(waiting.last_slot_reason.as_deref(), Some("prefill_order"));

        p.enter(Waiting::SlotLane);
        let latest = p.snapshot();
        assert_eq!(latest.slot_reason.as_deref(), Some("lane"));
        assert_eq!(latest.last_slot_reason.as_deref(), Some("lane"));

        // A later generic slot wait does not erase the last specific reason.
        p.enter(Waiting::Slot);
        let generic = p.snapshot();
        assert_eq!(generic.slot_reason, None);
        assert_eq!(generic.last_slot_reason.as_deref(), Some("lane"));

        p.enter(Waiting::Prepare);
        let prep = p.snapshot();
        assert_eq!(prep.slot_reason, None);
        assert_eq!(prep.last_slot_reason.as_deref(), Some("lane"));

        p.begin_prefill(8, 0);
        assert_eq!(p.snapshot().last_slot_reason.as_deref(), Some("lane"));
        p.finish();
        assert_eq!(p.snapshot().last_slot_reason.as_deref(), Some("lane"));
    }

    #[test]
    fn first_token_ms_runs_from_creation_and_is_retained() {
        let p = TurnProgress::new();
        assert_eq!(p.snapshot().first_token_ms, None);
        sleep_ms(5);
        p.enter(Waiting::SlotMemory);
        sleep_ms(5);
        p.enter(Waiting::Prepare);
        p.begin_prefill(8, 0);
        sleep_ms(5);
        p.first_token();

        let first = p.snapshot();
        assert_eq!(first.phase, "decode");
        let first_ms = first.first_token_ms.expect("first token measured");
        assert!(
            first_ms >= 10.0,
            "first_token_ms must include wait/slot/prepare: {first:?}"
        );
        assert_eq!(first.slot_reason, None);

        p.finish();
        assert_eq!(p.snapshot().first_token_ms, Some(first_ms));
    }

    #[test]
    fn rich_slot_reasons_map_and_share_slot_clock() {
        let p = TurnProgress::new();
        let cases = [
            (Waiting::SlotCoalesce, Some("coalesce")),
            (Waiting::SlotPrefillOrder, Some("prefill_order")),
            (Waiting::SlotMemory, Some("memory")),
            (Waiting::SlotLane, Some("lane")),
            (Waiting::Drain, Some("exclusive")),
            (Waiting::Slot, None),
        ];

        let mut prev_slot_ms = 0.0;
        for (waiting, expected_reason) in cases {
            p.enter(waiting);
            sleep_ms(10);
            let snap = p.snapshot();
            assert_eq!(snap.phase, "slot");
            assert_eq!(snap.slot_reason.as_deref(), expected_reason);
            let slot_ms = snap.slot_ms.expect("picked up");
            assert!(
                slot_ms >= prev_slot_ms,
                "slot_ms must tick monotonically across {waiting:?}: {prev_slot_ms} -> {slot_ms}"
            );
            prev_slot_ms = slot_ms;
        }

        // Entering prepare clears slot_reason and freezes slot_ms.
        p.enter(Waiting::SlotMemory);
        assert_eq!(p.snapshot().slot_reason.as_deref(), Some("memory"));
        p.enter(Waiting::Prepare);
        let prep = p.snapshot();
        assert_eq!(prep.phase, "prepare");
        assert_eq!(prep.slot_reason, None);

        // Moving into prefill and done clears any slot_reason.
        p.enter(Waiting::SlotCoalesce);
        assert_eq!(p.snapshot().slot_reason.as_deref(), Some("coalesce"));
        p.begin_prefill(16, 4);
        assert_eq!(p.snapshot().phase, "prefill");
        assert_eq!(p.snapshot().slot_reason, None);
        p.enter(Waiting::SlotLane);
        assert_eq!(p.snapshot().phase, "prefill");
        assert_eq!(p.snapshot().slot_reason, None);
        p.finish();
        assert_eq!(p.snapshot().phase, "done");
        assert_eq!(p.snapshot().slot_reason, None);
    }

    #[test]
    fn own_prefill_us_accumulates_before_decode_and_freezes_at_first_token() {
        let p = TurnProgress::new();
        assert_eq!(p.snapshot().prefill_own_ms, None);

        p.begin_prefill(128, 0);
        assert_eq!(p.snapshot().prefill_own_ms, None);
        p.add_own_prefill_us(0);
        assert_eq!(p.snapshot().prefill_own_ms, None);

        p.add_own_prefill_us(12_500);
        p.prefill_advanced(64);
        let mid = p.snapshot();
        assert_eq!(mid.prefill_done, Some(64));
        assert_eq!(mid.prefill_own_ms, Some(12.5));

        // Interleaved pause increases wall prefill_elapsed_ms, not prefill_own_ms.
        sleep_ms(25);
        let paused = p.snapshot();
        assert_eq!(paused.prefill_own_ms, Some(12.5));
        assert!(
            paused.prefill_elapsed_ms.is_some_and(|ms| ms >= 25.0),
            "{paused:?}"
        );

        p.add_own_prefill_us(7_500);
        p.first_token();
        let decode = p.snapshot();
        assert_eq!(decode.phase, "decode");
        assert_eq!(decode.prefill_own_ms, Some(20.0));

        // Calls after first_token (e.g. decode-phase preemption replay) are ignored.
        p.add_own_prefill_us(50_000);
        assert_eq!(p.snapshot().prefill_own_ms, Some(20.0));

        p.finish();
        assert_eq!(p.snapshot().prefill_own_ms, Some(20.0));

        // Non-scheduled / whole-turn path without own prefill reports None.
        let whole = TurnProgress::new();
        whole.begin_turn();
        whole.begin_prefill(64, 0);
        whole.first_token();
        whole.finish();
        assert_eq!(whole.snapshot().prefill_own_ms, None);
    }

    #[test]
    fn advance_prefill_and_first_token_with_own_us_publish_coherently_under_concurrency() {
        use std::sync::atomic::{AtomicBool, Ordering};

        // 1. Direct behavior of combined helpers (including clamping & post-decode freeze).
        let p = TurnProgress::new();
        p.begin_prefill(100, 16);
        p.advance_prefill_with_own_us(40, 40_000);
        let s1 = p.snapshot();
        assert_eq!(s1.phase, "prefill");
        assert_eq!(s1.prefill_done, Some(40));
        assert_eq!(s1.prefill_own_ms, Some(40.0));

        p.advance_prefill_with_own_us(80, 40_000);
        let s2 = p.snapshot();
        assert_eq!(s2.prefill_done, Some(80));
        assert_eq!(s2.prefill_own_ms, Some(80.0));

        p.first_token_with_own_us(20_000);
        let dec = p.snapshot();
        assert_eq!(dec.phase, "decode");
        assert_eq!(dec.prefill_done, Some(100));
        assert_eq!(dec.prefill_own_ms, Some(100.0));

        // Subsequent calls after decode are ignored.
        p.advance_prefill_with_own_us(50, 99_000);
        p.first_token_with_own_us(99_000);
        let after = p.snapshot();
        assert_eq!(after.prefill_done, Some(100));
        assert_eq!(after.prefill_own_ms, Some(100.0));

        // 2. Concurrent seqlock stress: a reader thread polls `snapshot()` nonstop while
        //    the writer advances `(prefill_done, own_prefill_us)` in exact 1 ms/token lockstep
        //    and seals with `first_token_with_own_us`. Every observed snapshot MUST satisfy
        //    `prefill_own_ms == prefill_done as f64` (never torn old done + new own_us or
        //    new done + old own_us, including across the `prefill -> decode` transition).
        const ROUNDS: usize = 64;
        const STEPS: u32 = 128;
        const STEP_TOKENS: u32 = 4;
        const TOTAL_TOKENS: u32 = STEPS * STEP_TOKENS;
        const US_PER_TOKEN: u64 = 1_000;

        for round in 0..ROUNDS {
            let progress = Arc::new(TurnProgress::new());
            progress.begin_prefill(TOTAL_TOKENS, 0);
            let done_flag = Arc::new(AtomicBool::new(false));
            let reader_progress = Arc::clone(&progress);
            let reader_done = Arc::clone(&done_flag);

            let reader = std::thread::spawn(move || {
                let mut observed = 0usize;
                let mut saw_decode = false;
                while !reader_done.load(Ordering::Acquire) || !saw_decode {
                    let snap = reader_progress.snapshot();
                    observed += 1;
                    let done_tokens = snap.prefill_done.expect("begin_prefill sets prefill_done");
                    let expected_ms = if done_tokens == 0 {
                        None
                    } else {
                        Some(f64::from(done_tokens))
                    };
                    assert_eq!(
                        snap.prefill_own_ms, expected_ms,
                        "round {round}: torn (prefill_done={done_tokens}, prefill_own_ms={:?}, phase={})",
                        snap.prefill_own_ms, snap.phase
                    );
                    if snap.phase == "decode" {
                        assert_eq!(
                            done_tokens, TOTAL_TOKENS,
                            "round {round}: decode phase must expose full prefill_done"
                        );
                        saw_decode = true;
                        if reader_done.load(Ordering::Acquire) {
                            break;
                        }
                    }
                }
                observed
            });

            for step in 1..STEPS {
                progress.advance_prefill_with_own_us(
                    step * STEP_TOKENS,
                    u64::from(STEP_TOKENS) * US_PER_TOKEN,
                );
                if step % 16 == 0 {
                    std::thread::yield_now();
                }
            }
            progress.first_token_with_own_us(u64::from(STEP_TOKENS) * US_PER_TOKEN);
            done_flag.store(true, Ordering::Release);

            let samples = reader.join().expect("reader thread must not see torn pair");
            assert!(samples > 0);
        }
    }
}
