mod tests {
    use std::collections::HashMap;

    use mlx_core::engine::backend::SpecFrontier;
    use mlx_core::engine::spec_paged::{
        NoDurableSettleInCycle, NoSettleInCycle, SpecPagedCache, SpecTurnEpilogue, VerifyTicket,
        abandoned_spec_turn_epilogues,
    };

    /// Reference conformer: a per-sequence recorded-row cursor (absolute
    /// positions, rollback = cursor subtraction), plus a call log so ordering
    /// tests can assert what reached the cache.
    #[derive(Default)]
    struct MockCursorCache {
        cursors: HashMap<u32, u64>,
        calls: Vec<String>,
        durable_settle: bool,
        /// Rows every `rollback_rows` call fails to retract while still
        /// reporting success — the shape a family's clamping or partially
        /// failing rollback takes.
        rollback_shortfall: usize,
    }

    impl MockCursorCache {
        /// Make `seq_id` known to the cache, as a real family's
        /// `reset_scheduled_request` does, and seed its committed history.
        fn open_seq(&mut self, seq_id: u32, history: u64) -> &mut Self {
            self.cursors.insert(seq_id, history);
            self
        }

        fn cursor(&self, seq_id: u32) -> Option<u64> {
            self.cursors.get(&seq_id).copied()
        }
    }

    impl SpecPagedCache for MockCursorCache {
        fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> Result<bool, String> {
            self.calls.push(format!("reserve({seq_id},{rows})"));
            Ok(true)
        }

        fn record_rows(&mut self, seq_id: u32, tokens: &[u32]) -> Result<(), String> {
            self.calls
                .push(format!("record({seq_id},{})", tokens.len()));
            let cursor = self
                .cursors
                .get_mut(&seq_id)
                .ok_or_else(|| format!("record_rows: sequence {seq_id} is not open"))?;
            *cursor += tokens.len() as u64;
            Ok(())
        }

        fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> Result<(), String> {
            self.calls.push(format!("rollback({seq_id},{rows})"));
            let retracted = rows.saturating_sub(self.rollback_shortfall);
            let cursor = self
                .cursors
                .get_mut(&seq_id)
                .ok_or_else(|| format!("rollback_rows: sequence {seq_id} is not open"))?;
            *cursor = cursor
                .checked_sub(retracted as u64)
                .ok_or_else(|| format!("rollback of {rows} rows underflows the cursor"))?;
            Ok(())
        }

        fn settle_committed(&mut self, seq_id: u32, committed_tokens: u64) -> Result<(), String> {
            self.calls
                .push(format!("settle({seq_id},{committed_tokens})"));
            Ok(())
        }

        fn settle_captures_durable_state(&self) -> bool {
            self.durable_settle
        }

        fn frontier(&self, seq_id: u32) -> Option<SpecFrontier> {
            self.cursors.get(&seq_id).map(|&attn_tokens| SpecFrontier {
                attn_tokens,
                recurrent_tokens: None,
            })
        }
    }

    /// L-EPILOGUE, executable half: a paged speculative turn that exits
    /// without discharging its [`SpecTurnEpilogue`] — the shape a forked
    /// reconcile/finalize/save takes — is COUNTED and trips the debug
    /// assertion. The positive half (a real driver discharging it through
    /// `finish` / `abort`) is asserted on the production driver by
    /// `models::gemma4::dspark_decode`'s paged turn gates, which read this
    /// same counter across a turn.
    ///
    /// Mutation this catches: dropping the `Drop` impl, or discharging the
    /// token anywhere other than `finish`/`abort`.
    #[test]
    fn an_abandoned_turn_epilogue_is_counted() {
        let before = abandoned_spec_turn_epilogues();
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(|| {
            let _epilogue = SpecTurnEpilogue::begin(41);
        });
        std::panic::set_hook(previous_hook);

        assert_eq!(
            abandoned_spec_turn_epilogues(),
            before + 1,
            "a turn epilogue dropped without finish/abort must be counted"
        );
        if cfg!(debug_assertions) {
            assert!(
                outcome.is_err(),
                "a debug build must also trip the abandoned-epilogue assertion"
            );
        }
    }

    #[test]
    fn spec_paged_commit_is_exact_cursor_arithmetic() {
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, 0);

        // Partial accept: 5 verify rows (anchor + 4 drafts), keep 3.
        let ticket = cache.record_verify(7, &[10, 11, 12, 13, 14]).unwrap();
        assert_eq!(cache.cursor(7), Some(5));
        assert_eq!((ticket.pre_attn_tokens(), ticket.rows()), (0, 5));
        cache.commit_cycle(7, ticket, 3).unwrap();
        assert_eq!(cache.cursor(7), Some(3), "commit(keep=3 of 5) rolls back 2");

        // Full accept: keep == rows rolls back exactly zero rows.
        let ticket = cache.record_verify(7, &[20, 21]).unwrap();
        cache.commit_cycle(7, ticket, 2).unwrap();
        assert_eq!(cache.cursor(7), Some(5), "commit(keep=2 of 2) rolls back 0");

        // Reject-all: keep == 0 retracts the whole verify write.
        let ticket = cache.record_verify(7, &[30]).unwrap();
        cache.commit_cycle(7, ticket, 0).unwrap();
        assert_eq!(cache.cursor(7), Some(5), "commit(keep=0 of 1) rolls back 1");

        // A full accept never touches the rollback primitive.
        assert_eq!(
            cache.calls,
            [
                "record(7,5)",
                "rollback(7,2)",
                "record(7,2)",
                "record(7,1)",
                "rollback(7,1)",
            ]
        );
    }

    /// The cycle is a transaction for ONE sequence: a ticket minted on
    /// sequence A may not close a cycle on sequence B. Both commit shapes
    /// are covered — the partial accept AND the full accept, whose rollback
    /// is zero and which therefore has no other reason to touch the cache.
    ///
    /// Mutation this catches: validating the ticket's sequence AFTER the
    /// zero-rollback early return (the pre-transaction shape, where a
    /// full-accept commit returned `Ok` before looking at the sequence id).
    #[test]
    fn commit_cycle_rejects_a_ticket_minted_for_another_sequence() {
        let mut cache = MockCursorCache::default();
        cache.open_seq(3, 4).open_seq(9, 4);

        // Full accept (rollback == 0) with a foreign ticket.
        let ticket_three = cache.record_verify(3, &[1, 2]).unwrap();
        let err = cache
            .commit_cycle(9, ticket_three, 2)
            .expect_err("sequence 9 may not be committed with sequence 3's ticket");
        assert!(
            err.contains("sequence 3's verify ticket"),
            "unexpected error text: {err}"
        );
        assert_eq!(cache.cursor(3), Some(6), "the refused commit moved 3");
        assert_eq!(cache.cursor(9), Some(4), "the refused commit moved 9");

        // Partial accept (rollback > 0) with a foreign ticket.
        let ticket_nine = cache.record_verify(9, &[5, 6, 7]).unwrap();
        cache
            .commit_cycle(3, ticket_nine, 1)
            .expect_err("sequence 3 may not be committed with sequence 9's ticket");
        assert_eq!(cache.cursor(3), Some(6));
        assert_eq!(cache.cursor(9), Some(7));
        assert!(
            !cache.calls.iter().any(|call| call.starts_with("rollback")),
            "a refused commit must reach no primitive: {:?}",
            cache.calls
        );
    }

    /// `keep` past the cycle's row count is a caller bug the facade REPORTS
    /// — the pre-transaction shape asserted, i.e. panicked, inside the
    /// commit arithmetic. Nothing may be mutated on the way out.
    ///
    /// Mutation this catches: restoring the `assert!(keep <= total)` /
    /// panicking form.
    #[test]
    fn commit_cycle_rejects_keep_past_the_cycle_rows_without_mutating() {
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, 12);

        let ticket = cache.record_verify(7, &[1, 2, 3]).unwrap();
        let err = cache
            .commit_cycle(7, ticket, 4)
            .expect_err("keep may never exceed the rows the cycle wrote");
        assert!(
            err.contains("kept 4 of only 3 verify rows"),
            "unexpected error text: {err}"
        );
        assert_eq!(
            cache.cursor(7),
            Some(15),
            "a refused commit must leave the cursor exactly where the write left it"
        );
        assert!(
            !cache.calls.iter().any(|call| call.starts_with("rollback")),
            "a refused commit must reach no primitive: {:?}",
            cache.calls
        );
    }

    /// The commit's rollback comes from the TICKET, never from the cursor —
    /// the cursor also counts pre-cycle history, so deriving from it turns a
    /// partial accept into a truncation of committed rows. And a ticket that
    /// does not describe the open cycle (oversized, or left over from an
    /// earlier one) is refused BEFORE any rollback, so it cannot reach that
    /// history either.
    ///
    /// Mutations this catches: (a) deriving the rollback from the current
    /// cursor instead of `ticket.rows() - keep`; (b) dropping the
    /// ticket-describes-this-cycle check, which lets an oversized ticket
    /// roll back past the rows the cycle actually wrote.
    #[test]
    fn commit_cycle_cannot_truncate_pre_cycle_history() {
        const HISTORY: u64 = 10;
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, HISTORY);

        // A healthy partial accept over non-empty history.
        let ticket = cache.record_verify(7, &[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(cache.cursor(7), Some(HISTORY + 5));
        cache
            .commit_cycle(7, ticket, 3)
            .expect("keep 3 of the cycle's 5 rows");
        assert_eq!(
            cache.cursor(7),
            Some(HISTORY + 3),
            "the commit must land on the pre-cycle frontier plus the kept rows, \
             not on cursor - keep"
        );

        // An oversized ticket over a shorter cycle: refused before it can
        // roll back past what the cycle wrote.
        let honest = cache
            .open_core_write_cycle(7, 2)
            .expect("open a cycle around a write the facade does not perform");
        cache.record_rows(7, &[6, 7]).expect("out-of-band write");
        let cursor_before = cache.cursor(7);
        let oversized = VerifyTicket::open_for_test(7, HISTORY + 3, 9);
        let err = cache
            .commit_cycle(7, oversized, 0)
            .expect_err("a ticket that does not describe the open cycle must be refused");
        assert!(
            err.contains("stale or oversized ticket"),
            "unexpected error text: {err}"
        );
        assert_eq!(
            cache.cursor(7),
            cursor_before,
            "the refused commit must roll back nothing at all"
        );

        // The honest ticket for that same out-of-band write commits.
        cache.commit_cycle(7, honest, 1).expect("keep 1 of 2");
        assert_eq!(cache.cursor(7), Some(HISTORY + 4));
    }

    /// A cycle the facade does not write opens through
    /// [`SpecPagedCache::open_core_write_cycle`], and the basis in its
    /// ticket comes off the CACHE — never off what the driver remembers.
    /// Over a sequence that already committed one cycle this turn, those two
    /// differ, and only the cache's answer lands the commit on the row the
    /// cycle actually started from.
    ///
    /// Mutation this catches: `open_core_write_cycle` minting with anything
    /// but the live frontier (a basis carried in from the turn's start, say)
    /// — it fails both the basis assert and the commit itself.
    #[test]
    fn an_out_of_band_cycle_takes_its_basis_from_the_cache() {
        const TURN_START: u64 = 100;
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, TURN_START);

        // Cycle 1 moves the committed frontier off the turn's start.
        let ticket = cache.record_verify(7, &[1, 2, 3, 4, 5]).unwrap();
        cache.commit_cycle(7, ticket, 3).expect("keep 3 of 5");
        assert_eq!(cache.cursor(7), Some(103));

        // Cycle 2's rows are written by the family's own verify core.
        let ticket = cache.open_core_write_cycle(7, 5).expect("open cycle 2");
        assert_eq!(
            ticket.pre_attn_tokens(),
            103,
            "the opener must read the live frontier, not the turn's start"
        );
        cache
            .record_rows(7, &[6, 7, 8, 9, 10])
            .expect("the core write");
        cache.commit_cycle(7, ticket, 1).expect("keep the anchor");
        assert_eq!(
            cache.cursor(7),
            Some(104),
            "the commit must land on cycle 2's own frontier plus the kept row"
        );
    }

    /// Why the mint is module-private. A ticket whose basis did NOT come off
    /// the cache is indistinguishable from an honest one as soon as the row
    /// width absorbs the same drift: the commit can only compare their SUM
    /// against the live cursor. Forged here from inside the module — `mod
    /// tests` is a child and can still reach the mint — the commit accepts
    /// it and the rollback reaches three rows INTO committed history.
    ///
    /// This is not a check the commit can add; it is the reason
    /// `VerifyTicket::open` is not `pub(crate)`, so no driver can express
    /// the shape at all. Should the ticket ever carry a basis the cache can
    /// authenticate, this test must fail and be deleted.
    #[test]
    fn a_forged_basis_is_why_the_mint_is_module_private() {
        const TURN_START: u64 = 100;
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, TURN_START);

        let ticket = cache.record_verify(7, &[1, 2, 3, 4, 5]).unwrap();
        cache.commit_cycle(7, ticket, 3).expect("keep 3 of 5");
        cache
            .record_rows(7, &[6, 7, 8, 9, 10])
            .expect("the core write");
        assert_eq!(cache.cursor(7), Some(108));

        // Basis stale by 3 (the turn's start), width wide by 3 (cursor minus
        // that basis): the sum still lands on the live cursor.
        let forged = VerifyTicket::open_for_test(7, TURN_START, 8);
        cache
            .commit_cycle(7, forged, 1)
            .expect("the sum check cannot tell a co-drifted basis apart");
        assert_eq!(
            cache.cursor(7),
            Some(101),
            "the forged basis ate the 3 rows cycle 1 committed — an honest cycle-2 \
             ticket lands on 104"
        );
    }

    /// The landing post-condition. The commit must end on the pre-cycle
    /// frontier plus the kept rows whatever the family's `rollback_rows`
    /// actually did; a family that clamps its retraction and reports success
    /// leaves the cursor ahead of the committed frontier, and this is the
    /// only check that sees it.
    ///
    /// Mutation this catches: deleting the landing post-condition — every
    /// other gate stays green without it, because every other mock retracts
    /// exactly the count it was asked for.
    #[test]
    fn commit_cycle_reports_a_rollback_that_lands_short() {
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, 20);
        cache.rollback_shortfall = 1;

        let ticket = cache.record_verify(7, &[1, 2, 3, 4, 5]).unwrap();
        let err = cache
            .commit_cycle(7, ticket, 1)
            .expect_err("a rollback that retracts 3 of the 4 rejected rows must be reported");
        assert!(
            err.contains(
                "landed on 22 attention tokens, not the pre-cycle frontier 20 plus the 1 \
                 kept rows (21)"
            ),
            "unexpected error text: {err}"
        );
        assert_eq!(
            cache.cursor(7),
            Some(22),
            "the short landing stays visible to the caller"
        );
    }

    /// A cycle abandoned between its open and its commit — the shape an
    /// early `?` in a driver takes. `#[must_use]` cannot see it, because the
    /// ticket was bound to a variable; the Drop guard is the only diagnostic.
    ///
    /// Mutation this catches: removing the `Drop` impl, or making it return
    /// unconditionally. (The opposite mutation — `commit_cycle` failing to
    /// mark the ticket closed — trips every other gate in this module, since
    /// each of them commits a ticket.)
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "was dropped without commit_cycle")]
    fn an_abandoned_cycle_trips_the_drop_guard() {
        let mut cache = MockCursorCache::default();
        cache.open_seq(7, 12);
        let _open_cycle = cache.record_verify(7, &[1, 2, 3]).unwrap();
    }

    /// A refused commit consumes the handle and leaves the cycle OPEN: the
    /// verify rows stay recorded past the committed frontier with nothing
    /// left to retract them. A call-order wrapper must keep refusing that
    /// sequence's settles — fail-closed, not a bug — until a later cycle on
    /// the same sequence commits cleanly and clears the bookkeeping.
    ///
    /// Mutation this catches: a wrapper clearing its open-cycle bookkeeping
    /// on a REFUSED commit, which would admit a settle over rows the cache
    /// still holds past the committed frontier.
    #[test]
    fn a_refused_commit_leaves_the_cycle_open() {
        let mut inner = MockCursorCache::default();
        inner.open_seq(3, 0);
        let mut cache = NoSettleInCycle::new(inner);

        // Refused for the cycle's OWN sequence — the shape that tells a
        // remove-on-`Ok` wrapper apart from a remove-on-every-path one.
        let ticket = cache.record_verify(3, &[1, 2]).unwrap();
        cache
            .commit_cycle(3, ticket, 5)
            .expect_err("keep may never exceed the rows the cycle wrote");
        let err = cache
            .settle_committed(3, 0)
            .expect_err("the refused commit left sequence 3's cycle open");
        assert!(err.contains("L-SETTLE"), "unexpected error text: {err}");
        assert_eq!(
            cache.inner().cursor(3),
            Some(2),
            "the abandoned cycle's rows are still recorded"
        );

        // A later clean cycle on the same sequence clears the bookkeeping.
        let ticket = cache.record_verify(3, &[3]).unwrap();
        cache.commit_cycle(3, ticket, 1).expect("a clean commit");
        cache
            .settle_committed(3, 0)
            .expect("the wrapper's bookkeeping heals on the next clean commit");
    }

    #[test]
    fn spec_paged_settle_never_runs_inside_a_cycle() {
        let mut inner = MockCursorCache::default();
        inner.open_seq(3, 0).open_seq(9, 0);
        let mut cache = NoSettleInCycle::new(inner);

        cache.reserve_lookahead(3, 2).unwrap();
        let ticket = cache.record_verify(3, &[1, 2]).unwrap();

        // Settle between the write and the commit must trip, and the
        // wrapped cache must never see the illegal call.
        let err = cache.settle_committed(3, 0).unwrap_err();
        assert!(err.contains("L-SETTLE"), "unexpected error text: {err}");
        assert!(
            !cache.inner().calls.iter().any(|c| c.starts_with("settle")),
            "an in-cycle settle reached the cache: {:?}",
            cache.inner().calls
        );

        // The lawful order flows through untouched.
        cache.commit_cycle(3, ticket, 1).unwrap();
        cache.settle_committed(3, 1).unwrap();
        assert_eq!(
            cache.inner().calls,
            [
                "reserve(3,2)",
                "record(3,2)",
                "rollback(3,1)",
                "settle(3,1)"
            ]
        );

        // The check is per sequence: another sequence's open cycle neither
        // blocks this one nor is unblocked by it.
        let nine = cache.record_verify(9, &[5]).unwrap();
        cache.settle_committed(3, 1).unwrap();
        cache.settle_committed(9, 0).unwrap_err();
        cache.commit_cycle(9, nine, 1).unwrap();
    }

    /// The permissive checker is the one a real driver fits in: a
    /// committed-basis settle inside an open cycle is LAWFUL (the
    /// coordinator-scope settle a per-chunk layer loop runs) and must pass
    /// through, while the two irreversible shapes must not — a cache whose
    /// settle captures durable state, and a settle at the write cursor.
    ///
    /// Mutations this catches: (a) letting a durable-capture cache settle
    /// in-cycle; (b) letting a cursor-basis settle through; (c) refusing the
    /// committed-basis settle (the strict shape, which no per-chunk driver
    /// could be wrapped in).
    #[test]
    fn permissive_checker_admits_the_committed_basis_prune_only() {
        let mut inner = MockCursorCache::default();
        inner.open_seq(7, 36);
        let mut cache = NoDurableSettleInCycle::new(inner);

        assert!(cache.reserve_lookahead(7, 5).unwrap());
        let ticket = cache.record_verify(7, &[100, 101, 102, 103, 104]).unwrap();
        assert_eq!(cache.frontier(7).unwrap().attn_tokens, 41);

        // Committed basis (at or below the frontier the cycle opened at):
        // lawful, and it must actually reach the cache.
        cache
            .settle_committed(7, 36)
            .expect("a committed-basis settle is lawful inside a cycle");
        cache
            .settle_committed(7, 30)
            .expect("a basis below the committed frontier is lawful too");
        assert_eq!(
            cache
                .inner()
                .calls
                .iter()
                .filter(|call| call.starts_with("settle"))
                .count(),
            2,
            "the lawful settles must reach the cache: {:?}",
            cache.inner().calls
        );

        // Write cursor basis: refused, and it must not reach the cache.
        let err = cache
            .settle_committed(7, 41)
            .expect_err("a cursor-basis settle inside a cycle must trip");
        assert!(err.contains("L-SETTLE"), "unexpected error text: {err}");
        assert!(
            !cache.inner().calls.iter().any(|c| c == "settle(7,41)"),
            "a cursor-basis settle reached the cache: {:?}",
            cache.inner().calls
        );

        cache.commit_cycle(7, ticket, 1).expect("keep the anchor");
        // Post-commit the basis is whatever the commit landed on.
        cache.settle_committed(7, 37).expect("post-commit settle");

        // Same call order against a cache whose settle captures durable
        // state: the committed basis is no longer enough.
        let mut durable = MockCursorCache::default();
        durable.open_seq(7, 36);
        durable.durable_settle = true;
        let mut cache = NoDurableSettleInCycle::new(durable);
        let ticket = cache.record_verify(7, &[100, 101, 102, 103, 104]).unwrap();
        let err = cache
            .settle_committed(7, 36)
            .expect_err("a durable-capture settle may not run inside a cycle at any basis");
        assert!(
            err.contains("captures durable state"),
            "unexpected error text: {err}"
        );
        assert!(
            !cache.inner().calls.iter().any(|c| c.starts_with("settle")),
            "a durable in-cycle settle reached the cache: {:?}",
            cache.inner().calls
        );
        cache.commit_cycle(7, ticket, 1).expect("keep the anchor");
        cache
            .settle_committed(7, 37)
            .expect("post-commit the durable capture is lawful");
    }
}
