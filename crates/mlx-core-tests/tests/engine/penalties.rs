mod tests {
    use std::sync::Arc;

    use mlx_core::array::{DType, MxArray};
    use mlx_core::engine::backend::{ThinkEndResolution, ThinkingSetup};
    use mlx_core::engine::penalties::{
        CYCLE_CUT_GRACE, ReasoningClose, ReasoningTracker, mask_suppressed_token,
    };

    const THINK_END_ID: u32 = 151668; // example </think> token ID

    #[test]
    fn test_tracker_starts_in_thinking() {
        let mut tracker = ReasoningTracker::new(true, None, &[THINK_END_ID]);
        assert!(tracker.observe_token(100)); // reasoning
        assert!(tracker.observe_token(200)); // reasoning
        assert!(!tracker.take_forced_token().is_some());
    }

    #[test]
    fn test_tracker_transitions_on_think_end() {
        let mut tracker = ReasoningTracker::new(true, None, &[THINK_END_ID]);
        assert!(tracker.observe_token(100)); // reasoning
        assert!(tracker.observe_token(THINK_END_ID)); // </think> is still reasoning
        assert!(!tracker.observe_token(300)); // now content
        assert!(!tracker.observe_token(400)); // still content
    }

    #[test]
    fn test_stream_reasoning_gate_predicate() {
        // Drives the boundary semantics the streaming send-gate relies on:
        // `observe_token` returns true for reasoning tokens INCLUDING the
        // `</think>` closer, and false for the first content token after.
        // The send-gate is `include_reasoning || !is_reasoning`.
        //
        // Token ids are chosen distinct from THINK_END_ID for the
        // reasoning/content tokens.
        let seq = [101u32, 102, THINK_END_ID, 301, 302];

        // include_reasoning == false: suppress the 3 reasoning tokens
        // (including the </think> closer), emit the 2 content tokens.
        {
            let mut tracker = ReasoningTracker::new(true, None, &[THINK_END_ID]);
            let include_reasoning = false;
            let gate: Vec<bool> = seq
                .iter()
                .map(|&tok| {
                    let is_reasoning = tracker.observe_token(tok);
                    include_reasoning || !is_reasoning
                })
                .collect();
            assert_eq!(gate, vec![false, false, false, true, true]);
        }

        // include_reasoning == true: emit everything.
        {
            let mut tracker = ReasoningTracker::new(true, None, &[THINK_END_ID]);
            let include_reasoning = true;
            let gate: Vec<bool> = seq
                .iter()
                .map(|&tok| {
                    let is_reasoning = tracker.observe_token(tok);
                    include_reasoning || !is_reasoning
                })
                .collect();
            assert_eq!(gate, vec![true, true, true, true, true]);
        }
    }

    #[test]
    fn test_tracker_starts_in_content() {
        let mut tracker = ReasoningTracker::new(false, None, &[THINK_END_ID]);
        assert!(!tracker.observe_token(100));
        assert!(!tracker.observe_token(200));
        assert!(!tracker.take_forced_token().is_some());
    }

    #[test]
    fn test_tracker_budget_enforcement() {
        // Budget=3: allows exactly 3 thinking tokens, then forces on the 3rd.
        let mut tracker = ReasoningTracker::new(true, Some(3), &[THINK_END_ID]);
        assert!(tracker.observe_token(100)); // count→1
        assert!(!tracker.take_forced_token().is_some());
        assert!(tracker.observe_token(200)); // count→2
        assert!(!tracker.take_forced_token().is_some());
        assert!(tracker.observe_token(300)); // count→3, 3>=3 → force!
        assert_eq!(tracker.take_forced_token(), Some(THINK_END_ID));
    }

    #[test]
    fn test_tracker_budget_zero() {
        // Budget=0: force is set in new() — triggers BEFORE any thinking token.
        let mut tracker = ReasoningTracker::new(true, Some(0), &[THINK_END_ID]);
        assert!(tracker.take_forced_token().is_some()); // immediate, no observe needed
    }

    #[test]
    fn test_tracker_budget_zero_vs_one() {
        // Budget=0: force immediately (0 thinking tokens allowed).
        let mut t0 = ReasoningTracker::new(true, Some(0), &[THINK_END_ID]);
        assert!(t0.take_forced_token().is_some()); // before any observe

        // Budget=1: allows exactly 1 thinking token before forcing.
        let mut t1 = ReasoningTracker::new(true, Some(1), &[THINK_END_ID]);
        assert!(!t1.take_forced_token().is_some()); // not yet
        assert!(t1.observe_token(100)); // count→1, 1>=1 → force!
        assert!(t1.take_forced_token().is_some()); // triggers after 1st token
    }

    #[test]
    fn test_tracker_budget_clears_on_think_end() {
        let mut tracker = ReasoningTracker::new(true, Some(2), &[THINK_END_ID]);
        assert!(tracker.observe_token(100)); // count→1
        assert!(!tracker.take_forced_token().is_some());
        assert!(tracker.observe_token(200)); // count→2, 2>=2 → force!
        assert!(tracker.take_forced_token().is_some());
        // When the forced think_end token is generated:
        assert!(tracker.observe_token(THINK_END_ID)); // transitions to content
        assert!(!tracker.take_forced_token().is_some()); // force cleared
        assert!(!tracker.observe_token(300)); // now content
    }

    #[test]
    fn test_tracker_no_double_force_with_pipeline_lag() {
        // A forced token is in flight from take until observed: a second take
        // before the observe hands nothing.
        let mut tracker = ReasoningTracker::new(true, Some(3), &[THINK_END_ID]);
        tracker.observe_token(100);
        tracker.observe_token(200);
        tracker.observe_token(300); // count 3 = budget: the cut starts
        assert_eq!(tracker.take_forced_token(), Some(THINK_END_ID));
        assert_eq!(tracker.take_forced_token(), None);
        assert!(tracker.observe_token(THINK_END_ID)); // closes
        assert_eq!(tracker.take_forced_token(), None);
        assert!(!tracker.observe_token(500)); // content
    }

    #[test]
    fn test_tracker_no_budget() {
        let mut tracker = ReasoningTracker::new(true, None, &[THINK_END_ID]);
        for i in 0..1000 {
            assert!(tracker.observe_token(i));
            assert!(!tracker.take_forced_token().is_some());
        }
    }

    #[test]
    fn test_tracker_no_think_end_id() {
        let mut tracker = ReasoningTracker::new(true, Some(5), &[]);
        // Without a close token nothing is ever forced
        for i in 0..100 {
            tracker.observe_token(i);
            assert!(!tracker.take_forced_token().is_some());
        }
    }

    #[test]
    fn test_tracker_no_think_end_id_labels_as_reasoning() {
        // When thinking is enabled but think_end_id is missing (tokenizer
        // renders </think> as multiple tokens), observe_token should still
        // return true (reasoning) for every token — consistent with the
        // text-level finalization that will find reasoning via parsing.
        let mut tracker = ReasoningTracker::new(true, None, &[]);
        assert!(tracker.observe_token(100)); // reasoning
        assert!(tracker.observe_token(200)); // reasoning
        assert!(tracker.observe_token(300)); // reasoning
        // Never transitions — no think_end_id to match
        assert!(!tracker.take_forced_token().is_some()); // budget disabled
    }

    #[test]
    fn test_peek_forced_token_is_non_consuming() {
        let mut tracker = ReasoningTracker::new(true, Some(2), &[THINK_END_ID]);
        assert!(tracker.observe_token(100));
        assert_eq!(tracker.peek_forced_token(), None);
        assert!(!tracker.ending());
        assert!(tracker.observe_token(200)); // the cut starts
        for _ in 0..3 {
            assert_eq!(tracker.peek_forced_token(), Some(THINK_END_ID));
            assert!(tracker.ending());
        }
        assert_eq!(tracker.take_forced_token(), Some(THINK_END_ID));
        assert_eq!(tracker.peek_forced_token(), None); // in flight
        assert!(tracker.ending()); // until the close is observed
    }

    #[test]
    fn tracker_without_a_close_never_cuts() {
        let mut tracker = ReasoningTracker::new(true, Some(1), &[]);
        for i in 0..4 {
            tracker.observe_token(i);
            assert!(!tracker.ending());
            assert_eq!(tracker.unforced_token_budget(), None);
            assert_eq!(tracker.take_forced_token(), None);
        }
        let zero = ReasoningTracker::new(true, Some(0), &[]);
        assert!(!zero.ending());
    }

    #[test]
    fn tracker_ends_thinking_with_the_whole_close() {
        // Budget 2, end "\n</think>" = [8, 9].
        let mut tracker = ReasoningTracker::new(true, Some(2), &[8, 9]);
        assert_eq!(tracker.unforced_token_budget(), Some(2));
        assert!(tracker.observe_token(100));
        assert_eq!(tracker.unforced_token_budget(), Some(1));
        assert!(tracker.observe_token(101)); // the cut starts
        assert!(tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(0));
        assert_eq!(tracker.take_forced_token(), Some(8));
        // 8 is in flight: a loop that takes again before observing gets nothing.
        assert_eq!(tracker.take_forced_token(), None);
        assert!(tracker.observe_token(8));
        // Between the end's tokens nothing may be drafted.
        assert!(tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(0));
        assert_eq!(tracker.take_forced_token(), Some(9));
        assert!(tracker.observe_token(9)); // the close is reasoning
        assert!(!tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), None);
        assert_eq!(tracker.take_forced_token(), None);
        assert!(!tracker.observe_token(5));
        // Splash count_reasoning_tokens: budget + len(end) - 1.
        assert_eq!(tracker.outcome().tokens, 3);

        // Budget 0: the first token is the end's first.
        let mut zero = ReasoningTracker::new(true, Some(0), &[8, 9]);
        assert_eq!(zero.take_forced_token(), Some(8));
        assert_eq!(zero.take_forced_token(), None);
        zero.observe_token(8);
        assert_eq!(zero.take_forced_token(), Some(9));
        zero.observe_token(9);
        assert_eq!(zero.outcome().tokens, 1);
    }

    #[test]
    #[should_panic(expected = "thinking went past its budget")]
    fn a_token_past_the_budget_is_a_defect() {
        let mut tracker = ReasoningTracker::new(true, Some(1), &[8, 9]);
        tracker.observe_token(100); // the cut starts
        tracker.observe_token(101); // not the end: Splash commitSelected throws
    }

    /// 100 distinct tokens, then one 300-token block over and over.
    fn looping_thought() -> impl Iterator<Item = u32> {
        (1000..1100).chain((0..).flat_map(|_| 2000..2300))
    }

    /// A lane: the forced token when one is due, else the next thought token,
    /// until the close or `limit` tokens.
    fn run_lane(
        tracker: &mut ReasoningTracker,
        mut thought: impl Iterator<Item = u32>,
        limit: usize,
    ) -> Vec<u32> {
        let mut emitted = Vec::new();
        while emitted.len() < limit {
            let token = match tracker.take_forced_token() {
                Some(token) => token,
                None => thought.next().unwrap(),
            };
            let reasoning = tracker.observe_token(token);
            emitted.push(token);
            if reasoning
                && !tracker
                    .outcome()
                    .close
                    .is_none_or(|c| c == ReasoningClose::Open)
            {
                break;
            }
        }
        emitted
    }

    #[test]
    fn a_cycle_closes_the_thought_64_tokens_after_two_periods() {
        let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let mut thought = looping_thought();
        for _ in 0..699 {
            tracker.observe_token(thought.next().unwrap());
        }
        assert_eq!(tracker.unforced_token_budget(), None);
        tracker.observe_token(thought.next().unwrap()); // count 700: two periods
        assert_eq!(tracker.unforced_token_budget(), Some(64));

        let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let emitted = run_lane(&mut tracker, looping_thought(), 2000);
        assert_eq!(emitted.len(), 766);
        assert!(
            emitted[..764]
                .iter()
                .copied()
                .eq(looping_thought().take(764))
        );
        assert_eq!(&emitted[764..], &[8, 9]);
        let outcome = tracker.outcome();
        assert_eq!(outcome.close, Some(ReasoningClose::Cycle));
        assert_eq!(outcome.cycle_period, Some(300));
        assert_eq!(outcome.cut_at, Some(764));
        assert_eq!(outcome.tokens, 764 + 2 - 1);
    }

    #[test]
    fn two_periods_are_enough() {
        let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let emitted = run_lane(&mut tracker, looping_thought(), 2000);
        assert_eq!(tracker.outcome().cut_at, Some(764), "not 1,064");
        assert_eq!(emitted.len(), 766);
    }

    #[test]
    fn short_or_broken_repeats_are_not_cycles() {
        let pattern = |len: usize| (0..len).map(|i| 500 + (i % 2) as u32);
        let cases: [(&str, Vec<u32>); 4] = [
            (
                "66-token block x 2.45, then new text",
                (0..162)
                    .map(|i| 3000 + (i % 66) as u32)
                    .chain(4000..4400)
                    .collect(),
            ),
            ("400 distinct tokens", (5000..5400).collect()),
            (
                "a block, 50 other tokens, the block again",
                (6000..6300).chain(7000..7050).chain(6000..6300).collect(),
            ),
            ("a 2-token pattern for 400 tokens", pattern(400).collect()),
        ];
        for (name, thought) in cases {
            let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
            for token in thought {
                tracker.observe_token(token);
            }
            assert_eq!(tracker.unforced_token_budget(), None, "{name}");
            assert_eq!(tracker.outcome().cycle_period, None, "{name}");
        }
        let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
        for token in pattern(512) {
            tracker.observe_token(token);
        }
        assert_eq!(tracker.outcome().cycle_period, Some(2));
        assert_eq!(tracker.unforced_token_budget(), Some(64));
    }

    #[test]
    fn a_block_in_flight_at_the_hit_stays_inside_the_grace() {
        let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let mut thought = (0..).map(|i| 500 + (i % 2) as u32);
        for _ in 0..512 {
            tracker.observe_token(thought.next().unwrap());
        }
        for _ in 0..16 {
            tracker.observe_token(thought.next().unwrap());
        }
        assert_eq!(tracker.unforced_token_budget(), Some(48));
        assert!(!tracker.ending());
    }

    #[test]
    fn the_close_names_its_cause() {
        let cut = |budget: Option<i32>| {
            let mut tracker = ReasoningTracker::guarded(true, budget, &[8, 9], true);
            run_lane(&mut tracker, looping_thought(), 2000);
            tracker.outcome()
        };
        let early = cut(Some(500));
        assert_eq!(early.close, Some(ReasoningClose::Budget));
        assert_eq!((early.cut_at, early.cycle_period), (Some(500), None));
        let late = cut(Some(5000));
        assert_eq!(late.close, Some(ReasoningClose::Cycle));
        assert_eq!((late.cut_at, late.cycle_period), (Some(764), Some(300)));
        let near = cut(Some(740));
        assert_eq!(near.close, Some(ReasoningClose::Budget));
        assert_eq!((near.cut_at, near.cycle_period), (Some(740), Some(300)));

        let mut model = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let emitted = run_lane(&mut model, looping_thought().take(720).chain([9]), 2000);
        assert_eq!(emitted.len(), 721);
        let model = model.outcome();
        assert_eq!(model.close, Some(ReasoningClose::Model));
        assert_eq!((model.cut_at, model.cycle_period), (None, Some(300)));

        let mut open = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let emitted = run_lane(&mut open, looping_thought(), 765);
        assert_eq!(emitted[764], 8);
        let open = open.outcome();
        assert_eq!(open.close, Some(ReasoningClose::Open));
        assert_eq!((open.cut_at, open.cycle_period), (Some(764), Some(300)));
    }

    #[test]
    fn a_cycle_hit_cuts_as_a_budget_of_that_size() {
        let mut probe = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let mut thought = looping_thought();
        let mut hit = 0;
        while probe.unforced_token_budget().is_none() {
            probe.observe_token(thought.next().unwrap());
            hit += 1;
        }
        assert_eq!(hit, 700);

        let mut guarded = ReasoningTracker::guarded(true, None, &[8, 9], true);
        let mut budgeted =
            ReasoningTracker::guarded(true, Some(hit + CYCLE_CUT_GRACE), &[8, 9], false);
        let mut thought = looping_thought();
        let mut emitted = 0;
        while guarded.in_thinking || budgeted.in_thinking {
            assert!(emitted < 2000, "the cut never closed the thought");
            let forced = guarded.take_forced_token();
            assert_eq!(forced, budgeted.take_forced_token(), "token {emitted}");
            let token = forced.unwrap_or_else(|| thought.next().unwrap());
            assert_eq!(guarded.observe_token(token), budgeted.observe_token(token));
            emitted += 1;
            if emitted >= hit {
                assert_eq!(
                    guarded.unforced_token_budget(),
                    budgeted.unforced_token_budget(),
                    "token {emitted}"
                );
                assert_eq!(guarded.ending(), budgeted.ending(), "token {emitted}");
                assert_eq!(
                    guarded.peek_forced_token(),
                    budgeted.peek_forced_token(),
                    "token {emitted}"
                );
                assert_eq!(
                    guarded.thinking_cut(),
                    budgeted.thinking_cut(),
                    "token {emitted}"
                );
            }
        }
        assert_eq!(emitted, 766);
        let (guarded, budgeted) = (guarded.outcome(), budgeted.outcome());
        assert_eq!(guarded.close, Some(ReasoningClose::Cycle));
        assert_eq!(budgeted.close, Some(ReasoningClose::Budget));
        assert_eq!(guarded.cut_at, budgeted.cut_at);
        assert_eq!(guarded.tokens, budgeted.tokens);
    }

    #[test]
    fn the_cut_follows_the_budget() {
        let mut tracker = ReasoningTracker::new(true, Some(5), &[8, 9]);
        for token in [100, 101, 102] {
            tracker.observe_token(token);
        }
        let cut = tracker.thinking_cut().expect("a budget cuts");
        assert_eq!((cut.row, cut.from, cut.left()), (2, 0, 2));
        tracker.observe_token(103);
        tracker.observe_token(104); // the cut starts
        let cut = tracker.thinking_cut().expect("the cut");
        assert_eq!((cut.row, cut.from, cut.left()), (0, 0, 2));
        tracker.observe_token(8);
        let cut = tracker.thinking_cut().expect("the close is left");
        assert_eq!((cut.row, cut.from, cut.left()), (0, 1, 1));
        assert_eq!(cut.proposals(3), &[9]);
        tracker.observe_token(9);
        assert_eq!(tracker.thinking_cut(), None);

        let mut taken = ReasoningTracker::new(true, Some(0), &[8, 9]);
        assert_eq!(taken.take_forced_token(), Some(8));
        assert_eq!(
            taken.thinking_cut().map(|cut| cut.from),
            Some(1),
            "an end token in flight is not handed out twice"
        );
        taken.observe_token(8);
        assert_eq!(taken.thinking_cut().map(|cut| cut.from), Some(1));

        assert_eq!(
            ReasoningTracker::new(true, None, &[8, 9]).thinking_cut(),
            None
        );
        assert_eq!(
            ReasoningTracker::new(true, Some(2), &[]).thinking_cut(),
            None
        );
        assert_eq!(
            ReasoningTracker::new(false, Some(2), &[8, 9]).thinking_cut(),
            None
        );
    }

    #[test]
    fn a_cycle_observes_its_end_tokens_without_a_take() {
        let mut cycle = ReasoningTracker::new(true, Some(1), &[7, 8, 9]);
        cycle.observe_token(100); // the cut starts
        assert!(cycle.observe_token(7));
        assert!(cycle.observe_token(8));
        assert_eq!(cycle.take_forced_token(), Some(9));
        assert!(cycle.observe_token(9));
        assert!(!cycle.observe_token(5));
        let outcome = cycle.outcome();
        assert_eq!(outcome.close, Some(ReasoningClose::Budget));
        assert_eq!((outcome.tokens, outcome.cut_at), (3, Some(1)));

        // An AR step takes the first end token, a cycle the rest.
        let mut mixed = ReasoningTracker::new(true, Some(1), &[7, 8, 9]);
        mixed.observe_token(100);
        assert_eq!(mixed.take_forced_token(), Some(7));
        mixed.observe_token(7);
        mixed.observe_token(8);
        assert_eq!(mixed.thinking_cut().map(|cut| cut.from), Some(2));
        assert_eq!(mixed.take_forced_token(), Some(9));
        mixed.observe_token(9);
        assert_eq!(mixed.outcome(), outcome);
    }

    #[test]
    fn cut_targets_stop_at_a_close_before_the_row() {
        let mut tracker = ReasoningTracker::new(true, Some(4), &[8, 9]);
        tracker.observe_token(100);
        tracker.observe_token(101);
        let cut = tracker.thinking_cut().expect("row 2");
        assert!(cut.touches(2) && !cut.touches(1));
        assert_eq!((cut.replaced(3), cut.proposals(3)), (0, &[][..]));
        let open = cut.targets(&[5, 6, 7]);
        assert_eq!(
            (0..5).map(|row| open.at(row)).collect::<Vec<_>>(),
            vec![None, None, Some(8), Some(9), None]
        );
        let closed = cut.targets(&[5, 9, 7]);
        assert!((0..4).all(|row| closed.at(row).is_none()));
        // A close at or after the cut row does not stop the cut.
        assert_eq!(cut.targets(&[5, 6, 9]).at(2), Some(8));

        let mut extra = ReasoningTracker::with_end(
            &ThinkingSetup {
                enabled: true,
                budget: Some(2),
                cycle_guard: false,
            },
            Arc::from(&[8u32, 9][..]),
            vec![11],
        );
        extra.observe_token(100);
        let cut = extra.thinking_cut().expect("row 1");
        assert!((0..3).all(|row| cut.targets(&[11, 5]).at(row).is_none()));

        // Row 0: the end replaces the first proposals, then the model's rows.
        tracker.observe_token(102);
        tracker.observe_token(103);
        tracker.observe_token(8);
        let cut = tracker.thinking_cut().expect("the close is left");
        assert_eq!((cut.replaced(3), cut.proposals(3)), (1, &[9][..]));
        let targets = cut.targets(&[9, 4, 4]);
        assert_eq!(
            (0..4).map(|row| targets.at(row)).collect::<Vec<_>>(),
            vec![Some(9), None, None, None]
        );
    }

    #[test]
    fn closes_after_the_thought_are_stray() {
        let mut tracker = ReasoningTracker::new(true, None, &[8, 9]);
        for token in [100, 9, 5, 9, 6] {
            tracker.observe_token(token);
        }
        let outcome = tracker.outcome();
        assert_eq!(outcome.close, Some(ReasoningClose::Model));
        assert_eq!(outcome.stray_closes, 1);
        assert_eq!(outcome.close_name().as_deref(), Some("model"));
        assert_eq!(outcome.reported_stray_closes(), Some(1));
        assert_eq!((outcome.cut_at, outcome.cycle_period), (None, None));

        let mut content = ReasoningTracker::new(false, None, &[8, 9]);
        for token in [100, 9, 5] {
            content.observe_token(token);
        }
        let content = content.outcome();
        assert_eq!(content.close_name(), None);
        assert_eq!(content.reported_stray_closes(), None);
        assert_eq!((content.cut_at, content.cycle_period), (None, None));
    }

    #[test]
    fn without_the_guard_or_a_close_a_loop_runs_on() {
        for (guard, end) in [(false, &[8u32, 9][..]), (true, &[][..])] {
            let mut tracker = ReasoningTracker::guarded(true, None, end, guard);
            let emitted = run_lane(&mut tracker, looping_thought(), 3000);
            assert!(emitted.iter().copied().eq(looping_thought().take(3000)));
            let outcome = tracker.outcome();
            assert_eq!(outcome.tokens, 3000);
            assert_eq!(outcome.cycle_period, None);
            assert_eq!(outcome.cut_at, None);
            let close = (!end.is_empty()).then_some(ReasoningClose::Open);
            assert_eq!(outcome.close, close);
        }
    }

    const OPEN_THOUGHT_ID: u32 = 200_050;
    const END_MESSAGE_ID: u32 = 200_051;
    const CONTENT_TEXT_ID: u32 = 200_052;

    fn open_token_tracker(
        enabled: bool,
        budget: Option<i32>,
        end: &[u32],
        cycle_guard: bool,
    ) -> ReasoningTracker {
        let setup = ThinkingSetup {
            enabled,
            budget,
            cycle_guard,
        };
        let close = ThinkEndResolution::with_open_token(OPEN_THOUGHT_ID, Arc::from(end));
        ReasoningTracker::from_setup(&setup, &close)
    }

    #[test]
    fn dynamic_open_token_without_thought_block_has_no_close_and_zero_strays() {
        let mut tracker = open_token_tracker(true, Some(10), &[END_MESSAGE_ID], true);
        assert!(!tracker.ending());
        assert_eq!(tracker.peek_forced_token(), None);
        assert_eq!(tracker.take_forced_token(), None);
        assert_eq!(tracker.unforced_token_budget(), None);
        assert_eq!(tracker.thinking_cut(), None);

        for token in [CONTENT_TEXT_ID, 10, 11, END_MESSAGE_ID] {
            assert!(!tracker.observe_token(token));
            assert_eq!(tracker.take_forced_token(), None);
            assert_eq!(tracker.thinking_cut(), None);
        }
        let outcome = tracker.outcome();
        assert_eq!(outcome.tokens, 0);
        assert_eq!(outcome.close, None);
        assert_eq!(outcome.cut_at, None);
        assert_eq!(outcome.cycle_period, None);
        assert_eq!(outcome.stray_closes, 0);
    }

    #[test]
    fn dynamic_open_token_budget_cut_and_following_text_block_record_zero_strays() {
        let mut tracker = open_token_tracker(true, Some(3), &[END_MESSAGE_ID], false);
        assert_eq!(tracker.unforced_token_budget(), None);
        assert_eq!(tracker.thinking_cut(), None);

        // Entering thought block dynamically.
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(!tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(3));
        assert_eq!(tracker.thinking_cut().map(|c| c.row), Some(3));
        assert_eq!(tracker.peek_forced_token(), None);

        assert!(tracker.observe_token(100)); // count = 1
        assert!(tracker.observe_token(101)); // count = 2
        assert_eq!(tracker.unforced_token_budget(), Some(1));
        assert!(tracker.observe_token(102)); // count = 3 -> cut starts!
        assert!(tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(0));
        assert_eq!(tracker.peek_forced_token(), Some(END_MESSAGE_ID));
        assert_eq!(
            tracker.thinking_cut().map(|c| (c.row, c.from)),
            Some((0, 0))
        );
        assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
        assert_eq!(tracker.peek_forced_token(), None); // in flight
        assert_eq!(tracker.take_forced_token(), None);

        // Observe forced close -> exits thinking.
        assert!(tracker.observe_token(END_MESSAGE_ID));
        assert!(!tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), None);
        assert_eq!(tracker.thinking_cut(), None);

        // Text block follows and closes with the SAME `<|end_message|>` token -> 0 stray closes!
        for token in [CONTENT_TEXT_ID, 200, 201, END_MESSAGE_ID] {
            assert!(!tracker.observe_token(token));
        }

        let outcome = tracker.outcome();
        assert_eq!(outcome.tokens, 3);
        assert_eq!(outcome.close, Some(ReasoningClose::Budget));
        assert_eq!(outcome.cut_at, Some(3));
        assert_eq!(outcome.stray_closes, 0);
        assert_eq!(outcome.reported_stray_closes(), Some(0));
    }

    #[test]
    fn dynamic_open_token_budget_zero_waits_for_open_then_cuts_immediately() {
        let mut tracker = open_token_tracker(true, Some(0), &[8, END_MESSAGE_ID], false);
        assert!(!tracker.ending());
        assert_eq!(tracker.peek_forced_token(), None);
        assert_eq!(tracker.thinking_cut(), None);

        // Model opens a thought block -> immediate cut on 0 budget.
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(0));
        assert_eq!(tracker.peek_forced_token(), Some(8));
        assert_eq!(tracker.take_forced_token(), Some(8));
        assert!(tracker.observe_token(8));
        assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
        assert!(tracker.observe_token(END_MESSAGE_ID));
        assert!(!tracker.ending());

        let outcome = tracker.outcome();
        assert_eq!(outcome.tokens, 1);
        assert_eq!(outcome.close, Some(ReasoningClose::Budget));
        assert_eq!(outcome.cut_at, Some(0));
        assert_eq!(outcome.stray_closes, 0);
    }

    #[test]
    fn dynamic_open_token_second_thought_block_respects_cumulative_budget() {
        // Case 1: block 1 uses 2 of 4 tokens and closes naturally; block 2 gets remaining 2.
        let mut tracker = open_token_tracker(true, Some(4), &[END_MESSAGE_ID], false);
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(tracker.observe_token(100)); // 1
        assert!(tracker.observe_token(101)); // 2
        assert!(tracker.observe_token(END_MESSAGE_ID)); // model closes block 1
        assert_eq!(tracker.outcome().close, Some(ReasoningClose::Model));
        assert!(!tracker.observe_token(CONTENT_TEXT_ID));
        assert!(!tracker.observe_token(200));
        assert!(!tracker.observe_token(END_MESSAGE_ID));

        // Block 2 re-enters with 2 tokens left in cumulative budget.
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(!tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(2));
        assert_eq!(tracker.outcome().close, Some(ReasoningClose::Open));
        assert!(tracker.observe_token(300)); // 3
        assert!(!tracker.ending());
        assert!(tracker.observe_token(301)); // 4 -> hits cumulative budget!
        assert!(tracker.ending());
        assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
        assert!(tracker.observe_token(END_MESSAGE_ID));
        let outcome = tracker.outcome();
        assert_eq!(outcome.tokens, 4);
        assert_eq!(outcome.close, Some(ReasoningClose::Budget));
        assert_eq!(outcome.cut_at, Some(4));
        assert_eq!(outcome.stray_closes, 0);

        // Block 3 re-enters after budget is already exhausted -> cuts immediately!
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(tracker.ending());
        assert_eq!(tracker.unforced_token_budget(), Some(0));
        assert_eq!(tracker.peek_forced_token(), Some(END_MESSAGE_ID));
        assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
        assert!(tracker.observe_token(END_MESSAGE_ID));
        let outcome3 = tracker.outcome();
        assert_eq!(outcome3.tokens, 4);
        assert_eq!(outcome3.close, Some(ReasoningClose::Budget));
        assert_eq!(outcome3.cut_at, Some(4));
        assert_eq!(outcome3.stray_closes, 0);
    }

    #[test]
    fn dynamic_open_token_cycle_guard_triggers_inside_thought_block() {
        let mut tracker = open_token_tracker(true, None, &[8, END_MESSAGE_ID], true);
        // Non-thinking preamble does not arm or trip the cycle guard.
        for _ in 0..600 {
            assert!(!tracker.observe_token(500));
        }
        assert_eq!(tracker.outcome().cycle_period, None);
        assert_eq!(tracker.outcome().close, None);

        // First short thinking block closes normally; second thinking block loops.
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(tracker.observe_token(42));
        assert!(tracker.observe_token(END_MESSAGE_ID));
        assert!(!tracker.observe_token(CONTENT_TEXT_ID));
        assert!(!tracker.observe_token(END_MESSAGE_ID));

        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        let emitted = run_lane(&mut tracker, looping_thought(), 2000);
        assert_eq!(emitted.len(), 766);
        assert_eq!(&emitted[764..], &[8, END_MESSAGE_ID]);
        let outcome = tracker.outcome();
        assert_eq!(outcome.close, Some(ReasoningClose::Cycle));
        assert_eq!(outcome.cycle_period, Some(300));
        assert_eq!(outcome.cut_at, Some(765)); // 1 from block 1 + 764 in block 2
        assert_eq!(outcome.tokens, 1 + 764 + 1);
        assert_eq!(outcome.stray_closes, 0);
    }

    #[test]
    fn dynamic_open_token_disabled_ignores_open_token() {
        let mut tracker = open_token_tracker(false, Some(2), &[END_MESSAGE_ID], true);
        for token in [OPEN_THOUGHT_ID, 100, 101, 102, END_MESSAGE_ID] {
            assert!(!tracker.observe_token(token));
            assert_eq!(tracker.take_forced_token(), None);
            assert_eq!(tracker.thinking_cut(), None);
        }
        let outcome = tracker.outcome();
        assert_eq!(outcome.tokens, 0);
        assert_eq!(outcome.close, None);
        assert_eq!(outcome.stray_closes, 0);
    }

    #[test]
    fn dynamic_open_token_speculative_wave_overshoot_stays_armed_for_next_cut() {
        // Speculative verify wave started outside thinking (`thinking_cut() == None`) and
        // emitted `[OPEN_THOUGHT_ID, 100, 101]` in a single committed wave under budget=0.
        let mut tracker = open_token_tracker(true, Some(0), &[8, END_MESSAGE_ID], false);
        assert_eq!(tracker.thinking_cut(), None);
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));
        assert!(tracker.observe_token(100));
        assert!(tracker.observe_token(101));
        // Next wave sees `row == 0, from == 0` and forces the entire `end` sequence cleanly.
        let cut = tracker.thinking_cut().expect("cut armed for next wave");
        assert_eq!((cut.row, cut.from, cut.left()), (0, 0, 2));
        assert_eq!(tracker.take_forced_token(), Some(8));
        assert!(tracker.observe_token(8));
        assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
        assert!(tracker.observe_token(END_MESSAGE_ID));
        assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));
        assert_eq!(tracker.outcome().cut_at, Some(0));
    }

    #[test]
    fn speculative_wave_limit_preserves_cycle_guard_lowered_budget_across_reopen() {
        // Unbounded dynamic-open thinking with cycle guard enabled.
        let mut tracker = open_token_tracker(true, None, &[8, END_MESSAGE_ID], true);
        assert!(tracker.observe_token(OPEN_THOUGHT_ID));

        // Feed 762 tokens of a 300-period loop: cycle guard triggers at token 700,
        // lowering live `self.budget` to `Some(764)` (`700 + CYCLE_CUT_GRACE`),
        // leaving 2 tokens before the cut starts (`cut == false`, `cut_at == None`).
        for token in looping_thought().take(762) {
            assert!(tracker.observe_token(token));
        }
        assert!(!tracker.ending());
        assert_eq!(tracker.outcome().cycle_period, Some(300));
        assert_eq!(tracker.outcome().cut_at, None);

        // Model closes naturally BEFORE hitting `cut_at`, then emits normal text.
        assert!(tracker.observe_token(END_MESSAGE_ID));
        assert!(!tracker.observe_token(CONTENT_TEXT_ID));
        assert_eq!(tracker.outcome().close, Some(ReasoningClose::Model));
        assert_eq!(tracker.outcome().cut_at, None);
        assert_eq!(tracker.thinking_cut(), None);

        // A later speculative wave starts outside thinking (`thinking_cut() == None`),
        // re-opens thinking, and tries to commit 4 thought tokens past the lowered budget.
        // Only `[OPEN_THOUGHT_ID, 1001, 1002]` (2 remaining tokens -> 764) may commit.
        let wave = [OPEN_THOUGHT_ID, 1001, 1002, 1003, 1004];
        assert_eq!(tracker.speculative_wave_limit(&wave), 3);

        for &token in &wave[..3] {
            assert!(tracker.observe_token(token));
        }
        assert!(tracker.ending());
        let cut = tracker
            .thinking_cut()
            .expect("cut must arm at lowered budget");
        assert_eq!((cut.row, cut.from, cut.left()), (0, 0, 2));
        assert_eq!(tracker.take_forced_token(), Some(8));
        assert!(tracker.observe_token(8));
        assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
        assert!(tracker.observe_token(END_MESSAGE_ID));
        assert_eq!(tracker.outcome().close, Some(ReasoningClose::Cycle));
        assert_eq!(tracker.outcome().cut_at, Some(764));
    }

    #[test]
    fn speculative_wave_limit_forces_multitoken_ending_before_close_marker() {
        // Multi-token ending `[8, END_MESSAGE_ID]` under zero budget: a premature close
        // marker right after `OPEN_THOUGHT_ID` must NOT skip forced ending token `8`.
        let tracker = open_token_tracker(true, Some(0), &[8, END_MESSAGE_ID], false);
        assert_eq!(
            tracker.speculative_wave_limit(&[OPEN_THOUGHT_ID, END_MESSAGE_ID, 500]),
            1,
            "close marker at cut with observed==0 must truncate so next wave forces `8` first"
        );
        // Emitting the exact forced ending sequence `[8, END_MESSAGE_ID]` is accepted in full.
        assert_eq!(
            tracker.speculative_wave_limit(&[OPEN_THOUGHT_ID, 8, END_MESSAGE_ID, 500]),
            4
        );
        // Emitting `8` then a non-close token truncates before the unexpected token.
        assert_eq!(
            tracker.speculative_wave_limit(&[OPEN_THOUGHT_ID, 8, 999]),
            2
        );

        // Positive budget hitting cut mid-wave: close marker immediately after reaching
        // budget must also truncate before skipping `8`, while closing BEFORE the budget
        // is still allowed naturally.
        let budgeted = open_token_tracker(true, Some(2), &[8, END_MESSAGE_ID], false);
        assert_eq!(
            budgeted.speculative_wave_limit(&[OPEN_THOUGHT_ID, 100, 101, END_MESSAGE_ID, 500]),
            3
        );
        assert_eq!(
            budgeted.speculative_wave_limit(&[OPEN_THOUGHT_ID, 100, END_MESSAGE_ID, 500]),
            4
        );
    }

    #[test]
    fn dynamic_open_token_budget_zero_single_close_cuts_repeated_opens_and_speculative_waves() {
        let mut tracker = open_token_tracker(true, Some(0), &[END_MESSAGE_ID], false);

        // Speculative wave opening thinking under budget=0 truncates right after OPEN_THOUGHT_ID.
        assert_eq!(
            tracker.speculative_wave_limit(&[OPEN_THOUGHT_ID, 100, 101]),
            1
        );
        // A wave that opens, closes immediately, emits text, then re-opens thinking cuts again.
        assert_eq!(
            tracker.speculative_wave_limit(&[
                OPEN_THOUGHT_ID,
                END_MESSAGE_ID,
                CONTENT_TEXT_ID,
                200,
                OPEN_THOUGHT_ID,
                300,
            ]),
            5
        );

        // Repeated dynamic opens in AR decoding cut every time with zero thought tokens counted.
        for _ in 0..2 {
            assert!(tracker.observe_token(OPEN_THOUGHT_ID));
            assert!(tracker.ending());
            assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
            assert!(tracker.observe_token(END_MESSAGE_ID));
            assert!(!tracker.ending());
            assert!(!tracker.observe_token(CONTENT_TEXT_ID));
            assert!(!tracker.observe_token(200));
            assert!(!tracker.observe_token(END_MESSAGE_ID));
        }

        let outcome = tracker.outcome();
        assert_eq!(outcome.tokens, 0);
        assert_eq!(outcome.close, Some(ReasoningClose::Budget));
        assert_eq!(outcome.cut_at, Some(0));
        assert_eq!(outcome.stray_closes, 0);
    }

    #[test]
    fn suppressed_open_token_only_active_for_dynamic_open_with_zero_budget() {
        assert_eq!(
            open_token_tracker(true, Some(0), &[END_MESSAGE_ID], false).suppressed_open_token(),
            Some(OPEN_THOUGHT_ID)
        );
        assert_eq!(
            open_token_tracker(true, Some(1), &[END_MESSAGE_ID], false).suppressed_open_token(),
            None
        );
        assert_eq!(
            open_token_tracker(true, None, &[END_MESSAGE_ID], false).suppressed_open_token(),
            None
        );
        assert_eq!(
            open_token_tracker(false, Some(0), &[END_MESSAGE_ID], false).suppressed_open_token(),
            None
        );
        // Static `<think>` models (`open_id == None`) never return a suppressed open token.
        assert_eq!(
            ReasoningTracker::new(true, Some(0), &[THINK_END_ID]).suppressed_open_token(),
            None
        );
    }

    #[test]
    fn mask_suppressed_token_masks_1d_2d_3d_fp32_and_bf16_and_skips_oob() {
        // 1D FP32
        let logits_1d = MxArray::from_float32(&[1.0, 9.0, 2.5, -1.0], &[4]).unwrap();
        let masked_1d = mask_suppressed_token(&logits_1d, 1).unwrap();
        assert_eq!(masked_1d.dtype().unwrap(), DType::Float32);
        let vals_1d = masked_1d.to_float32().unwrap();
        assert_eq!(vals_1d[0], 1.0);
        assert!(vals_1d[1].is_infinite() && vals_1d[1].is_sign_negative());
        assert_eq!(vals_1d[2], 2.5);
        assert_eq!(vals_1d[3], -1.0);
        let argmax = masked_1d.argmax(0, None).unwrap().item_at_int32(0).unwrap();
        assert_eq!(argmax, 2);

        // 2D BF16
        let logits_2d = MxArray::from_float32(&[1.0, 8.0, 3.0, 4.0, 9.0, 2.0], &[2, 3])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let masked_2d = mask_suppressed_token(&logits_2d, 1).unwrap();
        assert_eq!(masked_2d.dtype().unwrap(), DType::BFloat16);
        let vals_2d = masked_2d
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(vals_2d[0], 1.0);
        assert!(vals_2d[1].is_infinite() && vals_2d[1].is_sign_negative());
        assert_eq!(vals_2d[2], 3.0);
        assert_eq!(vals_2d[3], 4.0);
        assert!(vals_2d[4].is_infinite() && vals_2d[4].is_sign_negative());
        assert_eq!(vals_2d[5], 2.0);

        // 3D FP32 `[1, 2, 3]`
        let logits_3d =
            MxArray::from_float32(&[0.5, 5.0, 1.5, 2.5, 6.0, 0.25], &[1, 2, 3]).unwrap();
        let masked_3d = mask_suppressed_token(&logits_3d, 1).unwrap();
        let vals_3d = masked_3d.to_float32().unwrap();
        assert!(vals_3d[1].is_infinite() && vals_3d[1].is_sign_negative());
        assert!(vals_3d[4].is_infinite() && vals_3d[4].is_sign_negative());
        assert_eq!(vals_3d[2], 1.5);
        assert_eq!(vals_3d[3], 2.5);

        // Out-of-bounds token id is a safe no-op.
        let oob = mask_suppressed_token(&logits_1d, 99).unwrap();
        assert_eq!(oob.to_float32().unwrap().as_ref(), &[1.0, 9.0, 2.5, -1.0]);
    }

    #[test]
    fn presence_and_frequency_penalties_exclude_prompt_while_repetition_covers_full_history() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::penalties::{
            apply_all_penalties, apply_all_penalties_with_prompt_len,
        };
        use mlx_core::engine::types::ChatConfig;

        let base_logits = [2.0f32, 4.0, 6.0, 8.0, 10.0];
        let prompt = [0u32, 1, 1];
        let generated = [2u32, 3, 2];
        let mut full_history = prompt.to_vec();
        full_history.extend_from_slice(&generated);

        // 1. Presence + frequency only (repetition_penalty = 1.0):
        //    At prefill (`prompt_len == prompt.len()`, zero generated tokens), logits are untouched.
        let pf_params = extract_chat_params(&ChatConfig {
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.5),
            presence_context_size: Some(64),
            frequency_context_size: Some(64),
            ..Default::default()
        });
        let prefill_out = apply_all_penalties_with_prompt_len(
            MxArray::from_float32(&base_logits, &[5]).unwrap(),
            &prompt,
            prompt.len(),
            &pf_params,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        assert_eq!(
            prefill_out.as_ref(),
            &base_logits,
            "prefill must not apply presence or frequency penalty to prompt tokens"
        );

        //    During decode (`prompt_len = 3`), prompt tokens 0 & 1 are untouched;
        //    generated token 2 (count=2) loses 1.5 + 2*0.5 = 2.5;
        //    generated token 3 (count=1) loses 1.5 + 1*0.5 = 2.0;
        //    unseen token 4 is untouched.
        let decode_out = apply_all_penalties_with_prompt_len(
            MxArray::from_float32(&base_logits, &[5]).unwrap(),
            &full_history,
            prompt.len(),
            &pf_params,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        let expected_decode = [2.0f32, 4.0, 6.0 - 2.5, 8.0 - 2.0, 10.0];
        for (i, (&got, &want)) in decode_out.iter().zip(&expected_decode).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "token {i}: got {got}, expected {want}"
            );
        }

        // 2. Legacy `apply_all_penalties` delegates with `prompt_len = 0` and still
        //    penalizes every token in the slice (including index 0 and 1).
        let legacy_out = apply_all_penalties(
            MxArray::from_float32(&base_logits, &[5]).unwrap(),
            &full_history,
            &pf_params,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        assert!(
            (legacy_out[0] - (2.0 - 2.0)).abs() < 1e-5,
            "legacy apply_all_penalties should still penalize token 0"
        );
        assert!(
            (legacy_out[1] - (4.0 - 2.5)).abs() < 1e-5,
            "legacy apply_all_penalties should still penalize token 1"
        );

        // 3. Repetition penalty STILL covers prompt tokens AND generated tokens,
        //    while presence/frequency still skip prompt tokens.
        let combined_params = extract_chat_params(&ChatConfig {
            repetition_penalty: Some(2.0),
            presence_penalty: Some(1.0),
            frequency_penalty: Some(0.25),
            repetition_context_size: Some(64),
            presence_context_size: Some(64),
            frequency_context_size: Some(64),
            ..Default::default()
        });
        let combined_out = apply_all_penalties_with_prompt_len(
            MxArray::from_float32(&base_logits, &[5]).unwrap(),
            &full_history,
            prompt.len(),
            &combined_params,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        // Positive logits divided by repetition_penalty (2.0) for all history tokens (0,1,2,3);
        // then presence (1.0) + frequency (0.25 * count) subtracted ONLY for generated (2,3).
        let expected_combined = [
            2.0 / 2.0,
            4.0 / 2.0,
            6.0 / 2.0 - 1.0 - 2.0 * 0.25,
            8.0 / 2.0 - 1.0 - 1.0 * 0.25,
            10.0,
        ];
        for (i, (&got, &want)) in combined_out.iter().zip(&expected_combined).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "combined token {i}: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn prefill_to_decode_boundary_excludes_prompt_only_token_and_penalizes_generated_token() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::penalties::apply_all_penalties_with_prompt_len;
        use mlx_core::engine::types::ChatConfig;

        let base_logits = [3.0f32, 5.0, 7.0, 9.0];
        let prompt_only_token = 0u32;
        let prompt = [prompt_only_token, 1u32];
        let prompt_tokens = prompt.len();

        let params = extract_chat_params(&ChatConfig {
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.5),
            presence_context_size: Some(64),
            frequency_context_size: Some(64),
            ..Default::default()
        });

        let mut token_history = prompt.to_vec();
        let mut generated_tokens: Vec<u32> = Vec::new();

        // Step 0 (prefill first-token sampling): `prompt_len = token_history.len()`.
        let step0_out = apply_all_penalties_with_prompt_len(
            MxArray::from_float32(&base_logits, &[4]).unwrap(),
            &token_history,
            token_history.len(),
            &params,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        assert_eq!(
            step0_out.as_ref(),
            &base_logits,
            "step 0 (prefill) must not penalize prompt-only token {prompt_only_token}"
        );

        // Model emits token `2` (distinct from prompt-only token `0`), entering decode step 1.
        let generated_token = 2u32;
        generated_tokens.push(generated_token);
        token_history.push(generated_token);

        let step1_prompt_len = token_history.len().saturating_sub(generated_tokens.len());
        assert_eq!(step1_prompt_len, prompt_tokens);

        // Step 1 (decode): prompt-only token `0` remains unpenalized, while generated token `2`
        // receives presence (1.5) + frequency (1 * 0.5) = 2.0.
        let step1_out = apply_all_penalties_with_prompt_len(
            MxArray::from_float32(&base_logits, &[4]).unwrap(),
            &token_history,
            step1_prompt_len,
            &params,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        let expected_step1 = [3.0f32, 5.0, 7.0 - 2.0, 9.0];
        for (i, (&got, &want)) in step1_out.iter().zip(&expected_step1).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "step 1 token {i}: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn presence_bitmap_fused_sampler_matches_reference_penalties_and_suppression() {
        use mlx_core::engine::penalties::{PresenceBitmap, try_sample_with_presence_bitmap};
        use mlx_core::sampling::{
            SamplingConfig, apply_presence_penalty, metal_sample_ar_supported,
            sampling_distribution,
        };

        if !metal_sample_ar_supported() {
            return;
        }

        const VOCAB: usize = 96;
        // Token 0 has a huge logit (+20) so it would dominate unless suppressed.
        // Tokens 1..6 share competitive logits; penalizing tokens 1 & 2 shifts
        // probability mass sharply toward tokens 3..5.
        let mut raw = vec![-6.0f32; VOCAB];
        raw[0] = 20.0;
        raw[1] = 4.0;
        raw[2] = 3.8;
        raw[3] = 3.2;
        raw[4] = 3.0;
        raw[5] = 2.6;
        raw[33] = 3.5; // second uint32 bitmap word (word 1, bit 1) to verify multi-word indexing
        raw[65] = 3.4; // third uint32 bitmap word (word 2, bit 1) for pending_token test

        let logits_f32 = MxArray::from_float32(&raw, &[1, VOCAB as i64]).unwrap();
        let logits_bf16 = logits_f32.astype(DType::BFloat16).unwrap();

        let penalty = 2.5f64;
        let suppressed_id = 0u32;
        let bitmap_tokens = [1u32, 2u32, 33u32];
        let pending_id = 65u32;

        // Build bitmap via `new` + repeated `mark_token` (exercising both
        // lazy chaining and in-place donation on GPU).
        let mut bitmap = PresenceBitmap::new(VOCAB).unwrap();
        assert_eq!(bitmap.vocab_size(), VOCAB);
        for &tok in &bitmap_tokens {
            bitmap.mark_token(tok).unwrap();
        }
        // Out-of-range mark is a safe no-op.
        bitmap.mark_token(VOCAB as u32 + 77).unwrap();
        bitmap.as_array().eval();
        let words = bitmap.as_array().to_uint32().unwrap();
        assert_eq!(words.len(), VOCAB.div_ceil(32));
        assert_ne!(words[0] & (1u32 << 1), 0);
        assert_ne!(words[0] & (1u32 << 2), 0);
        assert_ne!(words[1] & (1u32 << 1), 0);
        assert_eq!(words[2] & (1u32 << 1), 0);

        let pending_u32 = MxArray::from_uint32(&[pending_id], &[1]).unwrap();
        let pending_i32 = MxArray::from_int32(&[pending_id as i32], &[1]).unwrap();
        let mut all_penalized = bitmap_tokens.to_vec();
        all_penalized.push(pending_id);

        for (dtype_label, logits) in [("f32", &logits_f32), ("bf16", &logits_bf16)] {
            let ref_penalized =
                apply_presence_penalty(logits, &all_penalized, penalty, Some(64)).unwrap();
            let ref_masked = mask_suppressed_token(&ref_penalized, suppressed_id).unwrap();

            for top_k in [20, 0] {
                let cfg = SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(top_k),
                    top_p: Some(0.95),
                    min_p: Some(0.0),
                };
                let expected = sampling_distribution(&ref_masked, Some(cfg))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec();
                assert_eq!(
                    expected[suppressed_id as usize], 0.0,
                    "reference distribution must mask suppressed token"
                );

                // Exercise 60 batched rows per call (40 calls = 2,400 draws) with
                // both `uint32` and `int32` pending_token handles.
                const DRAWS: usize = 2_400;
                let batched = logits.broadcast_to(&[60, VOCAB as i64]).unwrap();
                unsafe { mlx_sys::mlx_seed(0x9E5E_0001 ^ (top_k as u64)) };
                let mut counts = vec![0usize; VOCAB];
                for step in 0..(DRAWS / 60) {
                    let pending_ref = if step % 2 == 0 {
                        &pending_u32
                    } else {
                        &pending_i32
                    };
                    let sampled = try_sample_with_presence_bitmap(
                        &batched,
                        &bitmap,
                        Some(pending_ref),
                        penalty,
                        Some(suppressed_id),
                        Some(cfg),
                    )
                    .unwrap()
                    .expect("Metal AR fused presence sampler must engage");
                    sampled.eval();
                    for &id in sampled.to_int32().unwrap().iter() {
                        assert_ne!(
                            id as u32, suppressed_id,
                            "{dtype_label} top_k={top_k}: suppressed token was sampled"
                        );
                        let idx = id as usize;
                        assert!(
                            expected[idx] > 0.0,
                            "{dtype_label} top_k={top_k}: sampled out-of-support token {idx}"
                        );
                        counts[idx] += 1;
                    }
                }
                for (tok_id, (&cnt, &exp_p)) in counts.iter().zip(&expected).enumerate() {
                    let emp_p = cnt as f32 / DRAWS as f32;
                    let err = (emp_p - exp_p).abs();
                    assert!(
                        err < 0.04,
                        "{dtype_label} top_k={top_k} token {tok_id}: empirical {emp_p:.4} vs expected {exp_p:.4} (err={err:.4})"
                    );
                }
            }
        }

        // Verify copy-on-write safety when an earlier fused sample is NOT yet
        // evaluated before `mark_token` mutates the bitmap for a later sample:
        // sample_a must observe the UN-penalized token 3, while sample_b must
        // observe token 3 heavily penalized (100.0).
        let mut cow_raw = vec![-100.0f32; VOCAB];
        cow_raw[3] = 10.0;
        cow_raw[4] = 0.0;
        let cow_logits = MxArray::from_float32(&cow_raw, &[1, VOCAB as i64]).unwrap();
        let cow_cfg = SamplingConfig {
            temperature: Some(0.05),
            top_k: Some(4),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let mut cow_bm = PresenceBitmap::new(VOCAB).unwrap();
        let sample_a =
            try_sample_with_presence_bitmap(&cow_logits, &cow_bm, None, 20.0, None, Some(cow_cfg))
                .unwrap()
                .expect("sample_a");
        // Mutate bitmap BEFORE evaluating `sample_a`!
        cow_bm.mark_token(3).unwrap();
        let sample_b =
            try_sample_with_presence_bitmap(&cow_logits, &cow_bm, None, 20.0, None, Some(cow_cfg))
                .unwrap()
                .expect("sample_b");
        MxArray::eval_arrays(&[&sample_a, &sample_b]).unwrap();
        assert_eq!(
            sample_a.item_at_int32(0).unwrap(),
            3,
            "lazy sample_a must not observe subsequent mark_token(3)"
        );
        assert_eq!(
            sample_b.item_at_int32(0).unwrap(),
            4,
            "sample_b must observe mark_token(3) penalty (-20 -> -10 < 0)"
        );

        // Verify `pending_token` does NOT double-penalize a token already set in
        // `PresenceBitmap`: token 3 is in both bitmap and pending_token with
        // logit 15.0 and penalty 10.0 -> effective logit 5.0 > token 4 (0.0);
        // double penalty would yield -5.0 < 0.0 and flip the draw to token 4.
        let mut dup_raw = vec![-100.0f32; VOCAB];
        dup_raw[3] = 15.0;
        dup_raw[4] = 0.0;
        let dup_logits = MxArray::from_float32(&dup_raw, &[1, VOCAB as i64]).unwrap();
        let dup_pending = MxArray::from_uint32(&[3], &[1]).unwrap();
        let dup_sample = try_sample_with_presence_bitmap(
            &dup_logits,
            &cow_bm,
            Some(&dup_pending),
            10.0,
            None,
            Some(cow_cfg),
        )
        .unwrap()
        .expect("dup_sample");
        dup_sample.eval();
        assert_eq!(
            dup_sample.item_at_int32(0).unwrap(),
            3,
            "token present in both bitmap and pending_token must be penalized once, not twice"
        );
    }
}
