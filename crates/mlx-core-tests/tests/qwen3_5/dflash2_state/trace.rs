pub(crate) use mlx_core::models::qwen3_5::dflash2_state::trace::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::ResetScope;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::{
    TokenPrefixMismatchTrace, token_prefix_mismatch_trace,
};
#[allow(unused_imports)]
pub(crate) use std::collections::VecDeque;
#[allow(unused_imports)]
pub(crate) use std::fmt;

mod tests {
    use super::*;

    const BS: u32 = 16;
    const SUFFIX: [u32; 3] = [900, 901, 902];

    fn span(start: u32, len: usize) -> Vec<u32> {
        (start..start + len as u32).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.concat()
    }

    fn replay_point(prompt: &[u32]) -> Option<usize> {
        mlx_core::engine::gen_prompt::replay_point(prompt, &SUFFIX, BS as usize)
    }

    /// A prompt that ends with the generation suffix.
    fn prompt(body: &[u32]) -> Vec<u32> {
        cat(&[body, &SUFFIX])
    }

    fn record(ledger: &mut TurnLedger, prompt: &[u32], history: &[u32], captures: &[usize]) {
        ledger.record(LedgerTurn {
            history,
            prompt_len: prompt.len(),
            replay_point: replay_point(prompt),
            is_dflash2: true,
            captures,
        });
    }

    fn live(tokens: &[u32]) -> LiveView<'_> {
        LiveView {
            tokens,
            authoritative: true,
            context_matches: true,
        }
    }

    fn obs<'a>(prompt: &'a [u32], live: Option<LiveView<'a>>) -> TurnObservation<'a> {
        TurnObservation {
            prompt,
            reuse_cache: true,
            used: Hit::MISS,
            live,
            dropped: None,
            store: StoreView::default(),
        }
    }

    /// One finished turn of session A: a 200-token body, the suffix, then
    /// 40 generated rows.
    struct A1 {
        prompt: Vec<u32>,
        history: Vec<u32>,
    }

    fn a1() -> A1 {
        let prompt = prompt(&span(10_000, 200));
        let history = cat(&[&prompt, &span(11_000, 40)]);
        A1 { prompt, history }
    }

    /// A follow-up prompt that extends `history` with a new user message.
    fn follow_up(history: &[u32], start: u32) -> Vec<u32> {
        prompt(&cat(&[history, &span(start, 30)]))
    }

    fn reason(ledger: &TurnLedger, o: &TurnObservation<'_>) -> Option<MissReason> {
        ledger.classify(o).miss_reason
    }

    #[test]
    fn cold_first_without_a_shared_block() {
        let ledger = TurnLedger::new(BS);
        let a = a1();
        let c = ledger.classify(&obs(&a.prompt, None));
        assert_eq!(c.miss_reason, Some(MissReason::ColdFirst));
        assert_eq!((c.shadow_hit, c.ideal), (0, 0));
        assert_eq!(c.diverge.index, -1);
        assert_eq!(MissReason::ColdFirst.to_string(), "cold_first");
    }

    #[test]
    fn below_block_when_the_prompt_holds_no_whole_block() {
        let ledger = TurnLedger::new(BS);
        let short = prompt(&span(10_000, 13));
        assert_eq!(short.len(), 16);
        assert_eq!(
            reason(&ledger, &obs(&short, None)),
            Some(MissReason::BelowBlock)
        );
        assert_eq!(MissReason::BelowBlock.to_string(), "below_block");
    }

    #[test]
    fn reuse_disabled_wins_over_every_other_rule() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);
        let mut o = obs(&next, Some(live(&a.history)));
        o.reuse_cache = false;
        assert_eq!(reason(&ledger, &o), Some(MissReason::ReuseDisabled));
        assert_eq!(MissReason::ReuseDisabled.to_string(), "reuse_disabled");
    }

    #[test]
    fn live_hit_has_no_miss_reason() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);
        let mut o = obs(&next, Some(live(&a.history)));
        o.used = Hit {
            kind: HitKind::Live,
            tokens: a.history.len(),
        };
        let c = ledger.classify(&o);
        assert_eq!(c.miss_reason, None);
        assert_eq!(c.ideal, a.history.len());
        assert_eq!(c.hit.kind.as_str(), "live");
        assert_eq!(c.diverge.index, a.history.len() as i64);
        assert_eq!(c.diverge.cached_token, -1);
    }

    #[test]
    fn flat_dirty_when_the_live_history_extends_but_is_not_authoritative() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);
        let mut view = live(&a.history);
        view.authoritative = false;
        assert_eq!(
            reason(&ledger, &obs(&next, Some(view))),
            Some(MissReason::FlatDirty(None))
        );
        assert_eq!(MissReason::FlatDirty(None).to_string(), "flat_dirty");

        // A paged turn in between keeps the history, drops the draft context
        // and dirties the flat mirror.
        view.context_matches = false;
        let mut o = obs(&next, Some(view));
        o.dropped = Some(LiveDrop {
            site: "paged_turn",
            kind: DropKind::Dirtied,
        });
        let r = reason(&ledger, &o);
        assert_eq!(r, Some(MissReason::FlatDirty(Some("paged_turn"))));
        assert_eq!(r.unwrap().to_string(), "flat_dirty:paged_turn");
    }

    #[test]
    fn context_mismatch_when_the_draft_context_disagrees() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);
        let mut view = live(&a.history);
        view.context_matches = false;
        assert_eq!(
            reason(&ledger, &obs(&next, Some(view))),
            Some(MissReason::ContextMismatch)
        );
        assert_eq!(MissReason::ContextMismatch.to_string(), "context_mismatch");
    }

    #[test]
    fn invalidated_names_the_site_that_dropped_the_live_state() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);
        let owner_flip = Some(LiveDrop {
            site: "set_cache_owner_id",
            kind: DropKind::Invalidated,
        });
        let mut o = obs(&next, None);
        o.dropped = owner_flip;
        let r = reason(&ledger, &o);
        assert_eq!(r, Some(MissReason::Invalidated("set_cache_owner_id")));
        assert_eq!(r.unwrap().to_string(), "invalidated:set_cache_owner_id");

        // The MoE owner flip keeps the token history but drops the draft
        // context and the flat lane's authority.
        let mut view = live(&a.history);
        view.authoritative = false;
        view.context_matches = false;
        let mut kept_history = obs(&next, Some(view));
        kept_history.dropped = owner_flip;
        assert_eq!(
            reason(&ledger, &kept_history),
            Some(MissReason::Invalidated("set_cache_owner_id"))
        );
    }

    #[test]
    fn drop_site_names_a_live_state_replaced_by_another_lane() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        // A paged turn replaced the live state with a history the prompt does
        // not extend, while the prompt still extends the DFlash2 turn's end.
        let replaced = follow_up(&a.history, 13_000);
        let next = follow_up(&a.history, 12_000);
        let mut view = live(&replaced);
        view.authoritative = false;
        view.context_matches = false;
        let mut o = obs(&next, Some(view));
        o.dropped = Some(LiveDrop {
            site: "paged_whole_turn",
            kind: DropKind::Dirtied,
        });
        assert_eq!(
            reason(&ledger, &o),
            Some(MissReason::FlatDirty(Some("paged_whole_turn")))
        );
    }

    #[test]
    fn unknown_when_the_live_state_vanished_without_a_site() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);
        assert_eq!(
            reason(&ledger, &obs(&next, None)),
            Some(MissReason::Unknown)
        );
        assert_eq!(MissReason::Unknown.to_string(), "unknown");
    }

    #[test]
    fn evicted_when_an_older_lineage_lost_its_state() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let b_prompt = prompt(&span(20_000, 300));
        let b_history = cat(&[&b_prompt, &span(21_000, 20)]);
        record(&mut ledger, &b_prompt, &b_history, &[]);
        let next = follow_up(&a.history, 12_000);
        let mut o = obs(&next, Some(live(&b_history)));
        assert_eq!(reason(&ledger, &o), Some(MissReason::CrossSession));
        o.store.evicted_depth = a.history.len() / 16 * 16;
        assert_eq!(reason(&ledger, &o), Some(MissReason::Evicted));
        assert_eq!(MissReason::Evicted.to_string(), "evicted");
    }

    #[test]
    fn state_existed_unused_when_a_deeper_exact_state_was_skipped() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        let next = follow_up(&a.history, 12_000);

        let mut from_store = obs(&next, None);
        from_store.store.deepest = Some(Hit {
            kind: HitKind::End,
            tokens: a.history.len(),
        });
        assert_eq!(
            reason(&ledger, &from_store),
            Some(MissReason::StateExistedUnused)
        );
        from_store.used = Hit {
            kind: HitKind::Capture,
            tokens: replay_point(&a.prompt).unwrap(),
        };
        assert_eq!(
            reason(&ledger, &from_store),
            Some(MissReason::StateExistedUnused)
        );

        let unused_live = obs(&next, Some(live(&a.history)));
        assert_eq!(
            reason(&ledger, &unused_live),
            Some(MissReason::StateExistedUnused)
        );
        assert_eq!(
            MissReason::StateExistedUnused.to_string(),
            "state_existed_unused"
        );
    }

    /// Re-render with reasoning stripped: the previous turn generated
    /// `<think> reasoning </think> answer`; the next render keeps only the
    /// answer, so the prompt diverges right after the old prompt.
    #[test]
    fn rerender_with_stripped_reasoning() {
        let mut ledger = TurnLedger::new(BS);
        let body = span(10_000, 200);
        let a_prompt = prompt(&body);
        let reasoning = span(13_000, 120);
        let answer = span(14_000, 25);
        let a_history = cat(&[&a_prompt, &[800], &reasoning, &[801], &answer]);
        let r = replay_point(&a_prompt).unwrap();
        assert_eq!(r, 192);
        record(&mut ledger, &a_prompt, &a_history, &[r]);

        let rerender = prompt(&cat(&[&a_prompt, &answer, &span(15_000, 30)]));
        let c = ledger.classify(&obs(&rerender, Some(live(&a_history))));
        assert_eq!(c.miss_reason, Some(MissReason::Rerender));
        assert_eq!(c.ideal, r);
        assert_eq!(c.diverge.index, a_prompt.len() as i64);
        assert_eq!(c.diverge.prompt_token, answer[0] as i64);
        assert_eq!(c.diverge.cached_token, 800);
        assert_eq!(MissReason::Rerender.to_string(), "rerender");

        // Resuming at C(R) is the ideal: no miss left to explain.
        let mut resumed = obs(&rerender, Some(live(&a_history)));
        resumed.used = Hit {
            kind: HitKind::Capture,
            tokens: r,
        };
        assert_eq!(reason(&ledger, &resumed), None);
    }

    #[test]
    fn a_shared_header_below_the_replay_point_is_cross_session() {
        let mut ledger = TurnLedger::new(BS);
        let header = span(20_000, 2000);
        let b_prompt = prompt(&cat(&[&header, &span(30_000, 300)]));
        let b_history = cat(&[&b_prompt, &span(31_000, 20)]);
        record(&mut ledger, &b_prompt, &b_history, &[]);
        let c_prompt = prompt(&cat(&[&header, &span(40_000, 300)]));
        let c = ledger.classify(&obs(&c_prompt, Some(live(&b_history))));
        assert_eq!(c.miss_reason, Some(MissReason::CrossSession));
        assert_eq!(c.shadow_hit, 2000);
        assert_eq!(c.ideal, 0);
        assert_eq!(MissReason::CrossSession.to_string(), "cross_session");
    }

    /// One main session A and three subagents B/C/D that share a header (A
    /// shares nothing with them), run the way the flat lane does today: one
    /// live state, whole-history prefix reuse.
    #[test]
    fn main_and_three_subagents_interleaved() {
        let header = span(20_000, 2000);
        let firsts: Vec<Vec<u32>> = vec![
            prompt(&span(10_000, 1500)),
            prompt(&cat(&[&header, &span(30_000, 400)])),
            prompt(&cat(&[&header, &span(40_000, 400)])),
            prompt(&cat(&[&header, &span(50_000, 400)])),
        ];
        let mut histories: Vec<Vec<u32>> = vec![Vec::new(); 4];
        let mut ledger = TurnLedger::new(BS);
        let mut live_history: Vec<u32> = Vec::new();
        let mut seq = 100_000u32;

        let mut run = |prompt: Vec<u32>, ledger: &mut TurnLedger| {
            let live_view = (!live_history.is_empty()).then(|| live(&live_history));
            let used = match live_view {
                Some(view)
                    if view.tokens.len() < prompt.len() && prompt.starts_with(view.tokens) =>
                {
                    Hit {
                        kind: HitKind::Live,
                        tokens: view.tokens.len(),
                    }
                }
                _ => Hit::MISS,
            };
            let mut o = obs(&prompt, live_view);
            o.used = used;
            let c = ledger.classify(&o);
            seq += 1000;
            let history = cat(&[&prompt, &span(seq, 64)]);
            let r = replay_point(&prompt);
            ledger.record(LedgerTurn {
                history: &history,
                prompt_len: prompt.len(),
                replay_point: r,
                is_dflash2: true,
                captures: &design_captures(
                    StateDesign::Flat,
                    BS,
                    r,
                    prompt.len(),
                    used.tokens,
                    used.tokens,
                ),
            });
            live_history = history.clone();
            (c, prompt.len(), history)
        };

        let expect_first = [
            MissReason::ColdFirst,
            MissReason::ColdFirst,
            MissReason::CrossSession,
            MissReason::CrossSession,
        ];
        for (session, first) in firsts.into_iter().enumerate() {
            let (c, _, history) = run(first, &mut ledger);
            assert_eq!(c.miss_reason, Some(expect_first[session]), "{session}");
            histories[session] = history;
        }
        for (session, slot) in histories.iter_mut().enumerate() {
            let next = follow_up(slot, 60_000 + session as u32 * 100);
            let (c, len, history) = run(next, &mut ledger);
            *slot = history;
            assert_eq!(c.miss_reason, Some(MissReason::CrossSession), "{session}");
            assert_eq!(c.hit, Hit::MISS);
            assert_eq!(c.ideal, len - 30 - SUFFIX.len());
            assert!(
                c.shadow_hit * 10 >= len * 9,
                "{session}: {}/{len}",
                c.shadow_hit
            );
        }
        // D again, right after D: the live state serves the whole history.
        let next = follow_up(&histories[3], 70_000);
        let (c, _, _) = run(next, &mut ledger);
        assert_eq!(c.miss_reason, None);
        assert_eq!(c.hit.kind, HitKind::Live);
        assert_eq!(ledger.len(), 9);
    }

    #[test]
    fn ledger_keeps_the_last_32_turns() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        record(&mut ledger, &a.prompt, &a.history, &[]);
        for i in 0..LEDGER_CAPACITY as u32 {
            let p = prompt(&span(200_000 + i * 1000, 100));
            record(&mut ledger, &p, &p, &[]);
        }
        assert_eq!(ledger.len(), LEDGER_CAPACITY);
        let next = follow_up(&a.history, 12_000);
        assert_eq!(ledger.ideal_resume(&next), 0);
        assert_eq!(ledger.shadow_hit(&next), 0);
    }

    #[test]
    fn block_size_32_floors_the_shadow_hit_to_32() {
        let mut ledger = TurnLedger::new(32);
        let a = a1();
        ledger.record(LedgerTurn {
            history: &a.history,
            prompt_len: a.prompt.len(),
            replay_point: None,
            is_dflash2: true,
            captures: &[],
        });
        let next = follow_up(&a.history, 12_000);
        assert_eq!(a.history.len(), 243);
        assert_eq!(ledger.shadow_hit(&next), 224);
        assert_eq!(ledger.ideal_resume(&next), 243);
    }

    #[test]
    fn extends_needs_the_whole_history_and_resumes_stay_below_the_prompt() {
        let mut ledger = TurnLedger::new(BS);
        let a = a1();
        assert_eq!(a.history.len(), 243);
        record(&mut ledger, &a.prompt, &a.history, &[]);

        // Every whole block matches, the sub-block tail does not.
        let mut tail_differs = follow_up(&a.history, 12_000);
        tail_differs[242] += 1;
        assert_eq!(ledger.ideal_resume(&tail_differs), 0);
        assert_eq!(ledger.shadow_hit(&tail_differs), 240);

        // A prompt equal to a block-aligned history resumes one block early.
        let aligned = a.history[..240].to_vec();
        record(&mut ledger, &a.prompt, &aligned, &[]);
        assert_eq!(ledger.ideal_resume(&aligned), 0);
        assert_eq!(ledger.shadow_hit(&aligned), 224);
    }

    /// A1, B1 and C1 (B/C share a 4160-token header), A2 extends A1, D1
    /// shares the header again. Flat keeps only E and C(R); paged also
    /// captures the junction C1 prefilled past.
    #[test]
    fn ideal_prefill_on_a_five_request_trace() {
        let header = span(20_000, 4160);
        let a1_prompt = prompt(&span(10_000, 100));
        let a1_history = cat(&[&a1_prompt, &span(11_000, 20)]);
        let b1_prompt = prompt(&cat(&[&header, &span(30_000, 40)]));
        let b1_history = cat(&[&b1_prompt, &span(31_000, 10)]);
        let c1_prompt = prompt(&cat(&[&header, &span(40_000, 50)]));
        let c1_history = cat(&[&c1_prompt, &span(41_000, 10)]);
        let a2_prompt = prompt(&cat(&[&a1_history, &span(12_000, 30)]));
        let a2_history = cat(&[&a2_prompt, &span(13_000, 10)]);
        let d1_prompt = prompt(&cat(&[&header, &span(50_000, 60)]));
        let d1_history = cat(&[&d1_prompt, &span(51_000, 10)]);
        let turns: Vec<ReplayTurn<'_>> = [
            (&a1_prompt, &a1_history),
            (&b1_prompt, &b1_history),
            (&c1_prompt, &c1_history),
            (&a2_prompt, &a2_history),
            (&d1_prompt, &d1_history),
        ]
        .into_iter()
        .map(|(p, h)| ReplayTurn {
            prompt: p,
            history: h,
            replay_point: replay_point(p),
            is_dflash2: true,
        })
        .collect();
        let lens: Vec<usize> = turns.iter().map(|t| t.prompt.len()).collect();
        assert_eq!(lens, [103, 4203, 4213, 156, 4223]);

        let flat = ideal_prefill(StateDesign::Flat, BS, &turns);
        let flat_resume: Vec<usize> = flat.iter().map(|t| t.resume).collect();
        assert_eq!(flat_resume, [0, 0, 0, 123, 0]);
        assert_eq!(flat[2].captures, [4208]);
        assert_eq!(flat.iter().map(|t| t.prefill).sum::<usize>(), 12_775);

        let paged = ideal_prefill(StateDesign::Paged, BS, &turns);
        let paged_resume: Vec<usize> = paged.iter().map(|t| t.resume).collect();
        assert_eq!(paged_resume, [0, 0, 0, 123, 4160]);
        assert_eq!(paged[2].captures, [4160, 4208]);
        assert_eq!(paged[4].captures, [4208]);
        assert_eq!(paged.iter().map(|t| t.prefill).sum::<usize>(), 8_615);
    }

    /// A paged turn whose prompt has no known generation prompt still
    /// captures its junction: its replay state is the last whole block
    /// before its last token (Splash `promptReplayBoundary` with a
    /// one-token tail), past the junction.
    /// Mutation TJ1 (the replay state is 0 without a replay point) → red
    /// (nothing captured).
    #[test]
    fn a_paged_turn_without_a_replay_point_keeps_its_junction() {
        let captures = design_captures(StateDesign::Paged, BS, None, 5_000, 0, 4_100);
        assert_eq!(captures, [4096, 4992]);
    }
}
