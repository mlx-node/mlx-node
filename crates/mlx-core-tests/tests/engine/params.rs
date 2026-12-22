mod cache_salt_tests {
    use mlx_core::engine::params::cache_salt;

    #[test]
    fn cache_salt_is_stable_distinct_and_reserves_zero_for_shared_cache() {
        assert_eq!(cache_salt(None), 0);
        let tenant_a = cache_salt(Some("tenant-a/high-entropy-secret"));
        assert_ne!(tenant_a, 0);
        assert_eq!(tenant_a, cache_salt(Some("tenant-a/high-entropy-secret")));
        assert_ne!(tenant_a, cache_salt(Some("tenant-b/high-entropy-secret")));
    }
}

mod mtp_params_tests {
    //! MTP defaults + override plumbing for `ChatParams`. No Metal
    //! required; purely tests the `ChatConfig → ChatParams` extraction.

    use mlx_core::engine::params::extract_chat_params;
    use mlx_core::engine::types::ChatConfig;

    fn base_config() -> ChatConfig {
        ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            max_new_tokens: None,
            max_new_tokens_is_default: None,
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            repetition_context_size: None,
            presence_penalty: None,
            presence_context_size: None,
            frequency_penalty: None,
            frequency_context_size: None,
            max_consecutive_tokens: None,
            max_ngram_repeats: None,
            ngram_size: None,
            tools: None,
            reasoning_effort: None,
            thinking_token_budget: None,
            thinking_cycle_guard: None,
            thinking_end_text: None,
            include_reasoning: None,
            report_performance: None,
            perf_metrics: None,
            reuse_cache: None,
            enable_mtp: None,
            mtp_depth: None,
            mtp_adaptive_depth: None,
            prefix_breakpoint_hints: None,
            multimodal_content_order: None,
            image_max_pixels: None,
        }
    }

    /// Defaults: MTP off, depth 1, perf_metrics off.
    #[test]
    fn defaults_disable_mtp() {
        let cfg = base_config();
        let p = extract_chat_params(&cfg);
        assert!(!p.enable_mtp, "enable_mtp must default to false");
        assert_eq!(p.mtp_depth, 1, "mtp_depth must default to 1");
        assert!(!p.perf_metrics, "perf_metrics must default to false");
        assert!(
            !p.report_performance,
            "report_performance must default to false"
        );
    }

    #[test]
    fn perf_metrics_implies_report_performance() {
        let mut cfg = base_config();
        cfg.perf_metrics = Some(true);
        let p = extract_chat_params(&cfg);
        assert!(p.perf_metrics);
        assert!(p.report_performance);

        cfg.report_performance = Some(false);
        let p_override = extract_chat_params(&cfg);
        assert!(p_override.perf_metrics);
        assert!(p_override.report_performance);
    }

    #[test]
    fn cache_owner_defaults_empty_and_preserves_explicit_session_id() {
        let defaults = extract_chat_params(&base_config());
        assert_eq!(defaults.cache_owner_id, "");
        assert_eq!(defaults.cache_root_owner_id, None);

        let mut cfg = base_config();
        cfg.cache_owner_id = Some("pi-child-42".to_owned());
        cfg.cache_root_owner_id = Some("pi-root-7".to_owned());
        let explicit = extract_chat_params(&cfg);
        assert_eq!(explicit.cache_owner_id, "pi-child-42");
        assert_eq!(explicit.cache_root_owner_id.as_deref(), Some("pi-root-7"));
    }

    /// User override: `enable_mtp=true`, `mtp_depth=2` flows through.
    #[test]
    fn user_overrides_pass_through() {
        let mut cfg = base_config();
        cfg.enable_mtp = Some(true);
        cfg.mtp_depth = Some(2);
        let p = extract_chat_params(&cfg);
        assert!(p.enable_mtp);
        assert_eq!(p.mtp_depth, 2);
    }

    /// Depth clamping: <1 clamps to 1, >5 clamps to 5.
    #[test]
    fn depth_clamps_to_verify_ffi_range() {
        let mut cfg = base_config();
        cfg.mtp_depth = Some(0);
        let p = extract_chat_params(&cfg);
        assert_eq!(p.mtp_depth, 1, "mtp_depth=0 must clamp to 1");

        cfg.mtp_depth = Some(99);
        let p = extract_chat_params(&cfg);
        assert_eq!(
            p.mtp_depth, 5,
            "mtp_depth=99 must clamp to verify-FFI max 5"
        );

        // Negative depths are "<1" and must clamp to 1 — NOT wrap to
        // usize::MAX and clamp up to the slowest depth 5.
        cfg.mtp_depth = Some(-1);
        let p = extract_chat_params(&cfg);
        assert_eq!(p.mtp_depth, 1, "mtp_depth=-1 must clamp to 1, not 5");

        cfg.mtp_depth = Some(i32::MIN);
        let p = extract_chat_params(&cfg);
        assert_eq!(p.mtp_depth, 1, "mtp_depth=i32::MIN must clamp to 1");
    }

    /// `mtp_adaptive_depth` default resolution.
    ///
    ///   * Neither `mtpAdaptiveDepth` nor `mtpDepth` set → adaptive OFF.
    ///   * `mtpDepth` set, `mtpAdaptiveDepth` unset → adaptive OFF
    ///     (caller pinned a depth).
    ///   * `mtpAdaptiveDepth = Some(true)`, `mtpDepth` set → adaptive
    ///     ON (explicit field wins; depth becomes initial seed).
    ///   * `mtpAdaptiveDepth = Some(false)`, `mtpDepth` unset → OFF.
    #[test]
    fn adaptive_depth_default_resolution() {
        // Default: no fields set → adaptive OFF.
        let cfg = base_config();
        let p = extract_chat_params(&cfg);
        assert!(
            !p.mtp_adaptive_depth,
            "mtp_adaptive_depth must default to false when neither field is set"
        );

        // User pinned depth → adaptive OFF.
        let mut cfg = base_config();
        cfg.mtp_depth = Some(4);
        let p = extract_chat_params(&cfg);
        assert!(
            !p.mtp_adaptive_depth,
            "setting mtpDepth alone must pin (adaptive OFF)"
        );
        assert_eq!(p.mtp_depth, 4);

        // Explicit adaptive=true with pinned depth → adaptive ON.
        let mut cfg = base_config();
        cfg.mtp_depth = Some(2);
        cfg.mtp_adaptive_depth = Some(true);
        let p = extract_chat_params(&cfg);
        assert!(p.mtp_adaptive_depth);
        assert_eq!(p.mtp_depth, 2, "depth becomes the initial seed");

        // Explicit adaptive=false with no depth → OFF (uses default 1).
        let mut cfg = base_config();
        cfg.mtp_adaptive_depth = Some(false);
        let p = extract_chat_params(&cfg);
        assert!(!p.mtp_adaptive_depth);
        assert_eq!(p.mtp_depth, 1);
    }

    /// Repetition cutoff is OFF by default: with all three knobs unset the
    /// resolved params are zero, which the `check_consecutive` / `check_ngram`
    /// guards treat as disabled. This matches vLLM, which ships no
    /// repetition-stop heuristic out of the box.
    #[test]
    fn repetition_cutoff_disabled_by_default() {
        let cfg = base_config();
        let p = extract_chat_params(&cfg);
        assert_eq!(
            p.max_consecutive_tokens, 0,
            "max_consecutive_tokens must default to 0 (disabled)"
        );
        assert_eq!(
            p.max_ngram_repeats, 0,
            "max_ngram_repeats must default to 0 (disabled)"
        );
        assert_eq!(p.ngram_size, 0, "ngram_size must default to 0 (disabled)");
    }

    /// Opt-in still works: a positive value re-enables detection and the
    /// per-request override wins over the disabled default.
    #[test]
    fn repetition_cutoff_opt_in_overrides_default() {
        let mut cfg = base_config();
        cfg.max_consecutive_tokens = Some(16);
        let p = extract_chat_params(&cfg);
        assert_eq!(
            p.max_consecutive_tokens, 16,
            "explicit max_consecutive_tokens must pass through"
        );
        // Knobs left unset stay at the disabled default.
        assert_eq!(p.max_ngram_repeats, 0);
        assert_eq!(p.ngram_size, 0);
    }
}

mod tests {
    use mlx_core::engine::backend::ThinkEndResolution;
    use mlx_core::engine::params::{
        GENERATED_CAPACITY_HINT_CAP, ThinkingPolicy, default_thinking_budget_for_effort,
        generated_capacity_hint, is_open_token_thinking_disabled, kv_capacity_round_up,
        kv_capacity_round_up_saturating, resolve, resolve_enable_thinking,
        resolve_include_reasoning, resolve_public_thinking_enabled,
    };
    use mlx_core::engine::penalties::{ReasoningClose, ReasoningTracker};
    use mlx_core::engine::types::ChatConfig;

    /// Reference closed-form the helper must reproduce on the valid
    /// (non-overflowing, non-negative) range.
    fn legacy_round_up(prefill_len: i32, max_new_tokens: i32) -> i32 {
        ((prefill_len + max_new_tokens + 255) / 256) * 256
    }

    #[test]
    fn kv_capacity_round_up_matches_legacy_formula() {
        // Spread of normal (prefill_len, max_new_tokens) pairs that cannot
        // overflow i32. For every non-negative non-overflowing input the
        // helper equals the reference closed-form.
        let cases = [
            (0, 0),
            (1, 1),
            (255, 1),
            (256, 1),
            (1000, 2048),
            (10, 2038),
            (4096, 0),
            (0, 4096),
            (8192, 8192),
            (123_456, 654_321),
        ];
        for (p, m) in cases {
            let expected = legacy_round_up(p, m);
            assert_eq!(
                kv_capacity_round_up(p, m).unwrap(),
                expected,
                "kv_capacity_round_up({p}, {m}) must match the reference closed-form"
            );
        }
        // Spot-check a couple of the trickier ones by hand.
        assert_eq!(kv_capacity_round_up(0, 0).unwrap(), 0);
        assert_eq!(kv_capacity_round_up(1, 1).unwrap(), 256);
        assert_eq!(kv_capacity_round_up(255, 1).unwrap(), 256);
        assert_eq!(kv_capacity_round_up(256, 1).unwrap(), 512);
        // 10 + 2038 + 255 = 2303; 2303 / 256 = 8; 8 * 256 = 2048.
        assert_eq!(kv_capacity_round_up(10, 2038).unwrap(), 2048);
    }

    #[test]
    fn kv_capacity_round_up_boundary_exact() {
        // Largest representable multiple of 256 in i32.
        assert_eq!((i32::MAX / 256) * 256, 2_147_483_392);

        // Already a multiple of 256 (after +255 it lands exactly on i32::MAX,
        // which floors back to 2_147_483_392) — no overflow.
        assert_eq!(
            kv_capacity_round_up(0, 2_147_483_392).unwrap(),
            2_147_483_392
        );

        // One more token rounds up to 2_147_483_648 (> i32::MAX) -> Err.
        assert!(kv_capacity_round_up(0, 2_147_483_393).is_err());

        // Any non-empty prompt + an i32::MAX budget would overflow a naive
        // i32 sum; the i64 computation surfaces it as a clean Err instead.
        assert!(kv_capacity_round_up(1, i32::MAX).is_err());

        // i32::MAX budget alone already rounds up past i32::MAX -> Err.
        assert!(kv_capacity_round_up(0, i32::MAX).is_err());
    }

    #[test]
    fn kv_capacity_round_up_saturating_never_panics() {
        // Saturating variant clamps to the largest in-range multiple of 256
        // instead of erroring — for display/trace only.
        assert_eq!(kv_capacity_round_up_saturating(1, i32::MAX), 2_147_483_392);
        // Valid inputs pass through unchanged.
        assert_eq!(kv_capacity_round_up_saturating(1, 1), 256);
    }

    #[test]
    fn kv_capacity_round_up_floors_negative_inputs() {
        // Defense in depth: negative inputs are floored at 0 (callers already
        // clamp, but the helper must never produce a negative or wrapped size).
        assert_eq!(kv_capacity_round_up(-5, -5).unwrap(), 0);
        assert_eq!(kv_capacity_round_up(-1, 1).unwrap(), 256);
        // (256, -1000) floors to (256, 0): 256 + 0 + 255 = 511; 511/256 = 1; *256 = 256.
        assert_eq!(kv_capacity_round_up(256, -1000).unwrap(), 256);
        // Negative input must produce the SAME result as the floored positive input.
        assert_eq!(
            kv_capacity_round_up(256, -1000).unwrap(),
            kv_capacity_round_up(256, 0).unwrap()
        );
    }

    #[test]
    fn generated_capacity_hint_caps_and_floors() {
        // [high] scenario: a hostile-but-accepted budget near i32::MAX must NOT
        // trigger a multi-GiB eager reservation — the hint is capped.
        assert_eq!(generated_capacity_hint(i32::MAX), 8192);
        assert_eq!(
            generated_capacity_hint(i32::MAX),
            GENERATED_CAPACITY_HINT_CAP
        );
        // Negative budgets floor at 0 (never wrap to usize::MAX → abort).
        assert_eq!(generated_capacity_hint(-5), 0);
        assert_eq!(generated_capacity_hint(i32::MIN), 0);
        // Below-cap budgets pass through exactly (behavior-neutral pre-alloc).
        assert_eq!(generated_capacity_hint(0), 0);
        assert_eq!(generated_capacity_hint(100), 100);
        assert_eq!(generated_capacity_hint(2048), 2048);
        // Exact cap boundary.
        assert_eq!(generated_capacity_hint(8192), 8192);
        assert_eq!(generated_capacity_hint(8193), 8192);
    }

    #[test]
    fn test_default_thinking_budget_for_effort() {
        // none / off → Some(0): force </think> ASAP (minimal thinking).
        assert_eq!(default_thinking_budget_for_effort(Some("none")), Some(0));
        assert_eq!(default_thinking_budget_for_effort(Some("off")), Some(0));
        // minimal / low → Some(256): small cap.
        assert_eq!(
            default_thinking_budget_for_effort(Some("minimal")),
            Some(256)
        );
        assert_eq!(default_thinking_budget_for_effort(Some("low")), Some(256));
        // medium / high / unset / unknown → None (unlimited; preserves default).
        assert_eq!(default_thinking_budget_for_effort(Some("medium")), None);
        assert_eq!(default_thinking_budget_for_effort(Some("high")), None);
        assert_eq!(default_thinking_budget_for_effort(None), None);
        assert_eq!(default_thinking_budget_for_effort(Some("bogus")), None);
    }

    #[test]
    fn reasoning_effort_off_matches_none_across_params_helpers() {
        let off_cfg = ChatConfig {
            reasoning_effort: Some("off".to_string()),
            ..ChatConfig::default()
        };
        let none_cfg = ChatConfig {
            reasoning_effort: Some("none".to_string()),
            ..ChatConfig::default()
        };

        assert_eq!(resolve_enable_thinking(&off_cfg), Some(false));
        assert_eq!(
            resolve_enable_thinking(&off_cfg),
            resolve_enable_thinking(&none_cfg)
        );
        assert!(!resolve_include_reasoning(&off_cfg));
        assert_eq!(
            resolve_include_reasoning(&off_cfg),
            resolve_include_reasoning(&none_cfg)
        );
        assert!(is_open_token_thinking_disabled(&off_cfg));

        let explicit_include = ChatConfig {
            include_reasoning: Some(true),
            ..off_cfg.clone()
        };
        assert!(resolve_include_reasoning(&explicit_include));

        for policy in [
            || ThinkingPolicy::None,
            || ThinkingPolicy::TemplateHonoring,
            || ThinkingPolicy::AlwaysOnBudgetFromEffort,
            || ThinkingPolicy::OpenTokenHonoring,
        ] {
            assert!(!resolve_public_thinking_enabled(policy(), &off_cfg));
            let off_setup = resolve(policy(), &off_cfg);
            let none_setup = resolve(policy(), &none_cfg);
            assert_eq!(off_setup.enabled, none_setup.enabled);
            assert_eq!(off_setup.budget, none_setup.budget);
            assert_eq!(off_setup.cycle_guard, none_setup.cycle_guard);
        }
    }

    #[test]
    fn the_cycle_guard_is_off_unless_the_request_sets_it() {
        let close = ThinkEndResolution {
            think_end_id: Some(9),
            think_end_str: Some("</think>".to_string()),
            thinking_end: std::sync::Arc::from([8, 9]),
            think_end_extra_ids: Vec::new(),
            think_open_id: None,
        };
        let run = |policy: ThinkingPolicy, guard: Option<bool>| {
            let config = ChatConfig {
                thinking_cycle_guard: guard,
                ..ChatConfig::default()
            };
            let mut tracker = ReasoningTracker::from_setup(&resolve(policy, &config), &close);
            let thought = (1000..1100).chain((0..).flat_map(|_| 2000..2300));
            for token in thought.take(1500) {
                if tracker.ending() {
                    break;
                }
                tracker.observe_token(token);
            }
            tracker.outcome()
        };
        for policy in [
            || ThinkingPolicy::TemplateHonoring,
            || ThinkingPolicy::AlwaysOnBudgetFromEffort,
        ] {
            let off = run(policy(), None);
            assert_eq!(off.close, Some(ReasoningClose::Open));
            assert_eq!((off.cut_at, off.cycle_period), (None, None));
            assert_eq!(off.tokens, 1500);
            let on = run(policy(), Some(true));
            assert_eq!((on.cut_at, on.cycle_period), (Some(764), Some(300)));
        }
        let none = run(ThinkingPolicy::None, Some(true));
        assert_eq!(none.close, None);
        assert_eq!(none.cycle_period, None);
    }

    #[test]
    fn open_token_honoring_policy_resolves_effort_budget_and_cycle_guard() {
        let default_cfg = ChatConfig::default();
        assert!(!is_open_token_thinking_disabled(&default_cfg));
        let setup = resolve(ThinkingPolicy::OpenTokenHonoring, &default_cfg);
        assert!(setup.enabled);
        assert_eq!(setup.budget, None);
        assert!(!setup.cycle_guard);

        // reasoning_effort = "none" keeps the dynamic-open tracker armed with budget = Some(0)
        // and cycle_guard = false, regardless of thinking_token_budget (None, Some(0), Some(128)).
        for (budget, guard) in [(None, None), (Some(0), None), (Some(128), Some(true))] {
            let none_cfg = ChatConfig {
                reasoning_effort: Some("none".to_string()),
                thinking_token_budget: budget,
                thinking_cycle_guard: guard,
                ..ChatConfig::default()
            };
            assert!(is_open_token_thinking_disabled(&none_cfg));
            let disabled = resolve(ThinkingPolicy::OpenTokenHonoring, &none_cfg);
            assert!(
                disabled.enabled,
                "OpenTokenHonoring must stay armed to cut dynamic thought blocks when effort=none"
            );
            assert_eq!(disabled.budget, Some(0));
            assert!(!disabled.cycle_guard);
        }

        // Numeric zero reasoning_effort spellings ("0", "0.0", "-0.0", "0.00") also enforce budget=0.
        for effort in ["0", "0.0", "-0.0", "0.00", " 0.0 "] {
            let zero_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                thinking_token_budget: Some(128),
                thinking_cycle_guard: Some(true),
                ..ChatConfig::default()
            };
            assert!(
                is_open_token_thinking_disabled(&zero_cfg),
                "effort={effort:?} must disable open-token thinking"
            );
            let disabled = resolve(ThinkingPolicy::OpenTokenHonoring, &zero_cfg);
            assert!(disabled.enabled, "effort={effort:?} must stay armed");
            assert_eq!(disabled.budget, Some(0), "effort={effort:?} must cap to 0");
            assert!(!disabled.cycle_guard);
        }

        // Non-zero named and numeric efforts with positive budget preserve request budget and cycle_guard.
        for effort in ["low", "0.2", "0.9"] {
            let active_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                thinking_token_budget: Some(64),
                thinking_cycle_guard: Some(true),
                ..ChatConfig::default()
            };
            assert!(
                !is_open_token_thinking_disabled(&active_cfg),
                "effort={effort:?} must not disable open-token thinking"
            );
            let enabled = resolve(ThinkingPolicy::OpenTokenHonoring, &active_cfg);
            assert!(enabled.enabled);
            assert_eq!(enabled.budget, Some(64));
            assert!(enabled.cycle_guard);
        }

        // Zero/non-positive `thinking_token_budget` disables open-token thinking (both when
        // `reasoning_effort` is unset and when paired with an explicit non-zero effort) so
        // prompt effort and tracker budget stay aligned without entering a cut loop.
        for (effort, budget) in [
            (None, 0),
            (None, -1),
            (Some("high"), 0),
            (Some("0.5"), 0),
            (Some("low"), -4),
        ] {
            let zero_budget_cfg = ChatConfig {
                reasoning_effort: effort.map(str::to_string),
                thinking_token_budget: Some(budget),
                thinking_cycle_guard: Some(true),
                ..ChatConfig::default()
            };
            assert!(
                is_open_token_thinking_disabled(&zero_budget_cfg),
                "effort={effort:?}, budget={budget} must disable open-token thinking"
            );
            assert!(
                !resolve_public_thinking_enabled(
                    ThinkingPolicy::OpenTokenHonoring,
                    &zero_budget_cfg
                ),
                "public thinking_enabled must be false for effort={effort:?}, budget={budget}"
            );
            let disabled = resolve(ThinkingPolicy::OpenTokenHonoring, &zero_budget_cfg);
            assert!(
                disabled.enabled,
                "tracker must stay armed as reactive cut backstop"
            );
            assert_eq!(disabled.budget, Some(0));
            assert!(!disabled.cycle_guard);
        }
    }

    #[test]
    fn open_token_honoring_disabled_effort_cuts_dynamic_thought_and_noops_when_obeyed() {
        const OPEN_THOUGHT_ID: u32 = 200_008;
        const CONTENT_TEXT_ID: u32 = 200_007;
        const END_MESSAGE_ID: u32 = 200_005;

        let close = ThinkEndResolution::with_open_token(
            OPEN_THOUGHT_ID,
            std::sync::Arc::from([END_MESSAGE_ID]),
        );

        for effort in ["none", "0", "0.0"] {
            let none_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                ..ChatConfig::default()
            };
            let setup = resolve(ThinkingPolicy::OpenTokenHonoring, &none_cfg);

            // 1. Model disobeys soft hint and emits OPEN_THOUGHT_ID -> immediate budget=0 cut.
            let mut tracker = ReasoningTracker::from_setup(&setup, &close);
            assert_eq!(
                tracker.speculative_wave_limit(&[OPEN_THOUGHT_ID, 100, 101]),
                1,
                "effort={effort:?} must truncate speculative thought tokens immediately after open"
            );
            assert!(tracker.observe_token(OPEN_THOUGHT_ID));
            assert!(tracker.ending());
            assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
            assert!(tracker.observe_token(END_MESSAGE_ID));
            assert!(!tracker.ending());
            assert_eq!(tracker.outcome().tokens, 0);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));
            assert_eq!(tracker.outcome().cut_at, Some(0));

            // Re-emitting OPEN_THOUGHT_ID later in the turn cuts immediately again.
            assert!(tracker.observe_token(OPEN_THOUGHT_ID));
            assert!(tracker.ending());
            assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
            assert!(tracker.observe_token(END_MESSAGE_ID));
            assert!(!tracker.ending());
            assert_eq!(tracker.outcome().tokens, 0);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));

            // 2. Model obeys soft hint and never emits OPEN_THOUGHT_ID -> zero intervention.
            let mut compliant = ReasoningTracker::from_setup(&setup, &close);
            assert_eq!(
                compliant.speculative_wave_limit(&[CONTENT_TEXT_ID, 100, 101, END_MESSAGE_ID]),
                4
            );
            for token in [CONTENT_TEXT_ID, 100, 101, END_MESSAGE_ID] {
                assert!(!compliant.observe_token(token));
                assert_eq!(compliant.take_forced_token(), None);
                assert_eq!(compliant.thinking_cut(), None);
            }
            let outcome = compliant.outcome();
            assert_eq!(outcome.tokens, 0);
            assert_eq!(outcome.close, None);
            assert_eq!(outcome.cut_at, None);
            assert_eq!(outcome.stray_closes, 0);
        }
    }

    #[test]
    fn resolve_public_thinking_enabled_matches_policy_and_keeps_open_token_tracker_armed() {
        let cfg_for = |effort: Option<&str>| ChatConfig {
            reasoning_effort: effort.map(str::to_string),
            ..ChatConfig::default()
        };

        // OpenTokenHonoring: disabled efforts report public thinking_enabled=false while
        // keeping ThinkingSetup armed (enabled=true, budget=Some(0), cycle_guard=false).
        for effort in ["none", "0", "0.0", "-0.0", "0.00", " 0.0 "] {
            let cfg = cfg_for(Some(effort));
            assert!(
                !resolve_public_thinking_enabled(ThinkingPolicy::OpenTokenHonoring, &cfg),
                "OpenTokenHonoring public thinking_enabled must be false for effort={effort:?}"
            );
            let setup = resolve(ThinkingPolicy::OpenTokenHonoring, &cfg);
            assert!(
                setup.enabled,
                "tracker must stay armed for effort={effort:?}"
            );
            assert_eq!(setup.budget, Some(0));
            assert!(!setup.cycle_guard);
        }
        for effort in [
            None,
            Some("minimal"),
            Some("low"),
            Some("0.25"),
            Some("max"),
        ] {
            let cfg = cfg_for(effort);
            assert!(
                resolve_public_thinking_enabled(ThinkingPolicy::OpenTokenHonoring, &cfg),
                "OpenTokenHonoring public thinking_enabled must be true for effort={effort:?}"
            );
        }

        // Non-OpenTokenHonoring policies keep exact resolve_enable_thinking(config).unwrap_or(true).
        for policy in [
            || ThinkingPolicy::None,
            || ThinkingPolicy::TemplateHonoring,
            || ThinkingPolicy::AlwaysOnBudgetFromEffort,
        ] {
            assert!(!resolve_public_thinking_enabled(
                policy(),
                &cfg_for(Some("none"))
            ));
            for effort in [None, Some("low"), Some("0"), Some("0.0")] {
                assert!(
                    resolve_public_thinking_enabled(policy(), &cfg_for(effort)),
                    "non-OpenTokenHonoring policy must preserve template provenance for effort={effort:?}"
                );
            }
        }
    }
}
