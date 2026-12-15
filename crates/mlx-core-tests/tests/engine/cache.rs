mod image_cache_identity_tests {
    use mlx_core::engine::cache::{
        IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1, IMAGE_KV_PREPROCESSING_SEMANTICS_V1, ImageCacheDigest,
        build_paged_extra_keys, collapse_cached_media_placeholder_runs, combine_image_hashes,
        compute_image_cache_key, compute_image_cache_keys, map_expanded_image_token_positions,
        resolve_vlm_paged_prefix, vlm_prefix_requires_cold_restart,
    };
    use mlx_core::transformer::paged_kv_cache_adapter::{PagedTurnPlan, PagedTurnPlanReason};
    use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheKey, ColdGroup};

    const IMAGE_TOKEN_ID: u32 = 248_056;

    fn cold_key(extra_keys: &[u64]) -> ColdCacheKey {
        ColdCacheKey::chain(
            ColdGroup::Kv,
            ColdCacheFingerprint::from_components([b"image-cache-test".as_slice()]),
            None,
            &[1, IMAGE_TOKEN_ID, 2, 3],
            extra_keys,
            0,
            0,
        )
    }

    #[test]
    fn image_kv_candidate_requires_cold_restart_without_gdn_sidecar() {
        assert!(!vlm_prefix_requires_cold_restart(0, false));
        assert!(!vlm_prefix_requires_cold_restart(16, true));
        assert!(vlm_prefix_requires_cold_restart(16, false));

        let candidate = PagedTurnPlan {
            cached_prefix_len: 16,
            continued_live_prefix: false,
            allocated_blocks: 1,
            cached_blocks: 1,
            cold_restored_blocks: 0,
            total_budget: 32,
            suffix_len: 16,
            reason: PagedTurnPlanReason::FreshReset,
        };
        let cold = PagedTurnPlan {
            cached_prefix_len: 0,
            continued_live_prefix: false,
            allocated_blocks: 2,
            cached_blocks: 0,
            cold_restored_blocks: 0,
            total_budget: 32,
            suffix_len: 32,
            reason: PagedTurnPlanReason::FreshReset,
        };
        let mut restarted = false;
        let resolution = resolve_vlm_paged_prefix(candidate, false, || {
            restarted = true;
            Ok(cold)
        })
        .unwrap();
        assert!(restarted);
        assert!(resolution.downgraded_to_cold);
        assert_eq!(resolution.candidate_cached_prefix_len, 16);
        assert_eq!(resolution.effective_plan, cold);
        assert!(!resolution.gdn_prefix_already_primed);
        assert_eq!(candidate.prefix_match_source(), "ram_state");
        assert_eq!(cold.prefix_match_source(), "none");
        let warm = PagedTurnPlan {
            continued_live_prefix: true,
            ..candidate
        };
        assert_eq!(warm.prefix_match_source(), "warm_live");
        let cold_restored = PagedTurnPlan {
            cold_restored_blocks: 1,
            ..candidate
        };
        assert_eq!(cold_restored.prefix_match_source(), "cold_cache");

        let mut restarted_exact = false;
        let exact = resolve_vlm_paged_prefix(candidate, true, || {
            restarted_exact = true;
            Ok(cold)
        })
        .unwrap();
        assert!(!restarted_exact);
        assert!(!exact.downgraded_to_cold);
        assert_eq!(exact.effective_plan, candidate);
        assert!(exact.gdn_prefix_already_primed);
    }

    #[test]
    fn image_payload_digest_is_version_pinned_and_content_sensitive() {
        let image_a: &[u8] = &[1, 2, 3, 4];
        let changed: &[u8] = &[1, 2, 3, 5];

        let (_, first) = compute_image_cache_keys(&[image_a]);
        let (_, same_bytes_new_slice) = compute_image_cache_keys(&[&[1, 2, 3, 4][..]]);
        let (_, changed_digest) = compute_image_cache_keys(&[changed]);

        assert_eq!(first, same_bytes_new_slice);
        assert_ne!(first, changed_digest);
        assert_eq!(
            *first[0].as_bytes(),
            [
                0x45, 0x42, 0x12, 0xd9, 0x36, 0xe6, 0x52, 0x67, 0xe4, 0xf0, 0x29, 0x71, 0xff, 0x94,
                0x74, 0x9f, 0xf2, 0x7c, 0x13, 0xfb, 0x7c, 0x76, 0x31, 0xa0, 0xbc, 0x33, 0x39, 0x6a,
                0x6a, 0x53, 0xbd, 0x09,
            ],
            "the versioned SHA-256 derivation is part of the durable cache ABI",
        );
    }

    #[test]
    fn comparison_collapse_touches_only_recorded_media_runs() {
        let tokens = vec![
            10,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            20,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
        ];
        let positions = vec![(1, 0xA), (1, 0xB), (2, 0xA), (2, 0xB), (3, 0xA), (3, 0xB)];

        assert_eq!(
            collapse_cached_media_placeholder_runs(&tokens, IMAGE_TOKEN_ID, &positions),
            vec![10, IMAGE_TOKEN_ID, 20, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID],
            "the expanded cache span collapses, while unrecorded generated markers remain intact"
        );
        let untouched = collapse_cached_media_placeholder_runs(&tokens, IMAGE_TOKEN_ID, &[]);
        assert!(
            matches!(untouched, std::borrow::Cow::Borrowed(_)),
            "no sidecar must keep the comparison path allocation-free"
        );
        assert_eq!(
            untouched.as_ref(),
            tokens,
            "no sidecar means identity cannot safely rewrite any token"
        );
    }

    #[test]
    fn image_order_changes_hot_lineage_and_preserves_ordered_digests() {
        let images = vec![vec![1, 2, 3], vec![4, 5, 6]];
        let (combined, individual) = compute_image_cache_keys(&images);
        assert_eq!(combined, combine_image_hashes(&individual));
        assert_eq!(compute_image_cache_key(&images), combined);
        assert_eq!(combined, 0xe6e1_07bd_8bfe_ed56);

        let reversed = vec![images[1].clone(), images[0].clone()];
        let (reversed_combined, reversed_individual) = compute_image_cache_keys(&reversed);
        assert_eq!(reversed_individual, vec![individual[1], individual[0]]);
        assert_ne!(
            combined, reversed_combined,
            "combined image-set key must preserve image order",
        );
    }

    #[test]
    fn expanded_placeholders_carry_every_digest_word_in_prompt_order() {
        let expanded_tokens = [
            1,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            200,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            201,
        ];
        let positions = map_expanded_image_token_positions(
            &expanded_tokens,
            IMAGE_TOKEN_ID,
            &[2, 3],
            &[
                ImageCacheDigest::from_test_word(0xAAAA),
                ImageCacheDigest::from_test_word(0xBBBB),
            ],
        )
        .expect("valid expanded image metadata");

        let expected_positions = [1u32, 2, 4, 5, 6];
        let expected_digests = [
            ImageCacheDigest::from_test_word(0xAAAA),
            ImageCacheDigest::from_test_word(0xAAAA),
            ImageCacheDigest::from_test_word(0xBBBB),
            ImageCacheDigest::from_test_word(0xBBBB),
            ImageCacheDigest::from_test_word(0xBBBB),
        ];
        let expected = expected_positions
            .into_iter()
            .zip(expected_digests)
            .flat_map(|(position, digest)| {
                digest
                    .extra_key_words()
                    .into_iter()
                    .map(move |word| (position, word))
            })
            .collect::<Vec<_>>();
        assert_eq!(positions, expected);
    }

    #[test]
    fn expanded_placeholder_mapping_rejects_image_metadata_cardinality_mismatch() {
        let error = map_expanded_image_token_positions(
            &[1, IMAGE_TOKEN_ID],
            IMAGE_TOKEN_ID,
            &[1, 1],
            &[ImageCacheDigest::from_test_word(0xAAAA)],
        )
        .expect_err("counts and digests must have identical cardinality");

        assert!(error.contains("2 token counts for 1 image digests"));
    }

    #[test]
    fn expanded_placeholder_mapping_rejects_prompt_count_mismatch() {
        let too_few = map_expanded_image_token_positions(
            &[1, IMAGE_TOKEN_ID, 200],
            IMAGE_TOKEN_ID,
            &[2],
            &[ImageCacheDigest::from_test_word(0xAAAA)],
        )
        .expect_err("metadata requiring two placeholders must reject one placeholder");
        assert!(too_few.contains("prompt contains 1, image metadata requires 2"));

        let too_many = map_expanded_image_token_positions(
            &[1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 200],
            IMAGE_TOKEN_ID,
            &[1],
            &[ImageCacheDigest::from_test_word(0xAAAA)],
        )
        .expect_err("metadata requiring one placeholder must reject two placeholders");
        assert!(too_many.contains("prompt contains 2, image metadata requires 1"));
    }

    #[test]
    fn expanded_placeholder_mapping_rejects_zero_count_images() {
        let error = map_expanded_image_token_positions(
            &[1, 200],
            IMAGE_TOKEN_ID,
            &[0],
            &[ImageCacheDigest::from_test_word(0xAAAA)],
        )
        .expect_err("an image digest without an expanded token span is ambiguous");

        assert!(error.contains("zero expanded tokens for image 0"));
    }

    #[test]
    fn durable_image_keys_bind_full_digest_and_placeholder_position() {
        let (_, digests) = compute_image_cache_keys(&[&[1, 2, 3, 4][..]]);
        let at_one = map_expanded_image_token_positions(
            &[1, IMAGE_TOKEN_ID, 2, 3],
            IMAGE_TOKEN_ID,
            &[1],
            &digests,
        )
        .unwrap();
        let at_two = map_expanded_image_token_positions(
            &[1, 2, IMAGE_TOKEN_ID, 3],
            IMAGE_TOKEN_ID,
            &[1],
            &digests,
        )
        .unwrap();
        let extra_at_one = build_paged_extra_keys(4, 16, &at_one);
        let extra_at_two = build_paged_extra_keys(4, 16, &at_two);

        assert_eq!(
            &extra_at_one[0][..2],
            &[
                IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1,
                IMAGE_KV_PREPROCESSING_SEMANTICS_V1,
            ],
        );
        assert_eq!(extra_at_one[0].len(), 2 + 4 * 2);
        let carried_digest = extra_at_one[0][2..]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|pair| pair[0].to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(carried_digest.as_slice(), digests[0].as_bytes());
        assert!(
            extra_at_one[0][2..]
                .as_chunks::<2>()
                .0
                .iter()
                .all(|pair| pair[1] == 1),
            "every digest word must be bound to the placeholder position",
        );
        assert_ne!(extra_at_one, extra_at_two);
        assert_ne!(cold_key(&extra_at_one[0]), cold_key(&extra_at_two[0]));

        let (_, changed_digests) = compute_image_cache_keys(&[&[1, 2, 3, 5][..]]);
        let changed_positions = map_expanded_image_token_positions(
            &[1, IMAGE_TOKEN_ID, 2, 3],
            IMAGE_TOKEN_ID,
            &[1],
            &changed_digests,
        )
        .unwrap();
        let changed_extra = build_paged_extra_keys(4, 16, &changed_positions);
        assert_ne!(extra_at_one, changed_extra);
        assert_ne!(cold_key(&extra_at_one[0]), cold_key(&changed_extra[0]));
    }

    #[test]
    fn durable_image_keys_preserve_image_order() {
        let (_, ordered_digests) = compute_image_cache_keys(&[&[1, 2, 3][..], &[4, 5, 6][..]]);
        let (_, reversed_digests) = compute_image_cache_keys(&[&[4, 5, 6][..], &[1, 2, 3][..]]);
        let expanded = [IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7, 8];
        let ordered_positions = map_expanded_image_token_positions(
            &expanded,
            IMAGE_TOKEN_ID,
            &[1, 1],
            &ordered_digests,
        )
        .unwrap();
        let reversed_positions = map_expanded_image_token_positions(
            &expanded,
            IMAGE_TOKEN_ID,
            &[1, 1],
            &reversed_digests,
        )
        .unwrap();
        let ordered_extra = build_paged_extra_keys(expanded.len(), 16, &ordered_positions);
        let reversed_extra = build_paged_extra_keys(expanded.len(), 16, &reversed_positions);

        assert_ne!(ordered_extra, reversed_extra);
        assert_ne!(cold_key(&ordered_extra[0]), cold_key(&reversed_extra[0]));
    }

    #[test]
    fn expanded_placeholder_mapping_accepts_empty_text_only_metadata() {
        let positions = map_expanded_image_token_positions(&[1, 200], IMAGE_TOKEN_ID, &[], &[])
            .expect("empty image metadata must preserve the text-only baseline");
        assert!(positions.is_empty());

        let extra_keys = build_paged_extra_keys(16, 16, &positions);
        assert_eq!(extra_keys, vec![Vec::<u64>::new()]);
        assert_eq!(
            cold_key(&extra_keys[0]),
            cold_key(&[]),
            "text-only ColdCacheKey derivation must remain byte-identical",
        );
    }
}

mod save_cache_state_after_delta_tests {
    //! Guards the sticky-`cached_image_key` invariant on the text-only
    //! specialized suffix path. Calling `save_cache_state_direct(has_images:
    //! false, ...)` after such a continuation would clear `cached_image_key`
    //! even though the live KV cache still encodes the prior prefill's
    //! image attention state — contradicting the TS `ChatSession` routing
    //! contract (warm cache across text-only follow-ups).
    //! [`save_cache_state_after_delta`] preserves the key instead.
    use mlx_core::engine::cache::{save_cache_state_after_delta, save_cache_state_direct};

    /// Stand-in cache element. The helper's reuse_cache=false branch only
    /// does `*caches = None;` and never inspects the element, so a
    /// zero-sized dummy reproduces the exact `is_some()`/`is_none()`
    /// behavior these tests assert without binding the engine to a
    /// concrete model cache type.
    #[derive(Clone)]
    struct DummyCache;

    #[test]
    fn delta_preserves_cached_image_key_on_reuse_cache_true() {
        let mut cached_history: Vec<u32> = vec![1, 2, 3];
        let mut cached_image_key: Option<u64> = Some(0xdeadbeef);
        let mut cached_rope_deltas: Option<i32> = Some(5);
        let mut caches: Option<Vec<DummyCache>> = Some(vec![DummyCache]);

        save_cache_state_after_delta(
            /* reuse_cache */ true,
            /* generated_tokens */ &[10, 11],
            /* finish_reason */ "stop",
            /* drop_last_always */ false,
            /* save_tokens */ &[1, 2, 3, 4],
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        // Token history extended: pre-decode snapshot + generated tokens
        assert_eq!(cached_history, vec![1, 2, 3, 4, 10, 11]);
        // Image key preserved — THE invariant under test
        assert_eq!(cached_image_key, Some(0xdeadbeef));
        // Other cache state untouched
        assert_eq!(cached_rope_deltas, Some(5));
        assert!(caches.is_some());
    }

    #[test]
    fn delta_drops_trailing_generated_token_on_length_stop() {
        // Matches `save_cache_state_direct` truncation semantics: if the
        // decode terminated at max_new_tokens, the last generated token
        // was cut off mid-stream and must not be persisted.
        let mut cached_history: Vec<u32> = vec![];
        let mut cached_image_key: Option<u64> = Some(42);
        let mut cached_rope_deltas: Option<i32> = None;
        let mut caches: Option<Vec<DummyCache>> = None;

        save_cache_state_after_delta(
            true,
            &[10, 11, 12],
            "length",
            false,
            &[1, 2],
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        assert_eq!(cached_history, vec![1, 2, 10, 11]);
        assert_eq!(cached_image_key, Some(42));
    }

    #[test]
    fn delta_full_reset_clears_everything_when_reuse_cache_false() {
        // `reuse_cache=false` is the cold-path invariant from the prefill
        // helper — when the caller opts out of cache reuse, every piece
        // of session state must be cleared regardless of whether the
        // image key was previously populated.
        let mut cached_history: Vec<u32> = vec![1, 2, 3];
        let mut cached_image_key: Option<u64> = Some(0xabc);
        let mut cached_rope_deltas: Option<i32> = Some(7);
        let mut caches: Option<Vec<DummyCache>> = Some(vec![DummyCache]);

        save_cache_state_after_delta(
            false,
            &[10],
            "stop",
            false,
            &[1],
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        assert!(cached_history.is_empty());
        assert!(cached_image_key.is_none());
        assert!(cached_rope_deltas.is_none());
        assert!(caches.is_none());
    }

    #[test]
    fn delta_with_text_only_session_keeps_key_none() {
        // Sanity: if the session never had images, the delta must not
        // fabricate a key either.
        let mut cached_history: Vec<u32> = vec![];
        let mut cached_image_key: Option<u64> = None;
        let mut cached_rope_deltas: Option<i32> = None;
        let mut caches: Option<Vec<DummyCache>> = None;

        save_cache_state_after_delta(
            true,
            &[42],
            "stop",
            false,
            &[1, 2],
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        assert_eq!(cached_image_key, None);
        assert_eq!(cached_history, vec![1, 2, 42]);
    }

    #[test]
    fn delta_drop_last_always_drops_trailing_token_on_non_length_stop() {
        // Generic-flow contract (qwen3.5 dense/MoE): the shared
        // `run_decode_loop` never forwards the final committed token into
        // the physical cache, regardless of exit kind. With
        // `drop_last_always = true` the trailing generated token is dropped
        // even on a non-`length` finish (EOS / stop / cancel / repetition),
        // keeping `cached_token_history` aligned with the cache length.
        let mut cached_history: Vec<u32> = vec![];
        let mut cached_image_key: Option<u64> = None;
        let mut cached_rope_deltas: Option<i32> = None;
        let mut caches: Option<Vec<DummyCache>> = None;

        save_cache_state_after_delta(
            /* reuse_cache */ true,
            /* generated_tokens */ &[10, 11],
            /* finish_reason */ "stop",
            /* drop_last_always */ true,
            /* save_tokens */ &[1, 2, 3],
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        // Trailing token 11 dropped despite the "stop" finish: only the
        // forwarded prefix (prompt + [10]) is persisted.
        assert_eq!(cached_history, vec![1, 2, 3, 10]);
    }

    #[test]
    fn direct_drop_last_always_drops_trailing_token_on_non_length_stop() {
        // Generic-flow FRESH-turn contract (qwen3.5 dense/MoE
        // `save_cache_state` non-delta branch). The shared `run_decode_loop`
        // never forwards the final committed token, so on a non-`length`
        // finish (EOS / stop / cancel / repetition) `drop_last_always = true`
        // must still drop it, keeping `cached_token_history` aligned with the
        // physical cache length. Mirrors the delta-helper test for the
        // fresh-prefill path.
        let mut cached_history: Vec<u32> = vec![];
        let mut cached_image_key: Option<u64> = None;
        let mut cached_rope_deltas: Option<i32> = None;
        let mut caches: Option<Vec<DummyCache>> = None;

        save_cache_state_direct(
            /* reuse_cache */ true,
            /* has_images */ false,
            /* generated_tokens */ &[10, 11],
            /* finish_reason */ "stop",
            /* drop_last_always */ true,
            /* tokens */ &[1, 2, 3],
            /* expanded_tokens */ None,
            /* image_cache_key */ 0,
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        // Token 11 dropped despite "stop"; prompt + forwarded [10] kept.
        assert_eq!(cached_history, vec![1, 2, 3, 10]);
        // Text-only fresh turn must not fabricate an image key.
        assert_eq!(cached_image_key, None);
    }

    #[test]
    fn direct_legacy_false_keeps_terminal_token_on_non_length_stop() {
        // Macro-core contract (drop_last_always = false): the macro cores
        // forward the EOS/stop token BEFORE the stop check, so it IS in the
        // cache and must be KEPT on a non-`length` finish.
        let mut cached_history: Vec<u32> = vec![];
        let mut cached_image_key: Option<u64> = None;
        let mut cached_rope_deltas: Option<i32> = None;
        let mut caches: Option<Vec<DummyCache>> = None;

        save_cache_state_direct(
            true,
            false,
            &[10, 11],
            "stop",
            /* drop_last_always */ false,
            &[1, 2, 3],
            None,
            0,
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        // All generated tokens kept (the macro forwarded the terminal token).
        assert_eq!(cached_history, vec![1, 2, 3, 10, 11]);
    }

    #[test]
    fn direct_unforwarded_stop_drops_trailing_token() {
        // Macro-core contract for an UNFORWARDED stop token: when the macro
        // stops on a token it never forwarded into the physical KV/GDN cache
        // (final-step AR stop, or the MTP seed / Step-A stop arms), the caller
        // passes `drop_last_always = !last_in_cache` with `last_in_cache =
        // false`. The helper must then drop the terminal token even though the
        // finish reason is `stop`, keeping `cached_token_history` aligned with
        // the physical cache length. The generated output the caller returns is
        // unaffected — only the persisted history is trimmed.
        let mut cached_history: Vec<u32> = vec![];
        let mut cached_image_key: Option<u64> = None;
        let mut cached_rope_deltas: Option<i32> = None;
        let mut caches: Option<Vec<DummyCache>> = None;

        let generated = [10, 11];
        let last_in_cache = false;
        save_cache_state_direct(
            true,
            false,
            &generated,
            "stop",
            /* drop_last_always */ !last_in_cache,
            &[1, 2, 3],
            None,
            0,
            &mut cached_history,
            &mut cached_image_key,
            &mut cached_rope_deltas,
            &mut caches,
        );

        // Unforwarded terminal token 11 dropped from the persisted history.
        assert_eq!(cached_history, vec![1, 2, 3, 10]);
        // The generated output itself is untouched by the save helper.
        assert_eq!(generated, [10, 11]);
    }
}

mod verify_cache_prefix_invariant_tests {
    //! Guards the all-or-nothing return-value invariant of
    //! `verify_cache_prefix_direct` documented on its rustdoc. The Qwen3.5
    //! chat_session_start path runs `reset_caches_sync()` only in the
    //! in-core reset-on-miss branch and relies on verify returning either
    //! `0` or the full cached length — which is **only** safe as long as
    //! this function never returns a mid-sequence prefix length. A
    //! regression here would silently let the caller resume decoding on a
    //! GDN recurrent state that no longer corresponds to the token prefix
    //! in the KV cache, corrupting every generated token.
    use mlx_core::engine::cache::verify_cache_prefix_direct;

    #[test]
    fn returns_zero_when_reuse_cache_disabled() {
        // `reuse_cache = false` short-circuits; everything else is
        // irrelevant. This is the "caller explicitly opted out" path.
        assert_eq!(
            verify_cache_prefix_direct(
                false,
                false,
                &[1, 2, 3, 4],
                &[1, 2, 3, 4],
                0,
                &[1, 2, 3],
                &None,
                true,
            ),
            0,
        );
    }

    #[test]
    fn returns_zero_when_no_caches() {
        // `has_caches = false` means the model has no live KV caches to
        // resume from — a full prefill is required even if the history
        // matches.
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                false,
                &[1, 2, 3, 4],
                &[1, 2, 3, 4],
                0,
                &[1, 2, 3],
                &None,
                false,
            ),
            0,
        );
    }

    #[test]
    fn returns_zero_on_empty_history() {
        // First session-start turn: nothing cached yet, so we must
        // prefill the whole prompt.
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                false,
                &[1, 2, 3, 4],
                &[1, 2, 3, 4],
                0,
                &[],
                &None,
                true,
            ),
            0,
        );
    }

    #[test]
    fn returns_zero_on_first_token_mismatch() {
        // Histories diverge at index 0 — no reusable prefix.
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                false,
                &[9, 2, 3, 4],
                &[9, 2, 3, 4],
                0,
                &[1, 2, 3],
                &None,
                true,
            ),
            0,
        );
    }

    #[test]
    fn returns_zero_on_midsequence_mismatch() {
        // CRITICAL: histories match for 2 tokens then diverge. The
        // function MUST return 0 (full miss), NOT 2 (partial hit).
        // A partial hit would signal the caller to reuse only the first
        // 2 positions of the KV cache — which for the GDN linear layers
        // would require rewinding the recurrent state, which is
        // impossible. The all-or-nothing contract is what keeps this
        // safe.
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                false,
                &[1, 2, 7, 4],
                &[1, 2, 7, 4],
                0,
                &[1, 2, 3],
                &None,
                true,
            ),
            0,
        );
    }

    #[test]
    fn returns_zero_on_shorter_new_prompt() {
        // New prompt is shorter than the cached history — can't be a
        // forward extension. Rewinding is infeasible (see above), so
        // return 0 and force a fresh prefill.
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                false,
                &[1, 2],
                &[1, 2],
                0,
                &[1, 2, 3, 4, 5],
                &None,
                true,
            ),
            0,
        );
    }

    #[test]
    fn returns_full_length_on_exact_append_hit() {
        // Happy path: the new prompt is `cached + [extra]`. The function
        // returns `cached.len()` so the caller prefills only the delta
        // tail. This is the whole point of the cache-reuse machinery.
        let cached = vec![1u32, 2, 3, 4];
        let new_prompt = vec![1u32, 2, 3, 4, 5, 6];
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                false,
                &new_prompt,
                &new_prompt,
                0,
                &cached,
                &None,
                true,
            ),
            cached.len(),
        );
    }

    #[test]
    fn returns_full_length_on_exact_match() {
        // Edge case: new prompt is byte-identical to cached. Returns
        // `cached.len()` — the caller's zero-delta guard then takes
        // over (see the matching comment in `qwen3_5/model.rs` and
        // `qwen3_5_moe/model.rs`).
        let cached = vec![1u32, 2, 3, 4];
        assert_eq!(
            verify_cache_prefix_direct(true, false, &cached, &cached, 0, &cached, &None, true),
            cached.len(),
        );
    }

    #[test]
    fn returns_zero_on_image_key_mismatch() {
        // VLM path: cached image key differs from the current turn's
        // key — the images changed, so the cached KV state no longer
        // represents the new prompt's image attention. Full reset.
        let cached = vec![1u32, 2, 3];
        let new_prompt = vec![1u32, 2, 3, 4];
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                true,
                &new_prompt,
                &new_prompt,
                /* new image key */ 999,
                &cached,
                &Some(42),
                true,
            ),
            0,
        );
    }

    #[test]
    fn returns_full_length_on_vlm_image_key_match() {
        // VLM happy path: same images, new text tail. Returns the
        // cached prefix length so the caller prefills only the delta.
        let cached = vec![1u32, 2, 3];
        let new_prompt = vec![1u32, 2, 3, 4, 5];
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                true,
                &new_prompt,
                &new_prompt,
                42,
                &cached,
                &Some(42),
                true,
            ),
            cached.len(),
        );
    }

    #[test]
    fn returns_zero_on_vlm_missing_image_key() {
        // VLM turn but cached state carries no image key — the cache
        // came from a prior text-only exchange, not a VLM prefill.
        // Safety requires a fresh VLM prefill, not a reuse.
        let cached = vec![1u32, 2, 3];
        let new_prompt = vec![1u32, 2, 3, 4];
        assert_eq!(
            verify_cache_prefix_direct(
                true,
                true,
                &new_prompt,
                &new_prompt,
                42,
                &cached,
                &None,
                true,
            ),
            0,
        );
    }

    /// The contract-level invariant: across a broad sweep of inputs the
    /// return value is ALWAYS either `0` or `cached.len()`. Any
    /// intermediate value would corrupt GDN recurrent state on reuse.
    ///
    /// This property-style sweep is belt-and-suspenders on top of the
    /// targeted unit tests above: even if a future refactor changes
    /// branch structure, the invariant holds by construction.
    #[test]
    fn invariant_return_value_is_always_zero_or_cached_len() {
        let cached = vec![10u32, 20, 30, 40, 50];
        // Every prefix-plus-suffix combination and a selection of
        // divergent inputs.
        let candidates: Vec<Vec<u32>> = vec![
            vec![],
            vec![10],
            vec![10, 20],
            vec![10, 20, 30],
            vec![10, 20, 30, 40],
            cached.clone(),
            [cached.clone(), vec![60]].concat(),
            [cached.clone(), vec![60, 70, 80]].concat(),
            vec![99, 20, 30, 40, 50, 60],
            vec![10, 20, 99, 40, 50, 60],
            vec![10, 20, 30, 40, 99, 60],
        ];

        for candidate in &candidates {
            let result = verify_cache_prefix_direct(
                true, false, candidate, candidate, 0, &cached, &None, true,
            );
            assert!(
                result == 0 || result == cached.len(),
                "invariant violated: result={} for candidate={:?} (expected 0 or {})",
                result,
                candidate,
                cached.len(),
            );
        }
    }
}
