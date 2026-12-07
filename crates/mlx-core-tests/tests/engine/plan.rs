mod tests {
    use mlx_core::engine::plan::{
        DecoderPlan, ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan,
        SpeculativeDraftWidth, SpeculativeKind, SpeculativeLane, SpeculativePlan, TurnPath,
        TurnPlan, TurnRequest,
    };

    const PAGED: PagedAttentionPlan = PagedAttentionPlan {
        supports_delta: true,
    };
    const MTP_PAGED: SpeculativePlan = SpeculativePlan {
        kind: SpeculativeKind::NativeMtp,
        supported_input_media: MediaCapabilities::NONE,
        supported_context_media: MediaCapabilities::NONE,
        supports_paged_attention: true,
        supports_streaming: true,
    };

    fn request(
        is_delta: bool,
        input_media: MediaCapabilities,
        context_media: MediaCapabilities,
        speculative_requested: bool,
    ) -> TurnRequest {
        TurnRequest {
            is_delta,
            input_media,
            context_media,
            speculative_requested,
            streaming: false,
        }
    }

    fn streaming_request(speculative_requested: bool) -> TurnRequest {
        TurnRequest {
            streaming: true,
            ..request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                speculative_requested,
            )
        }
    }

    #[test]
    fn all_current_speculative_plans_are_barrier() {
        let media_shapes = [
            MediaCapabilities::NONE,
            MediaCapabilities::IMAGES,
            MediaCapabilities::AUDIO,
            MediaCapabilities::IMAGES_AND_AUDIO,
        ];
        for kind in [SpeculativeKind::NativeMtp, SpeculativeKind::DraftModel] {
            for supported_input_media in media_shapes {
                for supported_context_media in media_shapes {
                    for supports_paged_attention in [false, true] {
                        for supports_streaming in [false, true] {
                            let plan = SpeculativePlan {
                                kind,
                                supported_input_media,
                                supported_context_media,
                                supports_paged_attention,
                                supports_streaming,
                            };
                            assert_eq!(
                                plan.lane(false),
                                SpeculativeLane::Barrier,
                                "no speculative configuration may reach the scheduled lane \
                                 before its admission accounting exists: {plan:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lookahead_rows_counts_anchor_plus_drafts() {
        assert_eq!(MTP_PAGED.lookahead_rows(1), 2);
        assert_eq!(MTP_PAGED.lookahead_rows(4), 5);
    }

    #[test]
    fn lookahead_rows_per_kind() {
        let native = MTP_PAGED;
        let draft = SpeculativePlan {
            kind: SpeculativeKind::DraftModel,
            ..MTP_PAGED
        };

        // NativeMtp: anchor + D chained drafts.
        assert_eq!(
            native.lookahead_rows_for(SpeculativeDraftWidth::Depth(1)),
            2
        );
        assert_eq!(
            native.lookahead_rows_for(SpeculativeDraftWidth::Depth(4)),
            5
        );

        // DraftModel (DSpark/DFlash/assistant): anchor + L block drafts.
        assert_eq!(
            draft.lookahead_rows_for(SpeculativeDraftWidth::DraftBlockSize(7)),
            8
        );
        assert_eq!(
            draft.lookahead_rows_for(SpeculativeDraftWidth::DraftBlockSize(4)),
            5
        );

        // The two quantities are not interchangeable: sizing a kind's
        // reservation from the other kind's number must refuse, not return
        // a uniformly-`depth + 1` answer.
        assert!(
            std::panic::catch_unwind(
                || native.lookahead_rows_for(SpeculativeDraftWidth::DraftBlockSize(7))
            )
            .is_err(),
            "a NativeMtp plan accepted an external draft block size"
        );
        assert!(
            std::panic::catch_unwind(|| draft.lookahead_rows_for(SpeculativeDraftWidth::Depth(1)))
                .is_err(),
            "a DraftModel plan accepted a native MTP chain depth"
        );
    }

    #[test]
    fn media_capabilities_are_compositional() {
        assert!(MediaCapabilities::IMAGES_AND_AUDIO.supports(MediaCapabilities::IMAGES));
        assert!(MediaCapabilities::IMAGES_AND_AUDIO.supports(MediaCapabilities::IMAGES_AND_AUDIO));
        assert!(!MediaCapabilities::IMAGES.supports(MediaCapabilities {
            images: true,
            audio: true,
        }));
        assert_eq!(
            MediaCapabilities::IMAGES.union(MediaCapabilities {
                images: false,
                audio: true,
            }),
            MediaCapabilities::IMAGES_AND_AUDIO,
        );
    }

    #[test]
    fn backend_validated_media_is_admitted_without_claiming_availability() {
        let media =
            MediaPlan::with_backend_validation(MediaCapabilities::NONE, MediaCapabilities::IMAGES);
        assert!(!media.available.images);
        assert!(media.admitted().images);
        assert!(!media.admitted().audio);

        let audio_available = MediaPlan::with_backend_validation(
            MediaCapabilities::AUDIO,
            MediaCapabilities::IMAGES_AND_AUDIO,
        );
        assert_eq!(audio_available.available, MediaCapabilities::AUDIO);
        assert_eq!(audio_available.backend_validated, MediaCapabilities::IMAGES,);
    }

    #[test]
    fn delta_uses_paged_attention_only_when_admitted() {
        let mut execution = ExecutionPlan::TEXT_ONLY;
        execution.paged_attention = Some(PagedAttentionPlan {
            supports_delta: false,
        });
        let delta = TurnPlan::resolve(
            execution,
            request(
                true,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                false,
            ),
        );
        assert!(!delta.use_paged_attention);
        assert_eq!(delta.path(), TurnPath::Generic);

        let fresh = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                false,
            ),
        );
        assert!(fresh.use_paged_attention);
        assert_eq!(fresh.path(), TurnPath::Paged);
    }

    #[test]
    fn paged_attention_and_mtp_compose_when_supported() {
        let execution = ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: Some(PAGED),
            speculative: Some(MTP_PAGED),
        };
        let plan = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert!(plan.use_paged_attention);
        assert_eq!(
            plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
        );
        assert_eq!(plan.path(), TurnPath::Paged);
    }

    /// A flat-only decoder on a paged target keeps the speculation and takes
    /// the FLAT lane with its target. Resolving it to paged autoregressive
    /// instead is the shape that made families re-route the turn behind the
    /// planner's back.
    ///
    /// MUTATION: restore the paged-first ordering (compute
    /// `use_paged_attention` from `execution.paged_attention` alone, then gate
    /// the decoder on `!use_paged_attention || supports_paged_attention`) —
    /// the decoder resolves `Autoregressive` and the path resolves `Paged`,
    /// so both assertions fail.
    #[test]
    fn a_flat_only_decoder_on_a_paged_target_keeps_speculating_on_the_flat_lane() {
        let execution = ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: Some(PAGED),
            speculative: Some(SpeculativePlan {
                supports_paged_attention: false,
                ..MTP_PAGED
            }),
        };
        let plan = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert_eq!(
            plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
        );
        assert!(!plan.use_paged_attention);
        assert_eq!(plan.path(), TurnPath::Speculative);

        // Without the opt-in the same target is an ordinary paged turn.
        let unrequested = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                false,
            ),
        );
        assert_eq!(unrequested.decoder, DecoderPlan::Autoregressive);
        assert!(unrequested.use_paged_attention);
        assert_eq!(unrequested.path(), TurnPath::Paged);
    }

    /// A decoder with no streaming arm is refused on a sink-bearing turn and
    /// the target's own autoregressive lane serves it — on BOTH the paged and
    /// the flat target shape.
    ///
    /// MUTATION: drop the `admits_streaming` conjunct from `resolve` — every
    /// `assert_eq!(.., DecoderPlan::Autoregressive)` below fails.
    #[test]
    fn a_decoder_without_a_streaming_arm_is_refused_on_a_streaming_turn() {
        let sync_only = SpeculativePlan {
            supports_paged_attention: false,
            supports_streaming: false,
            ..MTP_PAGED
        };

        let paged_target = ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: Some(PAGED),
            speculative: Some(sync_only),
        };
        let streamed = TurnPlan::resolve(paged_target, streaming_request(true));
        assert_eq!(streamed.decoder, DecoderPlan::Autoregressive);
        assert!(streamed.use_paged_attention);
        assert_eq!(streamed.path(), TurnPath::Paged);

        let flat_target = ExecutionPlan {
            paged_attention: None,
            ..paged_target
        };
        let streamed_flat = TurnPlan::resolve(flat_target, streaming_request(true));
        assert_eq!(streamed_flat.decoder, DecoderPlan::Autoregressive);
        assert_eq!(streamed_flat.path(), TurnPath::Generic);

        // The same plan still speculates without a sink.
        let synced = TurnPlan::resolve(
            paged_target,
            request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert_eq!(
            synced.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
        );
        assert_eq!(synced.path(), TurnPath::Speculative);
    }

    /// A decoder that DOES stream is unaffected by the request fact.
    ///
    /// MUTATION: reduce `admits_streaming` to `!streaming` — the `streaming =
    /// true` leg here fails while the sync-only test above still passes, so
    /// the two pin the predicate from both sides. A full inversion
    /// (`!self.supports_streaming || !streaming`) is NOT that mutation: it
    /// flips the sync-only decoder's answer too and fails both tests.
    #[test]
    fn a_streaming_capable_decoder_is_admitted_on_both_turn_shapes() {
        let execution = ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: Some(PAGED),
            speculative: Some(MTP_PAGED),
        };
        for streamed in [false, true] {
            let plan = TurnPlan::resolve(
                execution,
                TurnRequest {
                    streaming: streamed,
                    ..request(
                        false,
                        MediaCapabilities::NONE,
                        MediaCapabilities::NONE,
                        true,
                    )
                },
            );
            assert_eq!(
                plan.decoder,
                DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
                "streaming={streamed}"
            );
            assert_eq!(plan.path(), TurnPath::Paged, "streaming={streamed}");
        }
    }

    #[test]
    fn incompatible_media_speculation_keeps_multimodal_target_path() {
        let execution = ExecutionPlan {
            media: MediaPlan {
                available: MediaCapabilities::IMAGES_AND_AUDIO,
                backend_validated: MediaCapabilities::NONE,
            },
            paged_attention: None,
            speculative: Some(MTP_PAGED),
        };
        let plan = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::IMAGES_AND_AUDIO,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert_eq!(plan.decoder, DecoderPlan::Autoregressive);
        assert_eq!(plan.path(), TurnPath::Multimodal);
    }

    #[test]
    fn compatible_flat_speculation_selects_speculative_handler() {
        let execution = ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: None,
            speculative: Some(MTP_PAGED),
        };
        let plan = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::NONE,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert_eq!(plan.path(), TurnPath::Speculative);
    }

    #[test]
    fn current_input_and_live_context_gate_speculation_independently() {
        let execution = ExecutionPlan {
            media: MediaPlan {
                available: MediaCapabilities::IMAGES,
                backend_validated: MediaCapabilities::NONE,
            },
            paged_attention: None,
            speculative: Some(SpeculativePlan {
                supported_input_media: MediaCapabilities::NONE,
                supported_context_media: MediaCapabilities::IMAGES,
                ..MTP_PAGED
            }),
        };

        // A dense-like native MTP implementation may continue a text delta
        // over an image-bearing target prefix without consuming new images.
        let supported_context = TurnPlan::resolve(
            execution,
            request(
                true,
                MediaCapabilities::NONE,
                MediaCapabilities::IMAGES,
                true,
            ),
        );
        assert_eq!(
            supported_context.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
        );
        assert_eq!(supported_context.path(), TurnPath::Speculative);

        // The same proposer still cannot consume a newly supplied image.
        let unsupported_input = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::IMAGES,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert_eq!(unsupported_input.decoder, DecoderPlan::Autoregressive);
        assert_eq!(unsupported_input.path(), TurnPath::Multimodal);

        // Conversely, an input-compatible proposer must not speculate over a
        // live media prefix unless it explicitly supports that context.
        let input_only_execution = ExecutionPlan {
            speculative: Some(SpeculativePlan {
                supported_input_media: MediaCapabilities::IMAGES,
                supported_context_media: MediaCapabilities::NONE,
                ..MTP_PAGED
            }),
            ..execution
        };
        let unsupported_context = TurnPlan::resolve(
            input_only_execution,
            request(
                true,
                MediaCapabilities::NONE,
                MediaCapabilities::IMAGES,
                true,
            ),
        );
        assert_eq!(unsupported_context.decoder, DecoderPlan::Autoregressive);
        assert_eq!(unsupported_context.path(), TurnPath::Generic);
    }

    #[test]
    fn multimodal_outer_path_keeps_paged_and_decoder_composition() {
        let execution = ExecutionPlan {
            media: MediaPlan {
                available: MediaCapabilities::IMAGES,
                backend_validated: MediaCapabilities::NONE,
            },
            paged_attention: Some(PAGED),
            speculative: Some(SpeculativePlan {
                supported_input_media: MediaCapabilities::IMAGES,
                supported_context_media: MediaCapabilities::NONE,
                ..MTP_PAGED
            }),
        };
        let plan = TurnPlan::resolve(
            execution,
            request(
                false,
                MediaCapabilities::IMAGES,
                MediaCapabilities::NONE,
                true,
            ),
        );
        assert!(plan.use_paged_attention);
        assert_eq!(
            plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
        );
        assert_eq!(plan.path(), TurnPath::Multimodal);
    }
}
