//! Load-time inference capabilities and request-time turn planning.
//!
//! Models declare the features wired at load time in an [`ExecutionPlan`].
//! The session engine resolves that immutable description with one request's
//! inputs into a compact [`TurnPlan`] exactly once, before prefill. The decode
//! hot loop never probes model capabilities.
//!
//! The dimensions deliberately compose:
//!
//! - image and audio inputs may coexist;
//! - paged attention describes eligible attention KV state, not every cache a
//!   hybrid model owns (sliding, convolutional, and recurrent state remains
//!   model-owned);
//! - speculative decoding decorates the target execution and may opt into
//!   paged attention, streaming, current-turn media, and live-session media
//!   independently.

/// Media kinds a loaded model (or speculative decoder) accepts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaCapabilities {
    pub images: bool,
    pub audio: bool,
}

impl MediaCapabilities {
    pub const NONE: Self = Self {
        images: false,
        audio: false,
    };
    pub const IMAGES: Self = Self {
        images: true,
        audio: false,
    };
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub const AUDIO: Self = Self {
        images: false,
        audio: true,
    };
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub const IMAGES_AND_AUDIO: Self = Self {
        images: true,
        audio: true,
    };

    pub const fn supports(self, requested: Self) -> bool {
        (!requested.images || self.images) && (!requested.audio || self.audio)
    }

    pub const fn union(self, other: Self) -> Self {
        Self {
            images: self.images || other.images,
            audio: self.audio || other.audio,
        }
    }

    /// Set difference (`self \\ other`) by media kind.
    pub const fn difference(self, other: Self) -> Self {
        Self {
            images: self.images && !other.images,
            audio: self.audio && !other.audio,
        }
    }

    pub const fn is_empty(self) -> bool {
        !self.images && !self.audio
    }
}

/// Load-time media admission policy for a target model.
///
/// `available` is the truthful set of encoders wired into this loaded model.
/// `backend_validated` is deliberately narrower in meaning: the engine may
/// admit those inputs only so the family's multimodal handler can preserve a
/// more specific compatibility error (for example, "vision encoder not
/// loaded"). It must never be treated as actual media capability by cache or
/// speculative-decoder admission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaPlan {
    pub available: MediaCapabilities,
    pub backend_validated: MediaCapabilities,
}

impl MediaPlan {
    pub const NONE: Self = Self {
        available: MediaCapabilities::NONE,
        backend_validated: MediaCapabilities::NONE,
    };

    /// Construct a truthful plan from the media actually wired into the
    /// target and the broader set the engine should admit. Kinds already
    /// available are removed from `backend_validated`, so the two fields keep
    /// distinct meanings even when `admitted` includes `available`.
    pub const fn with_backend_validation(
        available: MediaCapabilities,
        admitted: MediaCapabilities,
    ) -> Self {
        Self {
            available,
            backend_validated: admitted.difference(available),
        }
    }

    /// Media accepted at the engine's pre-render boundary. Inputs admitted
    /// only through `backend_validated` still route to the multimodal handler,
    /// which owns the family-specific validation and error.
    pub const fn admitted(self) -> MediaCapabilities {
        self.available.union(self.backend_validated)
    }
}

/// Raw media carried by one turn.
#[derive(Clone, Copy, Debug)]
pub struct MediaInputs<'a> {
    pub images: &'a [Vec<u8>],
    pub audio: &'a [Vec<u8>],
}

impl MediaInputs<'_> {
    pub const fn capabilities(self) -> MediaCapabilities {
        MediaCapabilities {
            images: !self.images.is_empty(),
            audio: !self.audio.is_empty(),
        }
    }

    pub const fn is_empty(self) -> bool {
        self.images.is_empty() && self.audio.is_empty()
    }
}

/// Load-time paged-attention admission policy.
///
/// This applies only to attention layers represented by the model's paged
/// adapter. Hybrid recurrent/sliding/conv state may coexist with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedAttentionPlan {
    /// Whether a live paged request can serve a raw session delta.
    pub supports_delta: bool,
}

/// Speculative implementation attached to a loaded target model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeKind {
    /// In-checkpoint multi-token-prediction head.
    NativeMtp,
    /// Separately loaded assistant/draft checkpoint.
    DraftModel,
}

/// Execution lane for an admitted speculative turn.
///
/// Computed only by [`SpeculativePlan::lane`] and consulted by every
/// admission gate, so de-barriering speculation is a one-property flip
/// rather than a per-gate hunt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeLane {
    /// Whole-turn exclusive execution through the ordered command lane.
    Barrier,
    /// Admission into the continuous-batching scheduler alongside plain
    /// autoregressive rows.
    Scheduled,
}

/// Drafted rows one speculative verify cycle carries, tagged by the
/// quantity's origin so a native MTP chain depth and an external draft
/// block size can never be conflated: they are different load-time numbers
/// that only coincidentally share the `+ 1` anchor arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum SpeculativeDraftWidth {
    /// Native MTP chain depth `D` — `D` chained head steps per cycle.
    Depth(usize),
    /// External draft-model block size `L` — one drafted block per cycle
    /// (gemma4 DSpark block size, muse DFlash mask width, qwen3.8 DFlash2
    /// block width).
    DraftBlockSize(usize),
}

/// Load-time admission policy for a speculative decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativePlan {
    pub kind: SpeculativeKind,
    /// Media supplied on this turn that the proposer can consume.
    pub supported_input_media: MediaCapabilities,
    /// Media already represented by the live target session that the
    /// proposer can continue against. This is intentionally independent of
    /// current-turn input: a text delta may still sit on an image/audio KV
    /// prefix.
    pub supported_context_media: MediaCapabilities,
    /// Whether proposal/verification is implemented against the target's
    /// paged attention state.
    pub supports_paged_attention: bool,
    /// Whether this decoder has a streaming arm. A decoder without one is
    /// not admitted on a sink-bearing turn; the target's own autoregressive
    /// path serves it instead of the decoder normalizing itself away
    /// mid-turn.
    pub supports_streaming: bool,
}

impl SpeculativePlan {
    /// The one streaming admission decision. [`TurnPlan::resolve`] and the
    /// scheduler's barrier gate both call this; neither re-derives it.
    pub const fn admits_streaming(self, streaming: bool) -> bool {
        self.supports_streaming || !streaming
    }

    /// The one Barrier-vs-Scheduled decision every admission gate consults.
    ///
    /// A backend declares scheduled support only when it provides owned
    /// per-request draft state, ragged target verification and transactional
    /// span commits. Gemma DSpark, Muse DFlash, Qwen native MTP and dense
    /// Qwen3.8 DFlash2 implement this contract. Backends borrowing
    /// whole-model state remain barriers.
    /// Cache layout and streaming support are separate admission constraints.
    pub const fn lane(self, supports_scheduled: bool) -> SpeculativeLane {
        if supports_scheduled && self.supports_paged_attention {
            SpeculativeLane::Scheduled
        } else {
            SpeculativeLane::Barrier
        }
    }

    /// Rows one speculative verify cycle appends to attention state: the
    /// anchor row plus `depth` draft rows.
    ///
    /// The single source for the speculative slot margin (vLLM's
    /// `num_lookahead_tokens`): every reserver reads this; none re-derives
    /// `depth + 1` locally.
    ///
    /// Depth-parameterized form for the engine MTP loop
    /// (`engine::mtp_turn::turn_lookahead_rows`), whose per-cycle quantity
    /// is a chain depth. Reservers sized by an external draft block cannot
    /// use it — this form has no way to know a block size — and go through
    /// [`Self::lookahead_rows_for`] with
    /// [`SpeculativeDraftWidth::DraftBlockSize`] instead.
    pub const fn lookahead_rows(self, depth: usize) -> usize {
        depth + 1
    }

    /// [`Self::lookahead_rows`], per kind: the TARGET-side verify rows one
    /// cycle appends — [`SpeculativeKind::NativeMtp`] writes `depth + 1`
    /// (anchor + `D` chained drafts), [`SpeculativeKind::DraftModel`]
    /// (DSpark, DFlash, DFlash2, assistant) writes `draft_block_size + 1` (anchor +
    /// `L` block drafts). The width must be the plan kind's own quantity;
    /// a mismatched pairing is a reservation-accounting bug at the call
    /// site and panics rather than sizing the pool from the wrong number.
    ///
    /// Divergence from vLLM, deliberate: vLLM's `num_lookahead_tokens`
    /// counts drafter-WRITTEN rows (DFlash reserves `K + 1` for the
    /// drafter, `config/vllm.py` `num_lookahead_tokens`) because its drafter KV is
    /// pool-resident; our drafter KV is off-pool (it dies with its owner and
    /// never registers), so the reservation counts the target's verify rows only. vLLM's harmless over-reserve for its
    /// read-only gemma4_mtp drafter is likewise not copied.
    ///
    /// `engine::dspark_turn::run_paged_dspark_turn` sizes its per-cycle
    /// `SpecPagedCache::reserve_lookahead` from this, so the reservation
    /// comes from the plan property rather than a re-derived local formula
    /// (I1).
    pub const fn lookahead_rows_for(self, width: SpeculativeDraftWidth) -> usize {
        match (self.kind, width) {
            (SpeculativeKind::NativeMtp, SpeculativeDraftWidth::Depth(depth)) => depth + 1,
            (SpeculativeKind::DraftModel, SpeculativeDraftWidth::DraftBlockSize(block)) => {
                block + 1
            }
            (SpeculativeKind::NativeMtp, SpeculativeDraftWidth::DraftBlockSize(_))
            | (SpeculativeKind::DraftModel, SpeculativeDraftWidth::Depth(_)) => {
                panic!("speculative draft width kind does not match the plan's kind")
            }
        }
    }
}

/// Immutable inference features resolved when a model is loaded.
///
/// Data-only by design: no engine coupling to family types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub media: MediaPlan,
    pub paged_attention: Option<PagedAttentionPlan>,
    pub speculative: Option<SpeculativePlan>,
}

impl ExecutionPlan {
    pub const TEXT_ONLY: Self = Self {
        media: MediaPlan::NONE,
        paged_attention: None,
        speculative: None,
    };
}

/// Request facts used to resolve a [`TurnPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnRequest {
    pub is_delta: bool,
    /// Media bytes carried by the current turn.
    pub input_media: MediaCapabilities,
    /// Media already encoded in the live session prefix. Fresh turns always
    /// resolve this as [`MediaCapabilities::NONE`].
    pub context_media: MediaCapabilities,
    pub speculative_requested: bool,
    /// Whether the caller attached a streaming sink. Carried as a request
    /// fact so the scheduler's lane gate and the planner cannot answer it
    /// differently.
    pub streaming: bool,
}

/// Decoder selected for one turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderPlan {
    Autoregressive,
    Speculative(SpeculativeKind),
}

/// Compact request-time plan consumed by the session boundary and specialized
/// whole-turn handlers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnPlan {
    pub is_delta: bool,
    pub input_media: MediaCapabilities,
    pub context_media: MediaCapabilities,
    pub use_paged_attention: bool,
    pub decoder: DecoderPlan,
}

/// Engine handler selected from the composable turn dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnPath {
    Generic,
    Paged,
    Speculative,
    Multimodal,
}

impl TurnPlan {
    /// Resolve load-time capabilities against one request.
    ///
    /// Media outside the target's admission set is rejected by the session
    /// before prompt rendering. Backend-validated media still reaches the
    /// family handler for its specific error. This function decides which
    /// compatible optional features can participate; a decoder the request
    /// cannot use falls back to the exact target autoregressive path and
    /// never drops the turn.
    ///
    /// This is the ONLY answer to "will this turn speculate?". Speculative
    /// admission is decided first and the attention lane follows it, so a
    /// family handler never has to re-route a turn the plan described
    /// wrongly.
    pub const fn resolve(execution: ExecutionPlan, request: TurnRequest) -> Self {
        let speculative = match execution.speculative {
            Some(speculative)
                if request.speculative_requested
                    && speculative
                        .supported_input_media
                        .supports(request.input_media)
                    && speculative
                        .supported_context_media
                        .supports(request.context_media)
                    && speculative.admits_streaming(request.streaming) =>
            {
                Some(speculative)
            }
            _ => None,
        };

        // A decoder that cannot read the paged pools takes the flat lane WITH
        // its target. Dropping it to paged autoregressive instead deletes the
        // speculation the request asked for.
        let use_paged_attention = match (execution.paged_attention, speculative) {
            (Some(_), Some(speculative)) if !speculative.supports_paged_attention => false,
            (Some(paged), _) => !request.is_delta || paged.supports_delta,
            (None, _) => false,
        };

        let decoder = match speculative {
            Some(speculative) => DecoderPlan::Speculative(speculative.kind),
            None => DecoderPlan::Autoregressive,
        };

        Self {
            is_delta: request.is_delta,
            input_media: request.input_media,
            context_media: request.context_media,
            use_paged_attention,
            decoder,
        }
    }

    /// Derive the outer whole-turn handler without collapsing the plan's
    /// independent dimensions. Multimodal preparation owns its prompt merge;
    /// a paged handler owns paged AR *or* paged speculative execution; a flat
    /// speculative handler owns the remaining speculative case.
    pub const fn path(self) -> TurnPath {
        if !self.input_media.is_empty() {
            TurnPath::Multimodal
        } else if self.use_paged_attention {
            TurnPath::Paged
        } else if matches!(self.decoder, DecoderPlan::Speculative(_)) {
            TurnPath::Speculative
        } else {
            TurnPath::Generic
        }
    }
}
