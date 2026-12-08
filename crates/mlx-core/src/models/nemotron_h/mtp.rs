//! NemotronH Multi-Token Prediction (MTP) head.
//!
//! Single-step predictor matching the vLLM NemotronH-MTP math:
//!
//!   x0 = eh_proj(concat(enorm(emb(t_{p+1})), hnorm(h_p)))
//!   layer 0 (attention): h = x0 + attention(norm(x0))  over the HEAD's OWN K/V
//!   layer 1 (moe):       h = h + moe(norm(h))          (dense bf16 experts)
//!   logits = shared lm_head(final_layernorm(h))
//!
//! The head is a real decoder layer with its OWN KV cache group, so it is STATEFUL
//! across cycles: [`NemotronHMtpModule::forward`] WRITES K/V into the caller-owned
//! caches, which the stepper rewinds by cursor `trim` and extends on commit.
//!
//! Slot convention (vLLM EAGLE): drafter slot `p` holds
//! `fused(enorm(emb(t_{p+1})), hnorm(h_p))` — ids shifted LEFT by one against the
//! target hiddens, with the newly sampled token in the final prompt slot.
//!
//! Attention is NoPE: no positions are threaded anywhere, and causality comes from
//! the cache offset plus the bottom-right-aligned "causal" SDPA mask.

use crate::array::MxArray;
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Linear, RMSNorm};
use napi::bindgen_prelude::*;

use super::attention::NemotronHAttention;
use super::config::NemotronHConfig;
use super::layer_cache::NemotronHLayerCache;
use super::sparse_moe::NemotronHMoE;

/// One MTP layer: pre-norm + a single mixer (attention or dense MoE).
pub struct NemotronHMtpLayer {
    pub(crate) norm: RMSNorm,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) mixer: NemotronHMtpMixer,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub mixer: NemotronHMtpMixer,
}

pub enum NemotronHMtpMixer {
    Attention(NemotronHAttention),
    MoE(NemotronHMoE),
}

impl NemotronHMtpLayer {
    pub fn new(config: &NemotronHConfig, kind: &str) -> Result<Self> {
        let mixer = match kind {
            "full_attention" => NemotronHMtpMixer::Attention(NemotronHAttention::new(config)?),
            "moe" => NemotronHMtpMixer::MoE(NemotronHMoE::new(config, /* dense */ true)?),
            other => {
                return Err(Error::from_reason(format!(
                    "NemotronH MTP layer: unsupported block type '{other}'"
                )));
            }
        };
        let norm = RMSNorm::new(config.hidden_size as u32, Some(config.layer_norm_epsilon))?;
        Ok(Self { norm, mixer })
    }
}

/// The MTP predictor module.
pub struct NemotronHMtpModule {
    pub(crate) enorm: RMSNorm,
    pub(crate) hnorm: RMSNorm,
    pub(crate) eh_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) layers: Vec<NemotronHMtpLayer>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub layers: Vec<NemotronHMtpLayer>,
    pub(crate) final_layernorm: RMSNorm,
}

impl NemotronHMtpModule {
    /// Build the MTP module from config. Fails closed unless the checkpoint
    /// declares exactly the supported [attention, moe] pattern.
    pub fn new(config: &NemotronHConfig) -> Result<Self> {
        if config.n_mtp_layers != 1 {
            return Err(Error::from_reason(format!(
                "NemotronHMtpModule::new requires n_mtp_layers == 1, got {}",
                config.n_mtp_layers
            )));
        }
        let kinds = &config.mtp_layers_block_type;
        if kinds.len() != 2 || kinds[0] != "full_attention" || kinds[1] != "moe" {
            return Err(Error::from_reason(format!(
                "NemotronHMtpModule::new supports only the [attention, moe] MTP block pattern,                  got {:?}",
                kinds
            )));
        }
        let h = config.hidden_size as u32;
        let enorm = RMSNorm::new(h, Some(config.layer_norm_epsilon))?;
        let hnorm = RMSNorm::new(h, Some(config.layer_norm_epsilon))?;
        // eh_proj [hidden, 2*hidden], bias-free.
        let eh_proj = LinearProj::Standard(Linear::new(h * 2, h, Some(false))?);
        let layers = kinds
            .iter()
            .map(|kind| NemotronHMtpLayer::new(config, kind))
            .collect::<Result<Vec<_>>>()?;
        let final_layernorm = RMSNorm::new(h, Some(config.layer_norm_epsilon))?;
        Ok(Self {
            enorm,
            hnorm,
            eh_proj,
            layers,
            final_layernorm,
        })
    }

    /// Build a fresh per-layer cache slot for every MTP layer: one per entry of
    /// `config.mtp_layers_block_type`, in order — `full_attention` gets a flat
    /// [`KVCache`](crate::transformer::KVCache), `moe` is stateless. The stepper owns
    /// these for the whole turn and rewinds them by `trim`, never by snapshot.
    pub fn fresh_caches(config: &NemotronHConfig) -> Vec<NemotronHLayerCache> {
        config
            .mtp_layers_block_type
            .iter()
            .map(|kind| {
                if kind == "full_attention" {
                    NemotronHLayerCache::new_attention()
                } else {
                    NemotronHLayerCache::new_moe()
                }
            })
            .collect()
    }

    /// One MTP forward over `[1, L, hidden]` inputs, writing the head's OWN K/V into
    /// `caches`. `prev_hidden` holds the target's post-final-norm hiddens `h_p ..`,
    /// `prev_emb` the embeddings of the tokens ONE POSITION LATER — the vLLM EAGLE
    /// left-shift. Returns the draft hidden; the caller applies the shared lm_head.
    /// Attention is NoPE, so no position is threaded in.
    pub fn forward(
        &self,
        prev_hidden: &MxArray,
        prev_emb: &MxArray,
        caches: &mut [NemotronHLayerCache],
    ) -> Result<MxArray> {
        if caches.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "NemotronHMtpModule::forward: caches length {} != layers length {}",
                caches.len(),
                self.layers.len()
            )));
        }
        let e_norm = self.enorm.forward(prev_emb)?;
        let h_norm = self.hnorm.forward(prev_hidden)?;
        let concat = MxArray::concatenate(&e_norm, &h_norm, -1)?;
        let mut h = self.eh_proj.forward(&concat)?;

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            // Pre-norm residual: the skip connection carries the PRE-norm hidden.
            // Adding the normed value here would replace the residual stream with
            // its normalized self and corrupt the draft logits.
            let normed = layer.norm.forward(&h)?;
            let out = match &layer.mixer {
                NemotronHMtpMixer::Attention(attn) => {
                    let kv = cache.as_kv_cache_mut().ok_or_else(|| {
                        Error::from_reason(
                            "NemotronH MTP forward: attention layer needs an Attention cache slot",
                        )
                    })?;
                    attn.forward(&normed, None, Some(kv))?
                }
                NemotronHMtpMixer::MoE(moe) => moe.forward(&normed)?,
            };
            h = h.add(&out)?;
        }

        self.final_layernorm.forward(&h)
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use napi::bindgen_prelude::Result;

    use crate::array::MxArray;
    use crate::decode_profiler::DecodeProfiler;
    use crate::engine::adaptive_depth::{AdaptiveDepthPolicy, CycleStats};
    use crate::engine::mtp_turn::{MtpTurnArgs, run_mtp_turn};
    use crate::engine::params::ChatParams;
    use crate::engine::penalties::ReasoningTracker;
    use crate::models::nemotron_h::model::NemotronHInner;
    use crate::stream::Stream;

    pub struct MtpTurnArgsForTest<'a> {
        pub y: MxArray,
        pub depth: usize,
        pub params: &'a ChatParams,
        pub reasoning_tracker: &'a mut ReasoningTracker,
        pub profiler: &'a mut DecodeProfiler,
        pub max_new_tokens: i32,
        pub eos_id: u32,
        pub generated_tokens: &'a mut Vec<u32>,
        pub token_history: &'a mut Vec<u32>,
        pub finish_reason: &'a mut String,
        pub first_token_instant: &'a mut Option<Instant>,
        pub report_perf: bool,
        pub generation_stream: Stream,
        pub prompt_hidden: Option<MxArray>,
        pub prompt_hidden_ids: Option<Vec<u32>>,
        pub cancel_flag: Option<&'a AtomicBool>,
    }

    pub struct MtpTurnOutcomeForTest {
        pub desynced: bool,
        pub rollback_unemitted: usize,
    }

    pub fn run_mtp_turn_for_test<R: rand::Rng>(
        inner: &mut NemotronHInner,
        rng: &mut R,
        args: MtpTurnArgsForTest<'_>,
    ) -> Result<MtpTurnOutcomeForTest> {
        let outcome = run_mtp_turn(
            inner,
            rng,
            MtpTurnArgs {
                y: args.y,
                depth: args.depth,
                params: args.params,
                reasoning_tracker: args.reasoning_tracker,
                profiler: args.profiler,
                max_new_tokens: args.max_new_tokens,
                eos_id: args.eos_id,
                generated_tokens: args.generated_tokens,
                token_history: args.token_history,
                finish_reason: args.finish_reason,
                first_token_instant: args.first_token_instant,
                report_perf: args.report_perf,
                generation_stream: args.generation_stream,
                prompt_hidden: args.prompt_hidden,
                prompt_hidden_ids: args.prompt_hidden_ids,
                cancel_flag: args.cancel_flag,
            },
            None,
        )?;
        Ok(MtpTurnOutcomeForTest {
            desynced: outcome.desynced,
            rollback_unemitted: outcome.rollback_unemitted,
        })
    }

    pub struct CycleStatsForTest {
        pub depth: u8,
        pub committed: u32,
        pub wall_ns: u64,
    }

    pub struct AdaptiveDepthPolicyForTest(AdaptiveDepthPolicy);

    impl AdaptiveDepthPolicyForTest {
        pub fn new(initial_depth: u8) -> Self {
            Self(AdaptiveDepthPolicy::new(initial_depth))
        }

        pub fn pick_depth(&self) -> u8 {
            self.0.pick_depth()
        }

        pub fn record_cycle(&mut self, stats: CycleStatsForTest) {
            self.0.record_cycle(CycleStats {
                depth: stats.depth,
                committed: stats.committed,
                wall_ns: stats.wall_ns,
            });
        }
    }
}
