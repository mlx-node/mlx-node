//! Streaming Audio Turn Detection (`fishaudio/realtime1-mini-atd`, `model_type = "fish_atd"`).
//!
//! Combines the shared Fish Audio non-centered log-mel frontend and causal sliding-window
//! RoPE audio encoder (`crate::models::fish_audio`) with a 32-layer hybrid Gated DeltaNet
//! and full-attention Qwen3.5 backbone (`crate::models::qwen3_5`), plus the deployed
//! 3-stage streaming decode chain ([`TwoChunkAggregator`], [`TurnStateMachine`], and
//! [`SessionResetPolicy`]).

pub mod config;
pub mod decode_chain;
pub mod model;
pub mod runtime;

pub use config::{FishAtdConfig, FishAtdDecodeDefaults, FishAtdStateTokenIds, FishAtdTurnConfig};
pub use decode_chain::{
    AggregatorParams, BACKGROUND_TOKENS, BG_SILENT, BG_SPEAK, BG_THIRD_PARTY, CLASS_BACKGROUND,
    DEFAULT_VOICE_REARM, EV_BACKCHANNEL, EV_EAGER, EV_RESUMED, EV_TAKEN, EV_TURN_END, EVENT_TOKENS,
    HARD_RESET_CHUNKS, RESET_QUIET_CHUNKS, SOFT_RESET_CHUNKS, STATE_IDLE, STATE_PLAYING,
    SessionReset, SessionResetPolicy, TURN_TOKEN_ORDER, TurnStateMachine, TwoChunkAggregator,
    VOICE_TOKENS, class_background, is_background_token, is_event_token, is_voice_token,
};
pub use model::{FishAtdChunkOutput, FishAtdSessionConfig};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use model::{FishAtdInner, FishAtdSessionState};
pub use runtime::{FishAtdChunkResult, FishAtdModel, FishAtdSession, FishAtdSessionOptions};
