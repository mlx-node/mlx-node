pub(crate) use mlx_core::models::qwen3_5::dflash2_state::replay::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::engine::gen_prompt::replay_point;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::session::SESSION_PRESERVE_THINKING;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::types::ChatConfig;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::trace::{
    self, Hit, HitKind, LedgerTurn, LiveView, StateDesign, StoreView, TurnLedger, TurnObservation,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
#[allow(unused_imports)]
pub(crate) use serde::{Deserialize, Serialize};

mod tests {
    use super::*;

    const IM_END: u32 = 7;

    #[test]
    fn history_keeps_the_generated_rows_before_im_end() {
        let prompt = [1, 2, 3];
        let next = [1, 2, 3, 40, 41, IM_END, 9, 1, 2];
        let (history, generated) = history(&prompt, Some(&next), Some(IM_END));
        assert_eq!(history, [1, 2, 3, 40, 41]);
        assert_eq!(generated, Some(2));
    }

    #[test]
    fn history_is_the_prompt_when_the_next_prompt_does_not_extend_it() {
        let prompt = [1, 2, 3];
        for next in [
            None,
            Some(&[1, 2, 4, 40, IM_END][..]),
            Some(&[1, 2, 3, 40, 41][..]),
        ] {
            let (history, generated) = history(&prompt, next, Some(IM_END));
            assert_eq!(history, prompt);
            assert_eq!(generated, None);
        }
    }

    fn unrecorded(label: &str, prompt_tokens: usize) -> RecordedRequest {
        RecordedRequest {
            label: label.to_string(),
            session: None,
            messages: Vec::new(),
            tools: None,
            reasoning_effort: None,
            prompt_tokens: Some(prompt_tokens),
        }
    }

    #[test]
    fn unrecorded_requests_share_no_block() {
        let tokenizer = mlx_core::tokenizer::audio_test_tokenizer();
        let requests = [unrecorded("x", 40), unrecorded("y", 40)];
        let turns = replay(&tokenizer, 16, &requests).unwrap();
        assert_eq!(turns.len(), 2);
        for (turn, label) in turns.iter().zip(["x", "y"]) {
            assert_eq!(turn.label, label);
            assert_eq!(turn.miss_reason, "extra_request");
            assert_eq!((turn.prompt_tokens, turn.prefilled_tokens), (40, 40));
            assert_eq!((turn.hit_tokens, turn.shadow_hit), (0, 0));
        }
        assert!(replay(&tokenizer, 16, &[unrecorded("z", 0)]).is_err());
    }
}
