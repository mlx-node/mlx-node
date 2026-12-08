//! Released Qwen3 12-Hz capability contract, independent of checkpoint names.
use super::{config::ModelConfig, model::Options};
use napi::{Error, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VoiceMode {
    Preset,
    Reference,
    Description,
}

#[derive(Clone, Copy)]
pub struct Profile {
    pub voice: VoiceMode,
    pub instruct: bool,
}

pub fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|s| !s.trim().is_empty())
}

impl Profile {
    pub fn resolve(config: &ModelConfig) -> Self {
        let voice = match config.tts_model_type.as_str() {
            "base" => VoiceMode::Reference,
            "voice_design" => VoiceMode::Description,
            _ => VoiceMode::Preset,
        };
        Self {
            voice,
            instruct: config.tts_model_size.as_deref() == Some("1b7")
                && matches!(voice, VoiceMode::Preset | VoiceMode::Description),
        }
    }
    pub fn metadata(self) -> serde_json::Value {
        serde_json::json!([{
            "voice": match self.voice { VoiceMode::Preset => "preset", VoiceMode::Reference => "reference", VoiceMode::Description => "description" },
            "instruct": if self.instruct { "supported" } else { "unsupported" }
        }])
    }
    pub fn validate_model(self) -> Result<()> {
        if self.voice == VoiceMode::Description && !self.instruct {
            return Err(Error::from_reason(
                "Unknown VoiceDesign instruction profile",
            ));
        }
        Ok(())
    }
    pub fn validate(self, options: &Options) -> Result<()> {
        let valid = match self.voice {
            VoiceMode::Preset => {
                nonempty(options.voice.as_deref()).is_some()
                    && options.prepared_voice_id.is_none()
                    && options.voice_description.is_none()
            }
            VoiceMode::Reference => {
                nonempty(options.prepared_voice_id.as_deref()).is_some()
                    && options.voice.is_none()
                    && options.voice_description.is_none()
            }
            VoiceMode::Description => {
                nonempty(options.voice_description.as_deref()).is_some()
                    && options.voice.is_none()
                    && options.prepared_voice_id.is_none()
            }
        };
        if !valid {
            return Err(Error::from_reason(
                "Voice condition is incompatible with this TTS model",
            ));
        }
        if !self.instruct
            && (nonempty(options.instruct.as_deref()).is_some()
                || self.voice == VoiceMode::Description)
        {
            return Err(Error::from_reason(
                "Instruction control is unsupported by this TTS profile",
            ));
        }
        Ok(())
    }
}

/// VoiceDesign exposes two application concepts, but has one learned channel.
pub fn instruction(options: &Options) -> Option<String> {
    let parts: Vec<_> = [
        nonempty(options.voice_description.as_deref()),
        nonempty(options.instruct.as_deref()),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!parts.is_empty()).then(|| parts.join("\n"))
}
