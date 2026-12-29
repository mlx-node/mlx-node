//! ChatML prompt encoding and tokenizer helpers for Fish Audio S2-Pro.

use std::path::Path;

use mlx_tokenizer::Tokenizer;
use napi::{Error, Result};

use crate::array::MxArray;

pub const IM_START_TOKEN: &str = "<|im_start|>";
pub const IM_END_TOKEN: &str = "<|im_end|>";
pub const MODALITY_TEXT_TOKEN: &str = "<|text|>";
pub const MODALITY_VOICE_TOKEN: &str = "<|voice|>";
pub const MODALITY_INTERLEAVE_TOKEN: &str = "<|interleave|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    Text,
    Voice,
    Interleave,
}

impl Modality {
    pub fn token(self) -> &'static str {
        match self {
            Self::Text => MODALITY_TEXT_TOKEN,
            Self::Voice => MODALITY_VOICE_TOKEN,
            Self::Interleave => MODALITY_INTERLEAVE_TOKEN,
        }
    }
}

/// Wrapper around HuggingFace `mlx_tokenizer::Tokenizer` for Fish S2-Pro.
pub struct FishTokenizer {
    inner: Tokenizer,
    im_start_id: i32,
    im_end_id: i32,
    voice_id: i32,
}

impl FishTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to load Fish S2-Pro tokenizer {}: {e}",
                tok_path.display()
            ))
        })?;
        Self::from_tokenizer(tokenizer)
    }

    pub fn from_tokenizer(tokenizer: Tokenizer) -> Result<Self> {
        let lookup = |tok: &str| -> Result<i32> {
            let id = tokenizer.token_to_id(tok).ok_or_else(|| {
                Error::from_reason(format!(
                    "Fish S2-Pro tokenizer is missing required token {tok}"
                ))
            })?;
            i32::try_from(id)
                .map_err(|_| Error::from_reason(format!("Token ID overflow for {tok}")))
        };
        let im_start_id = lookup(IM_START_TOKEN)?;
        let im_end_id = lookup(IM_END_TOKEN)?;
        let voice_id = lookup(MODALITY_VOICE_TOKEN)?;
        Ok(Self {
            inner: tokenizer,
            im_start_id,
            im_end_id,
            voice_id,
        })
    }

    pub fn im_start_id(&self) -> i32 {
        self.im_start_id
    }

    pub fn im_end_id(&self) -> i32 {
        self.im_end_id
    }

    pub fn voice_id(&self) -> i32 {
        self.voice_id
    }

    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.inner
            .token_to_id(token)
            .and_then(|id| i32::try_from(id).ok())
    }

    /// Encode trusted ChatML framing text so special control tokens (`<|im_start|>`,
    /// `<|im_end|>`, `<|voice|>`, etc.) map to their single special token IDs.
    pub fn encode_control(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::from_reason(format!("Tokenizer encode failed: {e}")))?;
        Ok(enc.ids().iter().map(|&id| id as i32).collect())
    }

    /// Encode caller-supplied text (target speech, reference transcript, style
    /// instruction) while neutralizing added control tokens so user text cannot
    /// forge turn boundaries. Inline prosody tags (`[laugh]`, `[sigh]`) and
    /// speaker tags (`<|speaker:0|>`) are ordinary vocabulary pieces and remain intact.
    pub fn encode_literal(&self, text: &str) -> Result<Vec<i32>> {
        Ok(crate::tokenizer::encode_literal_text(&self.inner, text)?
            .into_iter()
            .map(|id| id as i32)
            .collect())
    }
}

#[derive(Clone, Debug)]
pub enum PromptPart {
    /// Trusted framing text (may contain ChatML tokens).
    ControlText(String),
    /// Caller-provided literal text (prosody tags like `[laugh]` preserved; special control tokens neutralized).
    LiteralText(String),
    /// Quantized audio codes stored row-major `[num_codebooks, num_frames]`.
    Vq {
        codes: Vec<i32>,
        num_codebooks: usize,
        num_frames: usize,
    },
}

#[derive(Clone, Debug)]
pub struct PromptMessage {
    pub role: String,
    pub parts: Vec<PromptPart>,
    pub add_im_start: bool,
    pub add_im_end: bool,
    pub modality: Option<Modality>,
}

/// A reference voice prompt slice `(transcript, codes_row_major, num_codebooks, num_frames)`.
pub struct ReferenceVoiceSlice<'a> {
    pub transcript: &'a str,
    pub codes: &'a [i32],
    pub num_codebooks: usize,
    pub num_frames: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Conversation {
    pub messages: Vec<PromptMessage>,
}

/// Encoded `[1, num_codebooks + 1, seq_len]` i32 prompt tensor in row-major CPU storage.
#[derive(Clone, Debug)]
pub struct EncodedPrompt {
    pub data: Vec<i32>,
    pub num_codebooks: usize,
    pub seq_len: usize,
}

impl EncodedPrompt {
    pub fn to_mx_array(&self) -> Result<MxArray> {
        MxArray::from_int32(
            &self.data,
            &[1, (self.num_codebooks + 1) as i64, self.seq_len as i64],
        )
    }

    /// Borrow row `row` (`0` = text/semantic IDs, `1..=num_codebooks` = VQ codes).
    pub fn row(&self, row: usize) -> Option<&[i32]> {
        if row > self.num_codebooks {
            return None;
        }
        let start = row * self.seq_len;
        Some(&self.data[start..start + self.seq_len])
    }
}

impl Conversation {
    pub fn new() -> Self {
        Self {
            messages: Vec::new(),
        }
    }

    pub fn push(&mut self, message: PromptMessage) {
        self.messages.push(message);
    }

    /// Build the system-message base conversation matching `fish_speech.py::_build_conversation`.
    pub fn build_base(
        references: &[ReferenceVoiceSlice<'_>],
        instruct: Option<&str>,
    ) -> Result<Self> {
        let style_instruction = instruct.map(str::trim).filter(|s| !s.is_empty());
        let mut system_parts = Vec::new();

        if !references.is_empty() {
            let num_codebooks = references[0].num_codebooks;
            let mut total_frames = 0usize;
            for r in references {
                if r.num_codebooks != num_codebooks
                    || r.codes.len() != r.num_codebooks * r.num_frames
                {
                    return Err(Error::from_reason(
                        "Reference voice VQ codes have mismatched shape",
                    ));
                }
                total_frames = total_frames
                    .checked_add(r.num_frames)
                    .ok_or_else(|| Error::from_reason("Reference frames overflow"))?;
            }
            let mut merged_codes = vec![0i32; num_codebooks * total_frames];
            let mut frame_cursor = 0usize;
            let mut tagged_texts = Vec::with_capacity(references.len());
            for (idx, r) in references.iter().enumerate() {
                if r.transcript.contains("<|speaker:") {
                    tagged_texts.push(r.transcript.to_string());
                } else {
                    tagged_texts.push(format!("<|speaker:{idx}|>{}", r.transcript));
                }
                for cb in 0..num_codebooks {
                    let src = &r.codes[cb * r.num_frames..(cb + 1) * r.num_frames];
                    let dst_start = cb * total_frames + frame_cursor;
                    merged_codes[dst_start..dst_start + r.num_frames].copy_from_slice(src);
                }
                frame_cursor += r.num_frames;
            }

            system_parts.push(PromptPart::ControlText(
                "convert the provided text to speech reference to the following:\n\n".to_string(),
            ));
            if let Some(style) = style_instruction {
                system_parts.push(PromptPart::ControlText("Style instruction: ".to_string()));
                system_parts.push(PromptPart::LiteralText(style.to_string()));
                system_parts.push(PromptPart::ControlText("\n\n".to_string()));
            }
            system_parts.push(PromptPart::ControlText("Text:\n".to_string()));
            system_parts.push(PromptPart::LiteralText(tagged_texts.join("\n")));
            system_parts.push(PromptPart::ControlText("\n\nSpeech:\n".to_string()));
            system_parts.push(PromptPart::Vq {
                codes: merged_codes,
                num_codebooks,
                num_frames: total_frames,
            });
        } else {
            system_parts.push(PromptPart::ControlText(
                "convert the provided text to speech".to_string(),
            ));
            if let Some(style) = style_instruction {
                system_parts.push(PromptPart::ControlText(
                    "\n\nStyle instruction: ".to_string(),
                ));
                system_parts.push(PromptPart::LiteralText(style.to_string()));
            }
        }

        let mut conv = Self::new();
        conv.push(PromptMessage {
            role: "system".to_string(),
            parts: system_parts,
            add_im_start: true,
            add_im_end: true,
            modality: None,
        });
        Ok(conv)
    }

    pub fn push_user_text(&mut self, text: impl Into<String>) {
        self.push(PromptMessage {
            role: "user".to_string(),
            parts: vec![PromptPart::LiteralText(text.into())],
            add_im_start: true,
            add_im_end: true,
            modality: None,
        });
    }

    pub fn push_assistant_voice_open(&mut self) {
        self.push(PromptMessage {
            role: "assistant".to_string(),
            parts: Vec::new(),
            add_im_start: true,
            add_im_end: false,
            modality: Some(Modality::Voice),
        });
    }

    pub fn push_assistant_voice_turn(
        &mut self,
        codes: Vec<i32>,
        num_codebooks: usize,
        num_frames: usize,
    ) {
        self.push(PromptMessage {
            role: "assistant".to_string(),
            parts: vec![PromptPart::Vq {
                codes,
                num_codebooks,
                num_frames,
            }],
            add_im_start: true,
            add_im_end: true,
            modality: Some(Modality::Voice),
        });
    }

    /// Encode the conversation into the `[1, num_codebooks + 1, T]` i32 tensor format.
    pub fn encode_for_inference(
        &self,
        tokenizer: &FishTokenizer,
        semantic_start_token_id: i32,
        num_codebooks: usize,
    ) -> Result<EncodedPrompt> {
        enum Segment<'a> {
            Tokens(Vec<i32>),
            Vq { codes: &'a [i32], num_frames: usize },
        }

        let mut segments: Vec<Segment<'_>> = Vec::new();
        for message in &self.messages {
            if message.add_im_start {
                let mod_tok = message.modality.map(Modality::token).unwrap_or("");
                let header = format!("{IM_START_TOKEN}{}\n{mod_tok}", message.role);
                segments.push(Segment::Tokens(tokenizer.encode_control(&header)?));
            }
            for part in &message.parts {
                match part {
                    PromptPart::ControlText(s) => {
                        segments.push(Segment::Tokens(tokenizer.encode_control(s)?));
                    }
                    PromptPart::LiteralText(s) => {
                        segments.push(Segment::Tokens(tokenizer.encode_literal(s)?));
                    }
                    PromptPart::Vq {
                        codes,
                        num_codebooks: cb,
                        num_frames,
                    } => {
                        if *cb != num_codebooks || codes.len() != (*cb) * (*num_frames) {
                            return Err(Error::from_reason(format!(
                                "VQPart codebook mismatch: expected {num_codebooks} books, got {cb} (len={}, frames={num_frames})",
                                codes.len()
                            )));
                        }
                        segments.push(Segment::Vq {
                            codes,
                            num_frames: *num_frames,
                        });
                    }
                }
            }
            if message.add_im_end {
                let footer = format!("{IM_END_TOKEN}\n");
                segments.push(Segment::Tokens(tokenizer.encode_control(&footer)?));
            }
        }

        let seq_len: usize = segments
            .iter()
            .map(|seg| match seg {
                Segment::Tokens(v) => v.len(),
                Segment::Vq { num_frames, .. } => *num_frames,
            })
            .sum();
        if seq_len == 0 {
            return Err(Error::from_reason("Conversation produced an empty prompt"));
        }

        let rows = num_codebooks + 1;
        let mut data = vec![0i32; rows * seq_len];
        let mut cursor = 0usize;
        for seg in segments {
            match seg {
                Segment::Tokens(toks) => {
                    let n = toks.len();
                    data[cursor..cursor + n].copy_from_slice(&toks);
                    cursor += n;
                }
                Segment::Vq { codes, num_frames } => {
                    for t in 0..num_frames {
                        data[cursor + t] = codes[t] + semantic_start_token_id;
                    }
                    for cb in 0..num_codebooks {
                        let dst = (1 + cb) * seq_len + cursor;
                        let src = cb * num_frames;
                        data[dst..dst + num_frames].copy_from_slice(&codes[src..src + num_frames]);
                    }
                    cursor += num_frames;
                }
            }
        }

        Ok(EncodedPrompt {
            data,
            num_codebooks,
            seq_len,
        })
    }
}

/// Hand-written scanner splitting text on `<|speaker:<digits>|>` tags (no regex).
///
/// Mirrors `mlx_audio_s2pro/prompt.py::split_text_by_speaker`: returns an empty
/// vector when no speaker tag is present, otherwise returns each speaker turn
/// beginning with its `<|speaker:N|>` tag.
pub fn split_text_by_speaker(text: &str) -> Vec<String> {
    const PREFIX: &str = "<|speaker:";
    let bytes = text.as_bytes();
    let mut tag_spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(rel) = text[i..].find(PREFIX) {
            let start = i + rel;
            let digits_start = start + PREFIX.len();
            let mut j = digits_start;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > digits_start && j + 1 < bytes.len() && &bytes[j..j + 2] == b"|>" {
                let end = j + 2;
                tag_spans.push((start, end));
                i = end;
            } else {
                i = digits_start;
            }
        } else {
            break;
        }
    }

    if tag_spans.is_empty() {
        return Vec::new();
    }

    let mut turns = Vec::with_capacity(tag_spans.len());
    for idx in 0..tag_spans.len() {
        let (start, _) = tag_spans[idx];
        let next_start = tag_spans.get(idx + 1).map_or(text.len(), |&(s, _)| s);
        let slice = text[start..next_start].trim();
        if !slice.is_empty() {
            turns.push(slice.to_string());
        }
    }
    turns
}

/// Group speaker turns into batches bounded by speaker count and UTF-8 byte length.
pub fn group_turns_into_batches(
    turns: &[String],
    max_speakers: usize,
    max_bytes: usize,
) -> Vec<String> {
    if turns.is_empty() {
        return Vec::new();
    }
    let max_speakers = max_speakers.max(1);
    let mut batches = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut current_bytes = 0usize;

    for turn in turns {
        let turn_bytes = turn.len();
        let would_exceed_speakers = current.len() >= max_speakers;
        let would_exceed_bytes = !current.is_empty() && current_bytes + turn_bytes > max_bytes;
        if would_exceed_speakers || would_exceed_bytes {
            batches.push(current.join("\n"));
            current.clear();
            current.push(turn.as_str());
            current_bytes = turn_bytes;
        } else {
            current.push(turn.as_str());
            current_bytes += turn_bytes;
        }
    }
    if !current.is_empty() {
        batches.push(current.join("\n"));
    }
    batches
}

/// Split generation text into batches, returning `[text]` when no speaker tags appear.
pub fn split_generation_text(text: &str, chunk_length: usize) -> Vec<String> {
    let turns = split_text_by_speaker(text);
    if turns.is_empty() {
        vec![text.to_string()]
    } else {
        group_turns_into_batches(&turns, 5, chunk_length)
    }
}
