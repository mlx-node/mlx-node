use mlx_tokenizer::{AddedToken, Tokenizer, TokenizerSpec, bpe_model_from_files, byte_level};
use napi::{Error, Result};
use std::path::Path;

pub struct TextTokenizer(Tokenizer);
impl TextTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        if path.join("tokenizer.json").is_file() {
            return Tokenizer::from_file(path.join("tokenizer.json"))
                .map(Self)
                .map_err(|e| Error::from_reason(e.to_string()));
        }
        let vocab = path.join("vocab.json");
        let merges = path.join("merges.txt");
        let model = bpe_model_from_files(&vocab, &merges, None)
            .map_err(|e| Error::from_reason(e.to_string()))?;
        // Qwen2 byte-level BPE pre-tokenization contract. Kept with the family
        // tokenizer rather than imposing a regex on other model families.
        let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let mut spec = TokenizerSpec::new(model).pre_tokenizer(serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": pattern },
                    "behavior": "Isolated",
                    "invert": false,
                },
                byte_level(false),
            ],
        }));
        let mut expected = Vec::new();
        let config: serde_json::Value =
            super::config::read_json(&path.join("tokenizer_config.json"))?;
        if let Some(tokens) = config
            .get("added_tokens_decoder")
            .and_then(|x| x.as_object())
        {
            let mut entries = tokens
                .iter()
                .map(|(id, data)| {
                    Ok((
                        id.parse::<u32>()
                            .map_err(|e| Error::from_reason(e.to_string()))?,
                        data,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            entries.sort_by_key(|(id, _)| *id);
            for (id, data) in entries {
                let content = data
                    .get("content")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| Error::from_reason("Added token has no content"))?;
                let flag = |name| data.get(name).and_then(|x| x.as_bool()).unwrap_or(false);
                let token = AddedToken::from(content, flag("special"))
                    .single_word(flag("single_word"))
                    .lstrip(flag("lstrip"))
                    .rstrip(flag("rstrip"))
                    .normalized(flag("normalized"));
                spec = spec.added_tokens([token]);
                expected.push((id, content));
            }
        }
        let tokenizer = spec
            .build()
            .map_err(|e| Error::from_reason(e.to_string()))?;
        for (id, content) in expected {
            if tokenizer.token_to_id(content) != Some(id) {
                return Err(Error::from_reason(format!(
                    "Tokenizer ID mismatch for {content}"
                )));
            }
        }
        Ok(Self(tokenizer))
    }
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        self.0
            .encode(text, false)
            .map(|e| e.ids().iter().map(|&id| id as i32).collect())
            .map_err(|e| Error::from_reason(e.to_string()))
    }
    pub fn encode_text(&self, text: &str) -> Result<Vec<i32>> {
        Ok(crate::tokenizer::encode_literal_text(&self.0, text)?
            .into_iter()
            .map(|id| id as i32)
            .collect())
    }
    pub fn encode_instruction(&self, text: &str) -> Result<Vec<i32>> {
        let mut ids = self.encode("<|im_start|>")?;
        ids.extend(self.encode_text(&format!("user\n{text}"))?);
        ids.extend(self.encode("<|im_end|>\n")?);
        Ok(ids)
    }
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_tokenizer(tokenizer: Tokenizer) -> Self {
        Self(tokenizer)
    }
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inner(&self) -> &Tokenizer {
        &self.0
    }
}
