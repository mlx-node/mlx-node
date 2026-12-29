use std::path::Path;

use serde_json::{Map, Value, json};
use tokenizers::vocab::AddedToken;

use crate::{Result, Tokenizer};

/// A `tokenizer.json` under construction.
///
/// A loaded [`Tokenizer`] is read-only, so a tokenizer that has no `tokenizer.json`, or that needs
/// more added tokens, is described here first and loaded once.
#[derive(Clone, Debug)]
pub struct TokenizerSpec(Map<String, Value>);

impl TokenizerSpec {
    /// A tokenizer around the `model` section of a `tokenizer.json`, with no other component.
    pub fn new(model: Value) -> Self {
        Self(Map::from_iter([
            ("version".to_owned(), json!("1.0")),
            ("added_tokens".to_owned(), json!([])),
            ("model".to_owned(), model),
        ]))
    }

    /// Start from the bytes of an existing `tokenizer.json`.
    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Self> {
        Ok(Self(serde_json::from_slice(bytes.as_ref())?))
    }

    pub fn normalizer(self, normalizer: Value) -> Self {
        self.with("normalizer", normalizer)
    }

    pub fn pre_tokenizer(self, pre_tokenizer: Value) -> Self {
        self.with("pre_tokenizer", pre_tokenizer)
    }

    pub fn post_processor(self, post_processor: Value) -> Self {
        self.with("post_processor", post_processor)
    }

    pub fn decoder(self, decoder: Value) -> Self {
        self.with("decoder", decoder)
    }

    pub fn truncation(self, truncation: Value) -> Self {
        self.with("truncation", truncation)
    }

    pub fn padding(self, padding: Value) -> Self {
        self.with("padding", padding)
    }

    /// Append added tokens. A token that the model vocabulary holds keeps that id. Any other token
    /// takes the next id after the vocabulary and the added tokens before it.
    pub fn added_tokens(mut self, tokens: impl IntoIterator<Item = AddedToken>) -> Self {
        // Out of the map, because the map changes below. A clone of the vocabulary is slow.
        let model = self.0.remove("model").unwrap_or_default();
        let vocab = &model["vocab"];
        let model_id = |content: &str| match vocab {
            Value::Object(vocab) => vocab.get(content).and_then(Value::as_u64),
            Value::Array(vocab) => vocab
                .iter()
                .position(|entry| entry[0] == content)
                .map(|id| id as u64),
            _ => None,
        };
        let model_size = match vocab {
            Value::Object(vocab) => vocab.len() as u64,
            Value::Array(vocab) => vocab.len() as u64,
            _ => 0,
        };
        let entry = self.0.entry("added_tokens").or_insert_with(|| json!([]));
        if entry.is_null() {
            *entry = json!([]);
        }
        let Value::Array(added) = entry else {
            return self.with("model", model);
        };
        let id_of = |entry: &Value| entry["id"].as_u64();
        let mut next_id = added
            .iter()
            .filter_map(id_of)
            .map(|id| id + 1)
            .fold(model_size, u64::max);
        for token in tokens {
            let known = added
                .iter()
                .position(|entry| entry["content"] == token.content.as_str());
            let id = known
                .and_then(|at| id_of(&added[at]))
                .or_else(|| model_id(&token.content))
                .unwrap_or_else(|| {
                    next_id += 1;
                    next_id - 1
                });
            let entry = json!({
                "id": id,
                "content": token.content,
                "single_word": token.single_word,
                "lstrip": token.lstrip,
                "rstrip": token.rstrip,
                "normalized": token.normalized,
                "special": token.special,
            });
            match known {
                Some(at) => added[at] = entry,
                None => added.push(entry),
            }
        }
        self.with("model", model)
    }

    /// The bytes of the `tokenizer.json`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&self.0)?)
    }

    pub fn build(self) -> Result<Tokenizer> {
        Tokenizer::from_bytes(self.to_bytes()?)
    }

    fn with(mut self, key: &str, value: Value) -> Self {
        self.0.insert(key.to_owned(), value);
        self
    }
}

/// The `ByteLevel` component of a `tokenizer.json`, for a pre-tokenizer, post-processor or
/// decoder. `use_regex` cuts words with the GPT-2 pattern.
pub fn byte_level(use_regex: bool) -> Value {
    json!({
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": use_regex,
    })
}

/// The BPE `model` section from a `vocab.json` and a `merges.txt`.
pub fn bpe_model_from_files(vocab: &Path, merges: &Path, unk_token: Option<&str>) -> Result<Value> {
    let vocab: Value = serde_json::from_slice(&std::fs::read(vocab)?)?;
    let merges: Vec<Value> = std::fs::read_to_string(merges)?
        .lines()
        .filter(|line| !line.starts_with("#version"))
        .map(|line| match line.split(' ').collect::<Vec<_>>()[..] {
            [left, right] => Ok(json!([left, right])),
            _ => Err(format!("not a merge of two tokens: {line:?}")),
        })
        .collect::<std::result::Result<_, _>>()?;
    Ok(json!({
        "type": "BPE",
        "vocab": vocab,
        "merges": merges,
        "unk_token": unk_token,
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": false,
    }))
}
