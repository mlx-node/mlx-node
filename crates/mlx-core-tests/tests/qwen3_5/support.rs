//! Shared helpers for the `qwen3_5` out-of-crate test suite.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_core::tokenizer::Qwen3Tokenizer;

/// WordLevel tokenizer covering the full tiny vocab (ids 0..16 as `t0`..`t15`)
/// so every decode over tiny-model output succeeds, written to a temp
/// `tokenizer.json` for `Qwen3Tokenizer::from_file`.
pub(crate) fn tiny_qwen_tokenizer() -> Arc<Qwen3Tokenizer> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "qwen35_tiny_tokenizer_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");
    let vocab = (0..16)
        .map(|i| format!("\"t{i}\": {i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {{
                "type": "WordLevel",
                "vocab": {{ {vocab} }},
                "unk_token": "t0"
            }}
        }}"#
    );
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, json).expect("write temp tokenizer.json");
    let tok = Qwen3Tokenizer::from_file(&path).expect("load temp tokenizer");
    let _ = std::fs::remove_dir_all(&dir);
    Arc::new(tok)
}
