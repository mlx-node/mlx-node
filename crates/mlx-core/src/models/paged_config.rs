//! Shared block-paged KV cache options and raw `config.json` parsing.
//!
//! NAPI configs keep flat fields to preserve their TypeScript shape. Manual
//! loaders use the shared parsers without changing family-specific defaults;
//! Muse's serde-only `RawConfig` embeds this type with `#[serde(flatten)]`.

use serde_json::Value;

/// The flat block-paged KV cache options shared by every paged-capable model
/// family's `config.json` surface.
///
/// All fields are optional at the serde layer and presence is load-bearing —
/// `None` means "not configured", not "default value" — so keep resolving
/// through each family's own defaults.
///
/// Serde notes for future `#[serde(flatten)]` adopters: every field carries
/// `#[serde(default)]`, so the flattened struct never fails on absent keys,
/// and `Serialize` emits the keys inline at the flatten position (including
/// `null`s for `None`, matching the per-family declarations).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PagedCacheConfig {
    /// GPU memory budget for the paged KV pool in megabytes. Only consumed
    /// when `use_block_paged_cache` resolves on.
    #[serde(default)]
    pub paged_cache_memory_mb: Option<u32>,

    /// Paged block size in tokens. Universally read as `unwrap_or(16)`.
    #[serde(default)]
    pub paged_block_size: Option<u32>,

    /// Opt in/out of the block-paged KV adapter (`PagedKVCacheAdapter`).
    /// `None` defers to each family's load-time default (paged for every
    /// production family today); `Some(false)` selects the flat cache path.
    #[serde(default)]
    pub use_block_paged_cache: Option<bool>,

    /// Persist the family's paged cold-tier state (KV blocks plus per-family
    /// sidecars) to the SSD cold tier so warm prefixes survive restarts.
    /// Resolved against `MLX_PERSIST_PAGED_CACHE` by
    /// `crate::cold_tier::resolve_persist_cold`.
    #[serde(default)]
    pub persist_paged_cache: Option<bool>,
}

impl PagedCacheConfig {
    /// Shared `Some(explicit.unwrap_or(default))` policy behind each family's
    /// `resolve_use_block_paged_default`: an explicit `config.json` value
    /// always wins; absent resolves to the family default.
    pub fn resolve_use_paged_default(explicit: Option<bool>, default: bool) -> Option<bool> {
        Some(explicit.unwrap_or(default))
    }

    /// Parse the five keys from a raw `config.json` value.
    ///
    /// Mirrors the hand-rolled
    /// `raw.get(..).and_then(Value::as_u64).map(|v| v as u32)` / `as_bool`
    /// reads the manual-parse families use (gemma4, qwen3_5, qwen3_5_moe,
    /// nemotron_h): snake_case keys only, `as_u64` → `as u32` truncation on
    /// oversized numbers, `as_bool` strictness (non-bool → `None`).
    pub fn from_raw_json(raw: &Value) -> Self {
        Self {
            paged_cache_memory_mb: raw
                .get("paged_cache_memory_mb")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            paged_block_size: raw
                .get("paged_block_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            use_block_paged_cache: raw.get("use_block_paged_cache").and_then(Value::as_bool),
            persist_paged_cache: raw.get("persist_paged_cache").and_then(Value::as_bool),
        }
    }

    /// qwen3's dual-name variant of [`Self::from_raw_json`]: the snake_case
    /// key wins, then the camelCase alias, and numbers read via `as_i64`
    /// (not `as_u64`) before the `as u32` cast. The two conventions are NOT
    /// interchangeable — `as_i64` maps `-1` to `u32::MAX` where `as_u64`
    /// yields `None` — so each manual-parse site keeps the variant it already
    /// used.
    pub fn from_raw_json_camel_aliases(raw: &Value) -> Self {
        let number = |snake: &str, camel: &str| {
            raw.get(snake)
                .and_then(Value::as_i64)
                .or_else(|| raw.get(camel).and_then(Value::as_i64))
                .map(|v| v as u32)
        };
        let boolean = |snake: &str, camel: &str| {
            raw.get(snake)
                .and_then(Value::as_bool)
                .or_else(|| raw.get(camel).and_then(Value::as_bool))
        };
        Self {
            paged_cache_memory_mb: number("paged_cache_memory_mb", "pagedCacheMemoryMb"),
            paged_block_size: number("paged_block_size", "pagedBlockSize"),
            use_block_paged_cache: boolean("use_block_paged_cache", "useBlockPagedCache"),
            persist_paged_cache: boolean("persist_paged_cache", "persistPagedCache"),
        }
    }
}
