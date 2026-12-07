use mlx_core::models::paged_config::PagedCacheConfig;
use serde_json::json;

/// Flattened into a surrounding struct, the five keys keep their flat
/// top-level position and absent keys deserialize to `None` — the exact
/// contract the per-family declarations have today.
#[test]
fn flatten_round_trips_inside_a_host_struct() {
    #[derive(Debug, serde::Serialize, serde::Deserialize)]
    struct Host {
        required: i32,
        #[serde(default)]
        other: Option<String>,
        #[serde(flatten)]
        paged: PagedCacheConfig,
    }

    // Absent keys -> all None, required sibling fields untouched.
    let host: Host = serde_json::from_str(r#"{"required": 1}"#).unwrap();
    assert_eq!(host.paged, PagedCacheConfig::default());
    // Present keys land on the flattened struct; unknown keys still ignored.
    let host: Host = serde_json::from_str(
        r#"{"required": 1, "use_block_paged_cache": true, "paged_block_size": 32,
            "paged_cache_memory_mb": 256, "persist_paged_cache": false,
            "paged_cache_initial_memory_mb": 64, "unknown_key": [1,2,3]}"#,
    )
    .unwrap();
    assert_eq!(
        host.paged,
        PagedCacheConfig {
            paged_cache_memory_mb: Some(256),
            paged_block_size: Some(32),
            use_block_paged_cache: Some(true),
            persist_paged_cache: Some(false),
        }
    );
    // Explicit nulls read as None, same as `#[serde(default)]` fields.
    let host: Host = serde_json::from_str(r#"{"required": 1, "paged_block_size": null}"#).unwrap();
    assert_eq!(host.paged.paged_block_size, None);
    // Serialization emits the keys inline at the flatten position.
    let json = serde_json::to_string(&host).unwrap();
    assert!(json.contains("\"paged_block_size\":null"));
    assert!(json.contains("\"use_block_paged_cache\":null"));
    assert!(!json.contains("\"paged\""));
}

/// `from_raw_json` preserves the manual-parse semantics: `as_u64` for
/// numbers (negatives and non-numbers -> `None`), `as_bool` for flags.
#[test]
fn from_raw_json_matches_manual_value_reads() {
    let raw = json!({
        "paged_cache_memory_mb": 512,
        "paged_block_size": 16,
        "use_block_paged_cache": false,
        "persist_paged_cache": true,
        "paged_cache_initial_memory_mb": 128,
    });
    let paged = PagedCacheConfig::from_raw_json(&raw);
    assert_eq!(paged.paged_cache_memory_mb, Some(512));
    assert_eq!(paged.paged_block_size, Some(16));
    assert_eq!(paged.use_block_paged_cache, Some(false));
    assert_eq!(paged.persist_paged_cache, Some(true));

    // Strict reads: wrong types and negatives land on `None`.
    let raw = json!({
        "paged_cache_memory_mb": -1,
        "paged_block_size": "16",
        "use_block_paged_cache": 1,
        "persist_paged_cache": "yes",
    });
    assert_eq!(
        PagedCacheConfig::from_raw_json(&raw),
        PagedCacheConfig::default()
    );
    assert_eq!(
        PagedCacheConfig::from_raw_json(&json!({})),
        PagedCacheConfig::default()
    );
}

/// The camel-alias variant preserves qwen3's snake-first precedence and
/// its `as_i64` number reads (so `-1` wraps to `u32::MAX` as today).
#[test]
fn from_raw_json_camel_aliases_preserves_qwen3_convention() {
    let raw = json!({
        "use_block_paged_cache": false,
        "useBlockPagedCache": true,
        "pagedBlockSize": 32,
        "paged_cache_memory_mb": -1,
    });
    let paged = PagedCacheConfig::from_raw_json_camel_aliases(&raw);
    assert_eq!(paged.use_block_paged_cache, Some(false), "snake wins");
    assert_eq!(paged.paged_block_size, Some(32), "camel fallback");
    assert_eq!(paged.paged_cache_memory_mb, Some(u32::MAX), "as_i64 wrap");
}

#[test]
fn resolve_use_paged_default_applies_caller_default() {
    assert_eq!(
        PagedCacheConfig::resolve_use_paged_default(None, true),
        Some(true)
    );
    assert_eq!(
        PagedCacheConfig::resolve_use_paged_default(Some(false), true),
        Some(false)
    );
}
