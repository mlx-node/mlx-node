use mlx_core::models::rerank_checkpoint::UniqueMap;
use serde_json::Value;

#[test]
fn duplicate_header_and_index_keys_are_rejected() {
    assert!(serde_json::from_str::<UniqueMap<Value>>(r#"{"x":{},"x":{}}"#).is_err());
    assert!(serde_json::from_str::<UniqueMap<String>>(r#"{"x":"a","x":"b"}"#).is_err());
    assert!(serde_json::from_str::<UniqueMap<String>>(r#"{"x":"a","y":"b"}"#).is_ok());
}
