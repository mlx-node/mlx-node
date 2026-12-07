use mlx_core::array::memory::{
    FreeReleasedSources, PAGED_PREFILL_CHUNK_SIZE_DEFAULT,
    PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT, TEST_CLEAR_CACHE_CALLS, materialize_weights,
    parse_chunk_size, parse_privacy_filter_cache_clear_interval,
    should_clear_for_privacy_filter_call,
};
use mlx_core::array::{DType, MxArray};

/// The empty pass still mints a witness — nothing was read off disk, so its
/// counts must be zero. `cold_tier::build_model_fingerprint` keys its
/// fail-safe on exactly this value: without it, an
/// `materialize_weights(&[])?` placed above a cold-tier attach would satisfy
/// the compile-time ordering gate while materializing nothing.
#[test]
fn empty_materialize_yields_a_zero_witness() {
    let witness = materialize_weights(&[]).expect("empty materialize cannot fail");
    assert_eq!(
        (witness.arrays(), witness.bytes()),
        (0, 0),
        "an empty pass read no shard bytes, so its witness must not claim coverage"
    );
}

#[test]
fn materialize_frees_sources_only_under_the_guard() {
    let clears = |guard: bool| {
        let _free = guard.then(|| FreeReleasedSources::enable(true));
        let a = MxArray::zeros(&[8], Some(DType::Float32)).unwrap();
        let lazy = a.add(&a).unwrap();
        let before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        materialize_weights(&[&lazy]).unwrap();
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) - before
    };
    assert_eq!(clears(false), 0, "lazy-map materialize cleared the cache");
    assert_eq!(clears(true), 1, "preload materialize kept the cache");
    assert_eq!(clears(false), 0, "guard leaked past its scope");
}

/// The witness has to describe the pass truthfully: a witness that
/// under-reports (or reports zero for a real pass) would make the
/// fingerprint's fail-safe fire on a healthy load, and one that over-reports
/// would let the empty pass through.
#[test]
fn witness_counts_every_array_and_byte() {
    let arrays = [
        MxArray::zeros(&[8], Some(DType::Float32)).expect("zeros f32[8]"),
        MxArray::zeros(&[4, 4], Some(DType::BFloat16)).expect("zeros bf16[4,4]"),
        MxArray::zeros(&[3], Some(DType::Float32)).expect("zeros f32[3]"),
    ];
    let expected_bytes: u64 = arrays.iter().map(|a| a.nbytes() as u64).sum();
    assert!(expected_bytes > 0, "fixture must hold real bytes");

    let refs: Vec<&MxArray> = arrays.iter().collect();
    let witness = materialize_weights(&refs).expect("materialize of tiny arrays");

    assert_eq!(
        witness.arrays(),
        arrays.len(),
        "witness must count every array"
    );
    assert_eq!(
        witness.bytes(),
        expected_bytes,
        "witness must count every materialized byte"
    );
}

/// The VLM loaders materialize twice (text, then vision) and hand ONE
/// witness to `build_model_fingerprint`. Shadowing the first with the
/// second would leave that function's zero-coverage fail-safe describing
/// only the vision tensors on a vision-bearing checkpoint.
///
/// Catches, verified by mutation: replacing `weights_resident.and(..)` with
/// the bare vision witness at either loader — the combined counts below
/// then read as the second pass alone.
#[test]
fn combining_two_passes_counts_both() {
    let text = [MxArray::zeros(&[8], Some(DType::Float32)).expect("zeros f32[8]")];
    let vision = [MxArray::zeros(&[4, 4], Some(DType::BFloat16)).expect("zeros bf16[4,4]")];
    let text_refs: Vec<&MxArray> = text.iter().collect();
    let vision_refs: Vec<&MxArray> = vision.iter().collect();

    let text_witness = materialize_weights(&text_refs).expect("text pass");
    let vision_witness = materialize_weights(&vision_refs).expect("vision pass");
    let text_bytes = text_witness.bytes();
    let vision_bytes = vision_witness.bytes();
    assert!(text_bytes > 0 && vision_bytes > 0, "both passes read bytes");

    let combined = text_witness.and(vision_witness);
    assert_eq!(
        combined.arrays(),
        2,
        "combined witness must count both passes"
    );
    assert_eq!(
        combined.bytes(),
        text_bytes + vision_bytes,
        "combined witness must count both passes' bytes"
    );

    // An empty second pass must not erase the first pass's coverage — that
    // is what makes the fail-safe survive a text-only checkpoint.
    let text_only = materialize_weights(&text_refs)
        .expect("text pass")
        .and(materialize_weights(&[]).expect("empty pass"));
    assert_eq!(text_only.bytes(), text_bytes);
}

#[test]
fn parse_chunk_size_returns_default_when_env_unset() {
    assert_eq!(parse_chunk_size(None), PAGED_PREFILL_CHUNK_SIZE_DEFAULT);
}

#[test]
fn parse_chunk_size_returns_default_when_empty_string() {
    assert_eq!(
        parse_chunk_size(Some("".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
}

#[test]
fn parse_chunk_size_returns_default_when_non_integer() {
    assert_eq!(
        parse_chunk_size(Some("abc".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
}

#[test]
fn parse_chunk_size_returns_default_when_negative() {
    assert_eq!(
        parse_chunk_size(Some("-1".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
    assert_eq!(
        parse_chunk_size(Some("-1024".to_string())),
        PAGED_PREFILL_CHUNK_SIZE_DEFAULT
    );
}

#[test]
fn parse_chunk_size_zero_is_zero() {
    assert_eq!(parse_chunk_size(Some("0".to_string())), 0);
}

#[test]
fn parse_chunk_size_positive_returns_value() {
    assert_eq!(parse_chunk_size(Some("1024".to_string())), 1024);
    assert_eq!(parse_chunk_size(Some("256".to_string())), 256);
}

#[test]
fn parse_chunk_size_trims_whitespace() {
    assert_eq!(parse_chunk_size(Some("  512  ".to_string())), 512);
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_env_unset() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(None),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_empty_string() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_non_integer() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("abc".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_returns_default_when_zero_or_negative() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("0".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("-8".to_string())),
        PRIVACY_FILTER_CACHE_CLEAR_INTERVAL_DEFAULT
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_positive_returns_value() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("32".to_string())),
        32
    );
}

#[test]
fn parse_privacy_filter_cache_clear_interval_trims_whitespace() {
    assert_eq!(
        parse_privacy_filter_cache_clear_interval(Some("  16  ".to_string())),
        16
    );
}

#[test]
fn should_clear_for_privacy_filter_call_fires_on_multiples_of_interval() {
    let interval = 8;
    for call in 1..8 {
        assert!(
            !should_clear_for_privacy_filter_call(call, interval),
            "call {call} should not clear at interval {interval}"
        );
    }
    assert!(should_clear_for_privacy_filter_call(8, interval));
    for call in 9..16 {
        assert!(
            !should_clear_for_privacy_filter_call(call, interval),
            "call {call} should not clear at interval {interval}"
        );
    }
    assert!(should_clear_for_privacy_filter_call(16, interval));
}

#[test]
fn should_clear_for_privacy_filter_call_never_fires_for_nonpositive_interval() {
    for call in 1..20 {
        assert!(!should_clear_for_privacy_filter_call(call, 0));
        assert!(!should_clear_for_privacy_filter_call(call, -1));
    }
}
