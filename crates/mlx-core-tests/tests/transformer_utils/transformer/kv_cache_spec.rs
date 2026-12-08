use mlx_core::transformer::kv_cache_spec::{
    AttentionKind, KVCacheCoordinator, KVCacheCoordinatorError, KVCacheDType,
    KVCachePhysicalLayout, KVCacheSpecError, LayerKVCacheSpec, derive_layer_kv_cache_routes,
    group_layer_kv_cache_specs, validate_layer_kv_cache_specs,
};

fn layout(block_size: u32) -> KVCachePhysicalLayout {
    KVCachePhysicalLayout::new(block_size, 4, 128, KVCacheDType::BFloat16)
}

#[test]
fn physical_layout_compatibility_is_exact() {
    let a = layout(16);
    let b = layout(16);
    let c = KVCachePhysicalLayout::new(32, 4, 128, KVCacheDType::BFloat16);

    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn full_attention_max_blocks_rounds_up_to_model_len() {
    assert_eq!(
        AttentionKind::full_attention_max_blocks(4096, 16).unwrap(),
        256
    );
    assert_eq!(
        AttentionKind::full_attention_max_blocks(4097, 16).unwrap(),
        257
    );
}

#[test]
fn sliding_window_max_blocks_uses_window_chunk_cap_and_partial_block() {
    // sliding_window - 1 + max_chunk = 127 + 32 = 159.
    // ceil(159 / 16) + 1 partial block = 11.
    assert_eq!(
        AttentionKind::sliding_window_max_admission_blocks(128, 4096, 32, 16).unwrap(),
        11
    );

    // Cap by max_model_len before block rounding.
    assert_eq!(
        AttentionKind::sliding_window_max_admission_blocks(4096, 512, 256, 16).unwrap(),
        33
    );
}

/// The `min(max_model_len)` cap is DELIBERATE and must stay silent, and the
/// only refusal here is a 0 window. Recorded because the arithmetic reads like
/// a missing guard: an absurd window sails through with no error, so the next
/// reader is tempted to "harden" it into `Err`.
///
/// Two reasons not to.
///
///   1. It is vLLM's rule, line for line.
///      `vllm/v1/kv_cache_interface.py:618` is
///      `num_tokens = min(self.sliding_window - 1 + max_in_flight_tokens,
///      max_model_len)` followed by `cdiv(num_tokens, block_size) + 1`. A
///      window wider than the context needs exactly the context's worth of
///      blocks; capping is the correct answer, not a papered-over overflow.
///   2. A window larger than the context is LEGAL and must stay expressible.
///      gemma4 decides "this window cannot bite, keep the unmasked causal fast
///      path" by comparing the window against the context, which requires
///      representing it first. An `Err` here would refuse a legal
///      configuration.
///
/// Where the real bound lives instead: at config load, and it is `i32::MAX`,
/// not `max_model_len` — the window's consumers are an `i32` kernel argument
/// and an `i32` mask width, so `[2^31, 2^32-1]` fits this `u32` and still
/// reaches a dispatch negative. See
/// `models::muse_glimmer::config::tests::bounds_the_sliding_window_at_i32_max_not_u32_max`.
/// This function cannot enforce that bound: it never sees a config field, so
/// its error could not name one.
///
/// Mutations caught: turning the cap into a refusal (the huge windows start
/// erroring); replacing `saturating_*` with `+`/`-` (`u32::MAX` panics in
/// debug); dropping the `min(max_model_len)` (the huge windows stop agreeing
/// with the exactly-`max_model_len` window).
#[test]
fn a_sliding_window_wider_than_the_context_caps_silently_and_is_not_an_error() {
    const MAX_MODEL_LEN: u32 = 131_072;
    const CHUNK: u32 = 512;
    const BLOCK: u32 = 16;

    // The reference answer: a window that exactly fills the context.
    let capped = AttentionKind::sliding_window_max_admission_blocks(
        MAX_MODEL_LEN,
        MAX_MODEL_LEN,
        CHUNK,
        BLOCK,
    )
    .expect("a window equal to max_model_len is admissible");
    assert_eq!(capped, 8193);

    // Everything wider agrees with it, and none of it errors or wraps.
    for window in [
        MAX_MODEL_LEN + 1,
        i32::MAX as u32,
        i32::MAX as u32 + 1,
        3_000_000_000,
        u32::MAX - 1,
        u32::MAX, // `saturating_add(CHUNK)` must saturate, not wrap to 511
    ] {
        let blocks =
            AttentionKind::sliding_window_max_admission_blocks(window, MAX_MODEL_LEN, CHUNK, BLOCK)
                .unwrap_or_else(|e| {
                    panic!(
                        "window {window} is wider than the context, which is legal and \
                         must cap rather than fail, got: {e}"
                    )
                });
        assert_eq!(
            blocks, capped,
            "window {window} must admit the same blocks as a window that exactly \
             fills the context; a different answer means the cap was skipped or the \
             arithmetic wrapped"
        );
    }

    // The ONE refusal this function owns. It is also the only site that
    // produces `InvalidSlidingWindow`, which is why neither
    // `validate_layer_kv_cache_specs` nor the coordinator path catches a 0.
    assert!(matches!(
        AttentionKind::sliding_window_max_admission_blocks(0, MAX_MODEL_LEN, CHUNK, BLOCK),
        Err(KVCacheSpecError::InvalidSlidingWindow { sliding_window: 0 })
    ));
}

#[test]
fn shared_kv_anchor_omits_alias_from_physical_layers() {
    let specs = vec![
        LayerKVCacheSpec::full(0, layout(16)),
        LayerKVCacheSpec::full(1, layout(16)).shared_with_anchor(0),
        LayerKVCacheSpec::full(2, layout(16)),
    ];

    let groups = group_layer_kv_cache_specs(&specs, 128, 32).unwrap();

    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].layer_indices, vec![0, 1, 2]);
    assert_eq!(groups[0].physical_layer_indices, vec![0, 2]);
    assert_eq!(groups[0].max_admission_blocks, 8);
}

#[test]
fn grouping_splits_attention_kind_and_layout() {
    let specs = vec![
        LayerKVCacheSpec::full(0, layout(16)),
        LayerKVCacheSpec::sliding_window(1, 128, layout(16)),
        LayerKVCacheSpec::full(2, layout(32)),
        LayerKVCacheSpec::sliding_window(3, 128, layout(16)),
    ];

    let groups = group_layer_kv_cache_specs(&specs, 256, 32).unwrap();

    assert_eq!(groups.len(), 3);
    assert_eq!(groups[0].attention_kind, AttentionKind::Full);
    assert_eq!(groups[0].physical_layout.block_size, 16);
    assert_eq!(groups[0].layer_indices, vec![0]);
    assert_eq!(groups[1].attention_kind, AttentionKind::Full);
    assert_eq!(groups[1].physical_layout.block_size, 32);
    assert_eq!(groups[1].layer_indices, vec![2]);
    assert_eq!(
        groups[2].attention_kind,
        AttentionKind::SlidingWindow {
            sliding_window: 128
        }
    );
    assert_eq!(groups[2].layer_indices, vec![1, 3]);
}

#[test]
fn routes_map_shared_layers_to_anchor_physical_ordinals() {
    let specs = vec![
        LayerKVCacheSpec::sliding_window(0, 128, layout(16)),
        LayerKVCacheSpec::full(1, layout(16)),
        LayerKVCacheSpec::sliding_window(2, 128, layout(16)),
        LayerKVCacheSpec::full(3, layout(16)),
        LayerKVCacheSpec::sliding_window(4, 128, layout(16)).shared_with_anchor(2),
        LayerKVCacheSpec::full(5, layout(16)).shared_with_anchor(3),
    ];

    let routes = derive_layer_kv_cache_routes(&specs, 4096, 512).unwrap();

    assert_eq!(routes.len(), 6);
    assert_eq!(routes[0].layer_index, 0);
    assert_eq!(routes[0].physical_layer_ordinal, 0);
    assert_eq!(routes[2].physical_layer_ordinal, 1);
    assert_eq!(routes[4].shared_kv_anchor, Some(2));
    assert_eq!(routes[4].physical_layer_index, 2);
    assert_eq!(routes[4].physical_layer_ordinal, 1);
    assert_eq!(routes[5].shared_kv_anchor, Some(3));
    assert_eq!(routes[5].physical_layer_index, 3);
    assert_eq!(routes[5].physical_layer_ordinal, 1);
}

#[test]
fn coordinator_keeps_runtime_managers_aligned_with_layer_routes() {
    let specs = vec![
        LayerKVCacheSpec::sliding_window(0, 128, layout(16)),
        LayerKVCacheSpec::full(1, layout(16)),
        LayerKVCacheSpec::sliding_window(2, 128, layout(16)).shared_with_anchor(0),
        LayerKVCacheSpec::full(3, layout(16)).shared_with_anchor(1),
    ];
    let groups = group_layer_kv_cache_specs(&specs, 4096, 512).unwrap();
    let managers: Vec<String> = groups
        .iter()
        .map(|group| format!("manager-{}", group.group_id))
        .collect();
    let mut coordinator = KVCacheCoordinator::from_groups(&specs, groups, managers).unwrap();

    let sliding_alias = coordinator.route_for_layer(2).unwrap();
    assert_eq!(sliding_alias.physical_layer_index, 0);
    assert_eq!(sliding_alias.physical_layer_ordinal, 0);
    let sliding_alias_group = sliding_alias.group_id;
    assert_eq!(
        coordinator.manager(sliding_alias_group).map(String::as_str),
        Some("manager-1")
    );

    let full_alias_group = coordinator.route_for_layer(3).unwrap().group_id;
    *coordinator.manager_mut(full_alias_group).unwrap() = "full-mutated".to_string();
    assert_eq!(
        coordinator.manager(full_alias_group).map(String::as_str),
        Some("full-mutated")
    );
}

#[test]
fn coordinator_rejects_missing_group_managers() {
    let specs = vec![LayerKVCacheSpec::full(0, layout(16))];
    let groups = group_layer_kv_cache_specs(&specs, 128, 32).unwrap();
    let error = KVCacheCoordinator::<()>::from_groups(&specs, groups, Vec::new())
        .err()
        .expect("manager count mismatch");
    assert_eq!(
        error,
        KVCacheCoordinatorError::ManagerCountMismatch {
            group_count: 1,
            manager_count: 0
        }
    );
}

#[test]
fn coordinator_rejects_incomplete_or_incompatible_group_topology() {
    let specs = vec![
        LayerKVCacheSpec::full(0, layout(16)),
        LayerKVCacheSpec::sliding_window(1, 128, layout(16)),
    ];
    let mut groups = group_layer_kv_cache_specs(&specs, 128, 32).unwrap();
    let missing_layer = groups
        .iter_mut()
        .find(|group| group.layer_indices.contains(&1))
        .expect("sliding group");
    missing_layer.layer_indices.clear();
    missing_layer.physical_layer_indices.clear();
    let error = KVCacheCoordinator::from_groups(&specs, groups, vec![(), ()])
        .err()
        .expect("missing layer assignment");
    assert_eq!(
        error,
        KVCacheCoordinatorError::MissingLayerAssignment { layer_index: 1 }
    );

    let specs = vec![LayerKVCacheSpec::full(0, layout(16))];
    let mut groups = group_layer_kv_cache_specs(&specs, 128, 32).unwrap();
    groups[0].attention_kind = AttentionKind::SlidingWindow {
        sliding_window: 128,
    };
    let error = KVCacheCoordinator::from_groups(&specs, groups, vec![()])
        .err()
        .expect("incompatible group layer");
    assert_eq!(
        error,
        KVCacheCoordinatorError::IncompatibleGroupLayer {
            group_id: 0,
            layer_index: 0,
        }
    );
}

#[test]
fn shared_kv_anchor_must_exist_and_match() {
    let missing = vec![LayerKVCacheSpec::full(1, layout(16)).shared_with_anchor(0)];
    assert_eq!(
        validate_layer_kv_cache_specs(&missing),
        Err(KVCacheSpecError::MissingSharedKVAnchor {
            layer_index: 1,
            anchor_layer_index: 0
        })
    );

    let incompatible = vec![
        LayerKVCacheSpec::full(0, layout(16)),
        LayerKVCacheSpec::sliding_window(1, 128, layout(16)).shared_with_anchor(0),
    ];
    assert_eq!(
        validate_layer_kv_cache_specs(&incompatible),
        Err(KVCacheSpecError::SharedKVIncompatible {
            layer_index: 1,
            anchor_layer_index: 0
        })
    );
}

#[test]
fn shared_kv_anchor_cannot_chain_through_alias() {
    let specs = vec![
        LayerKVCacheSpec::full(0, layout(16)),
        LayerKVCacheSpec::full(1, layout(16)).shared_with_anchor(0),
        LayerKVCacheSpec::full(2, layout(16)).shared_with_anchor(1),
    ];

    assert_eq!(
        validate_layer_kv_cache_specs(&specs),
        Err(KVCacheSpecError::SharedKVAnchorIsAlias {
            layer_index: 2,
            anchor_layer_index: 1,
            root_anchor_layer_index: 0
        })
    );
}
