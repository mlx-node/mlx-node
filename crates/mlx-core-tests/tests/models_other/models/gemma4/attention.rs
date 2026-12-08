mod tests {
    use mlx_core::array::attention::{
        scaled_dot_product_attention, scaled_dot_product_attention_causal,
    };
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::gemma4::attention::dense_cache_hit::{
        GlobalDenseKernel, cache_hit_dense_window_arg, dense_cache_hit_attention,
    };
    use mlx_core::models::gemma4::attention::{
        CacheHitPrefillMode, CacheHitPrefillPath, DECODE_HEADROOM_RESERVE_BYTES, Gemma4Attention,
        Gemma4PagedPrefillRoutePolicy, Gemma4ProportionalRoPE, PagedDecodeMode, PagedDecodePath,
        PagedDecodePolicyInput, PagedDecodeReason, decode_context_bucket_end,
        decode_scratch_budget, estimate_decode_sdpa_gather_bytes,
        estimate_paged_pool_sdpa_bytes_for_test as estimate_paged_pool_sdpa_bytes,
        estimate_varlen_paged_attention_bytes_for_test as estimate_varlen_paged_attention_bytes,
        gemma4_paged_prefill_route_policy_for_mode, gemma4_paged_prefill_v2_layout_for_chunk,
        grouped_d512_kernel_candidate, grouped_d512_planned_stripes,
        logical_full_attention_invocation_count, paged_decode_route_hint,
        parse_cache_hit_prefill_mode, parse_grouped_d512_selector, parse_paged_decode_mode,
        resolve_paged_decode_mode, select_cache_hit_prefill_path, select_cache_hit_prefill_plan,
        select_paged_decode_plan, trim_mask,
    };
    use mlx_core::models::gemma4::config::Gemma4Config;
    use mlx_core::models::gemma4::model::sliding_mask_offset_for_chunk;
    use mlx_core::transformer::paged_kv_cache_adapter::{
        DenseAttentionWindow, PagedAttentionV2Layout, PagedDecodeRouteHint, PagedKVCacheAdapter,
    };
    use mlx_core::transformer::paged_policy::mlx_sdpa_uses_fused_kernel;
    use napi::bindgen_prelude::*;

    fn decode_policy_input() -> PagedDecodePolicyInput {
        PagedDecodePolicyInput {
            mode: PagedDecodeMode::Auto,
            query_dtype: DType::BFloat16,
            cache_dtype: Some(DType::BFloat16),
            context_bucket_end: 65_536,
            num_query_heads: 16,
            num_kv_heads: 2,
            head_dim: 512,
            block_size: 16,
            logical_full_attention_invocations: 8,
            graph_backend_available: true,
            direct_grouped_candidate: false,
            live_headroom_bytes: Some(16 * 1024 * 1024 * 1024),
            sdpa_failed_in_bucket: false,
        }
    }

    #[test]
    fn gemma4_paged_decode_route_is_geometry_memory_and_failure_gated() {
        let shared_layout = Gemma4Config {
            num_hidden_layers: 8,
            layer_types: (0..8)
                .map(|idx| {
                    if idx % 2 == 0 {
                        "sliding_attention".to_string()
                    } else {
                        "full_attention".to_string()
                    }
                })
                .collect(),
            num_kv_shared_layers: Some(4),
            ..Gemma4Config::default()
        };
        assert_eq!(
            logical_full_attention_invocation_count(&shared_layout),
            4,
            "shared global aliases execute attention and must contribute scratch even though only their anchors own physical pool slots"
        );

        assert_eq!(parse_paged_decode_mode(None), PagedDecodeMode::Auto);
        assert_eq!(
            parse_paged_decode_mode(Some("sdpa")),
            PagedDecodeMode::ForceSdpa
        );
        assert_eq!(
            parse_paged_decode_mode(Some("paged")),
            PagedDecodeMode::ForcePagedAttention
        );
        assert_eq!(
            parse_paged_decode_mode(Some("unknown")),
            PagedDecodeMode::Auto
        );
        assert_eq!(
            resolve_paged_decode_mode(None, Some("1")),
            PagedDecodeMode::Auto,
            "automatic grouped dispatch participates in policy rather than masquerading as an explicit route"
        );
        assert_eq!(
            resolve_paged_decode_mode(Some("auto"), Some("force")),
            PagedDecodeMode::ForcePagedAttention
        );
        assert_eq!(
            resolve_paged_decode_mode(Some("sdpa"), Some("force")),
            PagedDecodeMode::ForceSdpa,
            "an explicit decode-route override wins over the grouped selector"
        );
        assert_eq!(
            resolve_paged_decode_mode(None, Some("0")),
            PagedDecodeMode::Auto
        );
        assert_eq!(parse_grouped_d512_selector(Some("force")), "force");
        assert_eq!(parse_grouped_d512_selector(Some("auto")), "auto");
        assert_eq!(parse_grouped_d512_selector(None), "auto");
        // The partition count follows the shared device rule
        // (`engine::decode_tuning::grouped_partition_stripes`) under the
        // 256-partition reducer policy.
        assert_eq!(
            grouped_d512_planned_stripes("auto", None, 20_000, 8, 4_096),
            Some(256)
        );
        assert_eq!(
            grouped_d512_planned_stripes("auto", None, 20_000, 16, 40),
            Some(64)
        );
        assert_eq!(
            grouped_d512_planned_stripes("auto", None, 512, 16, 40),
            None
        );
        assert_eq!(
            grouped_d512_planned_stripes("off", None, 20_000, 16, 40),
            None
        );
        assert_eq!(
            grouped_d512_planned_stripes("auto", Some(16), 20_000, 16, 40),
            Some(16),
            "an explicit validated override remains authoritative"
        );
        assert_eq!(
            parse_grouped_d512_selector(Some(" FORCE ")),
            "off",
            "route diagnostics must use the dispatcher's exact env syntax"
        );

        assert_eq!(
            grouped_d512_kernel_candidate(
                "force",
                Some(16),
                3_417,
                DType::BFloat16,
                Some(DType::BFloat16),
                16,
                16,
                1,
                512,
                true,
                40,
            ),
            ("grouped_d512_direct", Some(16))
        );
        assert_eq!(
            grouped_d512_kernel_candidate(
                "off",
                Some(16),
                3_417,
                DType::BFloat16,
                Some(DType::BFloat16),
                16,
                16,
                1,
                512,
                true,
                40,
            ),
            ("generic_v2", None),
            "a stripes override alone must not enable the grouped kernel"
        );
        assert_eq!(
            grouped_d512_kernel_candidate(
                "force",
                Some(16),
                3_417,
                DType::Float16,
                Some(DType::Float16),
                16,
                16,
                1,
                512,
                true,
                40,
            ),
            ("generic_v2", None),
            "the diagnostic candidate must enforce the dispatcher's BF16 guard"
        );
        for (query_heads, kv_heads, expected_stripes) in
            [(8, 1, 128), (16, 1, 64), (16, 2, 64), (32, 4, 32)]
        {
            assert_eq!(
                grouped_d512_kernel_candidate(
                    "auto",
                    None,
                    4_015,
                    DType::BFloat16,
                    Some(DType::BFloat16),
                    16,
                    query_heads,
                    kv_heads,
                    512,
                    true,
                    40,
                ),
                ("grouped_d512_direct", Some(expected_stripes)),
                "every capability-confirmed D512 geometry is direct-paged beyond 512 tokens"
            );
        }
        assert_eq!(
            grouped_d512_kernel_candidate(
                "auto",
                None,
                4_015,
                DType::BFloat16,
                Some(DType::BFloat16),
                16,
                8,
                1,
                512,
                false,
                40,
            ),
            ("generic_v2", None),
            "an unconfirmed Metal capability keeps generic V2"
        );
        assert_eq!(
            paged_decode_route_hint("generic_v2"),
            PagedDecodeRouteHint::ForceGeneric,
            "model-level generic decisions must not be overridden by low-level Auto"
        );
        assert_eq!(
            paged_decode_route_hint("grouped_d512_direct"),
            PagedDecodeRouteHint::ForceD512Staged
        );

        assert_eq!(decode_context_bucket_end(1), 4096);
        assert_eq!(decode_context_bucket_end(4096), 4096);
        assert_eq!(decode_context_bucket_end(4097), 8192);
        assert_eq!(decode_context_bucket_end(91_765), 92 * 1024);

        let mut input = decode_policy_input();
        let exact_estimate = select_paged_decode_plan(input)
            .estimated_total_bytes
            .expect("eligible geometry has a finite estimate");
        assert_eq!(exact_estimate, 4_378_853_376);
        let exact_after_reserve = exact_estimate / 9 * 10;
        assert_eq!(
            decode_scratch_budget(DECODE_HEADROOM_RESERVE_BYTES + exact_after_reserve),
            exact_estimate
        );
        input.live_headroom_bytes = Some(DECODE_HEADROOM_RESERVE_BYTES + exact_after_reserve);
        let exact_fit = select_paged_decode_plan(input);
        assert_eq!(exact_fit.path, PagedDecodePath::PagedPoolSdpa);
        assert_eq!(exact_fit.reason, PagedDecodeReason::AutoSdpaFits);

        input.live_headroom_bytes = Some(DECODE_HEADROOM_RESERVE_BYTES + exact_after_reserve - 1);
        let one_byte_short = select_paged_decode_plan(input);
        assert_eq!(one_byte_short.path, PagedDecodePath::PagedAttention);
        assert_eq!(
            one_byte_short.reason,
            PagedDecodeReason::InsufficientHeadroom
        );

        input = decode_policy_input();
        input.live_headroom_bytes = None;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::UnknownHeadroom
        );

        input = decode_policy_input();
        input.query_dtype = DType::Float16;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::UnsupportedDtype
        );
        input = decode_policy_input();
        input.num_kv_heads = 1;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::UnsupportedGeometry
        );

        input = decode_policy_input();
        input.context_bucket_end = u64::MAX;
        let overflow = select_paged_decode_plan(input);
        assert_eq!(overflow.path, PagedDecodePath::PagedAttention);
        assert_eq!(overflow.reason, PagedDecodeReason::ScratchEstimateOverflow);

        input = decode_policy_input();
        input.direct_grouped_candidate = true;
        input.live_headroom_bytes = None;
        let grouped = select_paged_decode_plan(input);
        assert_eq!(grouped.path, PagedDecodePath::PagedAttention);
        assert_eq!(grouped.reason, PagedDecodeReason::DirectGroupedCandidate);

        input = decode_policy_input();
        input.sdpa_failed_in_bucket = true;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::SdpaFailedInBucket
        );

        input = decode_policy_input();
        input.mode = PagedDecodeMode::ForceSdpa;
        input.direct_grouped_candidate = true;
        input.live_headroom_bytes = None;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::ExplicitSdpa,
            "an explicit diagnostic override bypasses automatic crossover and memory gates"
        );
        input.graph_backend_available = false;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::ExplicitSdpaUnavailable
        );
        input.mode = PagedDecodeMode::ForcePagedAttention;
        assert_eq!(
            select_paged_decode_plan(input).reason,
            PagedDecodeReason::ExplicitPaged
        );

        assert_eq!(
            estimate_decode_sdpa_gather_bytes(3417, 1, 512, 2),
            13_996_032
        );
    }

    #[test]
    fn cache_hit_prefill_mode_resolves_explicit_routes() {
        assert_eq!(
            parse_cache_hit_prefill_mode(None),
            CacheHitPrefillMode::Auto
        );
        assert_eq!(
            parse_cache_hit_prefill_mode(Some("nonsense")),
            CacheHitPrefillMode::Auto,
            "an unrecognized route must fall back to Auto, never to a silent mode switch"
        );
        for (route, expected) in [
            ("auto", CacheHitPrefillMode::Auto),
            ("sdpa", CacheHitPrefillMode::ForceSdpa),
            ("varlen", CacheHitPrefillMode::ForceVarlen),
            ("legacy", CacheHitPrefillMode::ForceLegacy),
            ("host", CacheHitPrefillMode::ForceHostRead),
        ] {
            assert_eq!(parse_cache_hit_prefill_mode(Some(route)), expected);
        }
        assert_eq!(
            gemma4_paged_prefill_route_policy_for_mode(CacheHitPrefillMode::ForceSdpa),
            Gemma4PagedPrefillRoutePolicy::NonV2,
            "forced SDPA must never inherit a V2-only auxiliary cap"
        );
        assert_eq!(
            gemma4_paged_prefill_route_policy_for_mode(CacheHitPrefillMode::ForceHostRead),
            Gemma4PagedPrefillRoutePolicy::NonV2
        );
    }

    #[test]
    fn gemma4_d512_prefill_plan_is_memory_gated_and_keeps_legacy_explicit() {
        // Shipped Gemma4 global-attention geometries: 12B, 26B-A4B, 31B.
        // (8/1/512 belongs to E2B, not the 12B model.)
        for (query_heads, kv_heads, expected_sdpa, expected_varlen) in [
            (16, 1, 513_138_688, 405_012_480),
            (16, 2, 531_480_576, 405_012_480),
            (32, 4, 995_852_288, 742_916_096),
        ] {
            assert!(!mlx_sdpa_uses_fused_kernel(
                2048,
                query_heads,
                kv_heads,
                512,
                false
            ));
            assert_eq!(
                estimate_paged_pool_sdpa_bytes(2048, 4478, query_heads, kv_heads, 512, 2, false),
                expected_sdpa
            );
            assert_eq!(
                estimate_varlen_paged_attention_bytes(2048, 4478, query_heads, kv_heads, 512, 2),
                expected_varlen
            );
        }
        let sdpa = estimate_paged_pool_sdpa_bytes(2048, 4478, 16, 1, 512, 2, false);
        let varlen = estimate_varlen_paged_attention_bytes(2048, 4478, 16, 1, 512, 2);
        assert_eq!(sdpa, 513_138_688);
        assert_eq!(varlen, 405_012_480);

        assert_eq!(
            select_cache_hit_prefill_path(
                CacheHitPrefillMode::Auto,
                2048,
                sdpa,
                varlen,
                Some(16 * 1024 * 1024 * 1024),
                true,
            ),
            CacheHitPrefillPath::PagedPoolSdpa,
            "healthy headroom should match mlx-lm's matrix-prefill compute"
        );
        assert_eq!(
            select_cache_hit_prefill_path(
                CacheHitPrefillMode::Auto,
                2048,
                sdpa,
                varlen,
                Some(2560 * 1024 * 1024),
                true,
            ),
            CacheHitPrefillPath::PagedVarlen,
            "compact varlen must win when the unfused score matrix misses the reserve"
        );
        assert_eq!(
            select_cache_hit_prefill_path(
                CacheHitPrefillMode::ForceLegacy,
                2048,
                sdpa,
                varlen,
                None,
                true,
            ),
            CacheHitPrefillPath::PagedLegacy
        );
        assert_eq!(
            select_cache_hit_prefill_path(
                CacheHitPrefillMode::Auto,
                2048,
                sdpa,
                varlen,
                None,
                false,
            ),
            CacheHitPrefillPath::HostRead,
            "a non-Metal/batched caller must not enter a rank-3 paged bridge"
        );
    }

    /// EVERY cache-hit prefill route must carry the group's window.
    ///
    /// This is the enforcement the old code only claimed. There is no route,
    /// and no combination of mode/headroom/backend availability, that can
    /// plan a windowed group with a window of 0 -- which is what the Metal
    /// kernel reads as "no mask, attend the whole causal range".
    ///
    /// This test is why the window lives on the plan rather than being
    /// re-derived inside each arm: a new `CacheHitPrefillPath` variant is a
    /// compile error at the consuming match, and a route that forgot the
    /// window fails here.
    #[test]
    fn every_cache_hit_prefill_route_carries_the_sliding_window() {
        const WINDOW: u32 = 1024;
        let windowed = DenseAttentionWindow::for_test(WINDOW);
        let global = DenseAttentionWindow::for_test(0);
        let modes = [
            CacheHitPrefillMode::Auto,
            CacheHitPrefillMode::ForceSdpa,
            CacheHitPrefillMode::ForceVarlen,
            CacheHitPrefillMode::ForceLegacy,
            CacheHitPrefillMode::ForceHostRead,
        ];
        let headrooms = [None, Some(0), Some(64 * 1024 * 1024 * 1024)];
        let mut paths_seen: Vec<CacheHitPrefillPath> = Vec::new();
        for mode in modes {
            for headroom in headrooms {
                for backend in [true, false] {
                    for query_tokens in [1_u64, 512] {
                        let plan = select_cache_hit_prefill_plan(
                            mode,
                            windowed,
                            query_tokens,
                            1024,
                            2048,
                            headroom,
                            backend,
                        );
                        if !paths_seen.contains(&plan.path) {
                            paths_seen.push(plan.path);
                        }
                        assert_eq!(
                            plan.sliding_window.tokens(),
                            WINDOW,
                            "mode {mode:?} / headroom {headroom:?} / backend {backend} / \
                             {query_tokens} query tokens planned {:?} without the window",
                            plan.path
                        );
                    }
                }
            }
        }
        // The sweep must actually reach every route, or "all routes carry the
        // window" would be vacuously true for the ones it missed.
        for path in [
            CacheHitPrefillPath::PagedPoolSdpa,
            CacheHitPrefillPath::PagedVarlen,
            CacheHitPrefillPath::PagedLegacy,
            CacheHitPrefillPath::HostRead,
        ] {
            assert!(
                paths_seen.contains(&path),
                "the sweep never reached {path:?}, so it proves nothing about it"
            );
        }
        // A global group must be plumbed as 0, which is what every route
        // treats as full causal.
        assert_eq!(
            select_cache_hit_prefill_plan(
                CacheHitPrefillMode::Auto,
                global,
                512,
                1024,
                2048,
                None,
                true,
            )
            .sliding_window
            .tokens(),
            0
        );
    }

    /// The window must not steer route selection.
    ///
    /// Route choice is a memory/geometry decision. If the window could move
    /// it, a windowed group could be pushed off an otherwise better route on
    /// a byte estimate -- which is how `prefill_sdpa_cache_dtype`'s sliding
    /// `None` used to bias the prefill estimate while enforcing nothing.
    #[test]
    fn cache_hit_route_choice_is_independent_of_the_sliding_window() {
        for mode in [
            CacheHitPrefillMode::Auto,
            CacheHitPrefillMode::ForceSdpa,
            CacheHitPrefillMode::ForceVarlen,
            CacheHitPrefillMode::ForceLegacy,
            CacheHitPrefillMode::ForceHostRead,
        ] {
            for headroom in [None, Some(0), Some(64 * 1024 * 1024 * 1024)] {
                for backend in [true, false] {
                    let global = select_cache_hit_prefill_plan(
                        mode,
                        DenseAttentionWindow::for_test(0),
                        512,
                        1024,
                        2048,
                        headroom,
                        backend,
                    );
                    let sliding = select_cache_hit_prefill_plan(
                        mode,
                        DenseAttentionWindow::for_test(1024),
                        512,
                        1024,
                        2048,
                        headroom,
                        backend,
                    );
                    assert_eq!(
                        global.path, sliding.path,
                        "mode {mode:?} / headroom {headroom:?} / backend {backend}: the window \
                         changed the route ({:?} vs {:?})",
                        global.path, sliding.path
                    );
                }
            }
        }
    }

    /// The dense routes' window argument: when a mask is asked for, and when
    /// the fused causal kernel must be kept instead.
    ///
    /// `None` is load-bearing in two distinct cases and for one reason: MLX
    /// dispatches a different kernel when an explicit mask is present, and that
    /// kernel has a different BF16 reduction order.
    ///
    /// 1. A **global** group. Returning `Some(0)` would move every global
    ///    group's kernel and drift paged-vs-flat parity, and
    ///    `create_causal_mask(.., Some(0))` would additionally mask out every
    ///    position including the diagonal.
    /// 2. A windowed group whose window **cannot bite** on this chunk. The mask
    ///    would be pointwise identical to plain causal, so asking for it buys
    ///    nothing and costs a kernel change on the exact prompt range the flat
    ///    path leaves on the fused kernel.
    ///
    /// Mutation caught: deleting the `total_ctx > window` check (returning
    /// `Some(window)` for every windowed group). Concretely gemma-4-12b-it,
    /// window 1024, prefill step 512, a 600-token prompt: chunk 1 is
    /// `cached_prefix_len = 512`, `seq_len = 87`, `total_ctx = 599`. The flat
    /// path's `sliding_mask_offset_for_chunk(87, 512, 1024)` is `None`, so
    /// paged would take the mask-bearing kernel where flat takes the fused one,
    /// across all 40 sliding layers, for no change in value.
    #[test]
    fn dense_cache_hit_window_arg_asks_for_a_mask_only_when_the_window_bites() {
        let global = DenseAttentionWindow::for_test(0);
        let w1024 = DenseAttentionWindow::for_test(1024);

        // A global group: never a mask, at any geometry.
        assert_eq!(
            cache_hit_dense_window_arg(global, 0, 512),
            None,
            "a global group must keep the fused causal kernel, with no explicit mask"
        );
        assert_eq!(cache_hit_dense_window_arg(global, 4096, 512), None);

        // Windowed, window cannot bite: `cached_prefix_len + seq_len <= window`.
        // gemma-4-12b-it's 513..1024-token prompts land here.
        assert_eq!(
            cache_hit_dense_window_arg(w1024, 512, 87),
            None,
            "599 total context under a 1024 window cannot mask anything; asking for a \
             mask here moves the kernel away from the flat path's fused causal one"
        );
        assert_eq!(
            cache_hit_dense_window_arg(w1024, 512, 512),
            None,
            "exactly 1024 total context is still fully inside a 1024 window"
        );

        // Windowed, window bites: one token past the window is enough.
        assert_eq!(cache_hit_dense_window_arg(w1024, 512, 513), Some(1024));
        assert_eq!(cache_hit_dense_window_arg(w1024, 1024, 512), Some(1024));
        assert_eq!(
            cache_hit_dense_window_arg(DenseAttentionWindow::for_test(1), 0, 2),
            Some(1)
        );
        assert_eq!(
            cache_hit_dense_window_arg(DenseAttentionWindow::for_test(2048), 2048, 512),
            Some(2048)
        );

        // The predicate must agree with the flat path's, or paged and flat
        // disagree on the kernel. `sliding_mask_offset_for_chunk` clamps the
        // prior length to the window first; both reduce to
        // `cached_prefix_len + seq_len > window`.
        for window in [1_u32, 16, 512, 1024, 2048] {
            for cached_prefix_len in [0_u32, 1, 15, 511, 512, 1024, 4096] {
                for seq_len in [2_i64, 87, 512, 513] {
                    let paged = cache_hit_dense_window_arg(
                        DenseAttentionWindow::for_test(window),
                        cached_prefix_len,
                        seq_len,
                    )
                    .is_some();
                    let flat = sliding_mask_offset_for_chunk(
                        seq_len,
                        cached_prefix_len as i32,
                        window as i64,
                    )
                    .is_some();
                    assert_eq!(
                        paged, flat,
                        "window {window} / prefix {cached_prefix_len} / seq {seq_len}: paged \
                         asks for a mask ({paged}) where flat does not ({flat}); the two \
                         would dispatch different SDPA kernels for the same chunk"
                    );
                }
            }
        }
    }

    /// NUMERICS for the shared dense cache-hit implementation, driven against
    /// a real pruned sliding adapter and a real Metal gather.
    ///
    /// `dense_cache_hit_attention` is the only implementation of dense
    /// cache-hit attention, so this covers both dense routes -- the paged-pool
    /// SDPA route that production Auto actually selects, and the host-read
    /// fallback. Dropping the window inside it fails here.
    ///
    /// It also covers the **wiring**, not only the implementation: the window
    /// is taken from `gather_kv_for_dense_cache_hit_prefill`'s third return
    /// value, which is the same call and the same derivation production uses.
    /// The earlier version of this test passed the local `WINDOW` constant and
    /// therefore pinned the implementation while leaving
    /// `let sliding_window = adapter.sliding_window()` free to be mutated to
    /// `0` with the whole crate still green.
    ///
    /// Mutations caught, in the order they were tried:
    /// * `DenseAttentionWindow(self.sliding_window)` -> `DenseAttentionWindow(0)`
    ///   in `gather_kv_for_dense_cache_hit_prefill`
    ///   (`transformer/paged_kv_cache_adapter.rs`). Compiles; this test goes
    ///   red on every one of the 16 query rows.
    /// * The window argument of either dense call site in
    ///   `forward_paged_cache_hit_prefill` replaced by `0`. Does **not**
    ///   compile -- [`DenseAttentionWindow`] has no public constructor.
    /// * `let sliding_window = adapter.dense_attention_window()` replaced by
    ///   `let sliding_window = 0`. Does **not** compile, same reason.
    ///
    /// `V[pos] = pos + 1`, `K = 0`, `Q = 0`: every unmasked score is equal, so
    /// each output element is the mean of the `V` values summed, and the
    /// attended position set is readable straight off the output.
    #[cfg(target_os = "macos")]
    const DENSE_BLOCK: u32 = 8;
    #[cfg(target_os = "macos")]
    const DENSE_HEAD: i64 = 64;
    #[cfg(target_os = "macos")]
    const DENSE_PREFIX: u32 = 32;
    #[cfg(target_os = "macos")]
    const DENSE_CHUNK: u32 = 16;
    #[cfg(target_os = "macos")]
    const DENSE_TOTAL: u32 = DENSE_PREFIX + DENSE_CHUNK;

    /// A sliding adapter in the exact state production reaches at every body
    /// chunk after the first: prefix written, pruned, then the chunk written on
    /// top. `V[pos] = pos + 1`, `K = 0`.
    ///
    /// `Ok(None)` means Metal is unavailable and the caller should skip.
    #[cfg(target_os = "macos")]
    fn build_dense_cache_hit_adapter(window: u32) -> Result<Option<PagedKVCacheAdapter>> {
        use half::f16;
        use std::sync::{Arc, Mutex};

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: DENSE_BLOCK,
            num_kv_heads: 1,
            head_size: DENSE_HEAD as u32,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            16,
            16,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            // Only an absent GPU is a skip, matched on the same specific string
            // as the `write` arm below. A blanket `Err(_) => Ok(None)` would
            // turn every gate built on this fixture into a silent no-op the
            // first time the pool refused for any other reason -- a bad
            // geometry, or the cold-tier reserve declining on a full disk,
            // which already fails five tests in this crate on a full volume.
            // The gate this fixture feeds is the only thing standing between
            // the dense arms and a silent return of the window-dropping
            // defect, so it must fail loudly rather than pass vacuously.
            Err(e) if e.to_string().contains("Metal GPU not available") => {
                eprintln!("skipping dense cache-hit numerics: {e}");
                return Ok(None);
            }
            Err(e) => return Err(Error::from_reason(e.to_string())),
        };
        let allocator = Arc::new(Mutex::new(mlx_paged_attn::BlockAllocator::new(
            16,
            16,
            DENSE_BLOCK,
        )));
        let mut adapter =
            PagedKVCacheAdapter::new_sliding(allocator, pool, DENSE_BLOCK, window, 128)
                .map_err(Error::from_reason)?;
        adapter
            .reset_for_new_request(7)
            .map_err(Error::from_reason)?;

        let write = |adapter: &mut PagedKVCacheAdapter, first: u32, len: u32| -> Result<()> {
            let n = len as i64;
            let k = MxArray::zeros(&[n, 1, DENSE_HEAD], Some(DType::Float16))?;
            let mut bits = Vec::with_capacity((n * DENSE_HEAD) as usize);
            for off in 0..len {
                let b = f16::from_f32((first + off + 1) as f32).to_bits();
                bits.extend(std::iter::repeat_n(b, DENSE_HEAD as usize));
            }
            let v = MxArray::from_float16(&bits, &[n, 1, DENSE_HEAD])?;
            k.eval();
            v.eval();
            adapter
                .update_keys_values_native(0, &k, &v, first)
                .and_then(|()| adapter.eval_pending_pool_writes())
                .map_err(Error::from_reason)
        };

        adapter
            .record_tokens(&(0..DENSE_PREFIX).collect::<Vec<_>>())
            .map_err(Error::from_reason)?;
        match write(&mut adapter, 0, DENSE_PREFIX) {
            Ok(()) => {}
            Err(e) if e.to_string().contains("Metal GPU not available") => {
                eprintln!("skipping dense cache-hit numerics: {e}");
                return Ok(None);
            }
            Err(e) => return Err(e),
        }
        // Production ordering: prune AFTER the written chunk. A window wider
        // than the recorded context retires nothing, which is the point of the
        // non-biting control.
        adapter
            .prune_sliding_window_for(7)
            .map_err(Error::from_reason)?;
        adapter
            .record_tokens(&(DENSE_PREFIX..DENSE_TOTAL).collect::<Vec<_>>())
            .map_err(Error::from_reason)?;
        write(&mut adapter, DENSE_PREFIX, DENSE_CHUNK)?;
        Ok(Some(adapter))
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dense_cache_hit_attention_excludes_out_of_window_positions() {
        const WINDOW: u32 = 16;
        const BLOCK: u32 = DENSE_BLOCK;
        const HEAD: i64 = DENSE_HEAD;
        const PREFIX: u32 = DENSE_PREFIX;
        const CHUNK: u32 = DENSE_CHUNK;
        const TOTAL: u32 = DENSE_TOTAL;
        let _ = BLOCK;

        let Some(mut adapter) =
            build_dense_cache_hit_adapter(WINDOW).expect("build sliding fixture")
        else {
            return;
        };

        // The gather both dense routes consume -- retired placeholders included,
        // and the window handed back WITH them. Taking the window from here
        // rather than from the local `WINDOW` constant is what makes this test
        // cover the wiring: nothing in the production path types the number.
        let (keys, values, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, TOTAL)
            .expect("dense gather");
        assert_eq!(
            window.tokens(),
            WINDOW,
            "the windowed gather must report this group's own window"
        );
        let q = MxArray::zeros(&[1, 2, CHUNK as i64, HEAD], Some(DType::Float16)).expect("q");
        q.eval();

        let reference: Vec<f32> = (0..CHUNK)
            .map(|i| {
                let ctx = PREFIX + i + 1;
                let lo = ctx.saturating_sub(WINDOW);
                let sum: u32 = (lo..ctx).map(|p| p + 1).sum();
                sum as f32 / (ctx - lo) as f32
            })
            .collect();
        let read0 = |out: &MxArray| -> Vec<f32> {
            let v = out.to_float32().expect("to_float32");
            (0..CHUNK as usize).map(|t| v[t * HEAD as usize]).collect()
        };

        // Both dense routes, same window, same expectation.
        for kernel in [
            GlobalDenseKernel::FusedCausal,
            GlobalDenseKernel::ExplicitCausalMask,
        ] {
            let got =
                dense_cache_hit_attention(&q, &keys, &values, CHUNK as i64, PREFIX, window, kernel)
                    .map(|o| read0(&o))
                    .expect("dense cache-hit attention");
            for i in 0..CHUNK as usize {
                assert!(
                    (got[i] - reference[i]).abs() < 0.05,
                    "{kernel:?} token {i} (abs pos {}): got {}, window-masked reference {}. \
                     The dense cache-hit path attended positions the window retired, \
                     including the never-written null block.",
                    PREFIX as usize + i,
                    got[i],
                    reference[i]
                );
            }
        }

        // The window must actually bite, or the assertions above would be
        // satisfied by a no-op mask.
        let unwindowed = dense_cache_hit_attention(
            &q,
            &keys,
            &values,
            CHUNK as i64,
            PREFIX,
            DenseAttentionWindow::for_test(0),
            GlobalDenseKernel::FusedCausal,
        )
        .map(|o| read0(&o))
        .expect("global dense attention");
        for i in 0..CHUNK as usize {
            assert!(
                (unwindowed[i] - reference[i]).abs() > 4.0,
                "token {i}: windowed and full-causal results are too close ({} vs {}) \
                 for this test to discriminate -- fix the geometry",
                unwindowed[i],
                reference[i]
            );
        }
    }

    /// CONTROL: a windowed group whose window cannot bite is left alone.
    ///
    /// The other direction of the same fix. `full_attention_prefill_routes_are_
    /// unaffected_by_the_window_plumbing` covers window 0 only; this covers a
    /// real sliding group on a chunk where the whole context still fits inside
    /// its window, which is every gemma-4-12b-it prompt of 513..1024 tokens
    /// (window 1024, prefill step 512 -> one body chunk at
    /// `cached_prefix_len = 512`).
    ///
    /// Two things must hold there. The values must be plain causal -- a mask
    /// that over-masked would be *under*-attention, which is the failure mode
    /// the "fail closed" shape of an earlier proposal would have introduced.
    /// And the route must stay on the same SDPA kernel as the flat path, which
    /// `cache_hit_dense_window_arg` decides; that half is pinned exactly by
    /// `dense_cache_hit_window_arg_asks_for_a_mask_only_when_the_window_bites`,
    /// including a sweep asserting it agrees with the flat path's own
    /// predicate. This test is the numerics half: no value moves.
    ///
    /// Mutation caught: deleting the `total_ctx > window` check makes the
    /// windowed mask run here. Its values are mathematically identical to
    /// causal, so this test asserts what is actually observable -- that the
    /// windowed and unmasked results agree -- while the arg-level test is what
    /// catches the kernel change. Stated plainly rather than claimed as a
    /// kernel assertion this test cannot make.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_window_that_cannot_bite_leaves_the_dense_chunk_untouched() {
        // Wider than the 48-token context, so nothing is out of window and
        // `prune_sliding_window_for` retires nothing.
        const WINDOW: u32 = 64;
        const {
            assert!(
                WINDOW >= DENSE_TOTAL,
                "the control needs a non-biting window"
            )
        };

        let Some(mut adapter) =
            build_dense_cache_hit_adapter(WINDOW).expect("build non-biting sliding fixture")
        else {
            return;
        };

        let (keys, values, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, DENSE_TOTAL)
            .expect("dense gather");
        assert_eq!(window.tokens(), WINDOW);
        assert!(
            window.is_windowed(),
            "this must be a real sliding group, or it is the window-0 control again"
        );
        assert_eq!(
            cache_hit_dense_window_arg(window, DENSE_PREFIX, DENSE_CHUNK as i64),
            None,
            "a window this chunk cannot reach past must not ask for a mask"
        );

        let q = MxArray::zeros(
            &[1, 2, DENSE_CHUNK as i64, DENSE_HEAD],
            Some(DType::Float16),
        )
        .expect("q");
        q.eval();
        let read0 = |out: &MxArray| -> Vec<f32> {
            let v = out.to_float32().expect("to_float32");
            (0..DENSE_CHUNK as usize)
                .map(|t| v[t * DENSE_HEAD as usize])
                .collect()
        };

        // Plain causal over the whole 48-token context: mean of V[0..=abs_pos].
        let reference: Vec<f32> = (0..DENSE_CHUNK)
            .map(|i| {
                let ctx = DENSE_PREFIX + i + 1;
                let sum: u32 = (0..ctx).map(|p| p + 1).sum();
                sum as f32 / ctx as f32
            })
            .collect();

        for kernel in [
            GlobalDenseKernel::FusedCausal,
            GlobalDenseKernel::ExplicitCausalMask,
        ] {
            let got = dense_cache_hit_attention(
                &q,
                &keys,
                &values,
                DENSE_CHUNK as i64,
                DENSE_PREFIX,
                window,
                kernel,
            )
            .map(|o| read0(&o))
            .expect("dense cache-hit attention");
            for i in 0..DENSE_CHUNK as usize {
                assert!(
                    (got[i] - reference[i]).abs() < 0.05,
                    "{kernel:?} token {i} (abs pos {}): got {}, plain-causal reference {}. \
                     A window the chunk cannot reach past must not remove any position -- \
                     that would be under-attention on a legal turn.",
                    DENSE_PREFIX as usize + i,
                    got[i],
                    reference[i]
                );
            }
        }
    }

    /// A weightless `Gemma4Attention` shaped to fit
    /// `build_dense_cache_hit_adapter`: 2 query heads over 1 KV head,
    /// `head_dim = DENSE_HEAD`.
    ///
    /// `Linear::new` self-initializes every projection, so this needs no
    /// checkpoint and no network. Layer 0 must be `"sliding_attention"` so
    /// `Gemma4Attention::new` takes the infallible `Gemma4RoPE::Standard` arm;
    /// the cache-hit dispatcher applies neither RoPE nor any projection --
    /// `queries_bhtd` arrives already projected -- so none of these weights
    /// affect the numbers under test.
    #[cfg(target_os = "macos")]
    fn dense_route_attention() -> Result<Gemma4Attention> {
        Gemma4Attention::new(
            &Gemma4Config {
                hidden_size: 128,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: DENSE_HEAD as i32,
                num_hidden_layers: 1,
                layer_types: vec!["sliding_attention".to_string()],
                rms_norm_eps: 1e-6,
                rope_local_base_freq: 10_000.0,
                ..Gemma4Config::default()
            },
            0,
        )
    }

    /// THE PRODUCTION DISPATCHER, both dense arms, in one process.
    ///
    /// `dense_cache_hit_attention_excludes_out_of_window_positions` pins the
    /// dense *implementation* and catches a window dropped inside it. It calls
    /// that helper directly, so it cannot see either production arm STOP
    /// CALLING it. That gap was measured, not assumed: reverting the
    /// paged-pool SDPA arm to `scaled_dot_product_attention_causal(q, &keys,
    /// &values, 1.0)`, and separately reverting the host-read arm to its
    /// historical `create_causal_mask(seq_len, Some(cached_prefix_len), None)`
    /// -- each of which is exactly the defect this branch fixed -- left
    /// gemma4 416/0, `transformer::paged_kv_cache_adapter` 147/0 and
    /// muse_glimmer 169/0 byte-identically green. The only thing that noticed
    /// was `-D warnings` dead-code on the then-unconstructed
    /// `GlobalDenseKernel` variant, and that is incidental: adding one further
    /// live construction site makes `clippy -D warnings` clean again with the
    /// defect fully restored.
    ///
    /// So this test drives the real `forward_paged_cache_hit_prefill*` on the
    /// real pruned sliding fixture, once per dense route:
    /// * `ForceSdpa` -> `select_cache_hit_prefill_path` answers
    ///   `PagedPoolSdpa`, and `try_varlen` is false because the mode is
    ///   neither `Auto` nor `ForceVarlen`, so the paged-pool SDPA arm is the
    ///   only arm that can produce the output.
    /// * `ForceHostRead` -> path `HostRead`, every earlier arm skipped, so the
    ///   host-read fallback produces it.
    ///
    /// The mode is injected rather than set through the environment because
    /// `cache_hit_prefill_mode()` caches `MLX_GEMMA4_PAGED_PREFILL_ROUTE` in a
    /// `OnceLock` -- one route per process. A test that set the env var would
    /// silently exercise whichever route won the race and quietly cover the
    /// other one not at all.
    ///
    /// Mutations caught, each measured red and ~2x off (far outside any ULP
    /// tolerance, so this is not a bf16 lottery):
    /// * SDPA arm bypasses `dense_cache_hit_attention` ->
    ///   `ForceSdpa token 0 (abs pos 32): got 12.875, windowed reference 25.5`.
    /// * host-read arm bypasses it -> the same for `ForceHostRead`.
    #[cfg(target_os = "macos")]
    #[test]
    fn both_dense_cache_hit_arms_apply_the_window_through_the_dispatcher() {
        const WINDOW: u32 = 16;
        const {
            assert!(
                WINDOW < DENSE_TOTAL,
                "the window has to bite, or both arms pass while dropping it"
            )
        };

        let attn = dense_route_attention().expect("build weightless attention");

        // Mean of V over the in-window positions only. `V[pos] = pos + 1`,
        // `K = 0`, `Q = 0`, so every unmasked score is equal and the attended
        // position set is readable straight off the output.
        let windowed_reference: Vec<f32> = (0..DENSE_CHUNK)
            .map(|i| {
                let ctx = DENSE_PREFIX + i + 1;
                let lo = ctx.saturating_sub(WINDOW);
                let sum: u32 = (lo..ctx).map(|p| p + 1).sum();
                sum as f32 / (ctx - lo) as f32
            })
            .collect();
        // What dropping the window produces: plain causal over the whole
        // gather, retired null-block positions included.
        let full_causal_reference: Vec<f32> = (0..DENSE_CHUNK)
            .map(|i| {
                let ctx = DENSE_PREFIX + i + 1;
                let sum: u32 = (0..ctx).map(|p| p + 1).sum();
                sum as f32 / ctx as f32
            })
            .collect();
        for i in 0..DENSE_CHUNK as usize {
            assert!(
                (windowed_reference[i] - full_causal_reference[i]).abs() > 4.0,
                "token {i}: windowed and window-dropped answers are too close \
                 ({} vs {}) for this test to discriminate -- fix the geometry",
                windowed_reference[i],
                full_causal_reference[i]
            );
        }

        for mode in [
            CacheHitPrefillMode::ForceSdpa,
            CacheHitPrefillMode::ForceHostRead,
        ] {
            // Rebuilt per mode: the gather mutates adapter state, and each arm
            // must be judged against a fixture in the same production shape
            // (prefix written, pruned, chunk written on top).
            let Some(mut adapter) =
                build_dense_cache_hit_adapter(WINDOW).expect("build sliding fixture")
            else {
                return;
            };
            assert_eq!(
                cache_hit_dense_window_arg(
                    adapter.dense_attention_window(),
                    DENSE_PREFIX,
                    DENSE_CHUNK as i64,
                ),
                Some(WINDOW as i32),
                "{mode:?}: the fixture must be a group whose window actually bites, \
                 otherwise both arms are free to drop it"
            );

            let x = MxArray::zeros(&[1, DENSE_CHUNK as i64, 128], Some(DType::Float16)).expect("x");
            let q = MxArray::zeros(
                &[1, 2, DENSE_CHUNK as i64, DENSE_HEAD],
                Some(DType::Float16),
            )
            .expect("q");
            x.eval();
            q.eval();

            let out = attn
                .forward_paged_cache_hit_prefill_with_mode(
                    &x,
                    &q,
                    &mut adapter,
                    0,
                    DENSE_PREFIX,
                    mode,
                )
                .expect("cache-hit prefill dispatcher");
            let got_shape = [
                out.shape_at(0).expect("dim 0"),
                out.shape_at(1).expect("dim 1"),
                out.shape_at(2).expect("dim 2"),
                out.shape_at(3).expect("dim 3"),
            ];
            assert_eq!(
                got_shape,
                [1, 2, DENSE_CHUNK as i64, DENSE_HEAD],
                "{mode:?}: dense arms return [B, H, T, D] unreshaped"
            );
            let flat = out.to_float32().expect("to_float32");
            for i in 0..DENSE_CHUNK as usize {
                let got = flat[i * DENSE_HEAD as usize];
                assert!(
                    (got - windowed_reference[i]).abs() < 0.05,
                    "{mode:?} token {i} (abs pos {}): got {got}, windowed reference {}. \
                     The production dense arm dropped the sliding window: it attended \
                     positions the window retired, including the never-written null \
                     block, whose contents are undefined.",
                    DENSE_PREFIX as usize + i,
                    windowed_reference[i]
                );
            }
        }
    }

    /// DECODE MUST NOT MOVE. A windowed group stays on the paged kernel.
    ///
    /// Decode was already correct and this fix does not touch it. The
    /// mechanism is `prefill_sdpa_cache_dtype` returning `None` for a sliding
    /// adapter, which lands in the `cache_dtype != Some(BFloat16)` arm here
    /// and forces `PagedAttention` -- the only decode route with a
    /// kernel-side window. This pins that chain, since the fix reworded that
    /// accessor's contract and a future "cleanup" that drops its sliding arm
    /// would silently break decode instead of prefill.
    #[test]
    fn sliding_decode_still_forces_the_paged_kernel() {
        let sliding_like = PagedDecodePolicyInput {
            mode: PagedDecodeMode::Auto,
            query_dtype: DType::BFloat16,
            // What `prefill_sdpa_cache_dtype` returns for a sliding adapter.
            cache_dtype: None,
            context_bucket_end: 128 * 1024,
            num_query_heads: 16,
            num_kv_heads: 2,
            head_dim: 512,
            block_size: 16,
            logical_full_attention_invocations: 8,
            graph_backend_available: true,
            direct_grouped_candidate: false,
            live_headroom_bytes: Some(64 * 1024 * 1024 * 1024),
            sdpa_failed_in_bucket: false,
        };
        let plan = select_paged_decode_plan(sliding_like);
        assert_eq!(
            plan.path,
            PagedDecodePath::PagedAttention,
            "a sliding group must decode on the paged kernel: it is the only decode \
             route that applies the window kernel-side"
        );
        assert_eq!(plan.reason, PagedDecodeReason::UnsupportedDtype);

        // Control: the same geometry with a BF16 (global) cache is free to
        // take the dense decode route, so the assertion above is about the
        // sliding signal and not about the geometry being rejected anyway.
        let global_like = PagedDecodePolicyInput {
            cache_dtype: Some(DType::BFloat16),
            ..sliding_like
        };
        assert_eq!(
            select_paged_decode_plan(global_like).path,
            PagedDecodePath::PagedPoolSdpa,
            "the control geometry must be SDPA-eligible, else the sliding assertion \
             above passes for the wrong reason"
        );
    }

    #[test]
    fn gemma4_prefill_aux_preplan_only_selects_a_v2_layout_when_safe() {
        assert_eq!(
            gemma4_paged_prefill_v2_layout_for_chunk(
                Gemma4PagedPrefillRoutePolicy::NonV2,
                2048,
                2064,
                16,
                1,
                512,
            ),
            None,
            "a forced 2K SDPA chunk must remain at the configured compute size"
        );
        assert_eq!(
            gemma4_paged_prefill_v2_layout_for_chunk(
                Gemma4PagedPrefillRoutePolicy::Auto,
                8192,
                27_954,
                16,
                1,
                512,
            ),
            None,
            "auto must pre-plan SDPA when the varlen V2 auxiliary layout is unsafe"
        );
        assert_eq!(
            gemma4_paged_prefill_v2_layout_for_chunk(
                Gemma4PagedPrefillRoutePolicy::ForceVarlen,
                8192,
                27_954,
                16,
                1,
                512,
            ),
            Some(PagedAttentionV2Layout::Varlen),
            "an explicit varlen route remains V2-capped"
        );
    }

    #[test]
    fn gemma4_cache_hit_prefill_operators_preserve_causal_values() -> Result<()> {
        use std::sync::{Arc, Mutex};

        use half::bf16;
        use mlx_paged_attn::{BlockAllocator, LayerKVPool, PagedAttentionConfig};

        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping Gemma4 paged-prefill operator parity without GPU paged backend");
            return Ok(());
        }

        let cfg = PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 512,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match LayerKVPool::new(cfg, 4, 4, mlx_paged_attn::metal::MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(err) => {
                eprintln!("skipping Gemma4 paged-prefill operator parity: {err}");
                return Ok(());
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let keys = MxArray::zeros(&[4, 1, 512], Some(DType::BFloat16)).unwrap();
        let mut value_bits = Vec::with_capacity(4 * 512);
        for token_idx in 0..4 {
            value_bits.extend(std::iter::repeat_n(
                bf16::from_f32((token_idx + 1) as f32).to_bits(),
                512,
            ));
        }
        let values = MxArray::from_bfloat16(&value_bits, &[4, 1, 512]).unwrap();
        match adapter.update_keys_values_native(0, &keys, &values, 0) {
            Ok(()) => {}
            Err(err) if err.contains("Metal GPU not available") => {
                eprintln!("skipping Gemma4 paged-prefill operator parity: {err}");
                return Ok(());
            }
            Err(err) => panic!("unexpected native paged write failure: {err}"),
        }

        let queries = MxArray::zeros(&[2, 2, 512], Some(DType::BFloat16)).unwrap();
        let legacy = adapter
            .gather_kv_for_prefill_chunk(0, &queries, 2, 1.0)
            .expect("legacy paged prefill");
        let varlen = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &queries, 2, 1.0)
            .expect("compact varlen prefill");
        let (gathered_keys, gathered_values) = adapter
            .gather_kv_for_prefill_sdpa(0, 4)
            .expect("graph-native paged gather");
        let queries_bhtd = queries
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .reshape(&[1, 2, 2, 512])
            .unwrap();
        let sdpa = scaled_dot_product_attention_causal(
            &queries_bhtd,
            &gathered_keys,
            &gathered_values,
            1.0,
        )?
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[2, 2, 512])?;

        let outputs = [
            ("paged_pool_sdpa", sdpa),
            ("paged_attention_varlen", varlen),
            ("paged_attention_legacy", legacy),
        ];
        for (path, output) in outputs {
            let values = output.to_float32().unwrap();
            for (token_idx, expected) in [2.0_f32, 2.5].into_iter().enumerate() {
                for head_idx in 0..2 {
                    let actual = values[(token_idx * 2 + head_idx) * 512];
                    assert!(
                        (actual - expected).abs() < 0.06,
                        "{path} token={token_idx} head={head_idx}: got {actual}, expected {expected}"
                    );
                }
            }
        }

        // Single-token decode route parity over the same physical pool. Both
        // operators consume every recorded key, so zero queries must yield the
        // same uniform average of the four value rows (2.5) for every head.
        let decode_queries = MxArray::zeros(&[1, 2, 512], Some(DType::BFloat16)).unwrap();
        let paged_decode = adapter
            .gather_kv_for_decode_graph(0, &decode_queries, 1.0, 1.0)
            .expect("graph-native paged decode");
        let (decode_keys, decode_values) = adapter
            .gather_kv_for_prefill_sdpa(0, 4)
            .expect("graph-native compact decode gather");
        let decode_queries_bhtd = decode_queries.reshape(&[1, 2, 1, 512]).unwrap();
        let sdpa_decode = scaled_dot_product_attention(
            &decode_queries_bhtd,
            &decode_keys,
            &decode_values,
            1.0,
            None,
        )?
        .reshape(&[1, 2, 512])?;
        let paged_values = paged_decode.to_float32().unwrap();
        let sdpa_values = sdpa_decode.to_float32().unwrap();
        assert_eq!(paged_values.len(), sdpa_values.len());
        for (idx, (paged, sdpa)) in paged_values.iter().zip(sdpa_values.iter()).enumerate() {
            assert!(
                (paged - sdpa).abs() < 0.06,
                "decode operator mismatch at element {idx}: paged={paged}, sdpa={sdpa}"
            );
            assert!(
                (sdpa - 2.5).abs() < 0.06,
                "decode SDPA value mismatch at element {idx}: got {sdpa}, expected 2.5"
            );
        }
        Ok(())
    }

    #[test]
    fn proportional_rope_preserves_bfloat16_input_dtype() {
        let rope = Gemma4ProportionalRoPE::new(256, 0.25, 1_000_000.0).unwrap();
        let values = vec![half::bf16::from_f32(0.25).to_bits(); 256];
        let input = MxArray::from_bfloat16(&values, &[1, 1, 1, 256]).unwrap();
        let output = rope.forward(&input, 0).unwrap();

        assert_eq!(output.dtype().unwrap(), DType::BFloat16);
    }

    #[test]
    fn trim_mask_rejects_mask_shorter_than_kv() {
        let mask = MxArray::zeros(&[1, 1, 2, 3], None).unwrap();
        let err = match trim_mask(Some(&mask), 4) {
            Ok(_) => panic!("expected trim_mask to reject a short mask"),
            Err(err) => err,
        };
        assert!(
            err.reason.contains("mask is shorter than K/V"),
            "unexpected error: {}",
            err.reason
        );
    }

    #[test]
    fn trim_mask_trims_longer_mask_to_kv_len() {
        let mask = MxArray::zeros(&[1, 1, 2, 5], None).unwrap();
        let trimmed = trim_mask(Some(&mask), 3).unwrap().unwrap();
        assert_eq!(trimmed.shape_at(0).unwrap(), 1);
        assert_eq!(trimmed.shape_at(1).unwrap(), 1);
        assert_eq!(trimmed.shape_at(2).unwrap(), 2);
        assert_eq!(trimmed.shape_at(3).unwrap(), 3);
    }
}
