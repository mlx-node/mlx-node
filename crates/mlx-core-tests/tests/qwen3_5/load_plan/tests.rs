use super::*;

mod lane_plan;

/// The runway follows the layout's `kvRunwayPages` and adds one GDN cell of
/// blocks: bf16 27B 64 pages (2,048 tokens) + 147 = 275; int8 27B one
/// 128-page extent (4,096 tokens) + 290 = 546; int8 35B (2 heads) one
/// 256-page extent (8,192 tokens) + its cell. Mutation W2: tokens fixed at
/// 2,048 → int8 27B 418 → red.
#[test]
fn qwen35_runway_follows_kv_runway_pages() {
    let layout = |layers, heads, format| KvLayout::of(layers, heads, 256, DType::BFloat16, format);
    let bf16 = layout(16, 4, KvFormat::Bf16);
    let int8 = layout(16, 4, KvFormat::Int8);
    assert_eq!(
        qwen35_runway_blocks(16, 1 << 20, 153_944_064, &bf16),
        128 + 147
    );
    assert_eq!(qwen35_runway_blocks(16, 1 << 20, 0, &bf16), 128);
    assert_eq!(
        qwen35_runway_blocks(16, 532_480, 153_944_064, &int8),
        256 + 290
    );
    let moe = layout(10, 2, KvFormat::Int8);
    assert_eq!(moe.runway_pages(), 256);
    let bpb = mlx_paged_attn::profile::bytes_per_block(
        10,
        2,
        256,
        16,
        mlx_paged_attn::metal::MetalDtype::Int8,
    )
    .unwrap();
    assert_eq!(bpb, 166_400);
    assert_eq!(
        qwen35_runway_blocks(16, bpb, 64_389_120, &moe),
        512 + 64_389_120u64.div_ceil(166_400) as u32
    );
}

/// The pool's element type: bf16 or int8 only where the in-place prefill
/// attention kernel exists (query group 4 / 6 / 8 / 16, head 128 / 256, 16- /
/// 32-token blocks) on any GPU family, int8 only for BF16 rows; else the
/// load fails with the kernel named. Mutation L1: the geometry clause
/// applies to int8 pages only → red (the bf16 4/2-head head-32 pool loads).
/// Mutation A1: the Apple9 floor restored → red under
/// `MLX_METAL_GPU_ARCH=applegpu_g13s` (an M1 pool refused).
#[test]
fn pool_needs_a_prefill_kernel_geometry() {
    use mlx_paged_attn::metal::MetalDtype;
    let dtype = |format, (query, kv, dim), bs, compute| {
        qwen35_pool_cache_dtype("t", format, PoolHeads { query, kv, dim }, bs, compute)
    };
    for format in [KvFormat::Int8, KvFormat::Bf16] {
        let want = match format {
            KvFormat::Int8 => MetalDtype::Int8,
            KvFormat::Bf16 => MetalDtype::BFloat16,
            KvFormat::Nvfp4 | KvFormat::Fp8 => unreachable!("loop tests only Int8 and Bf16"),
        };
        for (heads, bs) in [((24, 4, 256), 16), ((32, 2, 256), 32), ((16, 4, 128), 16)] {
            assert_eq!(
                dtype(format, heads, bs, DType::BFloat16).unwrap(),
                want,
                "{format:?} {heads:?} bs {bs}"
            );
        }
        for (heads, bs) in [((4, 2, 32), 16), ((24, 4, 256), 8), ((40, 4, 256), 16)] {
            let error = dtype(format, heads, bs, DType::BFloat16).unwrap_err();
            assert!(
                error
                    .reason
                    .contains("no paged-attention kernel for layout"),
                "{format:?} {heads:?} bs {bs}: {}",
                error.reason
            );
        }
    }
    assert_eq!(
        dtype(KvFormat::Bf16, (24, 4, 256), 16, DType::Float16).unwrap(),
        MetalDtype::BFloat16
    );
    let error = dtype(KvFormat::Int8, (24, 4, 256), 16, DType::Float16).unwrap_err();
    assert!(
        error.reason.contains("BF16 rows") && error.reason.contains("kvFormat 'bf16'"),
        "{}",
        error.reason
    );
}

/// The unset default is int8 only where the pool would get int8 pages, so a
/// default load never fails: a paged 8-token block keeps bf16, a 16-token
/// block takes int8 (a pool, head 256, BF16), at the 27B's GQA 6
/// and at the 122B's 32 / 2 (GQA 16). An explicit int8 stays int8.
/// Mutation B1: the default ignores the block size → red.
/// Mutation D1: `default_for_geometry` keeps a `gqa <= 8` clause → red at
/// 32 / 2.
#[test]
fn unset_kv_format_defaults_to_int8_only_where_the_pool_has_kernels() {
    if !crate::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    for (q_heads, kv_heads) in [(24, 4), (32, 2)] {
        let mut config = crate::dflash2_decode::tests::qwen38_27b_cfg();
        config.num_heads = q_heads;
        config.num_kv_heads = kv_heads;
        config.kv_format = None;
        config.paged_block_size = Some(16);
        let label = format!("{q_heads} / {kv_heads}");
        assert_eq!(
            config.kv_format_for(DType::BFloat16),
            KvFormat::Int8,
            "{label}"
        );
        config.paged_block_size = Some(8);
        assert_eq!(
            config.kv_format_for(DType::BFloat16),
            KvFormat::Bf16,
            "{label}"
        );
        config.paged_block_size = Some(16);
        super::NO_METAL_POOL.with(|off| off.set(true));
        assert_eq!(
            config.kv_format_for(DType::BFloat16),
            KvFormat::Bf16,
            "{label} off Metal"
        );
        super::NO_METAL_POOL.with(|off| off.set(false));
        config.kv_format = Some("int8".to_string());
        assert_eq!(
            config.kv_format_for(DType::BFloat16),
            KvFormat::Int8,
            "{label}"
        );
    }
}

/// A saved config never carries the load's pinned `kv_format` (Splash
/// `--kv-format` is a runtime option), while a source config.json's value is
/// still read. Mutation: drop `skip_serializing` → red.
#[test]
fn pinned_kv_format_is_never_saved() {
    let mut config = crate::dflash2_decode::tests::qwen38_27b_cfg();
    config.pin_kv_format(Some(KvFormat::Int8), DType::BFloat16);
    let saved = serde_json::to_value(&config).unwrap();
    assert!(saved.get("kv_format").is_none(), "{saved}");
    let mut source = saved;
    source["kv_format"] = serde_json::json!("bf16");
    let read: mlx_core::models::qwen3_5::config::Qwen3_5Config =
        serde_json::from_value(source).unwrap();
    assert_eq!(read.kv_format.as_deref(), Some("bf16"));
}

/// `maxMemoryBytes` reaches the plan as given and is refused unless
/// positive. Mutation: accept 0 in `max_memory_option` → red.
#[test]
fn max_memory_load_option_reaches_the_plan() {
    assert_eq!(max_memory_option("Qwen3.5", None).expect("unset"), None);
    assert_eq!(
        max_memory_option("Qwen3.5", Some(21_474_836_480)).expect("20 GiB"),
        Some(21_474_836_480)
    );
    for bad in [0, -1] {
        let err = max_memory_option("Qwen3.5", Some(bad)).expect_err("not positive");
        assert_eq!(
            err.reason,
            "Qwen3.5 load: maxMemoryBytes must be a positive byte count"
        );
    }
}

/// A BF16 checkpoint with no `mtp.*` weights.
fn bf16_header() -> CheckpointHeader {
    CheckpointHeader {
        compute: DType::BFloat16,
        mtp: HashMap::new(),
    }
}

fn estimate_fixture_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen35-estimate-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A sparse file of `bytes`: the estimate only reads its length.
fn sparse_file(path: &std::path::Path, bytes: u64) {
    std::fs::File::create(path).unwrap().set_len(bytes).unwrap();
}

/// The 27B target geometry and its DFlash2 draft, as config files only.
fn write_27b_fixture(target: &std::path::Path, draft: &std::path::Path) {
    let layer_types = (0..64)
        .map(|layer| {
            if layer % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    std::fs::write(
        target.join("config.json"),
        serde_json::json!({
            "model_type": "qwen3_5",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 17408,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "layer_types": layer_types,
        })
        .to_string(),
    )
    .unwrap();
    let draft_layers = vec!["sliding_attention"; 5];
    std::fs::write(
        draft.join("config.json"),
        serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248070,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 19, 33, 47, 61],
            },
            "head_dim": 128,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "layer_types": draft_layers,
            "max_position_embeddings": 262144,
            "num_attention_heads": 32,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "num_target_layers": 64,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            "sliding_window": 2048,
            "vocab_size": 248320,
        })
        .to_string(),
    )
    .unwrap();
}

/// The load-free estimate prices the plan a load makes on the same device,
/// with the target's and the draft's weight files as active bytes: on the
/// M3 Pro working set (27 GiB) with 16,000 MiB of target shards and a
/// 1,357 MiB draft, the one window equals the load planner's at active
/// 17,357 MiB (the int8 pool lane with the draft state, 221,177).
/// Mutation: leave the draft file out of the active bytes in
/// `estimate_qwen35_load` → red.
#[test]
fn estimate_matches_the_load_plan() {
    const MIB: u64 = 1 << 20;
    let target = estimate_fixture_dir("target");
    let draft = estimate_fixture_dir("draft");
    write_27b_fixture(&target, &draft);
    sparse_file(
        &target.join("model-00001-of-00002.safetensors"),
        9_000 * MIB,
    );
    sparse_file(
        &target.join("model-00002-of-00002.safetensors"),
        7_000 * MIB,
    );
    sparse_file(&target.join("notes.bin"), 4_096 * MIB);
    sparse_file(&draft.join("model.safetensors"), 1_357 * MIB);

    let source = CheckpointSource::Dir(target.clone());
    let weight_bytes = checkpoint_weight_bytes(&source).expect("target weight bytes");
    assert_eq!(weight_bytes, 16_000 * MIB, "only safetensors shards count");

    let live = LiveMemory {
        working_set_bytes: 27 << 30,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(Some(live)));
    let estimate = estimate_qwen35_load(
        "Qwen3.5",
        &EstimateInput {
            asset_dir: &target,
            moe: false,
            weight_bytes,
            planes_bytes: 0,
            header: bf16_header(),
            draft_dir: Some(&draft),
            kv_format: None,
            max_memory_bytes: None,
            max_context: None,
            cache_disk: CacheDisk::Auto,
        },
    );
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
    let estimate = estimate.expect("estimate").expect("readable device");

    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
            .unwrap();
    let mut config = mlx_core::models::qwen3_5::persistence::parse_config(&raw).unwrap();
    let format = config.pin_kv_format(None, DType::BFloat16);
    let draft_config = mlx_core::models::qwen3_5::dflash2::read_dflash2_config(&draft).unwrap();
    let block_size = config.paged_block_size();
    let bytes_per_block = mlx_paged_attn::profile::bytes_per_block(
        16,
        4,
        256,
        block_size,
        qwen35_pool_cache_dtype(
            "t",
            format,
            PoolHeads::of(&config),
            block_size,
            DType::BFloat16,
        )
        .unwrap(),
    )
    .unwrap();
    let mut lanes = LoadLanes {
        config: &config,
        recurrent_state_bytes: config.recurrent_state_bytes(),
        pool: mlx_core::engine::persistence::paged_kv_backend_available().then_some(PoolGeometry {
            format,
            bytes_per_block,
            block_size,
            layers: 16,
            explicit_mib: None,
        }),
        draft: Some(DraftTerms::of(&draft_config, 1_357 * MIB)),
        mtp: false,
        draft_lanes: false,
        lanes: mlx_core::models::qwen3_5::load_plan::qwen35_scheduler_lanes(),
        expert_row_bytes: 0,
        state_staging_bytes: 0,
    };
    let plan = plan_with_disk(
        "Qwen3.5",
        &mut lanes,
        LiveMemory {
            active_bytes: 17_357 * MIB,
            ..live
        },
        None,
        None,
        CacheDisk::Auto,
    )
    .expect("load plan");
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();

    let window = plan.pool.expect("pool lane").lane.window;
    assert_eq!(plan.footprint.state_staging_bytes, 159_842_304);
    #[cfg(target_os = "macos")]
    assert_eq!(window.maximum(), 212_985);
    #[cfg(not(target_os = "macos"))]
    assert!(window.maximum() > 212_985, "window={}", window.maximum());
    assert_eq!(
        estimate,
        Qwen35ContextEstimate {
            window_tokens: window.maximum(),
            bound: window.bound().to_string(),
        }
    );
}

/// A sym8 checkpoint plans the pool like any other (its mixed-dtype operands
/// are cast to the pool's io dtype): its estimate equals the affine one.
/// Mutation N8: the estimate re-pins sym8 to no pool → red (the no-pool
/// estimate refuses the int8 default).
#[test]
fn sym8_estimate_plans_the_pool() {
    let target = estimate_fixture_dir("sym8");
    let draft = estimate_fixture_dir("sym8-draft");
    write_27b_fixture(&target, &draft);
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| {
        cell.set(Some(LiveMemory {
            working_set_bytes: 27 << 30,
            active_bytes: 0,
            registered_pool_bytes: 0,
        }))
    });
    let estimate = || {
        estimate_qwen35_load(
            "Qwen3.5",
            &EstimateInput {
                asset_dir: &target,
                moe: false,
                weight_bytes: 16_000 << 20,
                planes_bytes: 0,
                header: bf16_header(),
                draft_dir: None,
                kv_format: None,
                max_memory_bytes: None,
                max_context: None,
                cache_disk: CacheDisk::Off,
            },
        )
    };
    let affine = estimate();
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
            .unwrap();
    config["quantization"] = serde_json::json!({"mode": "sym8", "bits": 8, "group_size": null});
    std::fs::write(target.join("config.json"), config.to_string()).unwrap();
    let sym8 = estimate();
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    let affine = affine.expect("estimate").expect("readable device");
    assert_eq!(affine.bound, "model");
    assert_eq!(sym8.expect("estimate").expect("readable device"), affine);
}

/// An unknown family is refused before any file is read. Mutation: map
/// every other type to the dense parser → red.
#[test]
fn estimate_refuses_another_family() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let err = runtime
        .block_on(estimate_qwen35_context_window(
            "/nonexistent".to_string(),
            "gemma4".to_string(),
            None,
        ))
        .expect_err("gemma4 is not a Qwen3.5 family");
    assert!(err.reason.contains("not qwen3_5 or qwen3_5_moe"), "{err}");
}

/// The coordinator holds this load's pool with its 64 MiB of staging, which
/// the audit already charges from the plan: a footprint exactly at the hard
/// budget passes. Mutation: subtract only `pool_bytes` from the registered
/// bytes in `measured_after_load` → red (other pools 3 GiB + 64 MiB, and the
/// audit fails 64 MiB over).
#[test]
fn audit_counts_this_pools_staging_once() {
    use mlx_core::engine::memory_plan::{
        MemoryBound, PIPELINE_RESERVE_BYTES, RUNTIME_OVERHEAD_RESERVE_BYTES, audit,
    };
    const MIB: u64 = 1 << 20;
    let staging = mlx_paged_attn::RESTORE_STAGING_BYTES;
    let (active, pool, others) = (17_357 * MIB, 275 * MIB, 3 << 30);
    let plan = MemoryPlan {
        footprint: MemoryFootprint {
            working_set_bytes: 28_991_029_248,
            max_memory_bytes: None,
            active_bytes: active,
            other_pool_bytes: others,
            staging_bytes: staging,
            state_staging_bytes: 0,
            draft_weights_bytes: 0,
            held_back_bytes: 0,
            margin: mlx_core::engine::memory_plan::Margin::Ledger,
        },
        margin_bytes: 0,
        hard_budget_bytes: active
            + pool
            + others
            + staging
            + PIPELINE_RESERVE_BYTES
            + RUNTIME_OVERHEAD_RESERVE_BYTES,
        bound: MemoryBound::DeviceMemory,
        fixed_bytes: 0,
        dynamic_budget_bytes: 0,
        pool: None,
    };
    let live = LiveMemory {
        working_set_bytes: 28_991_029_248,
        active_bytes: active,
        registered_pool_bytes: others + pool + staging,
    };
    let measured = measured_after_load(&plan, live, pool);
    assert_eq!(measured.other_pool_bytes, others);
    assert_eq!(audit(&plan, measured), Ok(()));
    let flat = measured_after_load(
        &plan,
        LiveMemory {
            registered_pool_bytes: others,
            ..live
        },
        0,
    );
    assert_eq!(flat.other_pool_bytes, others);
}

const MIB: u64 = 1 << 20;

/// The 27B fixture's estimate at a working set of `working_set` bytes, with
/// 16,000 MiB of target shards and a 1,357 MiB draft.
fn estimate_27b(
    tag: &str,
    working_set: u64,
    max_memory_bytes: Option<u64>,
    max_context: Option<u32>,
) -> Result<Option<Qwen35ContextEstimate>> {
    let target = estimate_fixture_dir(tag);
    let draft = estimate_fixture_dir(&format!("{tag}-draft"));
    write_27b_fixture(&target, &draft);
    sparse_file(&draft.join("model.safetensors"), 1_357 * MIB);
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| {
        cell.set(Some(LiveMemory {
            working_set_bytes: working_set,
            active_bytes: 0,
            registered_pool_bytes: 0,
        }))
    });
    let estimate = estimate_qwen35_load(
        "Qwen3.5",
        &EstimateInput {
            asset_dir: &target,
            moe: false,
            weight_bytes: 16_000 * MIB,
            planes_bytes: 0,
            header: bf16_header(),
            draft_dir: Some(&draft),
            kv_format: None,
            max_memory_bytes,
            max_context,
            cache_disk: CacheDisk::Off,
        },
    );
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    estimate
}

/// The 27B plan at `working_set` with the target served for `max_context`.
fn plan_27b(tag: &str, working_set: u64, max_context: Option<u32>) -> MemoryPlan {
    plan_27b_with_draft(tag, working_set, max_context, 262_144)
}

/// [`plan_27b`] with a draft whose config says `draft_trained` tokens.
fn plan_27b_with_draft(
    tag: &str,
    working_set: u64,
    max_context: Option<u32>,
    draft_trained: u32,
) -> MemoryPlan {
    plan_27b_as(tag, working_set, max_context, draft_trained, None)
}

/// [`plan_27b_with_draft`] with the load's `kvFormat`.
fn plan_27b_as(
    tag: &str,
    working_set: u64,
    max_context: Option<u32>,
    draft_trained: u32,
    kv_format: Option<KvFormat>,
) -> MemoryPlan {
    plan_27b_lanes(
        tag,
        working_set,
        max_context,
        draft_trained,
        kv_format,
        false,
    )
}

/// [`plan_27b_as`]; with `mtp` set, the target has one MTP layer and no
/// draft.
fn plan_27b_lanes(
    tag: &str,
    working_set: u64,
    max_context: Option<u32>,
    draft_trained: u32,
    kv_format: Option<KvFormat>,
    mtp: bool,
) -> MemoryPlan {
    plan_27b_decode(
        tag,
        working_set,
        max_context,
        draft_trained,
        kv_format,
        mtp,
        !mtp,
        8,
    )
}

/// [`plan_27b_lanes`] with or without the draft, offering `lanes` decode
/// lanes.
#[allow(clippy::too_many_arguments)]
fn plan_27b_decode(
    tag: &str,
    working_set: u64,
    max_context: Option<u32>,
    draft_trained: u32,
    kv_format: Option<KvFormat>,
    mtp: bool,
    with_draft: bool,
    lanes: u32,
) -> MemoryPlan {
    plan_27b_disk(
        tag,
        working_set,
        max_context,
        draft_trained,
        kv_format,
        mtp,
        with_draft,
        lanes,
        None,
    )
    .expect("load plan")
}

/// [`plan_27b_decode`] through [`plan_with_disk`] when `cache_disk` is set.
#[allow(clippy::too_many_arguments)]
fn plan_27b_disk(
    tag: &str,
    working_set: u64,
    max_context: Option<u32>,
    draft_trained: u32,
    kv_format: Option<KvFormat>,
    mtp: bool,
    with_draft: bool,
    lanes: u32,
    cache_disk: Option<CacheDisk>,
) -> Result<MemoryPlan> {
    let target = estimate_fixture_dir(tag);
    let draft = estimate_fixture_dir(&format!("{tag}-draft"));
    write_27b_fixture(&target, &draft);
    let draft_json = draft.join("config.json");
    let mut raw_draft: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&draft_json).unwrap()).unwrap();
    raw_draft["max_position_embeddings"] = serde_json::json!(draft_trained);
    std::fs::write(&draft_json, raw_draft.to_string()).unwrap();
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
            .unwrap();
    let mut config = mlx_core::models::qwen3_5::persistence::parse_config(&raw).unwrap();
    config.rope_scaling =
        Some(RopeScaling::served_for("Qwen3.5", 262_144, config.scaling(), max_context).unwrap());
    if mtp {
        config.n_mtp_layers = 1;
    }
    let format = config.pin_kv_format(kv_format, DType::BFloat16);
    let draft_config = mlx_core::models::qwen3_5::dflash2::read_dflash2_config(&draft).unwrap();
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    let block_size = config.paged_block_size();
    let bytes_per_block = mlx_paged_attn::profile::bytes_per_block(
        16,
        4,
        256,
        block_size,
        qwen35_pool_cache_dtype(
            "t",
            format,
            PoolHeads::of(&config),
            block_size,
            DType::BFloat16,
        )
        .unwrap(),
    )
    .unwrap();
    let mut lanes = LoadLanes {
        config: &config,
        recurrent_state_bytes: config.recurrent_state_bytes(),
        pool: Some(PoolGeometry {
            format,
            bytes_per_block,
            block_size,
            layers: 16,
            explicit_mib: None,
        }),
        draft: with_draft.then(|| DraftTerms::of(&draft_config, 1_357 * MIB)),
        mtp,
        draft_lanes: false,
        lanes,
        expert_row_bytes: 0,
        state_staging_bytes: 0,
    };
    let live = LiveMemory {
        working_set_bytes: working_set,
        active_bytes: 17_357 * MIB,
        registered_pool_bytes: 0,
    };
    match cache_disk {
        Some(cache_disk) => {
            plan_with_disk("Qwen3.5", &mut lanes, live, None, max_context, cache_disk)
        }
        None => evaluate_qwen35_plan("Qwen3.5", &lanes, live, None),
    }
}

/// Splash `stateStagingBytes`: a draft load with the SSD tier sets one
/// state (GDN cell + draft window, 159,842,304 B on 27B) aside as fixed
/// bytes, and the window gives up what those bytes held; a pool load
/// without a draft sets its GDN cell aside (153,944,064 B). A quota below
/// one state sets nothing aside; an automatic tier that would cost a
/// `--max-context` the plan holds without it turns off.
/// Mutations SG1 (staging left out of fixed bytes) and AL1 (a load without
/// a draft stages nothing) → red.
#[test]
fn staging_moves_the_plan_once() {
    const STATE: u64 = 159_842_304;
    let plan = |tag, max_context, mtp: Option<bool>, disk| {
        plan_27b_disk(
            tag,
            27 << 30,
            max_context,
            262_144,
            None,
            mtp.is_some(),
            mtp.is_none(),
            8,
            disk,
        )
    };
    let off = plan("staging-off", None, None, Some(CacheDisk::Off)).expect("off plan");
    let auto = plan("staging-auto", None, None, Some(CacheDisk::Auto)).expect("auto plan");
    assert_eq!(off.footprint.state_staging_bytes, 0);
    assert_eq!(auto.footprint.state_staging_bytes, STATE);
    assert_eq!(auto.fixed_bytes, off.fixed_bytes + STATE);
    let window = |plan: &MemoryPlan| plan.pool.as_ref().expect("pool lane").lane.window;
    let (off_window, auto_window) = (window(&off).maximum(), window(&auto).maximum());
    assert!(auto_window < off_window, "{auto_window} vs {off_window}");
    assert_eq!(
        auto.dynamic_budget_bytes + STATE,
        off.dynamic_budget_bytes,
        "the staging comes out of the dynamic budget once"
    );
    #[cfg(target_os = "macos")]
    assert_eq!((off_window, auto_window), (221_177, 212_985));
    #[cfg(not(target_os = "macos"))]
    assert!(
        off_window >= 221_177 && auto_window < off_window,
        "off_window={off_window} auto_window={auto_window}"
    );

    // A load without a draft stages its GDN cell alone (Splash
    // `QwenStateStorage::stagingBytes` with no window span).
    const CELL: u64 = 153_944_064;
    let mtp_off = plan("staging-mtp-off", None, Some(false), Some(CacheDisk::Off)).unwrap();
    let mtp_auto = plan("staging-mtp-auto", None, Some(false), Some(CacheDisk::Auto)).unwrap();
    assert_eq!(mtp_off.footprint.state_staging_bytes, 0);
    assert_eq!(mtp_auto.footprint.state_staging_bytes, CELL);
    assert_eq!(mtp_auto.fixed_bytes, mtp_off.fixed_bytes + CELL);
    let (plain_off, plain_auto) = (window(&mtp_off).maximum(), window(&mtp_auto).maximum());
    #[cfg(target_os = "macos")]
    assert_eq!((plain_off, plain_auto), (155_641, 151_545));
    #[cfg(not(target_os = "macos"))]
    assert!(
        plain_off >= 155_641 && plain_auto < plain_off,
        "plain_off={plain_off} plain_auto={plain_auto}"
    );

    let small = plan(
        "staging-small",
        None,
        None,
        Some(CacheDisk::Bytes(100 << 20)),
    )
    .unwrap();
    assert_eq!(small.footprint.state_staging_bytes, 0);
    assert_eq!(small, off);

    let between = (auto_window + off_window) / 2;
    let capped_off =
        plan("staging-cap-off", Some(between), None, Some(CacheDisk::Off)).expect("fits without");
    let capped_auto = plan(
        "staging-cap-auto",
        Some(between),
        None,
        Some(CacheDisk::Auto),
    )
    .expect("the automatic tier turns off");
    assert_eq!(capped_auto.footprint.state_staging_bytes, 0);
    assert_eq!(capped_auto, capped_off);
    assert!(
        plan(
            "staging-cap-sized",
            Some(between),
            None,
            Some(CacheDisk::Bytes(1 << 30))
        )
        .is_err(),
        "a sized tier keeps its staging and refuses the context"
    );
}

/// Splash `ServingRuntime::start`: an explicit `--max-context` above the one
/// window fails the load with Splash's text, naming what bound it.
/// Mutation: clamp instead of refuse in `check_max_context` → red.
#[test]
fn max_context_above_the_plan_is_refused() {
    let working_set = 27u64 << 30;
    let unset = estimate_27b("refuse-unset", working_set, None, None)
        .unwrap()
        .unwrap();
    let plan = unset.window_tokens;
    let error = estimate_27b("refuse-device", working_set, None, Some(plan + 1)).unwrap_err();
    assert_eq!(
        error.reason,
        format!(
            "Qwen3.5: --max-context {} exceeds the {plan} tokens the model and this Mac's \
             memory allow; omit it or pass at most {plan}",
            plan + 1
        )
    );
    let hard = mlx_core::engine::memory_plan::hard_budget_bytes(
        working_set,
        None,
        mlx_core::engine::memory_plan::Margin::Ledger,
    );
    let error = estimate_27b("refuse-flag", working_set, Some(hard), Some(plan + 1)).unwrap_err();
    assert!(
        error.reason.contains(&format!(
            "the {plan} tokens the model and --max-memory allow"
        )),
        "{}",
        error.reason
    );
    let at = estimate_27b("refuse-at", working_set, None, Some(plan))
        .unwrap()
        .unwrap();
    assert_eq!(at.window_tokens, plan);
}

/// Gate: a 100K cap publishes 102,400 while the plan still prices the
/// native window. Mutation: publish the lane maximum without
/// the cap in `estimate_qwen35_load` → red (262,144).
#[test]
fn a_100k_cap_gives_window_100k() {
    let estimate = estimate_27b("cap-100k", 128 << 30, None, Some(102_400))
        .unwrap()
        .unwrap();
    assert_eq!(estimate.window_tokens, 102_400);
    let plan = plan_27b("cap-100k-plan", 128 << 30, Some(102_400));
    assert_eq!(plan.pool.unwrap().lane.window.window, 262_144);
}

/// 400K plans the YaRN-served window. Mutation: price the
/// native window in `evaluate_qwen35_plan` → red (262,144, then refused).
#[test]
fn four_hundred_k_plans_the_served_window() {
    let plan = plan_27b("yarn-400k", 128 << 30, Some(409_600));
    assert_eq!(plan.pool.unwrap().lane.window.window, 409_600);
    let estimate = estimate_27b("yarn-400k-estimate", 128 << 30, None, Some(409_600))
        .unwrap()
        .unwrap();
    assert_eq!(estimate.window_tokens, 409_600);
    let unset = plan_27b("yarn-unset", 128 << 30, None);
    assert_eq!(unset.pool.unwrap().lane.window.window, 262_144);
}

/// The draft's trained context does not bound the window (Splash
/// `readDraftLayout` never reads it): a draft whose config says 131,072
/// tokens leaves the pool lane at the target's 262,144. Mutation: the
/// draft's 131,072 as `trained.min(..)` in `evaluate_qwen35_plan` → red.
#[test]
fn dflash2_lane_takes_the_target_window() {
    let plan = plan_27b_with_draft("draft-cap", 128 << 30, None, 131_072);
    assert_eq!(plan.pool.unwrap().lane.window.window, 262_144);
}

/// A load whose device memory is unreadable has no plan, so it serves at
/// most its native window.
/// Mutation: accept any context in `check_unplanned_max_context` → red.
#[test]
fn unplanned_context_past_native_is_refused() {
    let target = estimate_fixture_dir("unplanned");
    let draft = estimate_fixture_dir("unplanned-draft");
    write_27b_fixture(&target, &draft);
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
            .unwrap();
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    let config = mlx_core::models::qwen3_5::persistence::parse_config(&raw).unwrap();
    assert!(check_unplanned_max_context("Qwen3.5", &config, Some(262_144)).is_ok());
    let error = check_unplanned_max_context("Qwen3.5", &config, Some(300_000)).unwrap_err();
    assert_eq!(
        error.reason,
        "Qwen3.5: --max-context 300000 is past the native window of 262144, and this load has \
         no memory plan to hold it"
    );
}

/// With the device unreadable the estimate refuses what the load refuses,
/// so `/v1/models` never lists a window the load then fails.
/// Mutation: the estimate returns no estimate without the check → red.
#[test]
fn unplanned_estimate_refuses_what_the_load_refuses() {
    let target = estimate_fixture_dir("unplanned-estimate");
    let draft = estimate_fixture_dir("unplanned-estimate-draft");
    write_27b_fixture(&target, &draft);
    let estimate = |max_context| {
        estimate_qwen35_load(
            "Qwen3.5",
            &EstimateInput {
                asset_dir: &target,
                moe: false,
                weight_bytes: 16_000 << 20,
                planes_bytes: 0,
                header: bf16_header(),
                draft_dir: None,
                kv_format: None,
                max_memory_bytes: None,
                max_context,
                cache_disk: CacheDisk::Off,
            },
        )
    };
    mlx_core::engine::memory_plan::LIVE_MEMORY_UNREADABLE.with(|cell| cell.set(true));
    let within = estimate(Some(100_000));
    let past = estimate(Some(300_000));
    mlx_core::engine::memory_plan::LIVE_MEMORY_UNREADABLE.with(|cell| cell.set(false));
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    assert_eq!(within.expect("within native"), None);
    assert_eq!(
        past.expect_err("past native without a plan").reason,
        "Qwen3.5: --max-context 300000 is past the native window of 262144, and this load has \
         no memory plan to hold it"
    );
}

/// Gate: the DFlash2 lane takes the one pool window (Splash
/// `CompositeStateLayout::laneBytes`). M3 Pro inputs (27 GiB working set,
/// 17,357 MiB active, the 27B with its DFlash2 draft), int8 pool: the lane
/// state (a GDN cell, the draft ring and the 4-bit context window,
/// 201,949,184) sits beside the pool,
/// the transient is the larger of the tapped prefill chunk and the 8-row
/// verify cycle with its free pool (491,126,784), the page is 1,064,960 B
/// in 128-page extents and the runway one extent plus a cell: 14,136 blocks
/// (7,178 MiB), window 221,177. No flat lane. A bf16 pool on the same
/// inputs holds 112,473.
/// Mutations: drop the draft state from the pool lane in
/// `evaluate_qwen35_plan` → red (more blocks); price the pool transient without
/// the draft taps → red (more blocks); the pool layout keeps `KvFormat::Bf16` →
/// red.
#[test]
fn dflash2_takes_the_one_pool_window() {
    let cell = 153_944_064u64;
    let int8 = plan_27b_as("int8-window", 27 << 30, None, 262_144, Some(KvFormat::Int8));
    let pool = int8.pool.expect("pool lane");
    assert_eq!(pool.bytes_per_block, 532_480);
    assert_eq!(pool.runway_blocks, 546);
    assert_eq!(pool.lane.lane_bytes, cell + 201_949_184);
    assert_eq!(pool.lane.extent_pages, 128);
    assert_eq!(pool.lane.window.bound(), "memory");
    #[cfg(target_os = "macos")]
    {
        assert_eq!(pool.max_blocks, 14_136);
        assert_eq!(pool.max_mib(), 7_178);
        assert_eq!(pool.lane.transient_bytes, 491_126_784);
        assert_eq!(pool.lane.window.maximum(), 221_177);
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Off macOS `RESTORE_STAGING_BYTES == 0`, giving +64 MiB more pool room.
        assert!(pool.max_blocks > 14_136);
        assert!(pool.lane.window.maximum() >= 221_177);
    }

    let bf16 = plan_27b_as("bf16-window", 27 << 30, None, 262_144, Some(KvFormat::Bf16));
    let bf16_pool = bf16.pool.expect("pool lane");
    assert_eq!(bf16_pool.bytes_per_block, 1 << 20);
    assert_eq!(bf16_pool.runway_blocks, 275);
    #[cfg(target_os = "macos")]
    assert_eq!(bf16_pool.lane.window.maximum(), 112_473);
    #[cfg(not(target_os = "macos"))]
    assert!(
        bf16_pool.lane.window.maximum() >= 112_473
            && pool.lane.window.maximum() > bf16_pool.lane.window.maximum()
    );
}

/// A dense draft load without a pool uses the eager flat lane and returns
/// the model's served window. MoE retains its separate Metal-pool gate.
#[test]
fn draft_without_a_pool_uses_the_dense_flat_lane() {
    let target = estimate_fixture_dir("draft-flat");
    let draft = estimate_fixture_dir("draft-flat-draft");
    write_27b_fixture(&target, &draft);
    sparse_file(&draft.join("model.safetensors"), 1_357 * MIB);
    super::NO_METAL_POOL.with(|off| off.set(true));
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| {
        cell.set(Some(LiveMemory {
            working_set_bytes: 27 << 30,
            active_bytes: 0,
            registered_pool_bytes: 0,
        }))
    });
    let estimate = estimate_qwen35_load(
        "Qwen3.5",
        &EstimateInput {
            asset_dir: &target,
            moe: false,
            weight_bytes: 1 << 30,
            planes_bytes: 0,
            header: bf16_header(),
            draft_dir: Some(&draft),
            kv_format: None,
            max_memory_bytes: None,
            max_context: None,
            cache_disk: CacheDisk::Off,
        },
    );
    mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
    super::NO_METAL_POOL.with(|off| off.set(false));
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    let estimate = estimate
        .expect("the dense flat lane accepts the draft")
        .expect("the live-memory estimate includes the served window");
    assert!(estimate.window_tokens > 0);
    assert_eq!(estimate.bound, "model");
}

/// One window for every turn: a load that can run MTP turns on
/// the pool lane (MTP heads, no draft) charges the MTP state it holds at the
/// window once, beside the pool (Splash `laneStateBytes`), scheduled or
/// serial. M3 Pro inputs, int8 pool: 155,641 (10,165 blocks).
/// `lane_bytes` carries the cell and the state at the window.
/// Mutation ST: `LaneKv::Pool::budget` ignores the state → red (a larger
/// window).
#[test]
fn mtp_state_prices_the_one_pool_window() {
    let cell = 153_944_064u64;
    let config = {
        let mut config = crate::dflash2_decode::tests::qwen38_27b_cfg();
        config.n_mtp_layers = 1;
        config
    };
    let plan = plan_27b_lanes(
        "mtp-once",
        27 << 30,
        None,
        262_144,
        Some(KvFormat::Int8),
        true,
    );
    let pool = plan.pool.expect("pool lane");
    let window = pool.lane.window.maximum();
    #[cfg(target_os = "macos")]
    {
        assert_eq!(window, 155_641);
        assert_eq!(pool.max_blocks, 10_165);
    }
    #[cfg(not(target_os = "macos"))]
    {
        assert!((155_641..262_144).contains(&window));
        assert!(pool.max_blocks >= 10_165);
    }
    assert_eq!(
        pool.lane.lane_bytes,
        cell + mlx_core::models::qwen3_5::scheduled_mtp::ScheduledMtpState::held_bytes(
            &config, window
        )
    );
}

/// A safetensors file of zero-filled `tensors` (name, dtype, shape).
fn write_safetensors(path: &std::path::Path, tensors: &[(&str, &str, &[usize])]) {
    let mut header = serde_json::Map::new();
    let mut end = 0usize;
    for (name, dtype, shape) in tensors {
        let width = match *dtype {
            "F32" | "U32" => 4,
            "F16" | "BF16" => 2,
            _ => 1,
        };
        let bytes = width * shape.iter().product::<usize>();
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [end, end + bytes]}),
        );
        end += bytes;
    }
    let mut json = serde_json::Value::Object(header).to_string();
    while !json.len().is_multiple_of(8) {
        json.push(' ');
    }
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(json.as_bytes());
    file.resize(file.len() + end, 0);
    std::fs::write(path, file).unwrap();
}

/// The window, or the refusal, a load of the 27B fixture whose embedding
/// computes in `compute` plans with 16,000 MiB of weights and no draft on
/// the M3 Pro working set: the load's own format pin, pool dtype and lane
/// dtype for that compute dtype. `mtp` is the load's `has_mtp_weights`.
fn load_window(
    target: &std::path::Path,
    compute: DType,
    kv_format: Option<KvFormat>,
    mtp: bool,
) -> Result<u32> {
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
            .unwrap();
    let mut config = mlx_core::models::qwen3_5::persistence::parse_config(&raw).unwrap();
    config.rope_scaling =
        Some(RopeScaling::served_for("Qwen3.5", 262_144, config.scaling(), None).unwrap());
    let format = config.pin_kv_format(kv_format, compute);
    let pool = if mlx_core::engine::persistence::paged_kv_backend_available() {
        let block_size = config.paged_block_size();
        let bytes_per_block = mlx_paged_attn::profile::bytes_per_block(
            16,
            4,
            256,
            block_size,
            qwen35_pool_cache_dtype(
                "Qwen3.5",
                format,
                PoolHeads::of(&config),
                block_size,
                compute,
            )?,
        )
        .unwrap();
        Some(PoolGeometry {
            format,
            bytes_per_block,
            block_size,
            layers: 16,
            explicit_mib: None,
        })
    } else {
        None
    };
    let lanes = LoadLanes {
        config: &config,
        recurrent_state_bytes: config.recurrent_state_bytes(),
        pool,
        draft: None,
        mtp,
        draft_lanes: false,
        lanes: 8,
        expert_row_bytes: 0,
        state_staging_bytes: 0,
    };
    let plan = evaluate_qwen35_plan(
        "Qwen3.5",
        &lanes,
        LiveMemory {
            working_set_bytes: 27 << 30,
            active_bytes: 16_000 * MIB,
            registered_pool_bytes: 0,
        },
        None,
    )?;
    Ok(plan
        .pool
        .map(|pool| pool.lane)
        .expect("a lane")
        .window
        .maximum())
}

/// The estimate resolves the compute dtype from the weights' headers by the
/// loaders' rule, so it pins the format and sizes the pool as the load
/// does: an f16 embedding gets the bf16 pool the load builds and an
/// explicit int8 fails with the load's refusal; a bf16 one gets int8 on
/// Metal. The header dtype equals what the loaded arrays give the rule.
/// Mutation CD1: the estimate pins BF16 again → red (f16 sized as int8).
#[test]
fn estimate_resolves_the_compute_dtype_like_the_load() {
    for (tag, dtype, compute) in [
        ("f16", "F16", DType::Float16),
        ("bf16", "BF16", DType::BFloat16),
    ] {
        let target = estimate_fixture_dir(&format!("compute-{tag}"));
        let draft = estimate_fixture_dir(&format!("compute-{tag}-draft"));
        write_27b_fixture(&target, &draft);
        write_safetensors(
            &target.join("model.safetensors"),
            &[
                ("model.language_model.embed_tokens.weight", dtype, &[8, 4]),
                ("model.language_model.norm.weight", dtype, &[4]),
            ],
        );
        let resolved = checkpoint_header(&CheckpointSource::Dir(target.clone()), false)
            .expect("header compute dtype")
            .compute;
        assert_eq!(resolved, compute, "{tag}");
        let loaded: std::collections::HashMap<String, mlx_core::array::MxArray> =
            mlx_core::engine::persistence::load_all_safetensors(&target, false)
                .unwrap()
                .into_iter()
                .filter_map(|(key, array)| {
                    Some((
                        mlx_core::models::qwen3_5::persistence::qwen35_text_key(&key)?,
                        array,
                    ))
                })
                .collect();
        assert_eq!(
            mlx_core::models::qwen3_5::persistence::embedding_compute_dtype(&loaded),
            resolved,
            "{tag}: the load's rule on the loaded arrays"
        );
        // Release lazy safetensors mmap handles before `remove_dir_all` on Windows.
        drop(loaded);
        for kv_format in [None, Some(KvFormat::Int8)] {
            mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| {
                cell.set(Some(LiveMemory {
                    working_set_bytes: 27 << 30,
                    active_bytes: 0,
                    registered_pool_bytes: 0,
                }))
            });
            let estimate = estimate_qwen35_load(
                "Qwen3.5",
                &EstimateInput {
                    asset_dir: &target,
                    moe: false,
                    weight_bytes: 16_000 * MIB,
                    planes_bytes: 0,
                    header: CheckpointHeader {
                        compute: resolved,
                        mtp: HashMap::new(),
                    },
                    draft_dir: None,
                    kv_format,
                    max_memory_bytes: None,
                    max_context: None,
                    cache_disk: CacheDisk::Off,
                },
            );
            mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
            match (estimate, load_window(&target, compute, kv_format, false)) {
                (Ok(estimate), Ok(window)) => assert_eq!(
                    estimate.expect("readable device").window_tokens,
                    window,
                    "{tag} {kv_format:?}"
                ),
                (Err(estimate), Err(load)) => {
                    assert_eq!(estimate.reason, load.reason, "{tag} {kv_format:?}")
                }
                (estimate, load) => panic!(
                    "{tag} {kv_format:?}: estimate {:?} but load {:?}",
                    estimate.map(|e| e.map(|e| e.window_tokens)),
                    load
                ),
            }
        }
        std::fs::remove_dir_all(&target).unwrap();
        std::fs::remove_dir_all(&draft).unwrap();
    }
}

/// The MoE estimate takes the MoE loader's rule: f16 affine embedding
/// scales beside bf16 norms are aligned to bf16 (`settle_compute_dtype`),
/// while the dense loader keeps f16 compute for the same tensors.
/// Mutation CD2: the MoE estimate takes the dense rule → red (F16).
#[test]
fn moe_estimate_aligns_the_affine_embedding() {
    let target = estimate_fixture_dir("compute-moe");
    let draft = estimate_fixture_dir("compute-moe-draft");
    write_27b_fixture(&target, &draft);
    write_safetensors(
        &target.join("model.safetensors"),
        &[
            ("model.language_model.embed_tokens.weight", "U32", &[8, 1]),
            ("model.language_model.embed_tokens.scales", "F16", &[8, 1]),
            ("model.language_model.embed_tokens.biases", "F16", &[8, 1]),
            (
                "model.language_model.layers.0.input_layernorm.weight",
                "BF16",
                &[4],
            ),
            ("model.language_model.norm.weight", "BF16", &[4]),
        ],
    );
    let source = CheckpointSource::Dir(target.clone());
    let moe = checkpoint_header(&source, true)
        .expect("MoE compute dtype")
        .compute;
    let dense = checkpoint_header(&source, false)
        .expect("dense compute dtype")
        .compute;
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    assert_eq!(moe, DType::BFloat16);
    assert_eq!(dense, DType::Float16);
}

#[test]
fn gguf_q8_0_checkpoint_header_resolves_bf16_for_dense_and_moe() {
    let target = estimate_fixture_dir("compute-gguf-q8");
    let draft = estimate_fixture_dir("compute-gguf-q8-draft");
    write_27b_fixture(&target, &draft);
    let config_path = target.join("config.json");
    let mut raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    raw["qwen35_gguf_gdn_layout"] = serde_json::json!("tiled");
    std::fs::write(&config_path, serde_json::to_string(&raw).unwrap()).unwrap();
    write_safetensors(
        &target.join("model.safetensors"),
        &[
            ("model.language_model.embed_tokens.weight", "U32", &[8, 1]),
            ("model.language_model.embed_tokens.scales", "F16", &[8, 1]),
            ("model.language_model.embed_tokens.biases", "F16", &[8, 1]),
            (
                "model.language_model.layers.0.input_layernorm.weight",
                "F32",
                &[4],
            ),
            ("model.language_model.norm.weight", "F32", &[4]),
        ],
    );
    let source = CheckpointSource::Dir(target.clone());
    assert_eq!(
        checkpoint_header(&source, false)
            .expect("dense GGUF Q8_0 compute dtype")
            .compute,
        DType::BFloat16
    );
    assert_eq!(
        checkpoint_header(&source, true)
            .expect("MoE GGUF Q8_0 compute dtype")
            .compute,
        DType::BFloat16
    );
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
}

/// The MTP head's tensors in the raw checkpoint naming, every one present
/// for one dense MTP layer.
const DENSE_MTP_HEAD: [&str; 15] = [
    "mtp.fc.weight",
    "mtp.norm.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
];

/// Adds `fields` to the fixture's `config.json`.
fn extend_config(target: &std::path::Path, fields: serde_json::Value) {
    let path = target.join("config.json");
    let mut raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for (key, value) in fields.as_object().unwrap() {
        raw[key] = value.clone();
    }
    std::fs::write(&path, raw.to_string()).unwrap();
}

/// The checkpoint's tensors as the load reads them, under the sanitized
/// (renamed) keys.
fn loaded_text_params(
    target: &std::path::Path,
) -> std::collections::HashMap<String, mlx_core::array::MxArray> {
    mlx_core::engine::persistence::load_all_safetensors(target, false)
        .unwrap()
        .into_iter()
        .filter_map(|(key, array)| {
            Some((
                mlx_core::models::qwen3_5::persistence::qwen35_text_key(&key)?,
                array,
            ))
        })
        .collect()
}

/// The estimate charges the MTP state only when the load turns the head on:
/// the loaders' completeness gate (`missing_required_mtp_keys`) over the
/// header's `mtp.*` keys. A 27B fixture that declares one MTP layer: with
/// every head weight the estimate takes the load's MTP window; with
/// `o_proj` missing the load runs without MTP and so does the estimate.
/// Mutation M1: the estimate prices MTP from `n_mtp_layers` alone → red
/// (the partial head charged).
#[test]
fn estimate_prices_mtp_only_when_the_load_enables_it() {
    let mut windows = Vec::new();
    for missing in [None, Some("mtp.layers.0.self_attn.o_proj.weight")] {
        let tag = if missing.is_some() {
            "partial"
        } else {
            "complete"
        };
        let target = estimate_fixture_dir(&format!("mtp-{tag}"));
        let draft = estimate_fixture_dir(&format!("mtp-{tag}-draft"));
        write_27b_fixture(&target, &draft);
        extend_config(&target, serde_json::json!({"mtp_num_hidden_layers": 1}));
        let mut tensors: Vec<(&str, &str, &[usize])> = vec![
            ("model.language_model.embed_tokens.weight", "BF16", &[8, 4]),
            ("model.language_model.norm.weight", "BF16", &[4]),
        ];
        for name in DENSE_MTP_HEAD {
            if Some(name) != missing {
                tensors.push((name, "BF16", &[4, 4]));
            }
        }
        write_safetensors(&target.join("model.safetensors"), &tensors);
        let header = checkpoint_header(&CheckpointSource::Dir(target.clone()), false)
            .expect("checkpoint header");
        let loads = mlx_core::models::mtp_drafter::missing_required_mtp_keys(
            &loaded_text_params(&target),
            mlx_core::models::mtp_drafter::DrafterBodyVariant::Dense,
            1,
        )
        .is_empty();
        assert_eq!(loads, missing.is_none(), "{tag}: the load's gate");
        mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| {
            cell.set(Some(LiveMemory {
                working_set_bytes: 27 << 30,
                active_bytes: 0,
                registered_pool_bytes: 0,
            }))
        });
        let estimate = estimate_qwen35_load(
            "Qwen3.5",
            &EstimateInput {
                asset_dir: &target,
                moe: false,
                weight_bytes: 16_000 * MIB,
                planes_bytes: 0,
                header,
                draft_dir: None,
                kv_format: None,
                max_memory_bytes: None,
                max_context: None,
                cache_disk: CacheDisk::Off,
            },
        );
        mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
        let window = load_window(&target, DType::BFloat16, None, loads).expect("load plan");
        std::fs::remove_dir_all(&target).unwrap();
        std::fs::remove_dir_all(&draft).unwrap();
        assert_eq!(
            estimate
                .expect("estimate")
                .expect("readable device")
                .window_tokens,
            window,
            "{tag}"
        );
        windows.push(window);
    }
    if mlx_core::engine::persistence::paged_kv_backend_available() {
        #[cfg(target_os = "macos")]
        assert_eq!(
            windows,
            [188_409, 262_144],
            "the complete head is charged its MTP state once"
        );
        #[cfg(not(target_os = "macos"))]
        assert!(
            windows.len() == 2
                && windows[1] == 262_144
                && (188_409..windows[1]).contains(&windows[0]),
            "the complete head is charged its MTP state once: {windows:?}"
        );
    }
}

/// The MoE header names the inline MTP experts as `sanitize_weights` does:
/// per-expert tensors, and a fused `experts.gate_up_proj` with
/// `experts.down_proj`, both land on `switch_mlp`, so the loaders' gate
/// reads the same `mtp.*` keys (and dtypes) from the header as from the
/// sanitized arrays, and finds the head complete.
/// Mutation M2: `mtp_expert_keys` keeps the raw name → red.
#[test]
fn moe_header_names_mtp_experts_like_the_sanitizer() {
    let common = [
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight",
    ];
    let per_expert: Vec<String> = (0..2)
        .flat_map(|expert| {
            ["gate_proj", "up_proj", "down_proj"]
                .map(|proj| format!("mtp.layers.0.mlp.experts.{expert}.{proj}.weight"))
        })
        .collect();
    let fused = [
        "mtp.layers.0.mlp.experts.gate_up_proj".to_string(),
        "mtp.layers.0.mlp.experts.down_proj".to_string(),
    ];
    for (tag, experts) in [
        ("per-expert", per_expert.as_slice()),
        ("fused", fused.as_slice()),
    ] {
        let target = estimate_fixture_dir(&format!("moe-mtp-{tag}"));
        let draft = estimate_fixture_dir(&format!("moe-mtp-{tag}-draft"));
        write_27b_fixture(&target, &draft);
        extend_config(
            &target,
            serde_json::json!({
                "model_type": "qwen3_5_moe",
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 4,
                "mtp_num_hidden_layers": 1,
            }),
        );
        let mut tensors: Vec<(&str, &str, &[usize])> = vec![
            ("model.language_model.embed_tokens.weight", "BF16", &[8, 4]),
            ("model.language_model.norm.weight", "BF16", &[4]),
        ];
        for name in common {
            tensors.push((name, "BF16", &[4]));
        }
        for name in experts {
            tensors.push((name.as_str(), "BF16", &[2, 4, 4]));
        }
        write_safetensors(&target.join("model.safetensors"), &tensors);
        let header = checkpoint_header(&CheckpointSource::Dir(target.clone()), true)
            .expect("checkpoint header");
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
                .unwrap();
        let config = mlx_core::models::qwen3_5_moe::persistence::parse_config(&raw).unwrap();
        let raw_params =
            mlx_core::engine::persistence::load_all_safetensors(&target, false).unwrap();
        let sanitized = mlx_core::models::qwen3_5_moe::persistence::sanitize_weights(
            raw_params,
            &config,
            &HashMap::new(),
        )
        .expect("sanitize");
        let loaded: HashMap<String, DType> = sanitized
            .iter()
            .filter(|(key, _)| key.starts_with("mtp."))
            .map(|(key, array)| (key.clone(), array.dtype().unwrap()))
            .collect();
        assert_eq!(header.mtp, loaded, "{tag}");
        assert!(
            mlx_core::models::mtp_drafter::missing_required_mtp_keys(
                &sanitized,
                mlx_core::models::mtp_drafter::DrafterBodyVariant::Moe,
                1,
            )
            .is_empty(),
            "{tag}: the fixture is a complete head"
        );
        // Release lazy safetensors mmap handles before `remove_dir_all` on Windows.
        drop(sanitized);
        std::fs::remove_dir_all(&target).unwrap();
        std::fs::remove_dir_all(&draft).unwrap();
    }
}

/// Splash `kQwen3_5_122BLayout` (Qwen3.5-122B-A10B): 48 layers, every
/// fourth full attention (12), 32 query / 2 KV heads at D 256, GDN 16 / 64
/// heads x 128, 256 experts, 8 per token.
fn qwen35_122b_raw() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5_moe",
        "hidden_size": 3072,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "intermediate_size": 1024,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 64,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    })
}

/// The 35B-A3B geometry the MoE persistence tests pin
/// (`moe_dflash2_lane_prices_the_default_format`): 40 layers, hidden 2,048,
/// 16 query / 2 KV heads at D 256, GDN 16 / 32 heads x 128, 256 experts of
/// width 512, 8 per token, shared expert 512.
fn qwen35_35b_a3b_raw() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    })
}

/// The dense view a MoE load of `raw` prices, with or without its MTP
/// head, and its decode rows' expert bytes.
fn moe_shape(raw: &serde_json::Value, mtp: bool) -> (Qwen3_5Config, u64) {
    let mut moe = mlx_core::models::qwen3_5_moe::persistence::parse_config(raw).unwrap();
    moe.n_mtp_layers = i32::from(mtp);
    let mut config = moe.to_dense_config();
    config.rope_scaling =
        Some(RopeScaling::served_for("Qwen3.5 MoE", 262_144, config.scaling(), None).unwrap());
    assert_eq!(config.recurrent_state_bytes(), moe.recurrent_state_bytes());
    (config, moe.decode_row_expert_bytes())
}

fn write_122b_fixture(target: &std::path::Path) {
    std::fs::write(target.join("config.json"), qwen35_122b_raw().to_string()).unwrap();
}

/// The 122B's unset default prices the int8 pool: its pages are half the
/// bf16 ones (bs 16: 199,680 vs 393,216 B; Splash 32-token pages 399,360 vs
/// 786,432), so on a 96 GiB working set with the lightest weights that leave
/// a memory-bound int8 window (91,750 MiB), the default equals explicit int8:
/// 245,753 tokens against bf16's 128,121.
/// Mutation D1: `default_for_geometry` keeps a `gqa <= 8` clause → red (the
/// default prices bf16 pages).
#[test]
fn estimate_122b_takes_the_int8_pool() {
    use mlx_paged_attn::metal::MetalDtype;
    const MIB: u64 = 1 << 20;
    let page = |dtype, bs| mlx_paged_attn::profile::bytes_per_block(12, 2, 256, bs, dtype).unwrap();
    assert_eq!(page(MetalDtype::Int8, 16), 199_680);
    assert_eq!(page(MetalDtype::BFloat16, 16), 393_216);
    assert_eq!(page(MetalDtype::Int8, 32), 399_360);
    assert_eq!(page(MetalDtype::BFloat16, 32), 786_432);
    if !crate::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    let target = estimate_fixture_dir("122b");
    write_122b_fixture(&target);
    let live = LiveMemory {
        working_set_bytes: 96 << 30,
        active_bytes: 0,
        registered_pool_bytes: 0,
    };
    let estimate = |weight_mib: u64, kv_format| {
        mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(Some(live)));
        let estimate = estimate_qwen35_load(
            "Qwen3.5 MoE",
            &EstimateInput {
                asset_dir: &target,
                moe: true,
                weight_bytes: weight_mib * MIB,
                planes_bytes: 0,
                header: bf16_header(),
                draft_dir: None,
                kv_format,
                max_memory_bytes: None,
                max_context: None,
                cache_disk: CacheDisk::Off,
            },
        );
        mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
        estimate.ok().flatten()
    };
    // The lightest weights (250 MiB steps from 70,000) whose int8 window is
    // memory-bound.
    let weight_mib = (0..128)
        .map(|step| 70_000 + 250 * step)
        .find(|&mib| estimate(mib, Some(KvFormat::Int8)).is_some_and(|e| e.bound == "memory"))
        .expect("a memory-bound int8 window");
    let unset = estimate(weight_mib, None).expect("unset");
    let int8 = estimate(weight_mib, Some(KvFormat::Int8)).expect("int8");
    let bf16 = estimate(weight_mib, Some(KvFormat::Bf16)).expect("bf16");
    std::fs::remove_dir_all(&target).unwrap();
    eprintln!(
        "122B at {weight_mib} MiB of weights, 96 GiB working set: unset {unset:?}, int8 {int8:?}, \
         bf16 {bf16:?}"
    );
    assert_eq!(weight_mib, 91_750);
    assert_eq!(unset, int8);
    assert_eq!(
        (int8.window_tokens, int8.bound.as_str()),
        (245_753, "memory")
    );
    assert_eq!(
        (bf16.window_tokens, bf16.bound.as_str()),
        (128_121, "memory")
    );
}

/// A Qwen3.5 text config of `layers` layers (every fourth full attention).
#[allow(clippy::too_many_arguments)]
fn shaped_config(
    hidden: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    intermediate: u32,
    linear_key_heads: u32,
    linear_value_heads: u32,
    mtp: bool,
) -> Qwen3_5Config {
    let layer_types = (0..layers)
        .map(|layer| {
            if layer % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    let mut config = mlx_core::models::qwen3_5::persistence::parse_config(&serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": 256,
        "intermediate_size": intermediate,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "full_attention_interval": 4,
        "linear_num_key_heads": linear_key_heads,
        "linear_num_value_heads": linear_value_heads,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "layer_types": layer_types,
    }))
    .unwrap();
    config.rope_scaling =
        Some(RopeScaling::served_for("Qwen3.5", 262_144, config.scaling(), None).unwrap());
    if mtp {
        config.n_mtp_layers = 1;
    }
    config
}

/// The plan of a load of `config` with `weights` resident on a device of
/// `working_set`, its pool in the format the load pins, offering `lanes`.
fn shaped_plan(
    config: &Qwen3_5Config,
    weights: u64,
    working_set: u64,
    mtp: bool,
    lanes: u32,
) -> Result<MemoryPlan> {
    shaped_moe_plan(config, weights, working_set, mtp, lanes, 0)
}

/// [`shaped_plan`] with each decode row's MoE layers taking
/// `expert_row_bytes` past the dense view.
fn shaped_moe_plan(
    config: &Qwen3_5Config,
    weights: u64,
    working_set: u64,
    mtp: bool,
    lanes: u32,
    expert_row_bytes: u64,
) -> Result<MemoryPlan> {
    shaped_disk_plan(
        config,
        weights,
        working_set,
        mtp,
        lanes,
        expert_row_bytes,
        None,
    )
}

/// [`shaped_moe_plan`] through [`plan_with_disk`] when `cache_disk` is
/// given: the plan a load with the SSD state tier at that setting gets.
fn shaped_disk_plan(
    config: &Qwen3_5Config,
    weights: u64,
    working_set: u64,
    mtp: bool,
    lanes: u32,
    expert_row_bytes: u64,
    cache_disk: Option<CacheDisk>,
) -> Result<MemoryPlan> {
    shaped_load_plan(
        config,
        weights,
        working_set,
        mtp,
        lanes,
        expert_row_bytes,
        cache_disk,
        None,
    )
}

/// The plan of a dense load of `config` with `draft` (its weights inside
/// `weights`), its turns run as DFlash2 decode lanes when `draft_lanes`.
fn shaped_draft_plan(
    config: &Qwen3_5Config,
    weights: u64,
    working_set: u64,
    lanes: u32,
    draft: DraftTerms,
    draft_lanes: bool,
) -> Result<MemoryPlan> {
    shaped_load_plan(
        config,
        weights,
        working_set,
        false,
        lanes,
        0,
        None,
        Some((draft, draft_lanes)),
    )
}

/// [`shaped_disk_plan`] with a DFlash2 draft and whether its turns run as
/// decode lanes.
fn shaped_load_plan(
    config: &Qwen3_5Config,
    weights: u64,
    working_set: u64,
    mtp: bool,
    lanes: u32,
    expert_row_bytes: u64,
    cache_disk: Option<CacheDisk>,
    draft: Option<(DraftTerms, bool)>,
) -> Result<MemoryPlan> {
    let format = config.kv_format_for(DType::BFloat16);
    let block_size = config.paged_block_size();
    let layers = config.full_attention_layer_count() as u32;
    let bytes_per_block = mlx_paged_attn::profile::bytes_per_block(
        layers,
        config.num_kv_heads as u32,
        256,
        block_size,
        qwen35_pool_cache_dtype(
            "Qwen3.5",
            format,
            PoolHeads::of(config),
            block_size,
            DType::BFloat16,
        )?,
    )
    .unwrap();
    let mut load = LoadLanes {
        config,
        recurrent_state_bytes: config.recurrent_state_bytes(),
        pool: Some(PoolGeometry {
            format,
            bytes_per_block,
            block_size,
            layers,
            explicit_mib: None,
        }),
        draft: draft.map(|(draft, _)| draft),
        mtp,
        draft_lanes: draft.is_some_and(|(_, lanes)| lanes),
        lanes,
        expert_row_bytes,
        state_staging_bytes: 0,
    };
    let live = LiveMemory {
        working_set_bytes: working_set,
        active_bytes: weights,
        registered_pool_bytes: 0,
    };
    match cache_disk {
        Some(cache_disk) => plan_with_disk("Qwen3.5", &mut load, live, None, None, cache_disk),
        None => evaluate_qwen35_plan("Qwen3.5", &load, live, None),
    }
}

/// The lane ceiling follows physical memory: 8 from 256 GB (a 256 GB Mac
/// reports 256 GiB), 4 below it (192 GB included) and when the memory is
/// unreadable. Mutation: the ceiling is always 8 → red.
#[test]
fn lane_ceiling_follows_physical_memory() {
    const GIB: u64 = 1 << 30;
    for (gib, lanes) in [(16, 4), (64, 4), (128, 4), (192, 4), (256, 8), (512, 8)] {
        assert_eq!(qwen35_lane_ceiling(Some(gib * GIB)), lanes, "{gib} GiB");
    }
    assert_eq!(qwen35_lane_ceiling(Some(255_999_999_999)), 4);
    assert_eq!(qwen35_lane_ceiling(Some(256_000_000_000)), 8);
    assert_eq!(qwen35_lane_ceiling(None), 4);
    assert!(
        qwen35_lane_ceiling(Some(u64::MAX))
            <= mlx_core::engine::recurrent_state::HYBRID_LIVE_STATE_UNITS
    );
}

/// One row of [`lanes_follow_the_device`]: the granted lanes and window,
/// or `None` when the load does not fit.
type LaneRow = Option<(u32, u32)>;

/// One model of [`lanes_follow_the_device`]: its name, resident weights
/// and dense view (with its decode rows' expert bytes) without and with
/// the MTP head.
type TableModel = (&'static str, u64, fn(bool) -> (Qwen3_5Config, u64));

/// The lanes a load gets follow the device: the plan grants up to the
/// machine's lane ceiling (4 below 256 GB, 8 from it) while the window
/// stays the one-lane window, never a lane at the window's cost, and a
/// load the one-lane plan refuses is refused the same way. The grant is
/// what an offer of eight grants, cut at the ceiling. Machines are their
/// RAM with 3/4 as the Metal working set; models are the 0.8B (bf16
/// weights, 1,666 MiB), a 9B shape (8-bit, 9,500 MiB), the 27B fixture
/// (16,000 MiB), the 35B-A3B (4-bit, 35e9 x 4.5 / 8 B = 18,780 MiB) and the
/// 122B-A10B (4-bit, 65,440 MiB). The reported width is the granted lane
/// count. With the automatic SSD state tier on (every host's default) each
/// load sets one GDN cell aside as state staging (0.8B 19,537,920 B, 9B
/// 51,511,296, 27B 153,944,064, 35B-A3B 64,389,120, 122B-A10B 153,649,152)
/// and the tier stays on in every row that loads: the table is the one of
/// the same weights plus that cell, and only five rows move. 9B 16 GB AR
/// loses its second lane to the cell and keeps its window; 9B MTP 16 and
/// 24 GB and 27B MTP 36 GB lose 180, 2,732 and 4,096 tokens (the 27B step
/// equals `staging_moves_the_plan_once`'s 155,641 → 151,545); 27B AR 36 GB
/// falls 7 tokens under the trained window. The 27B with its DFlash2
/// draft (1,357 MiB) grants the same lanes whether its turns run as
/// DFlash2 decode lanes (370,159,616 B per later lane) or not (one cell):
/// 36 GB holds one lane at 221,177 tokens, 64 GB and up the ceiling at the
/// full window. Mutations: price no decode step or state past one lane →
/// every fitting row grants its ceiling → red; the ceiling always 8 → the
/// 64, 128 and 192 GB rows grant 8 → red.
#[test]
fn lanes_follow_the_device() {
    let (rows, table) = lane_table(None, |_| 0);
    println!("{table}");
    const FULL: u32 = 262_144;
    #[rustfmt::skip]
    let expected: Vec<LaneRow> = vec![
        // 0.8B, MTP off: 16, 24, 36, 64, 128, 192, 256, 512 GB
        Some((4, FULL)), Some((4, FULL)), Some((4, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 0.8B, MTP on
        Some((4, FULL)), Some((4, FULL)), Some((4, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 9B, MTP off
        Some((2, 28_665)), Some((4, FULL)), Some((4, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 9B, MTP on
        Some((1, 4_089)), Some((1, 244_389)), Some((3, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 27B, MTP off
        None, None, Some((1, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 27B, MTP on
        None, None, Some((1, 188_409)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 35B-A3B, MTP off
        None, None, Some((4, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 35B-A3B, MTP on
        None, None, Some((1, FULL)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 122B-A10B, MTP off
        None, None, None, None,
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
        // 122B-A10B, MTP on
        None, None, None, None,
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
    ];
    #[cfg(target_os = "macos")]
    assert_eq!(rows, expected, "{table}");
    #[cfg(not(target_os = "macos"))]
    {
        // Off macOS `RESTORE_STAGING_BYTES == 0` (+64 MiB budget). Because the
        // planner maximizes the 1-lane window first and never trades window for
        // an extra lane, every fitting row achieves at least macOS's window, and
        // when the window is equal it achieves at least macOS's lane count.
        assert_eq!(rows.len(), expected.len());
        for (idx, (got, want)) in rows.iter().zip(&expected).enumerate() {
            match (got, want) {
                (Some((gl, gw)), Some((wl, ww))) => {
                    assert!(
                        *gw >= *ww && *gl >= 1 && (*gw > *ww || *gl >= *wl),
                        "row {idx}: got ({gl}, {gw}) < macOS ({wl}, {ww})\n{table}"
                    );
                }
                (None, Some((wl, ww))) => {
                    panic!(
                        "row {idx}: failed to fit off macOS where macOS fit ({wl}, {ww})\n{table}"
                    )
                }
                _ => {}
            }
        }
    }

    let (rows, table) = lane_table(Some(CacheDisk::Auto), |_| 0);
    println!("{table}");
    let (staged, staged_table) = lane_table(None, |config: &Qwen3_5Config| {
        config.recurrent_state_bytes()
    });
    assert_eq!(rows, staged, "{table}\n{staged_table}");
    let mut disk = expected;
    disk[16] = Some((1, 28_665));
    disk[24] = Some((1, 3_909));
    disk[25] = Some((1, 241_657));
    disk[34] = Some((1, 262_137));
    disk[42] = Some((1, 184_313));
    #[cfg(target_os = "macos")]
    assert_eq!(rows, disk, "{table}");
    #[cfg(not(target_os = "macos"))]
    {
        for (idx, (got, want)) in rows.iter().zip(&disk).enumerate() {
            if let (Some((gl, gw)), Some((wl, ww))) = (got, want) {
                assert!(
                    *gw >= *ww && *gl >= 1 && (*gw > *ww || *gl >= *wl),
                    "disk row {idx}: got ({gl}, {gw}) < macOS ({wl}, {ww})\n{table}"
                );
            }
        }
    }

    let (today, today_table) = draft_lane_table(false);
    println!("{today_table}");
    let (lanes, lanes_table) = draft_lane_table(true);
    println!("{lanes_table}");
    #[rustfmt::skip]
    let drafted: Vec<LaneRow> = vec![
        // 27B + DFlash2: 16, 24, 36, 64, 128, 192, 256, 512 GB
        None, None, Some((1, 221_177)), Some((4, FULL)),
        Some((4, FULL)), Some((4, FULL)), Some((8, FULL)), Some((8, FULL)),
    ];
    #[cfg(target_os = "macos")]
    {
        assert_eq!(today, drafted, "{today_table}");
        assert_eq!(lanes, drafted, "{lanes_table}");
    }
    #[cfg(not(target_os = "macos"))]
    {
        assert_eq!(today, lanes, "{today_table}\n{lanes_table}");
        for (idx, (got, want)) in lanes.iter().zip(&drafted).enumerate() {
            if let (Some((gl, gw)), Some((wl, ww))) = (got, want) {
                assert!(
                    *gw >= *ww && *gl >= 1 && (*gw > *ww || *gl >= *wl),
                    "draft row {idx}: got ({gl}, {gw}) < macOS ({wl}, {ww})\n{lanes_table}"
                );
            }
        }
    }
}

/// The rows of [`lanes_follow_the_device`] and their printed table, with
/// the SSD state tier at `cache_disk` (`None`: the plan without it) and
/// `held` more bytes resident beside each model's weights.
fn lane_table(
    cache_disk: Option<CacheDisk>,
    held: fn(&Qwen3_5Config) -> u64,
) -> (Vec<LaneRow>, String) {
    let models: [TableModel; 5] = [
        ("0.8B", 1_666 * MIB, |mtp| {
            (shaped_config(1024, 24, 8, 2, 3584, 16, 16, mtp), 0)
        }),
        ("9B", 9_500 * MIB, |mtp| {
            (shaped_config(4096, 32, 16, 4, 12288, 16, 32, mtp), 0)
        }),
        ("27B", 16_000 * MIB, |mtp| {
            (shaped_config(5120, 64, 24, 4, 17408, 16, 48, mtp), 0)
        }),
        ("35B-A3B", 18_780 * MIB, |mtp| {
            moe_shape(&qwen35_35b_a3b_raw(), mtp)
        }),
        ("122B-A10B", 65_440 * MIB, |mtp| {
            moe_shape(&qwen35_122b_raw(), mtp)
        }),
    ];
    let mut table = String::new();
    let mut rows: Vec<LaneRow> = Vec::new();
    for (name, weights, shape) in models {
        for mtp in [false, true] {
            let (config, expert_row_bytes) = shape(mtp);
            let mut previous = 0u32;
            for gib in TABLE_MACHINES {
                let plan = |lanes| {
                    shaped_disk_plan(
                        &config,
                        weights + held(&config),
                        working_set_of(gib),
                        mtp,
                        lanes,
                        expert_row_bytes,
                        cache_disk,
                    )
                };
                rows.push(device_row(
                    &format!("{name} mtp={mtp}"),
                    &config,
                    gib,
                    plan,
                    &mut previous,
                    &mut table,
                ));
            }
        }
    }
    (rows, table)
}

/// The machines of [`lanes_follow_the_device`], in GB of RAM.
const TABLE_MACHINES: [u64; 8] = [16, 24, 36, 64, 128, 192, 256, 512];

/// The Metal working set of a machine of `gib` GB: 3/4 of its RAM.
fn working_set_of(gib: u64) -> u64 {
    (gib << 30) / 4 * 3
}

/// One row of [`lanes_follow_the_device`]: the lanes and window `plan`
/// grants on a machine of `gib` GB, checked against the one-lane plan and
/// an offer of eight, and printed to `table` as `name`.
fn device_row(
    name: &str,
    config: &Qwen3_5Config,
    gib: u64,
    plan: impl Fn(u32) -> Result<MemoryPlan>,
    previous: &mut u32,
    table: &mut String,
) -> LaneRow {
    let ceiling = qwen35_lane_ceiling(Some(gib << 30)) as u32;
    let mut staging = 0u64;
    let row = match (plan(1), plan(8), plan(ceiling)) {
        (Ok(single), Ok(offered), Ok(planned)) => {
            let one = single.pool.unwrap();
            let eight = offered.pool.unwrap();
            let pool = planned.pool.unwrap();
            assert_eq!(one.lanes, 1);
            assert!((1..=ceiling).contains(&pool.lanes));
            assert_eq!(
                pool.lane.window.maximum(),
                one.lane.window.maximum(),
                "{name} {gib} GB: lanes never cost window"
            );
            assert_eq!(
                pool.lanes,
                eight.lanes.min(ceiling),
                "{name} {gib} GB: the machine's ceiling keeps its lanes"
            );
            let window = pool.lane.window.maximum();
            let (blocks, _) = mlx_core::engine::hybrid_scheduler::scheduled_booking(
                true,
                window - 1,
                1,
                config.paged_block_size(),
            );
            assert!(
                blocks <= pool.max_blocks,
                "{name} {gib} GB: a {} token prompt passes the max pool",
                window - 1
            );
            assert!(pool.lanes >= *previous, "{name}: monotonic");
            *previous = pool.lanes;
            if !super::super::model::Qwen35SchedulerState::force_serial()
                && std::env::var_os("MLX_SCHED_MAX_NUM_SEQS").is_none()
            {
                assert_eq!(
                    mlx_core::models::qwen3_5::model::qwen35_max_concurrent_sequences(
                        true, pool.lanes
                    ),
                    pool.lanes
                );
            }
            staging = planned.footprint.state_staging_bytes;
            Some((pool.lanes, window))
        }
        (Err(single), Err(offered), Err(planned)) => {
            assert_eq!(single.reason, offered.reason);
            assert_eq!(single.reason, planned.reason);
            None
        }
        (single, offered, planned) => panic!(
            "{name} {gib} GB: one lane {:?}, eight {:?}, ceiling {:?}",
            single.map(|_| ()),
            offered.map(|_| ()),
            planned.map(|_| ())
        ),
    };
    let cell = row.map_or("no load".to_string(), |(lanes, window)| {
        format!("{lanes} lanes, {window}, staging {staging}")
    });
    let _ = std::fmt::Write::write_fmt(table, format_args!("{name} {gib} GB: {cell}\n"));
    row
}

/// The 27B fixture's DFlash2 draft (5 layers, 8 KV heads of 128, a
/// 2,048-row window, hidden 5,120) with 1,357 MiB of weights.
fn draft_27b(tag: &str) -> DraftTerms {
    let target = estimate_fixture_dir(tag);
    let draft = estimate_fixture_dir(&format!("{tag}-draft"));
    write_27b_fixture(&target, &draft);
    let config = mlx_core::models::qwen3_5::dflash2::read_dflash2_config(&draft).unwrap();
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    DraftTerms::of(&config, 1_357 * MIB)
}

/// The rows of [`lanes_follow_the_device`] for the 27B with its DFlash2
/// draft (16,000 + 1,357 MiB resident), its turns run as decode lanes when
/// `draft_lanes`, and their printed table.
fn draft_lane_table(draft_lanes: bool) -> (Vec<LaneRow>, String) {
    let config = shaped_config(5120, 64, 24, 4, 17408, 16, 48, false);
    let draft = draft_27b(&format!("draft-lane-table-{draft_lanes}"));
    let mut table = String::new();
    let mut previous = 0u32;
    let rows = TABLE_MACHINES
        .into_iter()
        .map(|gib| {
            let plan = |lanes| {
                shaped_draft_plan(
                    &config,
                    17_357 * MIB,
                    working_set_of(gib),
                    lanes,
                    draft,
                    draft_lanes,
                )
            };
            device_row(
                &format!("27B+DFlash2 lanes={draft_lanes}"),
                &config,
                gib,
                plan,
                &mut previous,
                &mut table,
            )
        })
        .collect();
    (rows, table)
}

/// Decode rows a step prices: one AR row or the widest MTP verify the
/// scheduler reserves (8 rows) per lane.
#[test]
fn decode_step_rows_cover_every_lane() {
    assert_eq!(decode_step_rows(1, false), 1);
    assert_eq!(decode_step_rows(8, false), 8);
    assert_eq!(decode_step_rows(1, true), 8);
    assert_eq!(decode_step_rows(8, true), 64);
    assert_eq!(decode_step_rows(0, false), 1);
}

/// A plan of eight lanes prices the joint step of eight lanes and each
/// lane's state past the first, and charges the governor that transient; a
/// plan offered one lane prices the one-lane terms. Mutation: drop the
/// eight-lane step from the transient → red.
#[test]
fn eight_lanes_price_eight_decode_steps_and_states() {
    for mtp in [false, true] {
        let config = shaped_config(5120, 64, 24, 4, 17408, 16, 48, mtp);
        let working_set = 384u64 << 30;
        let one = shaped_plan(&config, 16_000 * MIB, working_set, mtp, 1).unwrap();
        let eight = shaped_plan(&config, 16_000 * MIB, working_set, mtp, 8).unwrap();
        let (one_pool, eight_pool) = (one.pool.unwrap(), eight.pool.unwrap());
        assert_eq!(eight_pool.lanes, 8, "mtp={mtp}");
        let window = eight_pool.lane.window.maximum();
        assert_eq!(window, one_pool.lane.window.maximum());
        let one_lane = mlx_core::models::qwen3_5::dflash2_decode::pool_lane_transient(
            &config, None, window, 1,
        );
        assert_eq!(one_pool.lane.transient_bytes, one_lane);
        let rows = if mtp { 64 } else { 8 };
        assert_eq!(
            eight_pool.lane.transient_bytes,
            one_lane.max(pool_decode_step_bytes(&config, rows, window))
        );
        assert!(eight_pool.lane.transient_bytes > one_pool.lane.transient_bytes);
        let held = if mtp {
            mlx_core::models::qwen3_5::scheduled_mtp::ScheduledMtpState::held_bytes(&config, window)
        } else {
            0
        };
        assert_eq!(
            eight_pool.lane.lane_bytes - one_pool.lane.lane_bytes,
            7 * (config.recurrent_state_bytes() + held),
            "mtp={mtp}"
        );
        assert_eq!(
            eight.untracked_reserve_bytes() - one.untracked_reserve_bytes(),
            eight_pool.lane.transient_bytes - one_pool.lane.transient_bytes
        );
        let describe = eight.describe();
        assert!(describe.contains("; 8 decode lanes"), "{describe}");
    }
}

/// A draft load whose turns run as DFlash2 decode lanes prices each lane
/// past the first at a GDN cell, the lane's second cell, its draft ring and
/// context window and its pending GDN tape: on the 27B 153,944,064 x 2 +
/// 42,106,880 + 5,898,240 + 14,266,368 = 370,159,616 B, the first lane
/// unchanged (its cell and the 201,949,184 B draft state; its tape is in
/// the one-lane transient). The decode step is unchanged: one lane's 8-row
/// verify (each lane verifies in its own `[1, 8]` call), or the joint step
/// of eight autoregressive rows when that is larger (1,653,800,960 B here,
/// over the 262,144-token window). A draft load whose turns are not lanes
/// keeps one cell per later lane.
#[test]
fn draft_lanes_price_two_cells_a_ring_and_a_window() {
    let config = shaped_config(5120, 64, 24, 4, 17408, 16, 48, false);
    let draft = draft_27b("draft-lanes-price");
    let cell = 153_944_064u64;
    assert_eq!(config.recurrent_state_bytes(), cell);
    assert_eq!(draft.lane_bytes, 42_106_880 + 5_898_240);
    assert_eq!(
        mlx_core::models::qwen3_5::dflash2_decode::gdn_pending_tape_bytes(&config),
        14_266_368
    );
    let working_set = 384u64 << 30;
    let plan = |lanes, draft_lanes| {
        shaped_draft_plan(
            &config,
            17_357 * MIB,
            working_set,
            lanes,
            draft,
            draft_lanes,
        )
        .unwrap()
        .pool
        .unwrap()
    };
    let (one, eight) = (plan(1, true), plan(8, true));
    assert_eq!(eight.lanes, 8);
    assert_eq!(one.lane.lane_bytes, cell + 201_949_184);
    assert_eq!(
        eight.lane.lane_bytes - one.lane.lane_bytes,
        7 * 370_159_616,
        "each later lane: two cells, a ring, a window and a tape"
    );
    assert_eq!(
        mlx_core::models::qwen3_5::scheduled_dflash2::lane_state_bytes(
            &config,
            cell,
            draft.lane_bytes
        ),
        370_159_616 - cell
    );
    assert_eq!(
        eight.lane.transient_bytes,
        one.lane.transient_bytes.max(pool_decode_step_bytes(
            &config,
            8,
            eight.lane.window.maximum()
        )),
        "one lane's verify, or eight autoregressive rows"
    );
    assert_eq!(eight.lane.transient_bytes, 1_653_800_960);
    assert_eq!(eight.lane.window.maximum(), one.lane.window.maximum());
    let (plain_one, plain_eight) = (plan(1, false), plan(8, false));
    assert_eq!(plain_one.lane.lane_bytes, one.lane.lane_bytes);
    assert_eq!(
        plain_eight.lane.lane_bytes - plain_one.lane.lane_bytes,
        7 * cell
    );
}

/// A decode step of N DFlash2 lanes holds every lane's 8-row verify until
/// the step's commit (a verify wave stacks their activations): each lane
/// past the first adds its rows' logits, GDN tape and one layer's scratch,
/// on the 27B 8 x 248,320 x 4 x 2 + 64 x 8 x 25,600 x 2 + 8 x 3 x 22,528 x
/// 2 = 43,188,224 B, to the verify side of the pool transient
/// (246,853,632 for one lane). The tapped prefill chunk (491,126,784) stays
/// the larger up to 6 lanes; 7 lanes price 505,982,976, 8 lanes
/// 549,171,200. On the 35B-A3B dense view the verify side wins at every
/// window, so every lane adds its 27,787,264 B. A plan of 8 draft lanes
/// prices that step, or the 8-row autoregressive step when larger; a plan
/// whose draft turns are not lanes prices one verify. Mutation: the
/// step priced as one lane → red.
#[test]
fn draft_lanes_price_every_verifying_lane() {
    use mlx_core::models::qwen3_5::dflash2_decode::pool_verify_lane_bytes;
    let cfg = crate::dflash2_decode::tests::qwen38_27b_cfg();
    let lane = pool_verify_lane_bytes(&cfg);
    assert_eq!(
        lane,
        8 * 248_320 * 4 * 2 + 64 * 8 * 25_600 * 2 + 8 * 3 * 22_528 * 2
    );
    assert_eq!(lane, 43_188_224);
    let verify_one: u64 = 246_853_632;
    let chunk: u64 = 491_126_784;
    for lanes in 1..=8u32 {
        assert_eq!(
            pool_lane_transient(&cfg, Some(5), 94_201, lanes),
            chunk.max(verify_one + u64::from(lanes - 1) * lane),
            "27B, {lanes} lanes"
        );
    }
    assert_eq!(pool_lane_transient(&cfg, Some(5), 94_201, 7), 505_982_976);
    assert_eq!(pool_lane_transient(&cfg, Some(5), 94_201, 8), 549_171_200);

    let dense_view = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        hidden_size: 2048,
        num_layers: 40,
        num_heads: 16,
        num_kv_heads: 2,
        intermediate_size: 0,
        linear_num_value_heads: 32,
        ..crate::dflash2_decode::tests::qwen38_27b_cfg()
    };
    assert_eq!(pool_verify_lane_bytes(&dense_view), 27_787_264);
    for window in [512, 2_048, 262_144] {
        for lanes in 1..=4u32 {
            assert_eq!(
                pool_lane_transient(&dense_view, Some(5), window, lanes),
                203_092_992 + u64::from(lanes - 1) * 27_787_264,
                "dense view, window {window}, {lanes} lanes"
            );
        }
    }

    let config = shaped_config(5120, 64, 24, 4, 17408, 16, 48, false);
    let draft = draft_27b("draft-lanes-verify-step");
    for draft_lanes in [true, false] {
        let pool = shaped_draft_plan(&config, 17_357 * MIB, 384 << 30, 8, draft, draft_lanes)
            .unwrap()
            .pool
            .unwrap();
        assert_eq!(pool.lanes, 8);
        let window = pool.lane.window.maximum();
        let verifying = if draft_lanes { 8 } else { 1 };
        assert_eq!(
            pool.lane.transient_bytes,
            pool_lane_transient(&config, Some(draft.tap_layers), window, verifying)
                .max(pool_decode_step_bytes(&config, 8, window)),
            "draft lanes {draft_lanes}"
        );
    }
}

/// A MoE decode row allocates its top-k expert work past the dense view:
/// 35B-A3B 8 x (4 x 2,048 + 3 x 512) x 2 + 3 x 512 x 2 + 256 x 6 = 160,256 B,
/// 122B-A10B 8 x (4 x 3,072 + 3 x 1,024) x 2 + 3 x 1,024 x 2 + 256 x 6 =
/// 253,440 B.
/// A plan of 4 or 8 lanes prices the joint step's rows (4 / 8 AR, 32 / 64
/// MTP verify) with that term on top of the dense view's step; a dense load
/// adds nothing. At a 262,144-token window the joint step outweighs one
/// lane at every row count here. Mutation: drop the expert term from the
/// multi-lane transient → red.
#[test]
fn moe_decode_rows_price_their_experts() {
    let dense = shaped_config(5120, 64, 24, 4, 17408, 16, 48, false);
    assert_eq!(
        shaped_plan(&dense, 16_000 * MIB, 384 << 30, false, 8)
            .unwrap()
            .pool
            .unwrap()
            .lane
            .transient_bytes,
        pool_lane_transient(&dense, None, 262_144, 1)
            .max(pool_decode_step_bytes(&dense, 8, 262_144))
    );
    for (name, raw, row_bytes, weights) in [
        ("35B-A3B", qwen35_35b_a3b_raw(), 160_256u64, 18_780 * MIB),
        ("122B-A10B", qwen35_122b_raw(), 253_440, 65_440 * MIB),
    ] {
        for mtp in [false, true] {
            let (config, expert) = moe_shape(&raw, mtp);
            assert_eq!(expert, row_bytes, "{name}");
            for lanes in [4u32, 8] {
                let plan =
                    shaped_moe_plan(&config, weights, 384 << 30, mtp, lanes, expert).unwrap();
                let pool = plan.pool.unwrap();
                assert_eq!(pool.lanes, lanes, "{name} mtp={mtp}");
                let window = pool.lane.window.maximum();
                let rows = decode_step_rows(lanes, mtp);
                let one_lane = pool_lane_transient(&config, None, window, 1);
                let step = pool_decode_step_bytes(&config, rows, window);
                let experts = rows * expert;
                println!(
                    "{name} mtp={mtp} {lanes} lanes, {rows} rows: one lane {one_lane}, dense-view \
                     step {step}, experts {experts}, transient {}",
                    pool.lane.transient_bytes
                );
                assert_eq!(
                    pool.lane.transient_bytes,
                    one_lane.max(step + experts),
                    "{name} mtp={mtp} {lanes} lanes"
                );
                assert!(step + experts > one_lane, "{name} mtp={mtp} {lanes} lanes");
            }
        }
    }
}

/// The 27B plan on a working set of `working_set` bytes with the UD-Q4_K_XL
/// GGUF and its DFlash2 draft resident (17,559,178,144 and 3,848,817,896 B,
/// the files' sizes) plus `extra` weight bytes, the scheduler's lanes and
/// DFlash2 lanes, the automatic SSD tier.
fn plan_27b_with_weights(working_set: u64, extra: u64) -> napi::Result<MemoryPlan> {
    const GGUF_BYTES: u64 = 17_559_178_144;
    const DRAFT_BYTES: u64 = 3_848_817_896;
    let target = estimate_fixture_dir("planes");
    let draft = estimate_fixture_dir("planes-draft");
    write_27b_fixture(&target, &draft);
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(target.join("config.json")).unwrap())
            .unwrap();
    let mut config = mlx_core::models::qwen3_5::persistence::parse_config(&raw).unwrap();
    config.rope_scaling =
        Some(RopeScaling::served_for("Qwen3.5", 262_144, config.scaling(), None).unwrap());
    let format = config.pin_kv_format(None, DType::BFloat16);
    let draft_config = mlx_core::models::qwen3_5::dflash2::read_dflash2_config(&draft).unwrap();
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    let block_size = config.paged_block_size();
    let bytes_per_block = mlx_paged_attn::profile::bytes_per_block(
        16,
        4,
        256,
        block_size,
        qwen35_pool_cache_dtype(
            "t",
            format,
            PoolHeads::of(&config),
            block_size,
            DType::BFloat16,
        )
        .unwrap(),
    )
    .unwrap();
    let mut lanes = LoadLanes {
        config: &config,
        recurrent_state_bytes: config.recurrent_state_bytes(),
        pool: Some(PoolGeometry {
            format,
            bytes_per_block,
            block_size,
            layers: 16,
            explicit_mib: None,
        }),
        draft: Some(DraftTerms::of(&draft_config, DRAFT_BYTES)),
        mtp: false,
        draft_lanes: true,
        lanes: qwen35_scheduler_lanes(),
        expert_row_bytes: 0,
        state_staging_bytes: 0,
    };
    let live = LiveMemory {
        working_set_bytes: working_set,
        active_bytes: GGUF_BYTES + DRAFT_BYTES + extra,
        registered_pool_bytes: 0,
    };
    plan_with_disk("Qwen3.5", &mut lanes, live, None, None, CacheDisk::Auto)
}

/// The planes guard on the 27B plan: on this machine's working set the
/// planes of the plan of record keep the lanes and window and cost under 15 %
/// of the pool, so they stay with a ledger line; on 48 and 64 GiB they cost
/// more of the pool and leave; a plan whose lanes or window move leaves too.
#[test]
fn the_planes_guard_keeps_lanes_window_and_the_pool_limit() {
    const GIB: u64 = 1 << 30;
    let planes = 9_885_491_200u64;
    let mut cases = vec![(48 * GIB, false), (64 * GIB, false)];
    if let Some(here) = mlx_core::engine::memory_plan::recommended_working_set()
        && here >= 100 * GIB
    {
        cases.push((here, true));
    }
    for (working_set, keeps) in cases {
        let without = plan_27b_with_weights(working_set, 0).expect("the plan without planes");
        let with = plan_27b_with_weights(working_set, planes).expect("the plan with planes");
        let verdict = planes_ledger(planes, &with, &without);
        println!("PLANESGUARD working_set={working_set} {verdict:?}");
        assert_eq!(verdict.is_ok(), keeps, "working set {working_set}");
        if let Ok(line) = verdict {
            assert!(
                line.starts_with("planes 9885491200 B in the weights: pool "),
                "{line}"
            );
        }
    }
    let base = plan_27b_with_weights(115_448_725_504, 0).expect("a plan");
    let mut fewer_lanes = base.clone();
    if let Some(pool) = fewer_lanes.pool.as_mut() {
        pool.lanes -= 1;
    }
    assert!(
        planes_ledger(1, &fewer_lanes, &base).is_err(),
        "a lane less"
    );
    let mut no_pool = base.clone();
    no_pool.pool = None;
    assert!(planes_ledger(1, &no_pool, &base).is_err(), "no pool");
    assert!(planes_ledger(1, &base, &base).is_ok(), "nothing lost");
}

/// The 27B load on this machine's working set and on 48, 64 and 96 GiB
/// ones: with no planes plan, with the planes plan of that working set on top, and with
/// +12.11 GB. `MEMPLAN` lines give lanes and the one window, or the refusal.
#[test]
fn planes_weights_keep_the_lanes_and_window() {
    const GIB: u64 = 1 << 30;
    let mut working_sets: Vec<u64> = vec![48 * GIB, 64 * GIB, 96 * GIB];
    match mlx_core::engine::memory_plan::recommended_working_set() {
        Some(here) => working_sets.insert(0, here),
        None => println!("MEMPLAN no working set on this device"),
    }
    for working_set in working_sets {
        let device = mlx_core::utils::gguf_planes::PlanesDevice {
            planes: true,
            cores: 40,
            working_set_bytes: working_set,
            max_memory_bytes: None,
        };
        let planes = mlx_core::utils::gguf_planes::plan_planes(
            &mlx_core::utils::gguf_planes::fixture_header(),
            &device,
        )
        .bytes();
        for (what, extra) in [
            ("today", 0u64),
            ("planes_plan", planes),
            ("plus_12.11GB", 12_113_469_440),
        ] {
            let plan = match plan_27b_with_weights(working_set, extra) {
                Ok(plan) => plan,
                Err(e) => {
                    println!(
                        "MEMPLAN {what} working_set={working_set} extra={extra} refused: {}",
                        e.reason
                    );
                    continue;
                }
            };
            let pool = plan.pool.expect("pool lane");
            println!(
                "MEMPLAN {what} working_set={working_set} extra={extra} lanes={} window={} bound={} hard_budget={} dynamic={} max_blocks={}",
                pool.lanes,
                pool.lane.window.maximum(),
                pool.lane.window.bound(),
                plan.hard_budget_bytes,
                plan.dynamic_budget_bytes,
                pool.max_blocks
            );
            for line in plan.describe().lines() {
                println!("MEMPLAN {what} working_set={working_set} | {line}");
            }
        }
    }
}

/// The import guard prices the planes before the import, on the device as it
/// is now, with the UD-Q4_K_XL GGUF and its DFlash2 draft as active bytes:
/// on this machine's working set with nothing else resident the planes of
/// record keep the lanes, the window and the pool limit and are admitted;
/// with another 48 GiB model resident they would cost more than the pool
/// limit, so the load never allocates them.
/// Mutation admit-always → red.
#[test]
fn the_import_guard_admits_planes_only_with_room() {
    const GIB: u64 = 1 << 30;
    const GGUF_BYTES: u64 = 17_559_178_144;
    const DRAFT_BYTES: u64 = 3_848_817_896;
    const PLANES: u64 = 9_885_491_200;
    let target = estimate_fixture_dir("admit");
    let draft = estimate_fixture_dir("admit-draft");
    write_27b_fixture(&target, &draft);
    sparse_file(&draft.join("model.safetensors"), DRAFT_BYTES);
    let verdict = |active: u64, planes_bytes: u64| {
        mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| {
            cell.set(Some(LiveMemory {
                working_set_bytes: 115_448_725_504,
                active_bytes: active,
                registered_pool_bytes: 0,
            }))
        });
        let verdict = admit_planes(
            "Qwen3.5",
            &EstimateInput {
                asset_dir: &target,
                moe: false,
                weight_bytes: GGUF_BYTES,
                planes_bytes,
                header: bf16_header(),
                draft_dir: Some(&draft),
                kv_format: None,
                max_memory_bytes: None,
                max_context: None,
                cache_disk: CacheDisk::Auto,
            },
        );
        mlx_core::engine::memory_plan::LIVE_MEMORY_OVERRIDE.with(|cell| cell.set(None));
        verdict
    };
    let crowded = verdict(48 * GIB, PLANES);
    let alone = verdict(0, PLANES);
    let nothing = verdict(0, 0);
    std::fs::remove_dir_all(&target).unwrap();
    std::fs::remove_dir_all(&draft).unwrap();
    println!("ADMIT crowded {crowded:?}");
    println!("ADMIT alone {alone:?}");
    println!("ADMIT nothing {nothing:?}");
    assert!(
        crowded.is_err(),
        "planes that cost a lane, the window or the pool limit are not admitted before the import"
    );
    let line = alone.expect("the planes of record are admitted with nothing else resident");
    assert!(
        line.starts_with("planes 9885491200 B in the weights: pool "),
        "{line}"
    );
    assert!(nothing.is_err(), "no planes, nothing to admit");
}

/// The page rule, every row: only a dense draft load of heads 24/4, head
/// 256, on an int8 pool, with no `paged_block_size` and a GPU that builds
/// the tile takes 32-token pages with keys token-major; an explicit block
/// keeps the vLLM page of that block; every other load keeps the 16-token
/// vLLM page (MoE's 16/2 heads among them).
/// Mutation plain-takes-page (the rule reads no draft flag) → red.
#[test]
fn the_pool_page_rule_takes_the_token_major_page_only_on_its_load() {
    use mlx_paged_attn::metal::MetalDtype;
    let app = PageInputs {
        heads: PoolHeads {
            query: 24,
            kv: 4,
            dim: 256,
        },
        cache_dtype: MetalDtype::Int8,
        draft: true,
        explicit_block: None,
        tile: true,
    };
    let heads = |query, kv, dim| PoolHeads { query, kv, dim };
    let page = |block_size, keys_token_major| PoolPage {
        block_size,
        keys_token_major,
    };
    let rows = [
        ("the app's draft load", app, page(32, true)),
        (
            "no draft",
            PageInputs {
                draft: false,
                ..app
            },
            page(16, false),
        ),
        (
            "bf16 pool",
            PageInputs {
                cache_dtype: MetalDtype::BFloat16,
                ..app
            },
            page(16, false),
        ),
        (
            "MoE heads 16/2",
            PageInputs {
                heads: heads(16, 2, 256),
                ..app
            },
            page(16, false),
        ),
        (
            "heads 24/4 of 128",
            PageInputs {
                heads: heads(24, 4, 128),
                ..app
            },
            page(16, false),
        ),
        (
            "heads 32/4",
            PageInputs {
                heads: heads(32, 4, 256),
                ..app
            },
            page(16, false),
        ),
        (
            "explicit block 16",
            PageInputs {
                explicit_block: Some(16),
                ..app
            },
            page(16, false),
        ),
        (
            "explicit block 32",
            PageInputs {
                explicit_block: Some(32),
                ..app
            },
            page(32, false),
        ),
        (
            "no tile",
            PageInputs { tile: false, ..app },
            page(16, false),
        ),
    ];
    for (label, load, want) in rows {
        let got = pool_page(&load);
        println!("PAGE_RULE {label}: {got:?}");
        assert_eq!(got, want, "{label}");
    }
}

/// On a 7 GB macOS CI runner (`working_set = 5,010,305,024` B,
/// `hard_budget = 3,936,563,200` B) with the real measured active footprint of
/// `qwen3.5-0.8b-mlx-bf16` (`2,462,871,120` B ≈ 2,348.78 MiB: 1,666 MiB
/// safetensors + 683 MiB finalized caches):
///
/// 1. Native `int8 + mtp=true + max_pos=262_144` plans `lanes == 1`.
/// 2. `int8 + mtp=true + max_pos=8_192` STILL plans `lanes == 1`, because the
///    2-lane int8 + MTP minimum (~713 MiB) exceeds the ~555 MiB dynamic budget
///    regardless of context cap.
/// 3. Plain AR (`int8 + mtp=false + max_pos=8_192`) plans `lanes == 2` at the
///    full 8,192 window with >256 MiB headroom.
#[test]
fn small_runner_0_8b_plain_ar_grants_two_lanes() {
    const CI_7GB_WORKING_SET: u64 = 5_010_305_024;
    const REAL_0_8B_ACTIVE_BYTES: u64 = 2_462_871_120;
    let make_0_8b = |max_pos: i32, mtp: bool| {
        let mut config = shaped_config(1024, 24, 8, 2, 3584, 16, 16, mtp);
        config.max_position_embeddings = max_pos;
        config.rope_scaling = Some(
            RopeScaling::served_for("Qwen3.5", max_pos as u32, RopeScaling::default(), None)
                .unwrap(),
        );
        config
    };

    // 1. Native int8 + MTP at 262,144 -> 1 lane (memory-bound).
    let native = make_0_8b(262_144, true);
    let native_plan = shaped_disk_plan(
        &native,
        REAL_0_8B_ACTIVE_BYTES,
        CI_7GB_WORKING_SET,
        true,
        2,
        0,
        Some(CacheDisk::Auto),
    )
    .expect("0.8B native fits 1 lane on 7 GB runner");
    let native_pool = native_plan.pool.expect("pool plan");
    println!(
        "CI_7GB native int8+mtp max_pos=262144: lanes={} window={} dynamic={:.2}MiB min={:.2}MiB",
        native_pool.lanes,
        native_pool.lane.window.maximum(),
        native_plan.dynamic_budget_bytes as f64 / MIB as f64,
        native_pool.lane.minimum_bytes as f64 / MIB as f64,
    );
    assert_eq!(native_plan.hard_budget_bytes, 3_936_563_200);
    assert_eq!(native_pool.lanes, 1);
    assert!(native_pool.lane.window.maximum() < 262_144);

    // 2. int8 + MTP at 8,192 -> STILL 1 lane (2-lane minimum ~713 MiB > ~555 MiB dynamic budget).
    let capped_int8_mtp = make_0_8b(8_192, true);
    let capped_int8_mtp_plan = shaped_disk_plan(
        &capped_int8_mtp,
        REAL_0_8B_ACTIVE_BYTES,
        CI_7GB_WORKING_SET,
        true,
        2,
        0,
        Some(CacheDisk::Auto),
    )
    .expect("0.8B int8+mtp capped fits 1 lane on 7 GB runner");
    let capped_int8_mtp_pool = capped_int8_mtp_plan.pool.expect("pool plan");
    println!(
        "CI_7GB int8+mtp max_pos=8192: lanes={} window={} dynamic={:.2}MiB min={:.2}MiB",
        capped_int8_mtp_pool.lanes,
        capped_int8_mtp_pool.lane.window.maximum(),
        capped_int8_mtp_plan.dynamic_budget_bytes as f64 / MIB as f64,
        capped_int8_mtp_pool.lane.minimum_bytes as f64 / MIB as f64,
    );
    assert_eq!(
        capped_int8_mtp_pool.lanes, 1,
        "capping context alone cannot grant 2 int8+MTP lanes on 7 GB CI"
    );

    // 3. Plain AR (int8 + mtp=false + max_pos=8_192) -> 2 lanes with huge headroom.
    let plain_ar = make_0_8b(8_192, false);
    let plain_ar_plan = shaped_disk_plan(
        &plain_ar,
        REAL_0_8B_ACTIVE_BYTES,
        CI_7GB_WORKING_SET,
        false,
        2,
        0,
        Some(CacheDisk::Auto),
    )
    .expect("0.8B plain AR fits 2 lanes on 7 GB runner");
    let plain_ar_pool = plain_ar_plan.pool.expect("pool plan");
    let plain_ar_headroom = plain_ar_plan
        .dynamic_budget_bytes
        .saturating_sub(plain_ar_pool.lane.minimum_bytes);
    println!(
        "CI_7GB int8+ar max_pos=8192: lanes={} window={} dynamic={:.2}MiB min={:.2}MiB headroom={:.2}MiB",
        plain_ar_pool.lanes,
        plain_ar_pool.lane.window.maximum(),
        plain_ar_plan.dynamic_budget_bytes as f64 / MIB as f64,
        plain_ar_pool.lane.minimum_bytes as f64 / MIB as f64,
        plain_ar_headroom as f64 / MIB as f64,
    );
    assert_eq!(plain_ar_pool.lanes, 2);
    assert_eq!(plain_ar_pool.lane.window.maximum(), 8_192);
    assert!(
        plain_ar_headroom >= 256 * MIB,
        "expected >256 MiB headroom for plain AR int8, got {:.2} MiB",
        plain_ar_headroom as f64 / MIB as f64,
    );
}
