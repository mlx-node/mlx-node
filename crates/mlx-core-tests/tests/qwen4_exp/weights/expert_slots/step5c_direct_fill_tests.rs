use crate::support::TempDir;
use crate::support::qwen4_gguf;
use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::array::alloc::OutLayout;
use mlx_core::models::qwen4_exp::weights::expert_slots::*;
use mlx_core::models::qwen4_exp::weights::*;
use mlx_core::utils::gguf::GgufMetaValue;
use mlx_core::utils::gguf::GgufTensorType;
use mlx_core::utils::gguf_gpu::gpu_repack_available;
use napi::Result;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn fake_bank(mode: &str, bits: i32, group: i32, has_scales: bool, has_biases: bool) -> Arc<Weight> {
    let z = || MxArray::zeros(&[1, 1], Some(DType::Uint32)).unwrap();
    Arc::new(Weight {
        values: z(),
        dense_bf16: None,
        scales: has_scales.then(z),
        biases: has_biases.then(z),
        group,
        bits,
        mode: mode.into(),
        q8_symmetric_128: false,
        qlinear: None,
    })
}

/// A `qwen4exp` GGUF of `experts` routed experts, 2 used per token, whose
/// `(name, dims, type, bytes)` tensors hold, in order, one LCG byte stream
/// from `seed`.
fn lcg_experts_gguf(
    seed: u32,
    experts: usize,
    tensors: &[(String, Vec<u64>, GgufTensorType, usize)],
) -> Vec<u8> {
    let mut state = seed;
    let data: Vec<u8> = (0..tensors.iter().map(|t| t.3).sum::<usize>())
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let mut at = 0;
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(name, dims, ty, len)| {
            at += len;
            (name.as_str(), dims.as_slice(), *ty, &data[at - len..at])
        })
        .collect();
    qwen4_gguf(
        &[
            (
                "qwen4exp.expert_count",
                GgufMetaValue::Uint32(experts as u32),
            ),
            ("qwen4exp.expert_used_count", GgufMetaValue::Uint32(2)),
        ],
        &tensors,
    )
}

#[test]
fn fused_bank_modes_admits_kquant_gate_up_and_kquant_or_affine_down() {
    for (gu_mode, gu_bits, gu_group) in [("q4k", 4, 32), ("q5k", 5, 32), ("q6k", 6, 16)] {
        for (dn_mode, dn_bits, dn_group) in [
            ("affine", 5, 32),
            ("affine", 8, 32),
            ("q4k", 4, 32),
            ("q5k", 5, 32),
            ("q6k", 6, 16),
        ] {
            let banks = [
                fake_bank(gu_mode, gu_bits, gu_group, true, true),
                fake_bank(gu_mode, gu_bits, gu_group, true, true),
                fake_bank(dn_mode, dn_bits, dn_group, true, true),
            ];
            assert!(
                fused_bank_modes(&banks),
                "expected fused_bank_modes to admit GU=({gu_mode},{gu_bits},{gu_group}) DN=({dn_mode},{dn_bits},{dn_group})"
            );
        }
    }
    // Reject mismatched gate/up modes.
    assert!(!fused_bank_modes(&[
        fake_bank("q4k", 4, 32, true, true),
        fake_bank("q5k", 5, 32, true, true),
        fake_bank("q6k", 6, 16, true, true),
    ]));
    // Reject affine gate/up.
    assert!(!fused_bank_modes(&[
        fake_bank("affine", 5, 32, true, true),
        fake_bank("affine", 5, 32, true, true),
        fake_bank("affine", 5, 32, true, true),
    ]));
    // Reject wrong group size for q6k or q5k.
    assert!(!fused_bank_modes(&[
        fake_bank("q6k", 6, 32, true, true),
        fake_bank("q6k", 6, 32, true, true),
        fake_bank("q6k", 6, 16, true, true),
    ]));
    // Reject missing scales/biases.
    assert!(!fused_bank_modes(&[
        fake_bank("q4k", 4, 32, true, true),
        fake_bank("q4k", 4, 32, true, true),
        fake_bank("q5k", 5, 32, true, false),
    ]));
}

#[test]
fn coalesced_direct_fill_matches_cpu_import_across_layers_and_does_not_starve_on_rows_pending() {
    if !gpu_repack_available() {
        return;
    }
    let _host = mlx_core::models::qwen4_exp::memory::scoped_fixture_host();
    let dir = TempDir::new("qwen4-step5c-coalesced");
    let path = dir.join("q5k_q6k_experts.gguf");

    // Build a 2-layer, 6-expert GGUF with Q5_K gate/up + Q6_K down (Qwen4-35B-A3B layout!).
    const LAYERS: usize = 2;
    const EXPERTS: usize = 6;
    // (part, rows, k, type, row_bytes): Q5_K 176 B / 256 vals; Q6_K 210 B / 256 vals.
    const PARTS: [(&str, usize, usize, GgufTensorType, usize); 3] = [
        ("gate", 32, 256, GgufTensorType::Q5K, 176),
        ("up", 32, 256, GgufTensorType::Q5K, 176),
        ("down", 64, 256, GgufTensorType::Q6K, 210),
    ];
    let tensors: Vec<_> = (0..LAYERS)
        .flat_map(|layer| {
            PARTS.map(|(part, rows, k, ty, row_bytes)| {
                (
                    format!("blk.{layer}.ffn_{part}_exps.weight"),
                    vec![k as u64, rows as u64, EXPERTS as u64],
                    ty,
                    EXPERTS * rows * row_bytes,
                )
            })
        })
        .collect();
    std::fs::write(&path, lcg_experts_gguf(0x51a7_9b3d, EXPERTS, &tensors)).unwrap();

    let mut store = Store::open_fixture(&path, Some(&dir)).unwrap();
    store.plan_fixture_store().unwrap();
    assert!(
        store
            .select_direct_residency_with(
                EXPERTS,
                0,
                &mut mlx_core::models::qwen4_exp::memory::direct_gate,
                &mut |_| Ok(()),
            )
            .unwrap()
    );
    assert!(store.plan.direct);
    assert!(
        store.prefill_device_slots_ready(LAYERS),
        "Q5_K GU + Q6_K DN direct banks must pass prefill_device_slots_ready"
    );

    // Verify coalescing produces 3 tensors/layer (not 3 * EXPERTS = 18).
    let source = store.gguf_source.as_ref().unwrap();
    let descs = [
        store
            .descriptor("blk.0.ffn_gate_exps.weight")
            .unwrap()
            .clone(),
        store
            .descriptor("blk.0.ffn_up_exps.weight")
            .unwrap()
            .clone(),
        store
            .descriptor("blk.0.ffn_down_exps.weight")
            .unwrap()
            .clone(),
    ];
    let experts: Vec<u32> = (0..EXPERTS as u32).collect();
    let chosen: Vec<usize> = (0..EXPERTS).collect();
    let row_major = [OutLayout::RowMajor; 3];
    let (reqs_c, infos_c, stats_c) = direct_requests(
        source,
        &descs,
        &store.slots[&0],
        &experts,
        &chosen,
        &row_major,
        true,
    )
    .unwrap();
    let (reqs_u, infos_u, stats_u) = direct_requests(
        source,
        &descs,
        &store.slots[&0],
        &experts,
        &chosen,
        &row_major,
        false,
    )
    .unwrap();
    assert_eq!(reqs_c.len(), 3);
    assert_eq!(infos_c.len(), 3);
    assert_eq!(reqs_u.len(), 3 * EXPERTS);
    assert_eq!(infos_u.len(), 3 * EXPERTS);
    assert_eq!(stats_c.source_bytes, stats_u.source_bytes);
    assert_eq!(stats_c.bank_bytes, stats_u.bank_bytes);

    // Simulate 45,000 cold PLE rows pending during Turn 1: DirectFill MUST NOT starve!
    store.rows_pending.store(45_000, Ordering::Release);
    store.begin_turn().unwrap();
    for layer in 0..LAYERS {
        let (banks, local, capacity) = store
            .expert_slots(layer, EXPERTS, 2, &experts)
            .unwrap()
            .unwrap();
        assert_eq!(capacity, EXPERTS);
        assert_eq!(local, experts);
        for (part, (part_name, rows, ..)) in PARTS.iter().enumerate() {
            let name = format!("blk.{layer}.ffn_{part_name}_exps.weight");
            let chunks: Vec<_> = (0..EXPERTS)
                .map(|e| {
                    store
                        .descriptor(&name)
                        .unwrap()
                        .import_rows(e * rows, *rows)
                        .map(Arc::new)
                })
                .collect::<Result<_>>()
                .unwrap();
            let oracle = Weight::concatenate_rows(&chunks).unwrap();
            assert_eq!(
                &*banks[part].values.to_uint32().unwrap(),
                &*oracle.values.to_uint32().unwrap(),
                "{name} values mismatch"
            );
            let f32_bits = |arr: &MxArray| -> Vec<u32> {
                arr.astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(
                f32_bits(banks[part].scales.as_ref().unwrap()),
                f32_bits(oracle.scales.as_ref().unwrap()),
                "{name} scales mismatch"
            );
            assert_eq!(
                f32_bits(banks[part].biases.as_ref().unwrap()),
                f32_bits(oracle.biases.as_ref().unwrap()),
                "{name} biases mismatch"
            );
        }
    }
    store.rows_pending.store(0, Ordering::Release);
    assert!(store.device_slots_ready(LAYERS));
}

#[test]
fn moe_tiled64_env_toggle_and_legacy_override() {
    assert!(moe_tiled64_env_enabled(None));
    assert!(moe_tiled64_env_enabled(Some("0")));
    assert!(moe_tiled64_env_enabled(Some("false")));
    assert!(moe_tiled64_env_enabled(Some("OFF")));
    assert!(moe_tiled64_env_enabled(Some("no")));
    assert!(!moe_tiled64_env_enabled(Some("1")));
    assert!(!moe_tiled64_env_enabled(Some(" true ")));
    assert!(!moe_tiled64_env_enabled(Some("YES")));
    assert!(!moe_tiled64_env_enabled(Some("on")));
}

#[test]
fn tiled64_direct_fill_repacks_3d_kquant_banks_and_gates_fallbacks() {
    let _host = mlx_core::models::qwen4_exp::memory::scoped_fixture_host();
    let dir = TempDir::new("qwen4-tiled64-routed");
    let path = dir.join("qwen4_35b_tiled64.gguf");

    // Build a 2-layer, 2-expert GGUF with Q4_K/Q5_K/Q6_K routed experts
    // and Q8_0 shared experts (H=256, I=256: both multiples of 64 and 256).
    const LAYERS: usize = 2;
    const EXPERTS: usize = 2;
    const H: usize = 256;
    const I: usize = 256;
    // (part, n, k, type, row_bytes, unit_words, b_per_sb)
    const LAYER_PARTS: [[(&str, usize, usize, GgufTensorType, usize, i64, i64); 3]; LAYERS] = [
        [
            ("gate", I, H, GgufTensorType::Q4K, 144, 4, 2),
            ("up", I, H, GgufTensorType::Q4K, 144, 4, 2),
            ("down", H, I, GgufTensorType::Q5K, 176, 5, 2),
        ],
        [
            ("gate", I, H, GgufTensorType::Q5K, 176, 5, 2),
            ("up", I, H, GgufTensorType::Q5K, 176, 5, 2),
            ("down", H, I, GgufTensorType::Q6K, 210, 6, 1),
        ],
    ];
    // Q8_0 (type 8): 34 bytes per 32-value block -> 272 bytes/row for K=256.
    const SHEXP_ROW_BYTES: usize = (H / 32) * 34;
    const SHEXP_PARTS: [(&str, usize, usize); 3] = [("gate", I, H), ("up", I, H), ("down", H, I)];

    // Quantized `token_embd.weight` (`[4, H]`, Q8_0) so `embedding_is_bf16()` is true.
    let mut tensors = vec![(
        "token_embd.weight".to_string(),
        vec![H as u64, 4],
        GgufTensorType::Q8_0,
        4 * SHEXP_ROW_BYTES,
    )];
    for (layer, parts) in LAYER_PARTS.iter().enumerate() {
        for &(part, rows, k, ty, row_bytes, ..) in parts {
            tensors.push((
                format!("blk.{layer}.ffn_{part}_exps.weight"),
                vec![k as u64, rows as u64, EXPERTS as u64],
                ty,
                EXPERTS * rows * row_bytes,
            ));
        }
        for &(part, rows, k) in &SHEXP_PARTS {
            tensors.push((
                format!("blk.{layer}.ffn_{part}_shexp.weight"),
                vec![k as u64, rows as u64],
                GgufTensorType::Q8_0,
                rows * SHEXP_ROW_BYTES,
            ));
        }
    }
    std::fs::write(&path, lcg_experts_gguf(0x71ed_6401, EXPERTS, &tensors)).unwrap();

    let mut store = Store::open_fixture(&path, Some(&dir)).unwrap();
    store.plan_fixture_store().unwrap();
    if !gpu_repack_available() {
        return;
    }
    assert!(
        store
            .select_direct_residency_with(
                EXPERTS,
                0,
                &mut mlx_core::models::qwen4_exp::memory::direct_gate,
                &mut |_| Ok(()),
            )
            .unwrap()
    );
    assert!(store.plan.direct);

    let descs0 = [
        store
            .descriptor("blk.0.ffn_gate_exps.weight")
            .unwrap()
            .clone(),
        store
            .descriptor("blk.0.ffn_up_exps.weight")
            .unwrap()
            .clone(),
        store
            .descriptor("blk.0.ffn_down_exps.weight")
            .unwrap()
            .clone(),
    ];

    // Verify non-resident shared experts stay RowMajor before `prepare_fixture_hot`.
    assert_eq!(
        store.direct_part_layouts(0, &descs0),
        [OutLayout::RowMajor; 3],
        "layer with non-resident shared experts must stay RowMajor"
    );
    store.prepare_fixture_hot().unwrap();

    // Verify fallback exclusions stay RowMajor even when Tiled64 is enabled.
    store.plan.direct = false;
    assert_eq!(
        store.direct_part_layouts(0, &descs0),
        [OutLayout::RowMajor; 3]
    );
    store.plan.direct = true;

    // F32 / F16 `token_embd.weight` produces non-BF16 activations, so Tiled64 must stay off.
    {
        let saved_embd = store
            .tensors
            .get("token_embd.weight")
            .unwrap()
            .encoding
            .clone();
        store.tensors.get_mut("token_embd.weight").unwrap().encoding =
            Encoding::Gguf(GgufTensorType::F32);
        assert_eq!(
            store.direct_part_layouts(0, &descs0),
            [OutLayout::RowMajor; 3],
            "F32 token_embd must keep direct expert banks RowMajor"
        );
        store.tensors.get_mut("token_embd.weight").unwrap().encoding =
            Encoding::Gguf(GgufTensorType::F16);
        assert_eq!(
            store.direct_part_layouts(0, &descs0),
            [OutLayout::RowMajor; 3],
            "F16 token_embd must keep direct expert banks RowMajor"
        );
        store.tensors.get_mut("token_embd.weight").unwrap().encoding = saved_embd;
    }

    // Removing a resident shared-expert bank must keep the layer RowMajor even when
    // its descriptor is valid Q8_0.
    let saved_bank = store.banks.remove("blk.0.ffn_down_shexp.weight").unwrap();
    assert_eq!(
        store.direct_part_layouts(0, &descs0),
        [OutLayout::RowMajor; 3],
        "layer with non-resident shared expert bank must stay RowMajor"
    );
    store
        .banks
        .insert("blk.0.ffn_down_shexp.weight".into(), saved_bank);

    let saved_shexp = store.tensors.remove("blk.0.ffn_down_shexp.weight").unwrap();
    assert_eq!(
        store.direct_part_layouts(0, &descs0),
        [OutLayout::RowMajor; 3],
        "layer missing Q8_0 shared expert must stay RowMajor"
    );
    let mut non_q8 = saved_shexp.clone();
    non_q8.encoding = Encoding::Gguf(GgufTensorType::Q5K);
    store
        .tensors
        .insert("blk.0.ffn_down_shexp.weight".into(), non_q8);
    assert_eq!(
        store.direct_part_layouts(0, &descs0),
        [OutLayout::RowMajor; 3],
        "layer with non-Q8_0 shared expert must stay RowMajor"
    );
    store
        .tensors
        .insert("blk.0.ffn_down_shexp.weight".into(), saved_shexp);

    // Verify Flash-Next affine-down shape (H=2560, I=640, top_k=10, Q5_1 down) stays RowMajor.
    {
        let mut flash_descs = descs0.clone();
        flash_descs[0].shape = vec![EXPERTS, 640, 2560];
        flash_descs[1].shape = vec![EXPERTS, 640, 2560];
        flash_descs[2].shape = vec![EXPERTS, 2560, 640];
        flash_descs[2].encoding = Encoding::Gguf(GgufTensorType::Q5_1);
        let old_top = store.metadata.insert(
            "qwen4exp.expert_used_count".into(),
            GgufMetaValue::Uint32(10),
        );
        let old_shapes = [
            ("blk.0.ffn_gate_shexp.weight", vec![640, 2560]),
            ("blk.0.ffn_up_shexp.weight", vec![640, 2560]),
            ("blk.0.ffn_down_shexp.weight", vec![2560, 640]),
        ]
        .map(|(name, shape)| {
            let tensor = store.tensors.get_mut(name).unwrap();
            (name, std::mem::replace(&mut tensor.shape, shape))
        });
        assert_eq!(
            store.direct_part_layouts(0, &flash_descs),
            [OutLayout::RowMajor; 3],
            "Flash-Next affine-down parity shape must stay RowMajor"
        );
        for (name, shape) in old_shapes {
            store.tensors.get_mut(name).unwrap().shape = shape;
        }
        if let Some(v) = old_top {
            store
                .metadata
                .insert("qwen4exp.expert_used_count".into(), v);
        }
    }

    if !moe_tiled64_enabled() {
        return;
    }
    assert_eq!(
        store.direct_part_layouts(0, &descs0),
        [OutLayout::Tiled64; 3],
        "eligible 35B-shaped K-quant direct layer must select Tiled64"
    );
    assert!(store.direct_layer_may_use_tiled64(0));
    assert!(store.direct_layer_may_use_tiled64(1));

    // Verify Tiled64 band planning aligns every band to 64 rows.
    let experts: Vec<u32> = (0..EXPERTS as u32).collect();
    let chosen: Vec<usize> = (0..EXPERTS).collect();
    let source = store.gguf_source.as_ref().unwrap();
    let planned = plan_direct_layer(
        source,
        &descs0,
        &store.slots[&0],
        &experts,
        &chosen,
        &[OutLayout::Tiled64; 3],
        true,
    )
    .unwrap();
    for batch in &planned.batches {
        for band in &batch.bands {
            assert_eq!(band.row0 % 64, 0, "Tiled64 band row0 must be 64-aligned");
            assert_eq!(band.rows % 64, 0, "Tiled64 band rows must be 64-aligned");
        }
    }

    // Run DirectFill and verify 3D shapes + bit-exact Tiled64 payload vs CPU oracle.
    store.begin_turn().unwrap();
    for (layer, parts) in LAYER_PARTS.iter().enumerate() {
        let (banks, local, capacity) = store
            .expert_slots(layer, EXPERTS, 2, &experts)
            .unwrap()
            .unwrap();
        assert_eq!(capacity, EXPERTS);
        assert_eq!(local, experts);
        assert!(fused_bank_modes(&banks));
        assert!(store.direct_layer_may_use_tiled64(layer));

        let f32_bits = |arr: &MxArray| -> Vec<u32> {
            arr.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        for (part, &(part_name, rows, k, _, _, unit_words, b_per_sb)) in parts.iter().enumerate() {
            let tiles = (EXPERTS * (rows / 64)) as i64;
            let k_i64 = k as i64;
            assert_eq!(
                &*banks[part].values.shape().unwrap(),
                &[tiles, k_i64 / 32, 64 * unit_words],
                "L{layer} {part_name} values 3D Tiled64 shape mismatch"
            );
            assert_eq!(
                &*banks[part].scales.as_ref().unwrap().shape().unwrap(),
                &[tiles, k_i64 / 256, 64 * 16],
                "L{layer} {part_name} scales 3D Tiled64 shape mismatch"
            );
            assert_eq!(
                &*banks[part].biases.as_ref().unwrap().shape().unwrap(),
                &[tiles, k_i64 / 256, 64 * b_per_sb],
                "L{layer} {part_name} biases 3D Tiled64 shape mismatch"
            );

            let name = format!("blk.{layer}.ffn_{part_name}_exps.weight");
            let chunks: Vec<_> = (0..EXPERTS)
                .map(|e| {
                    store
                        .descriptor(&name)
                        .unwrap()
                        .import_rows(e * rows, rows)
                        .map(Arc::new)
                })
                .collect::<Result<_>>()
                .unwrap();
            let oracle = Weight::concatenate_rows(&chunks).unwrap();
            assert_eq!(
                banks[part].bytes().unwrap(),
                oracle.bytes().unwrap(),
                "{name} zero-copy 3D Tiled64 bank must preserve exact byte size"
            );
            let exp_w =
                mlx_core::models::quant_dispatch::kquant_tile_rows(&oracle.values, unit_words)
                    .unwrap();
            let exp_s = mlx_core::models::quant_dispatch::kquant_tile_rows(
                oracle.scales.as_ref().unwrap(),
                16,
            )
            .unwrap();
            let exp_b = mlx_core::models::quant_dispatch::kquant_tile_rows(
                oracle.biases.as_ref().unwrap(),
                b_per_sb,
            )
            .unwrap();
            assert_eq!(
                &*banks[part].values.to_uint32().unwrap(),
                &*exp_w.to_uint32().unwrap(),
                "{name} Tiled64 values mismatch vs kquant_tile_rows oracle"
            );
            assert_eq!(
                f32_bits(banks[part].scales.as_ref().unwrap()),
                f32_bits(&exp_s),
                "{name} Tiled64 scales mismatch vs kquant_tile_rows oracle"
            );
            assert_eq!(
                f32_bits(banks[part].biases.as_ref().unwrap()),
                f32_bits(&exp_b),
                "{name} Tiled64 biases mismatch vs kquant_tile_rows oracle"
            );
        }
    }
    assert!(store.device_slots_ready(LAYERS));
}

#[test]
fn direct_fill_credits_live_bytes_read_per_layer_without_double_count() {
    if !gpu_repack_available() {
        return;
    }
    let _host = mlx_core::models::qwen4_exp::memory::scoped_fixture_host();
    let dir = TempDir::new("qwen4-step5c-direct-fill-bytes-read");
    let path = dir.join("direct_fill_bytes_read.gguf");

    const LAYERS: usize = 2;
    const EXPERTS: usize = 6;
    const PARTS: [(&str, usize, usize, GgufTensorType, usize); 3] = [
        ("gate", 32, 256, GgufTensorType::Q5K, 176),
        ("up", 32, 256, GgufTensorType::Q5K, 176),
        ("down", 64, 256, GgufTensorType::Q6K, 210),
    ];
    let tensors: Vec<_> = (0..LAYERS)
        .flat_map(|layer| {
            PARTS.map(|(part, rows, k, ty, row_bytes)| {
                (
                    format!("blk.{layer}.ffn_{part}_exps.weight"),
                    vec![k as u64, rows as u64, EXPERTS as u64],
                    ty,
                    EXPERTS * rows * row_bytes,
                )
            })
        })
        .collect();
    std::fs::write(&path, lcg_experts_gguf(0x0d17_f111, EXPERTS, &tensors)).unwrap();

    let mut store = Store::open_fixture(&path, Some(&dir)).unwrap();
    store.plan_fixture_store().unwrap();
    assert!(
        store
            .select_direct_residency_with(
                EXPERTS,
                0,
                &mut mlx_core::models::qwen4_exp::memory::direct_gate,
                &mut |_| Ok(()),
            )
            .unwrap()
    );
    let source_bytes: u64 = store
        .tensors
        .iter()
        .filter(|(name, _)| name.contains("_exps.weight"))
        .map(|(_, tensor)| tensor.bytes)
        .sum();
    assert!(source_bytes > 0);
    assert_eq!(store.bytes_read, 0);
    assert_eq!(store.live.bytes_read.load(Ordering::Acquire), 0);

    // Start background DirectFill without polling/draining messages yet.
    store.start_direct_fill().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        if store.live.direct_filled_layers.load(Ordering::Acquire) == LAYERS as u64
            && !store.live.direct_fill_in_progress.load(Ordering::Acquire)
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "direct fill worker did not complete all {LAYERS} layers"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    // Worker must have credited `live.bytes_read` per layer BEFORE messages are
    // drained on Turn 1, while `store.bytes_read` catches up upon draining.
    assert_eq!(
        store.live.bytes_read.load(Ordering::Acquire),
        source_bytes,
        "DirectFill worker must credit live.bytes_read as layers finish before drain"
    );
    assert_eq!(
        store.bytes_read, 0,
        "local store.bytes_read must not advance until direct messages are drained"
    );

    // Drain messages via `poll_direct_fills`: updates local counters WITHOUT
    // double-counting `live.bytes_read`.
    store.poll_direct_fills();
    assert!(store.device_slots_ready(LAYERS));
    assert_eq!(store.bytes_read, source_bytes);
    assert_eq!(
        store.live.bytes_read.load(Ordering::Acquire),
        source_bytes,
        "draining DirectFill messages must not double-count live.bytes_read"
    );
    assert_eq!(store.slot_upload_bytes, store.slot_bytes);
    assert!(!store.direct_read_windows.is_empty());

    // `clone_for_test` takes `max(self.bytes_read, self.live.bytes_read)` so a
    // live atomic counter ahead of `self.bytes_read` is never lost.
    store.live.bytes_read.fetch_add(123, Ordering::Relaxed);
    let cloned = store.clone_direct_for_test();
    assert_eq!(cloned.bytes_read, source_bytes + 123);
    assert_eq!(
        cloned.live.bytes_read.load(Ordering::Acquire),
        source_bytes + 123
    );
}
