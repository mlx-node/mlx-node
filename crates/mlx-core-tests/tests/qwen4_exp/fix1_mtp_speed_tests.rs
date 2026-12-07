use super::support::{TempDir, qwen4_gguf};
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::ChatBackend;
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledProposalRequest};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::qwen4_exp::*;
use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_q8_0_matrix(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for block in vals.as_chunks::<32>().0 {
        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &v in block {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

/// Synthetic valid Q4_K blocks (144 bytes per 256 values) with deterministic
/// non-zero scales, mins, and nibbles for exact direct-repack parity testing.
fn encode_q4k_blocks(seed: u64, n_blocks: usize) -> Vec<u8> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut out = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        out.extend_from_slice(&half::f16::from_f32(0.03125).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(0.015625).to_le_bytes());
        for _ in 0..12 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push((s as u8) & 0x3F);
        }
        for _ in 0..128 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push(s as u8);
        }
    }
    out
}

fn raw_bytes_of(a: &MxArray) -> Vec<u8> {
    a.eval();
    let n = a.nbytes();
    let ptr = unsafe { mlx_sys::mlx_array_data_ptr(a.as_raw_ptr()) };
    assert!(!ptr.is_null());
    unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), n).to_vec() }
}

/// Bug A + Area 3: GGUF inline `blk.40` expert banks (`Q4_K` gate/up + `Q8_0`
/// down, width 256) admit under exact tight `cache_limit = pinned + mtp_fixed +
/// mtp_experts + staging`, decline when 1 byte short (OOM safety), match
/// `import_rows` bit-for-bit via 1x direct band repack, and `blk.40` fixed
/// weights install separately without changing trunk `hot_bytes()`.
#[test]
fn bug_a_gguf_inline_mtp_tight_admission_direct_parity_and_fixed_banks() {
    let dir = TempDir::new("qwen4-fix1-bug-a");
    let rows_per_exp = 4usize;
    let experts = 4usize;
    let width = 256usize;
    let total_rows = rows_per_exp * experts;

    let gate_bytes = encode_q4k_blocks(1, total_rows * (width / 256));
    let up_bytes = encode_q4k_blocks(2, total_rows * (width / 256));
    let down_bytes = encode_q8_0_matrix(&det_f32(3, total_rows * width, 0.25));
    let fixed_q_bytes = encode_q8_0_matrix(&det_f32(4, 64 * width, 0.1));
    let fixed_inj_bytes = encode_q8_0_matrix(&det_f32(5, 4 * width, 0.1));
    let fixed_gate_inp = f32_bytes(&det_f32(6, experts * width, 0.05));
    let fixed_shexp_gate = f32_bytes(&det_f32(7, width, 0.05));
    let fixed_shexp_w = encode_q8_0_matrix(&det_f32(8, 32 * width, 0.1));
    let trunk_norm = f32_bytes(&vec![1.0f32; width]);

    let gguf_bytes = qwen4_gguf(
        &[
            ("qwen4exp.block_count", GgufMetaValue::Uint32(41)),
            ("qwen4exp.nextn_predict_layers", GgufMetaValue::Uint32(1)),
        ],
        &[
            (
                "output_norm.weight",
                &[width as u64],
                GgufTensorType::F32,
                &trunk_norm,
            ),
            (
                "blk.40.attn_q.weight",
                &[width as u64, 64],
                GgufTensorType::Q8_0,
                &fixed_q_bytes,
            ),
            (
                "blk.40.hc_attn_inject.weight",
                &[width as u64, 4],
                GgufTensorType::Q8_0,
                &fixed_inj_bytes,
            ),
            (
                "blk.40.ffn_gate_inp.weight",
                &[width as u64, experts as u64],
                GgufTensorType::F32,
                &fixed_gate_inp,
            ),
            (
                "blk.40.ffn_gate_inp_shexp.weight",
                &[width as u64],
                GgufTensorType::F32,
                &fixed_shexp_gate,
            ),
            (
                "blk.40.ffn_gate_shexp.weight",
                &[width as u64, 32],
                GgufTensorType::Q8_0,
                &fixed_shexp_w,
            ),
            (
                "blk.40.ffn_gate_exps.weight",
                &[width as u64, rows_per_exp as u64, experts as u64],
                GgufTensorType::Q4K,
                &gate_bytes,
            ),
            (
                "blk.40.ffn_up_exps.weight",
                &[width as u64, rows_per_exp as u64, experts as u64],
                GgufTensorType::Q4K,
                &up_bytes,
            ),
            (
                "blk.40.ffn_down_exps.weight",
                &[width as u64, rows_per_exp as u64, experts as u64],
                GgufTensorType::Q8_0,
                &down_bytes,
            ),
        ],
    );
    let path = dir.path().join("inline_blk40.gguf");
    std::fs::write(&path, &gguf_bytes).unwrap();

    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    assert_eq!(store.inline_mtp_block, Some(40));

    // Trunk hot_bytes excludes ALL blk.40 tensors.
    assert_eq!(store.hot_bytes().unwrap(), (width * 4) as u64);
    let fixed_est = store.mtp_fixed_bank_estimate().unwrap();
    let expert_est = store.mtp_bank_estimate().unwrap();
    assert!(fixed_est > 0);
    assert!(expert_est > 0);

    // Disabling MTP zeros both inline MTP estimates cleanly.
    store.set_mtp_disabled(true);
    assert_eq!(store.mtp_fixed_bank_estimate().unwrap(), 0);
    assert_eq!(store.mtp_bank_estimate().unwrap(), 0);
    assert!(store.mtp_fixed_bank_names().is_empty());
    store.set_mtp_disabled(false);
    assert_eq!(store.mtp_fixed_bank_estimate().unwrap(), fixed_est);
    assert_eq!(store.mtp_bank_estimate().unwrap(), expert_est);

    // Tight budget matching `load_inventory`: trunk + mtp_fixed + mtp_experts + staging.
    let staging = store.import_staging_bytes().unwrap();
    let exact_fixed = store.hot_bytes().unwrap() + fixed_est + expert_est;
    store.set_store_plan(
        mlx_core::engine::memory_plan::StorePlan {
            whole: true,
            expert_cap_bytes: 0,
            row_cache_bytes: staging,
        },
        exact_fixed,
    );
    store.prepare_fixture_hot().unwrap();
    // Trunk prepare_hot must NOT install blk.40 tensors.
    assert!(store.resident_bank("blk.40.attn_q.weight").is_none());

    // 1 byte short of `total + staging` must still decline (OOM safety).
    let mut short_store = weights::Store::open_fixture(&path, None).unwrap();
    short_store.set_store_plan(
        mlx_core::engine::memory_plan::StorePlan {
            whole: true,
            expert_cap_bytes: 0,
            row_cache_bytes: staging,
        },
        short_store.hot_bytes().unwrap() + expert_est - 1,
    );
    short_store.prepare_fixture_hot().unwrap();
    assert!(
        short_store.mtp_bank_admission().unwrap().is_none(),
        "direct MTP admission must still decline when 1 byte short of total + staging"
    );

    // Under the exact tight budget, prepare_fixture_mtp_fixed_banks installs blk.40
    // fixed weights (with BF16 HC inject + dense_bf16 routers), AND
    // mtp_bank_admission() admits all 3 GGUF expert banks via 1x direct repack!
    let installed_fixed = store.prepare_fixture_mtp_fixed_banks().unwrap();
    assert!(installed_fixed > 0);
    let inj = store
        .resident_bank("blk.40.hc_attn_inject.weight")
        .expect("blk.40 HC inject must be resident");
    assert!(
        inj.scales.is_none(),
        "blk.40 quantized hc_attn_inject must be dequantized to dense BF16"
    );
    let router = store
        .resident_bank("blk.40.ffn_gate_inp.weight")
        .expect("blk.40 router must be resident");
    assert!(
        router.dense_bf16.is_some(),
        "blk.40 F32 router must cache dense_bf16 for metal_fused_router"
    );
    let sh_gate = store
        .resident_bank("blk.40.ffn_gate_inp_shexp.weight")
        .expect("blk.40 shared gate must be resident");
    assert!(
        sh_gate.dense_bf16.is_some(),
        "blk.40 F32 shared gate must cache dense_bf16 for metal_fused_router"
    );
    let shexp = store
        .resident_bank("blk.40.ffn_gate_shexp.weight")
        .expect("blk.40 shared expert must be resident");
    assert!(
        !shexp.is_tiled64_q8(),
        "blk.40 shared expert must stay row-major Q8_0 for Qwen4GroupedMoe"
    );

    assert!(
        store.mtp_bank_admission().unwrap().is_some(),
        "GGUF blk.40 expert banks must be admitted under exact tight budget"
    );
    let installed_experts = store.prepare_fixture_mtp_expert_banks().unwrap();
    assert_eq!(installed_experts, expert_est);
    assert!(store.mtp_banks_ready());

    // Bit-for-bit parity between 1x direct band repack and `Tensor::import_rows`.
    for name in [
        "blk.40.ffn_gate_exps.weight",
        "blk.40.ffn_up_exps.weight",
        "blk.40.ffn_down_exps.weight",
    ] {
        let bank = store.resident_bank(name).unwrap();
        let desc = store.tensors.get(name).unwrap();
        let reference = desc.import_rows(0, total_rows).unwrap();
        assert_eq!(
            raw_bytes_of(&bank.values),
            raw_bytes_of(&reference.values),
            "{name} values mismatch vs import_rows"
        );
        assert_eq!(
            bank.scales.as_ref().map(raw_bytes_of),
            reference.scales.as_ref().map(raw_bytes_of),
            "{name} scales mismatch vs import_rows"
        );
        assert_eq!(
            bank.biases.as_ref().map(raw_bytes_of),
            reference.biases.as_ref().map(raw_bytes_of),
            "{name} biases mismatch vs import_rows"
        );
        assert_eq!(bank.mode, reference.mode);
        assert_eq!(bank.bits, reference.bits);
        assert_eq!(bank.group, reference.group);
    }
}

/// Bug B: `append_draft_kv` appends in place on Metal/CUDA WITHOUT calling
/// `synchronize()` between appends (zero COW full-KV copy from in-flight CBs),
/// and sibling `LayerCache` clones never suffer shared-`Arc<MxHandle>` overwrites.
#[test]
fn bug_b_draft_kv_appends_in_place_without_sync_and_isolates_clones() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut kv_rows = |n: usize| -> MxArray {
        let bits: Vec<u16> = (0..n * 16)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 16) as u16 & 0xBFFF
            })
            .collect();
        MxArray::from_bfloat16(&bits, &[1, n as i64, 2, 8])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
    };

    let mut owner = decoder::LayerCache::default();
    let (k0, v0) = (kv_rows(2), kv_rows(2));
    owner.append_draft_kv(&k0, &v0).unwrap();
    let (_, init_k, init_v) = owner.draft_kv().unwrap();
    MxArray::eval_arrays(&[init_k, init_v]).unwrap();
    let start_ptrs = (init_k.storage_ptr(), init_v.storage_ptr());
    let f32_slice = |a: &MxArray| -> Vec<f32> {
        a.slice_axis(2, 0, 2)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec()
    };
    let snap_k0 = f32_slice(init_k);

    // Repeatedly clone and append WITHOUT calling `synchronize()` in between:
    // on Metal/CUDA, `store_kv_pair` must keep the exact same buffer address
    // and never mutate `owner`'s handle.
    let mut cur = owner.clone();
    for n in [1usize, 3, 2, 1, 4, 2] {
        let (k, v) = (kv_rows(n), kv_rows(n));
        let mut next = cur.clone();
        next.append_draft_kv(&k, &v).unwrap();
        let (_, nk, nv) = next.draft_kv().unwrap();
        MxArray::eval_arrays(&[nk, nv]).unwrap();
        if mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available() {
            assert_eq!(
                (nk.storage_ptr(), nv.storage_ptr()),
                start_ptrs,
                "store_kv_pair must stay in-place without synchronize()"
            );
        }
        cur = next;
    }
    assert_eq!(owner.draft_kv().unwrap().0, 2);
    let (_, ok, _) = owner.draft_kv().unwrap();
    assert_eq!(
        f32_slice(ok),
        snap_k0,
        "owner rows must remain bit-exact after subsequent clones append"
    );
}

/// Build a tiny self-contained inline-MTP (`blk.4`) GGUF checkpoint suitable
/// for running full `Inner` prefill, `propose_mtp`, `propose_mtp_batch`, and
/// `CopyHistory` verification tests in milliseconds.
fn write_inline_mtp_test_gguf(dir: &std::path::Path) -> std::path::PathBuf {
    let base_path = dir.join("base.gguf");
    let cfg = super::tests::write_direct_gguf_fixture(&base_path);
    let base = parse_gguf(&base_path).unwrap();
    let file_bytes = std::fs::read(&base_path).unwrap();

    let mut metadata: Vec<(String, GgufMetaValue)> = base
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let set_meta = |meta: &mut Vec<(String, GgufMetaValue)>, key: &str, val: GgufMetaValue| {
        if let Some((_, cur)) = meta.iter_mut().find(|(k, _)| k == key) {
            *cur = val;
        } else {
            meta.push((key.into(), val));
        }
    };
    set_meta(
        &mut metadata,
        "qwen4exp.block_count",
        GgufMetaValue::Uint32(5),
    );
    set_meta(
        &mut metadata,
        "qwen4exp.nextn_predict_layers",
        GgufMetaValue::Uint32(1),
    );
    set_meta(
        &mut metadata,
        "qwen4exp.attention.compress_ratios",
        GgufMetaValue::ArrayU32(vec![0, 0, 0, 4, 4]),
    );

    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = base
        .tensors
        .iter()
        .map(|t| {
            let start = (base.data_offset + t.offset) as usize;
            let size = t.data_size().unwrap() as usize;
            (
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                file_bytes[start..start + size].to_vec(),
            )
        })
        .collect();

    let h = cfg.hidden_size;
    let hc_n = cfg.hc_count;
    let hc = hc_n * h;
    let lr = cfg.hc_lowrank;
    let hd = cfg.head_dim;
    let nh = cfg.num_attention_heads;
    let kh = cfg.num_key_value_heads;
    let ih = cfg.indexer_n_heads;
    let id = cfg.indexer_head_dim;
    let ne = cfg.num_experts;
    let moe_m = cfg.moe_intermediate_size;
    let sh_m = cfg.shared_expert_intermediate_size;
    let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
    let mtp_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = vec![
        (
            "blk.4.nextn.enorm.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones(h),
        ),
        (
            "blk.4.nextn.hnorm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            ones(hc),
        ),
        (
            "blk.4.nextn.eh_proj.weight".into(),
            vec![(2 * h) as u64, h as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(1, h * 2 * h, 0.05)),
        ),
        (
            "blk.4.hc_attn_norm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            ones(hc),
        ),
        (
            "blk.4.hc_attn_down_inject.weight".into(),
            vec![hc as u64, (lr + hc_n) as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(2, (lr + hc_n) * hc, 0.02)),
        ),
        (
            "blk.4.hc_attn_up.weight".into(),
            vec![lr as u64, hc as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(3, hc * lr, 0.02)),
        ),
        (
            "blk.4.hc_ffn_norm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            ones(hc),
        ),
        (
            "blk.4.hc_ffn_down_inject.weight".into(),
            vec![hc as u64, (lr + hc_n) as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(7, (lr + hc_n) * hc, 0.02)),
        ),
        (
            "blk.4.hc_ffn_up.weight".into(),
            vec![lr as u64, hc as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(8, hc * lr, 0.02)),
        ),
        (
            "blk.4.nextn.hc_head_norm.weight".into(),
            vec![hc as u64],
            GgufTensorType::F32,
            ones(hc),
        ),
        (
            "blk.4.nextn.hc_head_down.weight".into(),
            vec![hc as u64, lr as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(12, lr * hc, 0.02)),
        ),
        (
            "blk.4.nextn.hc_head_up.weight".into(),
            vec![lr as u64, hc as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(13, hc * lr, 0.02)),
        ),
        (
            "blk.4.attn_q.weight".into(),
            vec![h as u64, (nh * hd * 2) as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(15, nh * hd * 2 * h, 0.02)),
        ),
        (
            "blk.4.attn_k.weight".into(),
            vec![h as u64, (kh * hd) as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(16, kh * hd * h, 0.02)),
        ),
        (
            "blk.4.attn_v.weight".into(),
            vec![h as u64, (kh * hd) as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(17, kh * hd * h, 0.02)),
        ),
        (
            "blk.4.attn_output.weight".into(),
            vec![(nh * hd) as u64, h as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(18, h * nh * hd, 0.02)),
        ),
        (
            "blk.4.attn_q_norm.weight".into(),
            vec![hd as u64],
            GgufTensorType::F32,
            ones(hd),
        ),
        (
            "blk.4.attn_k_norm.weight".into(),
            vec![hd as u64],
            GgufTensorType::F32,
            ones(hd),
        ),
        (
            "blk.4.indexer.q_proj.weight".into(),
            vec![h as u64, (ih * id) as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(19, ih * id * h, 0.02)),
        ),
        (
            "blk.4.indexer.k_proj.weight".into(),
            vec![h as u64, id as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(20, id * h, 0.02)),
        ),
        (
            "blk.4.indexer.q_norm.weight".into(),
            vec![id as u64],
            GgufTensorType::F32,
            ones(id),
        ),
        (
            "blk.4.indexer.k_norm.weight".into(),
            vec![id as u64],
            GgufTensorType::F32,
            ones(id),
        ),
        (
            "blk.4.ffn_gate_inp.weight".into(),
            vec![h as u64, ne as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(21, ne * h, 0.02)),
        ),
        (
            "blk.4.ffn_gate_exps.weight".into(),
            vec![h as u64, moe_m as u64, ne as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(22, ne * moe_m * h, 0.01)),
        ),
        (
            "blk.4.ffn_up_exps.weight".into(),
            vec![h as u64, moe_m as u64, ne as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(23, ne * moe_m * h, 0.01)),
        ),
        (
            "blk.4.ffn_down_exps.weight".into(),
            vec![moe_m as u64, h as u64, ne as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(24, ne * h * moe_m, 0.01)),
        ),
        (
            "blk.4.ffn_gate_shexp.weight".into(),
            vec![h as u64, sh_m as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(25, sh_m * h, 0.01)),
        ),
        (
            "blk.4.ffn_up_shexp.weight".into(),
            vec![h as u64, sh_m as u64],
            GgufTensorType::Q8_0,
            encode_q8_0_matrix(&det_f32(26, sh_m * h, 0.01)),
        ),
        (
            "blk.4.ffn_down_shexp.weight".into(),
            vec![sh_m as u64, h as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(27, h * sh_m, 0.01)),
        ),
        (
            "blk.4.ffn_gate_inp_shexp.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_bytes(&det_f32(28, h, 0.02)),
        ),
    ];
    tensors.extend(mtp_tensors);

    let mtp_path = dir.join("inline_mtp_fix1.gguf");
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let desc: Vec<_> = tensors
        .iter()
        .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
        .collect();
    std::fs::write(
        &mtp_path,
        mlx_core::utils::gguf_test_fixtures::build_minimal_gguf(&meta_refs, &desc),
    )
    .unwrap();
    mtp_path
}

fn open_inline_mtp_inner(path: &std::path::Path) -> Inner {
    let mut store = weights::Store::open_fixture(path, None).unwrap();
    let cfg = gguf::config(&store).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &cfg).unwrap();
    store.plan_fixture_store().unwrap();
    store.prepare_fixture_hot().unwrap();
    let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    super::tests::inner_over(decoder, vision, true)
}

/// Area 4 + Area 5a: inline MTP defaults `mtp_depth = 3`, grants greedy
/// non-adaptive turns `scheduled_draft_allowance = 7` (for CopyHistory up to 8
/// verify rows), keeps sampled/adaptive turns at `params.mtp_depth`, batches
/// `W = 3` heterogeneous lanes bit-for-bit identically to serial `propose_mtp`,
/// and extends greedy inline MTP proposals via `CopyHistory` on 6-gram + draft1
/// match.
#[test]
fn area4_and_area5_inline_mtp_defaults_batched_parity_and_copy_history() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-fix1-inline-batch");
    let mtp_path = write_inline_mtp_test_gguf(dir.path());
    let mut serial = open_inline_mtp_inner(&mtp_path);
    let mut batched = open_inline_mtp_inner(&mtp_path);

    // 1. Default depth & scheduled_draft_allowance contracts.
    let greedy_cfg = ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    };
    let greedy_params = serial.resolve_params(&greedy_cfg);
    assert_eq!(
        greedy_params.mtp_depth, 3,
        "inline MTP must default to depth = 3"
    );
    assert_eq!(
        HybridSchedulerBackend::scheduled_draft_allowance(&serial, &greedy_params),
        (decoder::DRAFT_VERIFY_ROWS - 1) as u32,
        "greedy non-adaptive inline MTP must allow CopyHistory extension up to DRAFT_VERIFY_ROWS - 1"
    );

    let sampled_cfg = ChatConfig {
        temperature: Some(0.8),
        ..Default::default()
    };
    let sampled_params = serial.resolve_params(&sampled_cfg);
    assert_eq!(sampled_params.mtp_depth, 3);
    assert_eq!(
        HybridSchedulerBackend::scheduled_draft_allowance(&serial, &sampled_params),
        3,
        "sampled inline MTP must keep draft allowance equal to mtp_depth"
    );

    let adaptive_cfg = ChatConfig {
        temperature: Some(0.0),
        mtp_adaptive_depth: Some(true),
        mtp_depth: Some(2),
        ..Default::default()
    };
    let adaptive_params = serial.resolve_params(&adaptive_cfg);
    assert_eq!(adaptive_params.mtp_depth, 2);
    assert_eq!(
        HybridSchedulerBackend::scheduled_draft_allowance(&serial, &adaptive_params),
        2,
        "adaptive-depth profiling turns must keep exact mtp_depth allowance"
    );

    // 2. Heterogeneous W=3 batched inline MTP parity vs serial `propose_mtp`.
    let hc = serial.decoder.config.hc_count * serial.decoder.config.hidden_size;
    let make_hidden = |seed: u64, n: usize| -> Vec<MxArray> {
        (0..n)
            .map(|j| {
                let h =
                    MxArray::from_float32(&det_f32(seed + j as u64, hc, 0.03), &[1, 1, hc as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                h.eval();
                h
            })
            .collect()
    };
    let lane_prompts: [(u32, Vec<u32>, u32); 3] = [
        (1, vec![1, 2, 3], 4),       // 2 waiting rows + anchor
        (2, vec![5, 6], 7),          // 1 waiting row + anchor
        (3, vec![8, 9, 10, 11], 12), // 3 waiting rows + anchor
    ];
    for (idx, (seq, prompt, _)) in lane_prompts.iter().enumerate() {
        let h = make_hidden(200 + idx as u64 * 10, prompt.len());
        assert!(serial.begin_mtp(*seq, 0).unwrap());
        assert!(batched.begin_mtp(*seq, 0).unwrap());
        serial.observe_mtp(*seq, prompt, &h).unwrap();
        batched.observe_mtp(*seq, prompt, &h).unwrap();
    }

    let mut rng_s = rand::rngs::StdRng::seed_from_u64(42);
    let mut serial_out = Vec::new();
    for (seq, _, anchor) in &lane_prompts {
        let prop = serial
            .propose_mtp(*seq, *anchor, 1, &greedy_params, &mut rng_s, false)
            .unwrap();
        serial_out.push(prop.draft_ids);
    }

    let mut rngs_b = [
        rand::rngs::StdRng::seed_from_u64(42),
        rand::rngs::StdRng::seed_from_u64(42),
        rand::rngs::StdRng::seed_from_u64(42),
    ];
    let (r0, rest) = rngs_b.split_at_mut(1);
    let (r1, r2) = rest.split_at_mut(1);
    let mut batch_reqs = vec![
        ScheduledProposalRequest {
            seq_id: lane_prompts[0].0,
            anchor: lane_prompts[0].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lane_prompts[1].0,
            anchor: lane_prompts[1].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lane_prompts[2].0,
            anchor: lane_prompts[2].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut r2[0],
            confidence: false,
        },
    ];
    let batched_out: Vec<Vec<i32>> = batched
        .propose_mtp_batch(&mut batch_reqs)
        .into_iter()
        .map(|r| r.unwrap().draft_ids)
        .collect();
    assert_eq!(
        batched_out, serial_out,
        "batched W=3 inline MTP draft IDs must match serial propose_mtp token-for-token"
    );
    for (seq, _, _) in &lane_prompts {
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            serial.mtp.draft_bits(*seq).unwrap(),
            "lane {seq} draft cache bits must match serial propose_mtp bit-for-bit"
        );
    }

    // 3. CopyHistory extension wired into greedy inline MTP:
    // Find a fixed point where `matched_prompt[6]` equals the exact neural
    // `draft1` predicted for `anchor = 13` so `[2, 3, 4, 5, 6, anchor]` +
    // `draft1` deterministically triggers CopyHistory extension (+2 tokens ->
    // 4 verify rows on ladder rung 0).
    let anchor = 13u32;
    let mut matched_prompt = vec![2, 3, 4, 5, 6, anchor, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6];
    let copy_h = make_hidden(500, matched_prompt.len());
    let mut converged_draft1 = None;
    for _ in 0..8 {
        let mut probe = open_inline_mtp_inner(&mtp_path);
        assert!(probe.begin_mtp(99, 0).unwrap());
        probe.observe_mtp(99, &matched_prompt, &copy_h).unwrap();
        let pred = probe
            .propose_mtp(99, anchor, 1, &greedy_params, &mut rng_s, false)
            .unwrap()
            .draft_ids[0] as u32;
        if matched_prompt[6] == pred {
            converged_draft1 = Some(pred);
            break;
        }
        matched_prompt[6] = pred;
    }
    let exact_draft1 = converged_draft1.expect("inline MTP draft1 fixed point should converge");
    let mut matched_inner = open_inline_mtp_inner(&mtp_path);
    assert!(matched_inner.begin_mtp(100, 0).unwrap());
    matched_inner
        .observe_mtp(100, &matched_prompt, &copy_h)
        .unwrap();
    let extended = matched_inner
        .propose_mtp(100, anchor, 7, &greedy_params, &mut rng_s, false)
        .unwrap();
    assert_eq!(
        extended.draft_ids,
        vec![exact_draft1 as i32, 14, 15],
        "first CopyHistory hit must extend [anchor, draft1] to 4 verify rows (+2 copy tokens)"
    );

    // 4. Mid-step cancellation rollback preserves `owner.cache` cleanly on BOTH
    // solo `propose_mtp` and batched `propose_mtp_batch`.
    let before_cancel = serial.mtp.draft_bits(1).unwrap();
    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    serial.decoder.cancelled = Some(std::sync::Arc::clone(&cancel_flag));
    {
        let _guard = decoder::trip_cancel_after_checks(1);
        let cancel_err = serial.propose_mtp(1, 5, 1, &greedy_params, &mut rng_s, false);
        assert!(
            cancel_err.is_err(),
            "tripped cancel flag must abort propose_mtp"
        );
    }
    serial.decoder.cancelled = None;
    assert_eq!(
        serial.mtp.draft_bits(1).unwrap(),
        before_cancel,
        "cancelled propose_mtp must restore owner.cache without corruption"
    );

    let batch_before: Vec<_> = lane_prompts
        .iter()
        .map(|(seq, _, _)| batched.mtp.draft_bits(*seq).unwrap())
        .collect();
    let batch_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    batched.decoder.cancelled = Some(batch_cancel);
    let mut batch_cancel_reqs = vec![
        ScheduledProposalRequest {
            seq_id: lane_prompts[0].0,
            anchor: lane_prompts[0].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lane_prompts[1].0,
            anchor: lane_prompts[1].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lane_prompts[2].0,
            anchor: lane_prompts[2].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut r2[0],
            confidence: false,
        },
    ];
    let cancel_res = batched.propose_mtp_batch(&mut batch_cancel_reqs);
    batched.decoder.cancelled = None;
    assert!(
        cancel_res.iter().all(Result::is_err),
        "cancelled propose_mtp_batch must fail every lane cleanly"
    );
    for ((seq, _, _), expected) in lane_prompts.iter().zip(batch_before) {
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            expected,
            "cancelled propose_mtp_batch must restore lane {seq} cache cleanly"
        );
    }
}

/// Regression for Bug A (`build_mtp_bank_direct` band sizing):
/// When `rows * row_bytes <= 64 MiB` AND `rows * width * 4 > 64 MiB` (e.g.
/// `Q4_K` at `width = 2048, rows = 9000` -> ~10.4 MiB on disk, 73.7 MiB
/// F32-equivalent), `build_mtp_bank_direct` must split across multiple bands
/// bounded by `max(row_bytes, width * 4)` so `Tensor::range` never rejects the
/// read with `"SSD tensor read exceeds the 64 MiB staging budget"`, and rows
/// across BOTH bands must match `Tensor::import_rows` bit-for-bit.
#[test]
fn bug_a_direct_mtp_bank_multi_band_respects_f32_staging_budget() {
    let dir = TempDir::new("qwen4-fix1-bug-a-multiband");
    let width = 2048usize;
    let rows_per_exp = 1000usize;
    let experts = 9usize;
    let total_rows = rows_per_exp * experts; // 9000 rows: ~10.37 MiB Q4_K, 73.73 MiB F32-equiv
    assert!((total_rows * (width / 256) * 144) as u64 <= 64 * 1024 * 1024);
    assert!((total_rows * width * 4) as u64 > 64 * 1024 * 1024);

    let gate_bytes = encode_q4k_blocks(11, total_rows * (width / 256));
    let up_bytes = encode_q4k_blocks(12, total_rows * (width / 256));
    let down_bytes = encode_q4k_blocks(13, total_rows * (width / 256));
    let trunk_norm = f32_bytes(&vec![1.0f32; width]);

    let gguf_bytes = qwen4_gguf(
        &[
            ("qwen4exp.block_count", GgufMetaValue::Uint32(41)),
            ("qwen4exp.nextn_predict_layers", GgufMetaValue::Uint32(1)),
        ],
        &[
            (
                "output_norm.weight",
                &[width as u64],
                GgufTensorType::F32,
                &trunk_norm,
            ),
            (
                "blk.40.ffn_gate_exps.weight",
                &[width as u64, rows_per_exp as u64, experts as u64],
                GgufTensorType::Q4K,
                &gate_bytes,
            ),
            (
                "blk.40.ffn_up_exps.weight",
                &[width as u64, rows_per_exp as u64, experts as u64],
                GgufTensorType::Q4K,
                &up_bytes,
            ),
            (
                "blk.40.ffn_down_exps.weight",
                &[width as u64, rows_per_exp as u64, experts as u64],
                GgufTensorType::Q4K,
                &down_bytes,
            ),
        ],
    );
    let path = dir.path().join("inline_blk40_multiband.gguf");
    std::fs::write(&path, &gguf_bytes).unwrap();

    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    assert_eq!(store.inline_mtp_block, Some(40));
    let expert_est = store.mtp_bank_estimate().unwrap();
    let staging = store.import_staging_bytes().unwrap();
    store.set_store_plan(
        mlx_core::engine::memory_plan::StorePlan {
            whole: true,
            expert_cap_bytes: 0,
            row_cache_bytes: staging,
        },
        store.hot_bytes().unwrap() + expert_est,
    );
    store.prepare_fixture_hot().unwrap();
    assert!(store.mtp_bank_admission().unwrap().is_some());
    let installed = store.prepare_fixture_mtp_expert_banks().unwrap();
    assert_eq!(installed, expert_est);
    assert!(store.mtp_banks_ready());

    // Verify band 0 (rows 0..4) AND band 1 (rows 8192..8196, crossing the 8192-row
    // 64 MiB F32-equiv boundary) match `Tensor::import_rows` bit-for-bit.
    for name in [
        "blk.40.ffn_gate_exps.weight",
        "blk.40.ffn_up_exps.weight",
        "blk.40.ffn_down_exps.weight",
    ] {
        let bank = store.resident_bank(name).unwrap();
        let desc = store.tensors.get(name).unwrap();
        for start in [0usize, 8190usize, 8192usize, total_rows - 4] {
            let take = 4usize;
            let got = bank.slice_rows(start, take).unwrap();
            let reference = desc.import_rows(start, take).unwrap();
            assert_eq!(
                raw_bytes_of(&got.values),
                raw_bytes_of(&reference.values),
                "{name} values mismatch at rows {start}..{}",
                start + take
            );
            assert_eq!(
                got.scales.as_ref().map(raw_bytes_of),
                reference.scales.as_ref().map(raw_bytes_of),
                "{name} scales mismatch at rows {start}..{}",
                start + take
            );
            assert_eq!(
                got.biases.as_ref().map(raw_bytes_of),
                reference.biases.as_ref().map(raw_bytes_of),
                "{name} biases mismatch at rows {start}..{}",
                start + take
            );
        }
    }
}

/// Regression for Codex Finding #2 (`propose_mtp_batch` aggregate width guard):
/// When 2+ individually valid lanes finish prefill together with waiting-row
/// sum `> prefill_chunk_size`, wave 0 must fall back cleanly to per-lane
/// `propose_mtp_owner` (never failing the wave with `"Qwen4 batched MTP
/// history window exceeds admission"`), drain waiting rows, and then run wave 1
/// on the batched fast path with exact token-for-token & cache bit-parity.
#[test]
fn area4_propose_mtp_batch_falls_back_when_wave_rows_exceed_prefill_chunk_size() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-fix1-batch-chunk-fallback");
    let mtp_path = write_inline_mtp_test_gguf(dir.path());
    let mut serial = open_inline_mtp_inner(&mtp_path);
    let mut batched = open_inline_mtp_inner(&mtp_path);

    // Constrain `prefill_chunk_size = 4`: each lane can legally hold up to 3
    // waiting rows + 1 anchor (= 4 <= 4), while 2 such lanes sum to 8 > 4.
    serial.decoder.prefill_chunk_size = 4;
    batched.decoder.prefill_chunk_size = 4;

    let greedy_cfg = ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    };
    let greedy_params = serial.resolve_params(&greedy_cfg);
    let hc = serial.decoder.config.hc_count * serial.decoder.config.hidden_size;
    let make_hidden = |seed: u64, n: usize| -> Vec<MxArray> {
        (0..n)
            .map(|j| {
                let h =
                    MxArray::from_float32(&det_f32(seed + j as u64, hc, 0.03), &[1, 1, hc as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                h.eval();
                h
            })
            .collect()
    };

    // Each lane observes 4 tokens -> 3 waiting rows + 1 seed (0 drafted yet).
    // On wave 0, each lane's proposal covers 3 waiting + 1 anchor = 4 rows;
    // total across both lanes = 8 > prefill_chunk_size (4)!
    let lanes: [(u32, Vec<u32>, u32); 2] = [(1, vec![1, 2, 3, 4], 5), (2, vec![6, 7, 8, 9], 10)];
    for (idx, (seq, prompt, _)) in lanes.iter().enumerate() {
        let h = make_hidden(700 + idx as u64 * 20, prompt.len());
        assert!(serial.begin_mtp(*seq, 0).unwrap());
        assert!(batched.begin_mtp(*seq, 0).unwrap());
        serial.observe_mtp(*seq, prompt, &h).unwrap();
        batched.observe_mtp(*seq, prompt, &h).unwrap();
        assert_eq!(serial.mtp.draft_rows(*seq), Some((0, 3)));
        assert_eq!(batched.mtp.draft_rows(*seq), Some((0, 3)));
    }

    // Wave 0: total_rows = 8 > 4 -> must fall back cleanly to per-lane without error.
    let mut rng_s = rand::rngs::StdRng::seed_from_u64(99);
    let serial_w0: Vec<Vec<i32>> = lanes
        .iter()
        .map(|(seq, _, anchor)| {
            serial
                .propose_mtp(*seq, *anchor, 1, &greedy_params, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();

    let mut rng_b0 = rand::rngs::StdRng::seed_from_u64(99);
    let mut rng_b1 = rand::rngs::StdRng::seed_from_u64(99);
    let mut reqs_w0 = vec![
        ScheduledProposalRequest {
            seq_id: lanes[0].0,
            anchor: lanes[0].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut rng_b0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes[1].0,
            anchor: lanes[1].2,
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut rng_b1,
            confidence: false,
        },
    ];
    let batched_w0: Vec<Vec<i32>> = batched
        .propose_mtp_batch(&mut reqs_w0)
        .into_iter()
        .map(|r| {
            r.expect("wave 0 must fall back cleanly instead of failing")
                .draft_ids
        })
        .collect();
    assert_eq!(batched_w0, serial_w0);
    for (seq, _, _) in &lanes {
        assert_eq!(batched.mtp.draft_rows(*seq), Some((3, 0)));
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            serial.mtp.draft_bits(*seq).unwrap(),
            "wave 0 fallback draft cache must match serial bit-for-bit on lane {seq}"
        );
    }

    // Wave 1: observe 1 accepted token per lane -> 1 waiting row + 1 anchor = 2
    // rows/lane -> total_rows = 4 <= prefill_chunk_size (4) -> runs batched path!
    let next_anchors = [11u32, 12u32];
    for (idx, (seq, _, anchor)) in lanes.iter().enumerate() {
        let h = make_hidden(900 + idx as u64 * 10, 1);
        serial.observe_mtp(*seq, &[*anchor], &h).unwrap();
        batched.observe_mtp(*seq, &[*anchor], &h).unwrap();
        assert_eq!(batched.mtp.draft_rows(*seq), Some((3, 1)));
    }
    let serial_w1: Vec<Vec<i32>> = lanes
        .iter()
        .zip(next_anchors)
        .map(|((seq, _, _), anchor)| {
            serial
                .propose_mtp(*seq, anchor, 1, &greedy_params, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    let mut reqs_w1 = vec![
        ScheduledProposalRequest {
            seq_id: lanes[0].0,
            anchor: next_anchors[0],
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut rng_b0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes[1].0,
            anchor: next_anchors[1],
            max_drafts: 1,
            params: &greedy_params,
            rng: &mut rng_b1,
            confidence: false,
        },
    ];
    let batched_w1: Vec<Vec<i32>> = batched
        .propose_mtp_batch(&mut reqs_w1)
        .into_iter()
        .map(|r| r.expect("wave 1 batched pass must succeed").draft_ids)
        .collect();
    assert_eq!(batched_w1, serial_w1);
    for (seq, _, _) in &lanes {
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            serial.mtp.draft_bits(*seq).unwrap(),
            "wave 1 batched draft cache must match serial bit-for-bit on lane {seq}"
        );
    }
}

/// Multi-step batched inline MTP (`depth = 1..=3`) regression test:
/// 1. `W = 3` lanes at default `depth = 3` where lane 0 hits `CopyHistory` at
///    step 0 (short-circuiting steps 1..3) while lanes 1 & 2 continue batched
///    through steps 1 & 2 -> exact token-for-token & draft-cache parity vs
///    serial `propose_mtp`.
/// 2. `W = 3` lanes with heterogeneous depths `[1, 3, 2]` (exercises `M = 3`
///    at step 0 -> `M = 2` at step 1 -> solo `M = 1` at step 2) -> exact
///    token-for-token & draft-cache parity vs serial `propose_mtp`.
/// 3. Cancellation on step 0 restores pre-step-0 caches & waiting rows, while
///    cancellation on step 1 preserves step-0-committed caches & cleared
///    waiting rows (matching `propose_mtp_owner`).
#[test]
fn area4_propose_mtp_batch_multi_step_depth3_mixed_copy_history_and_cancel() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-fix1-multistep-batch");
    let mtp_path = write_inline_mtp_test_gguf(dir.path());
    let mut serial = open_inline_mtp_inner(&mtp_path);
    let mut batched = open_inline_mtp_inner(&mtp_path);

    let greedy_d3 = serial.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });
    assert_eq!(greedy_d3.mtp_depth, 3);
    let greedy_d1 = serial.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let greedy_d2 = serial.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(2),
        ..Default::default()
    });

    let hc = serial.decoder.config.hc_count * serial.decoder.config.hidden_size;
    let make_hidden = |seed: u64, n: usize| -> Vec<MxArray> {
        (0..n)
            .map(|j| {
                let h =
                    MxArray::from_float32(&det_f32(seed + j as u64, hc, 0.03), &[1, 1, hc as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                h.eval();
                h
            })
            .collect()
    };

    // Build a deterministic CopyHistory-matching prompt for lane 0 (anchor = 13).
    let anchor0 = 13u32;
    let mut copy_prompt0 = vec![2, 3, 4, 5, 6, anchor0, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6];
    let copy_h0 = make_hidden(500, copy_prompt0.len());
    let mut rng_probe = rand::rngs::StdRng::seed_from_u64(7);
    let mut converged = None;
    for _ in 0..8 {
        let mut probe = open_inline_mtp_inner(&mtp_path);
        assert!(probe.begin_mtp(99, 0).unwrap());
        probe.observe_mtp(99, &copy_prompt0, &copy_h0).unwrap();
        let pred = probe
            .propose_mtp(99, anchor0, 1, &greedy_d1, &mut rng_probe, false)
            .unwrap()
            .draft_ids[0] as u32;
        if copy_prompt0[6] == pred {
            converged = Some(pred);
            break;
        }
        copy_prompt0[6] = pred;
    }
    let exact_draft1 = converged.expect("CopyHistory draft1 fixed point should converge");

    // Part 1: W = 3 at depth = 3, lane 0 hits CopyHistory at step 0 while
    // lanes 1 & 2 miss CopyHistory and continue batched through steps 1 and 2.
    let prompts_p1: [(u32, Vec<u32>, Vec<MxArray>, u32); 3] = [
        (1, copy_prompt0, copy_h0, anchor0),
        (2, vec![5, 6, 7], make_hidden(610, 3), 8),
        (3, vec![9, 10, 11, 12], make_hidden(620, 4), 1),
    ];
    for (seq, prompt, h, _) in &prompts_p1 {
        assert!(serial.begin_mtp(*seq, 0).unwrap());
        assert!(batched.begin_mtp(*seq, 0).unwrap());
        serial.observe_mtp(*seq, prompt, h).unwrap();
        batched.observe_mtp(*seq, prompt, h).unwrap();
    }

    let mut rng_s = rand::rngs::StdRng::seed_from_u64(42);
    let serial_p1: Vec<Vec<i32>> = prompts_p1
        .iter()
        .map(|(seq, _, _, anchor)| {
            // Match wave_lanes = 3 CopyHistory cap (`16 / 3 = 5` rows -> max 4 drafts;
            // rung 0 returns +2 extra = 3 drafts, identical to `cap = 7` on both).
            serial
                .propose_mtp(*seq, *anchor, 7, &greedy_d3, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    // Confirm lane 0 actually hit CopyHistory (`[draft1, 14, 15]`) and lanes 1 & 2
    // produced 3 neural drafts each.
    assert_eq!(serial_p1[0], vec![exact_draft1 as i32, 14, 15]);
    assert_eq!(serial_p1[1].len(), 3);
    assert_eq!(serial_p1[2].len(), 3);

    let mut rngs = [
        rand::rngs::StdRng::seed_from_u64(42),
        rand::rngs::StdRng::seed_from_u64(42),
        rand::rngs::StdRng::seed_from_u64(42),
    ];
    let (r0, rest) = rngs.split_at_mut(1);
    let (r1, r2) = rest.split_at_mut(1);
    let mut reqs_p1 = vec![
        ScheduledProposalRequest {
            seq_id: prompts_p1[0].0,
            anchor: prompts_p1[0].3,
            max_drafts: 7,
            params: &greedy_d3,
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_p1[1].0,
            anchor: prompts_p1[1].3,
            max_drafts: 7,
            params: &greedy_d3,
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_p1[2].0,
            anchor: prompts_p1[2].3,
            max_drafts: 7,
            params: &greedy_d3,
            rng: &mut r2[0],
            confidence: false,
        },
    ];
    let batched_p1: Vec<Vec<i32>> = batched
        .propose_mtp_batch(&mut reqs_p1)
        .into_iter()
        .map(|r| r.unwrap().draft_ids)
        .collect();
    assert_eq!(
        batched_p1, serial_p1,
        "W=3 depth=3 batch with CopyHistory short-circuit on lane 0 must match serial token-for-token"
    );
    for (seq, _, _, _) in &prompts_p1 {
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            serial.mtp.draft_bits(*seq).unwrap(),
            "Part 1 lane {seq} draft cache bits must match serial bit-for-bit"
        );
    }

    // Part 2: W = 3 with heterogeneous neural depths [1, 3, 2]
    // (step 0: M=3 batched -> step 1: M=2 batched -> step 2: M=1 solo).
    let mut serial2 = open_inline_mtp_inner(&mtp_path);
    let mut batched2 = open_inline_mtp_inner(&mtp_path);
    let prompts_p2: [(u32, Vec<u32>, Vec<MxArray>, u32); 3] = [
        (11, vec![1, 2], make_hidden(710, 2), 3),
        (12, vec![4, 5, 6], make_hidden(720, 3), 7),
        (13, vec![8, 9, 10, 11], make_hidden(730, 4), 12),
    ];
    let params_p2 = [&greedy_d1, &greedy_d3, &greedy_d2];
    for (seq, prompt, h, _) in &prompts_p2 {
        assert!(serial2.begin_mtp(*seq, 0).unwrap());
        assert!(batched2.begin_mtp(*seq, 0).unwrap());
        serial2.observe_mtp(*seq, prompt, h).unwrap();
        batched2.observe_mtp(*seq, prompt, h).unwrap();
    }
    let serial_p2: Vec<Vec<i32>> = prompts_p2
        .iter()
        .zip(params_p2)
        .map(|((seq, _, _, anchor), p)| {
            serial2
                .propose_mtp(*seq, *anchor, p.mtp_depth, p, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    assert_eq!(
        serial_p2.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![1, 3, 2]
    );
    let mut reqs_p2 = vec![
        ScheduledProposalRequest {
            seq_id: prompts_p2[0].0,
            anchor: prompts_p2[0].3,
            max_drafts: 1,
            params: params_p2[0],
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_p2[1].0,
            anchor: prompts_p2[1].3,
            max_drafts: 3,
            params: params_p2[1],
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_p2[2].0,
            anchor: prompts_p2[2].3,
            max_drafts: 2,
            params: params_p2[2],
            rng: &mut r2[0],
            confidence: false,
        },
    ];
    let batched_p2: Vec<Vec<i32>> = batched2
        .propose_mtp_batch(&mut reqs_p2)
        .into_iter()
        .map(|r| r.unwrap().draft_ids)
        .collect();
    assert_eq!(
        batched_p2, serial_p2,
        "W=3 heterogeneous depths [1, 3, 2] must match serial token-for-token"
    );
    for (seq, _, _, _) in &prompts_p2 {
        assert_eq!(
            batched2.mtp.draft_bits(*seq).unwrap(),
            serial2.mtp.draft_bits(*seq).unwrap(),
            "Part 2 lane {seq} draft cache bits must match serial bit-for-bit"
        );
    }

    // Part 3: Cancellation on step 0 vs step 1.
    // (a) Step-0 cancel before step 0 commits -> restores pre-step-0 caches & waiting rows.
    let mut c0 = open_inline_mtp_inner(&mtp_path);
    for (seq, prompt, h, _) in &prompts_p2[..2] {
        assert!(c0.begin_mtp(*seq, 0).unwrap());
        c0.observe_mtp(*seq, prompt, h).unwrap();
    }
    let c0_before: Vec<_> = prompts_p2[..2]
        .iter()
        .map(|(seq, _, _, _)| c0.mtp.draft_bits(*seq).unwrap())
        .collect();
    c0.decoder.cancelled = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        false,
    )));
    {
        // Check #1 (propose_mtp_batch step 0 entry) passes and trips flag ->
        // check #2 (draft_step_greedy_window_batch entry) aborts BEFORE step 0 commits.
        let _guard = decoder::trip_cancel_after_checks(1);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: prompts_p2[0].0,
                anchor: prompts_p2[0].3,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r0[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: prompts_p2[1].0,
                anchor: prompts_p2[1].3,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r1[0],
                confidence: false,
            },
        ];
        let res = c0.propose_mtp_batch(&mut reqs);
        assert!(res.iter().all(Result::is_err));
    }
    c0.decoder.cancelled = None;
    for ((seq, _, _, _), expected) in prompts_p2[..2].iter().zip(c0_before) {
        assert_eq!(
            c0.mtp.draft_bits(*seq).unwrap(),
            expected,
            "step-0 cancel must roll back lane {seq} cache & waiting rows"
        );
    }

    // (b) Step-1 cancel AFTER step 0 commits -> preserves step-0-committed
    // caches & cleared waiting rows (never reverting `owner.cache` to pre-step-0).
    let mut c1 = open_inline_mtp_inner(&mtp_path);
    let mut c1_ref = open_inline_mtp_inner(&mtp_path);
    for (seq, prompt, h, _) in &prompts_p2[..2] {
        assert!(c1.begin_mtp(*seq, 0).unwrap());
        assert!(c1_ref.begin_mtp(*seq, 0).unwrap());
        c1.observe_mtp(*seq, prompt, h).unwrap();
        c1_ref.observe_mtp(*seq, prompt, h).unwrap();
    }
    // Reference: step 0 only (`max_drafts = 1`) leaves the exact committed step-0 state.
    for (seq, _, _, anchor) in &prompts_p2[..2] {
        c1_ref
            .propose_mtp(*seq, *anchor, 1, &greedy_d1, &mut rng_s, false)
            .unwrap();
    }
    c1.decoder.cancelled = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        false,
    )));
    {
        // Check #1 (step 0 entry) passes; check #2 (draft_step_greedy_window_batch
        // step 0 entry) passes and trips flag -> step 0 finishes & commits ->
        // check #3 (step 1 loop entry) aborts cleanly!
        let _guard = decoder::trip_cancel_after_checks(2);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: prompts_p2[0].0,
                anchor: prompts_p2[0].3,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r0[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: prompts_p2[1].0,
                anchor: prompts_p2[1].3,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r1[0],
                confidence: false,
            },
        ];
        let res = c1.propose_mtp_batch(&mut reqs);
        assert!(
            res.iter().all(Result::is_err),
            "step-1 cancel must fail the wave"
        );
    }
    c1.decoder.cancelled = None;
    for (seq, _, _, _) in &prompts_p2[..2] {
        assert_eq!(
            c1.mtp.draft_rows(*seq),
            c1_ref.mtp.draft_rows(*seq),
            "step-1 cancel must preserve step-0 committed rows & cleared waiting rows on lane {seq}"
        );
        assert_eq!(
            c1.mtp.draft_bits(*seq).unwrap(),
            c1_ref.mtp.draft_bits(*seq).unwrap(),
            "step-1 cancel must preserve step-0 committed cache bits on lane {seq}"
        );
    }

    // (c) Partial-wave step-1 failure isolation:
    // Lane 0 finishes at step 0 via CopyHistory (`[exact_draft1, 14, 15]`),
    // lane 1 finishes at step 0 (`depth = 1`), and lane 2 continues to step 1
    // (`depth = 3`). Cancelling on step 1 must fail ONLY lane 2 while lanes 0
    // and 1 still return `Ok(DsparkProposal)` with their completed drafts!
    let mut partial = open_inline_mtp_inner(&mtp_path);
    let mut partial_ref = open_inline_mtp_inner(&mtp_path);
    let prompts_p3: [(u32, Vec<u32>, Vec<MxArray>, u32); 3] = [
        (
            21,
            prompts_p1[0].1.clone(),
            prompts_p1[0].2.clone(),
            anchor0,
        ),
        (22, vec![1, 2], make_hidden(810, 2), 3),
        (23, vec![4, 5, 6], make_hidden(820, 3), 7),
    ];
    for (seq, prompt, h, _) in &prompts_p3 {
        assert!(partial.begin_mtp(*seq, 0).unwrap());
        assert!(partial_ref.begin_mtp(*seq, 0).unwrap());
        partial.observe_mtp(*seq, prompt, h).unwrap();
        partial_ref.observe_mtp(*seq, prompt, h).unwrap();
    }
    let ref_lane1 = partial_ref
        .propose_mtp(
            prompts_p3[1].0,
            prompts_p3[1].3,
            1,
            &greedy_d1,
            &mut rng_s,
            false,
        )
        .unwrap()
        .draft_ids;
    partial_ref
        .propose_mtp(
            prompts_p3[2].0,
            prompts_p3[2].3,
            1,
            &greedy_d1,
            &mut rng_s,
            false,
        )
        .unwrap();

    partial.decoder.cancelled = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        false,
    )));
    let partial_res = {
        let _guard = decoder::trip_cancel_after_checks(2);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: prompts_p3[0].0,
                anchor: prompts_p3[0].3,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r0[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: prompts_p3[1].0,
                anchor: prompts_p3[1].3,
                max_drafts: 1,
                params: &greedy_d1,
                rng: &mut r1[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: prompts_p3[2].0,
                anchor: prompts_p3[2].3,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r2[0],
                confidence: false,
            },
        ];
        partial.propose_mtp_batch(&mut reqs)
    };
    partial.decoder.cancelled = None;
    assert_eq!(
        partial_res[0]
            .as_ref()
            .expect("lane 0 (CopyHistory done at step 0) must succeed despite step-1 failure")
            .draft_ids,
        vec![exact_draft1 as i32, 14, 15]
    );
    assert_eq!(
        partial_res[1]
            .as_ref()
            .expect("lane 1 (depth=1 done at step 0) must succeed despite step-1 failure")
            .draft_ids,
        ref_lane1
    );
    assert!(
        partial_res[2].is_err(),
        "lane 2 (active at step 1) must fail on step-1 cancellation"
    );
    assert_eq!(
        partial.mtp.draft_bits(prompts_p3[2].0).unwrap(),
        partial_ref.mtp.draft_bits(prompts_p3[2].0).unwrap(),
        "failed lane 2 must keep its step-0 committed cache intact"
    );
}

/// Regression for Codex Finding #1 (`mtp_banks_ready()` guard in `propose_mtp_batch`):
/// When `blk.40` routed expert banks were declined under tight memory,
/// `propose_mtp_batch` must fall back cleanly to serial per-lane drafting
/// instead of entering `per_expert_moe_fallback` with `W >= 2` rows.
#[test]
fn area4_propose_mtp_batch_falls_back_when_mtp_banks_declined() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-fix1-declined-banks");
    let mtp_path = write_inline_mtp_test_gguf(dir.path());

    let open_without_mtp_banks = || -> Inner {
        let mut store = weights::Store::open_fixture(&mtp_path, None).unwrap();
        let cfg = gguf::config(&store).unwrap();
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &cfg).unwrap();
        store.plan_fixture_store().unwrap();
        store.prepare_fixture_hot().unwrap();
        // Deliberately do NOT prepare `blk.4` routed expert banks (`mtp_banks_ready() == false`).
        let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
        let mut inner = super::tests::inner_over(decoder, vision, false);
        inner.has_mtp = true;
        assert!(
            !inner.decoder.weights.mtp_banks_ready(),
            "test fixture must have inline MTP expert banks unavailable"
        );
        inner
    };

    let mut serial = open_without_mtp_banks();
    let mut batched = open_without_mtp_banks();
    let greedy_d3 = serial.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });
    assert_eq!(greedy_d3.mtp_depth, 3);

    let hc = serial.decoder.config.hc_count * serial.decoder.config.hidden_size;
    let make_hidden = |seed: u64, n: usize| -> Vec<MxArray> {
        (0..n)
            .map(|j| {
                let h =
                    MxArray::from_float32(&det_f32(seed + j as u64, hc, 0.03), &[1, 1, hc as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                h.eval();
                h
            })
            .collect()
    };
    let lanes: [(u32, Vec<u32>, u32); 2] = [(1, vec![1, 2, 3], 4), (2, vec![5, 6], 7)];
    for (idx, (seq, prompt, _)) in lanes.iter().enumerate() {
        let h = make_hidden(910 + idx as u64 * 20, prompt.len());
        assert!(serial.begin_mtp(*seq, 0).unwrap());
        assert!(batched.begin_mtp(*seq, 0).unwrap());
        serial.observe_mtp(*seq, prompt, &h).unwrap();
        batched.observe_mtp(*seq, prompt, &h).unwrap();
    }

    let mut rng_s = rand::rngs::StdRng::seed_from_u64(123);
    let serial_out: Vec<Vec<i32>> = lanes
        .iter()
        .map(|(seq, _, anchor)| {
            serial
                .propose_mtp(*seq, *anchor, 3, &greedy_d3, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    assert_eq!(serial_out[0].len(), 3);
    assert_eq!(serial_out[1].len(), 3);

    let mut rng_b0 = rand::rngs::StdRng::seed_from_u64(123);
    let mut rng_b1 = rand::rngs::StdRng::seed_from_u64(123);
    let mut reqs = vec![
        ScheduledProposalRequest {
            seq_id: lanes[0].0,
            anchor: lanes[0].2,
            max_drafts: 3,
            params: &greedy_d3,
            rng: &mut rng_b0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes[1].0,
            anchor: lanes[1].2,
            max_drafts: 3,
            params: &greedy_d3,
            rng: &mut rng_b1,
            confidence: false,
        },
    ];
    let batched_out: Vec<Vec<i32>> = batched
        .propose_mtp_batch(&mut reqs)
        .into_iter()
        .map(|r| {
            r.expect("propose_mtp_batch must fall back cleanly when MTP expert banks are absent")
                .draft_ids
        })
        .collect();
    assert_eq!(batched_out, serial_out);
    for (seq, _, _) in &lanes {
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            serial.mtp.draft_bits(*seq).unwrap(),
            "declined-banks fallback draft cache must match serial bit-for-bit on lane {seq}"
        );
    }
}
