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
        // step 0 entry) passes; check #3 (step 0 post-eval / pre-commit) passes
        // and trips flag -> step 0 commits -> check #4 (step 1 loop entry) aborts cleanly!
        let _guard = decoder::trip_cancel_after_checks(3);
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
        // Check #1 (step 0 entry), #2 (draft_step_greedy_window_batch step 0),
        // and #3 (step 0 post-eval / pre-commit) pass and trip flag -> step 0
        // commits -> check #4 (step 1 loop entry) aborts ONLY lane 2!
        let _guard = decoder::trip_cancel_after_checks(3);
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

/// Build an inline-MTP (`blk.4`) GGUF checkpoint whose `token_embd.weight` is
/// `Q8_0` (so `prepare_fixture_hot` admits it as a resident row bank and
/// enables on-device `embed_tokens_device` GPU chaining). Optionally trims
/// `token_embd.weight` and `output.weight` to `vocab_override` rows (e.g. `8`
/// to exercise the `vocab < 16` sparse sampling fallback).
fn write_inline_mtp_q8_embd_test_gguf(
    dir: &std::path::Path,
    vocab_override: Option<usize>,
) -> std::path::PathBuf {
    let base_path = write_inline_mtp_test_gguf(dir);
    let parsed = parse_gguf(&base_path).unwrap();
    let file_bytes = std::fs::read(&base_path).unwrap();

    let metadata: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let size = t.data_size().unwrap() as usize;
        if t.name == "token_embd.weight" {
            let h = t.dims[0] as usize;
            let orig_v = t.dims[1] as usize;
            let v = vocab_override.unwrap_or(orig_v);
            let vals = det_f32(31415, v * h, 0.25);
            let q8 = encode_q8_0_matrix(&vals);
            tensors.push((
                t.name.clone(),
                vec![h as u64, v as u64],
                GgufTensorType::Q8_0,
                q8,
            ));
        } else if t.name == "output.weight"
            && let Some(v) = vocab_override
        {
            let h = t.dims[0] as usize;
            let row_bytes = h * 2; // BF16
            tensors.push((
                t.name.clone(),
                vec![h as u64, v as u64],
                t.tensor_type,
                file_bytes[start..start + v * row_bytes].to_vec(),
            ));
        } else {
            tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                file_bytes[start..start + size].to_vec(),
            ));
        }
    }

    let suffix = match vocab_override {
        Some(v) => format!("inline_mtp_q8_embd_v{v}.gguf"),
        None => "inline_mtp_q8_embd.gguf".to_string(),
    };
    let out_path = dir.join(suffix);
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let desc: Vec<_> = tensors
        .iter()
        .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
        .collect();
    std::fs::write(
        &out_path,
        mlx_core::utils::gguf_test_fixtures::build_minimal_gguf(&meta_refs, &desc),
    )
    .unwrap();
    out_path
}

/// Open an inline-MTP `Inner` over a `Q8_0` `token_embd` checkpoint through the
/// real production direct residency lifecycle (`go_live`), so both trunk
/// layers (for full `HybridSchedulerState` runs) and quantized
/// `token_embd.weight` (`has_row_bank == true`, enabling on-device GPU
/// chaining) are live and ready.
fn open_inline_mtp_inner_direct(path: &std::path::Path) -> Inner {
    let _host = memory::scoped_fixture_host();
    let store = weights::Store::open_fixture(path, None).unwrap();
    let cfg = gguf::config(&store).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &cfg).unwrap();
    let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
    super::tests::go_live(&mut decoder, 0);
    assert!(
        decoder.weights.has_row_bank("token_embd.weight"),
        "direct fixture store must admit quantized token_embd.weight as a resident row bank"
    );
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    super::tests::inner_over(decoder, vision, true)
}

/// Open an inline-MTP `Inner` over the BF16 `token_embd` checkpoint and
/// install `token_embd.weight` as an unquantized resident row bank so
/// `embed_tokens_device` GPU chaining runs over the EXACT same BF16 rows as
/// host `lookup_rows` (0 ULP difference for bit-exact parity tests).
fn open_inline_mtp_inner_bf16_row_bank(path: &std::path::Path) -> Inner {
    let mut inner = open_inline_mtp_inner(path);
    let vocab = inner.decoder.config.vocab_size;
    let hidden = inner.decoder.config.hidden_size;
    let all_ids: Vec<usize> = (0..vocab).collect();
    let table = inner
        .decoder
        .weights
        .lookup_rows("token_embd.weight", &all_ids)
        .unwrap();
    table.eval();
    inner.decoder.weights.install_test_bank(
        "token_embd.weight",
        vec![vocab, hidden],
        weights::Weight {
            values: table,
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        },
    );
    assert!(inner.decoder.weights.has_row_bank("token_embd.weight"));
    inner
}

fn assert_valid_sparse_proposal(
    prop: &mlx_core::engine::backend::DsparkProposal,
    expected_depth: usize,
    expected_k: usize,
    vocab: usize,
) {
    assert!(
        prop.device_draft_ids.is_none(),
        "inline MTP proposal must return evaluated host draft_ids with device_draft_ids = None"
    );
    assert!(
        prop.draft_dists.is_empty(),
        "inline MTP sampled proposal must not emit dense draft_dists"
    );
    assert!(
        prop.draft_sparse_dists.is_empty(),
        "inline MTP sampled proposal must keep sparse rows GPU-resident"
    );
    assert_eq!(prop.draft_ids.len(), expected_depth);
    let sparse = prop
        .device_draft_sparse
        .as_ref()
        .expect("inline MTP sampled proposal must populate device_draft_sparse");
    assert_eq!(sparse.vocab_size, vocab);
    assert!(
        sparse.ids.is_available() && sparse.probs.is_available(),
        "device_draft_sparse tensors must be evaluated before returning"
    );
    assert_eq!(
        sparse.ids.shape().unwrap().as_ref(),
        &[expected_depth as i64, expected_k as i64]
    );
    assert_eq!(
        sparse.probs.shape().unwrap().as_ref(),
        &[expected_depth as i64, expected_k as i64]
    );
    assert_eq!(sparse.ids.dtype().unwrap(), DType::Int32);
    assert_eq!(sparse.probs.dtype().unwrap(), DType::Float32);

    let all_ids = sparse.ids.to_int32().unwrap();
    let all_probs = sparse.probs.to_float32().unwrap();
    for row in 0..expected_depth {
        let ids_row = &all_ids[row * expected_k..(row + 1) * expected_k];
        let probs_row = &all_probs[row * expected_k..(row + 1) * expected_k];
        let mut uniq = std::collections::HashSet::with_capacity(expected_k);
        let mut sum = 0.0f32;
        for (&id, &p) in ids_row.iter().zip(probs_row.iter()) {
            assert!(
                id >= 0 && (id as usize) < vocab,
                "sparse candidate id {id} out of range 0..{vocab}"
            );
            assert!(
                uniq.insert(id),
                "duplicate candidate id {id} in sparse row {row}"
            );
            assert!(
                p.is_finite() && p >= 0.0,
                "invalid probability {p} in sparse row {row}"
            );
            sum += p;
        }
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "sparse row {row} probabilities must sum to ~1.0 (got {sum})"
        );
        let chosen = prop.draft_ids[row];
        let pos = ids_row
            .iter()
            .position(|&id| id == chosen)
            .unwrap_or_else(|| {
                panic!("draft_ids[{row}]={chosen} not found in sparse support {ids_row:?}")
            });
        assert!(
            probs_row[pos] > 0.0,
            "draft_ids[{row}]={chosen} must have nonzero support probability (got {})",
            probs_row[pos]
        );
    }
}

/// Test 1: `Store::lookup_rows_device` parity vs `lookup_rows` on quantized
/// (`Q8_0`) and unquantized (`BF16`) resident banks, lookup counter accounting,
/// and `Ok(None)` when absent, `tiled64_q8`, `@t64`, or invalid `ids` shape.
#[test]
fn lookup_rows_device_parity_quantized_unquantized_absent_and_tiled64() {
    let dir = TempDir::new("qwen4-lookup-rows-device");
    let rows = 64usize;
    let width = 256usize;
    let q8_bytes = encode_q8_0_matrix(&det_f32(101, rows * width, 0.25));
    let trunk_norm = f32_bytes(&vec![1.0f32; width]);
    let gguf_bytes = qwen4_gguf(
        &[("qwen4exp.block_count", GgufMetaValue::Uint32(1))],
        &[
            (
                "output_norm.weight",
                &[width as u64],
                GgufTensorType::F32,
                &trunk_norm,
            ),
            (
                "token_embd.weight",
                &[width as u64, rows as u64],
                GgufTensorType::Q8_0,
                &q8_bytes,
            ),
        ],
    );
    let path = dir.path().join("lookup_device.gguf");
    std::fs::write(&path, &gguf_bytes).unwrap();

    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.plan_fixture_store().unwrap();
    store.plan.direct = true;
    store.prepare_fixture_hot().unwrap();

    // 1. Quantized resident bank (`token_embd.weight`, Q8_0).
    assert!(
        store.has_row_bank("token_embd.weight"),
        "quantized token_embd.weight must be admitted as a resident row bank"
    );
    let query_usize = [7usize, 2, 7, 15, 0];
    let query_i32: Vec<i32> = query_usize.iter().map(|&id| id as i32).collect();
    let query_u32: Vec<u32> = query_usize.iter().map(|&id| id as u32).collect();
    let expected_q8 = store
        .lookup_rows("token_embd.weight", &query_usize)
        .unwrap();
    let lookups_before = store.lookup.lookups();
    let ids_i32 = MxArray::from_int32(&query_i32, &[query_i32.len() as i64]).unwrap();
    let got_q8_i32 = store
        .lookup_rows_device("token_embd.weight", &ids_i32)
        .unwrap()
        .expect("quantized row bank must succeed on-device");
    assert_eq!(
        store.lookup.lookups(),
        lookups_before + query_usize.len() as u64,
        "lookup_rows_device must increment lookup.lookups by ids.shape_at(0)"
    );
    assert_eq!(
        raw_bytes_of(&got_q8_i32),
        raw_bytes_of(&expected_q8),
        "quantized lookup_rows_device (Int32 ids) must match lookup_rows bit-for-bit"
    );
    // Also verify non-Int32 ID cast path (Uint32).
    let ids_u32 = MxArray::from_uint32(&query_u32, &[query_u32.len() as i64]).unwrap();
    let got_q8_u32 = store
        .lookup_rows_device("token_embd.weight", &ids_u32)
        .unwrap()
        .expect("quantized row bank must cast Uint32 ids to Int32");
    assert_eq!(
        raw_bytes_of(&got_q8_u32),
        raw_bytes_of(&expected_q8),
        "quantized lookup_rows_device (Uint32 ids) must match lookup_rows bit-for-bit"
    );

    // 2. Unquantized resident bank (`scales: None`, dense BF16).
    let dense_vals = MxArray::from_float32(
        &det_f32(202, rows * width, 0.5),
        &[rows as i64, width as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    dense_vals.eval();
    store.install_test_bank(
        "dense_embd.weight",
        vec![rows, width],
        weights::Weight {
            values: dense_vals,
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        },
    );
    assert!(store.has_row_bank("dense_embd.weight"));
    let expected_dense = store
        .lookup_rows("dense_embd.weight", &query_usize)
        .unwrap();
    let got_dense = store
        .lookup_rows_device("dense_embd.weight", &ids_i32)
        .unwrap()
        .expect("unquantized row bank must succeed on-device");
    assert_eq!(
        raw_bytes_of(&got_dense),
        raw_bytes_of(&expected_dense),
        "unquantized lookup_rows_device must match lookup_rows bit-for-bit"
    );

    // 3. Absent bank -> false / Ok(None).
    assert!(!store.has_row_bank("absent_embd.weight"));
    assert!(
        store
            .lookup_rows_device("absent_embd.weight", &ids_i32)
            .unwrap()
            .is_none()
    );

    // 4. `tiled64_q8` and `@t64` banks -> false / Ok(None).
    let q8_bank = store.resident_bank("token_embd.weight").unwrap();
    let mut tiled64 = (*q8_bank).clone().try_into_tiled64().unwrap();
    if !tiled64.is_tiled64_q8() {
        // Non-Metal fallback: explicitly tag mode as tiled64_q8.
        tiled64.mode = "tiled64_q8".to_owned();
    }
    store.install_test_bank("tiled64_embd.weight", vec![rows, width], tiled64);
    assert!(!store.has_row_bank("tiled64_embd.weight"));
    assert!(
        store
            .lookup_rows_device("tiled64_embd.weight", &ids_i32)
            .unwrap()
            .is_none(),
        "tiled64_q8 bank must decline lookup_rows_device"
    );

    let mut q6k_t64 = (*q8_bank).clone();
    q6k_t64.mode = "q6k@t64".to_owned();
    store.install_test_bank("q6k_t64_embd.weight", vec![rows, width], q6k_t64);
    assert!(!store.has_row_bank("q6k_t64_embd.weight"));
    assert!(
        store
            .lookup_rows_device("q6k_t64_embd.weight", &ids_i32)
            .unwrap()
            .is_none(),
        "@t64 bank must decline lookup_rows_device"
    );

    // 5. Invalid `ids` shapes (empty 1-D, 2-D) -> Ok(None).
    let empty_ids = MxArray::from_int32(&[], &[0]).unwrap();
    assert!(
        store
            .lookup_rows_device("token_embd.weight", &empty_ids)
            .unwrap()
            .is_none()
    );
    let ids_2d = MxArray::from_int32(&[1, 2], &[1, 2]).unwrap();
    assert!(
        store
            .lookup_rows_device("token_embd.weight", &ids_2d)
            .unwrap()
            .is_none()
    );
}

/// Test 2: GPU-chained greedy `propose_mtp` & `propose_mtp_batch` (`depth = 3`,
/// `W = 3`) bit-exact token & `draft_bits` parity vs non-chained host-embedded
/// reference over the identical `Q8_0` weights, covering BOTH
/// `has_anchor_candidate == false` (single-eval chained) AND `== true`
/// (step-0 CopyHistory hit + false-positive miss followed by chained steps 1..3).
#[test]
fn gpu_chained_greedy_propose_mtp_and_batch_parity_with_and_without_copy_candidate() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-gpu-chained-greedy");
    let bf16_mtp_path = write_inline_mtp_test_gguf(dir.path());
    let q8_mtp_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), None);

    // Quick unit check on `CopyHistory::has_anchor_candidate`.
    let mut ch = copy_history::CopyHistory::new();
    assert!(!ch.has_anchor_candidate(10, 4));
    ch.observe(&[1, 2, 3, 4, 5, 10, 20, 21, 9, 1, 2, 3, 4, 5]);
    assert!(ch.has_anchor_candidate(10, 4));
    assert!(!ch.has_anchor_candidate(10, 0));
    assert!(!ch.has_anchor_candidate(11, 4));
    assert_eq!(ch.extend_from_mtp(10, 20, 4), vec![21, 9]);
    assert!(ch.extend_from_mtp(10, 99, 4).is_empty());

    // Exact bit-for-bit comparison between host-embedded non-chained (`has_row_bank == false`)
    // and GPU-chained solo & batched (`has_row_bank == true`) over the identical BF16 table.
    let mut host_ref = open_inline_mtp_inner(&bf16_mtp_path);
    let mut chained_solo = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
    let mut chained_batch = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
    assert!(
        !host_ref.decoder.weights.has_row_bank("token_embd.weight"),
        "host reference must use non-chained host embeddings"
    );
    assert!(
        chained_solo
            .decoder
            .weights
            .has_row_bank("token_embd.weight"),
        "chained solo must have resident token_embd row bank"
    );
    assert!(
        chained_batch
            .decoder
            .weights
            .has_row_bank("token_embd.weight"),
        "chained batch must have resident token_embd row bank"
    );

    let greedy_d3 = host_ref.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });
    assert_eq!(greedy_d3.mtp_depth, 3);
    let greedy_d1 = host_ref.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let greedy_d2 = host_ref.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(2),
        ..Default::default()
    });

    let hc = host_ref.decoder.config.hc_count * host_ref.decoder.config.hidden_size;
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

    // Part A: `has_anchor_candidate == false` (single-eval GPU-chained path)
    // for W = 3 at depth = 3 (solo chained & batch chained vs host reference).
    let prompts_a: [(u32, Vec<u32>, Vec<MxArray>, u32); 3] = [
        (1, vec![1, 2, 3], make_hidden(100, 3), 4),
        (2, vec![5, 6], make_hidden(200, 2), 7),
        (3, vec![8, 9, 10, 11], make_hidden(300, 4), 12),
    ];
    for (seq, prompt, h, _) in &prompts_a {
        assert!(host_ref.begin_mtp(*seq, 0).unwrap());
        assert!(chained_solo.begin_mtp(*seq, 0).unwrap());
        assert!(chained_batch.begin_mtp(*seq, 0).unwrap());
        host_ref.observe_mtp(*seq, prompt, h).unwrap();
        chained_solo.observe_mtp(*seq, prompt, h).unwrap();
        chained_batch.observe_mtp(*seq, prompt, h).unwrap();
    }

    let mut rng_h = rand::rngs::StdRng::seed_from_u64(1);
    let mut rng_s = rand::rngs::StdRng::seed_from_u64(1);
    let host_a: Vec<Vec<i32>> = prompts_a
        .iter()
        .map(|(seq, _, _, anchor)| {
            host_ref
                .propose_mtp(*seq, *anchor, 7, &greedy_d3, &mut rng_h, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    let solo_a: Vec<Vec<i32>> = prompts_a
        .iter()
        .map(|(seq, _, _, anchor)| {
            chained_solo
                .propose_mtp(*seq, *anchor, 7, &greedy_d3, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    assert_eq!(
        solo_a, host_a,
        "GPU-chained solo must match host-embedded bit-for-bit"
    );
    for (seq, _, _, _) in &prompts_a {
        assert_eq!(
            chained_solo.mtp.draft_bits(*seq).unwrap(),
            host_ref.mtp.draft_bits(*seq).unwrap()
        );
    }

    let mut rngs_b = [
        rand::rngs::StdRng::seed_from_u64(1),
        rand::rngs::StdRng::seed_from_u64(1),
        rand::rngs::StdRng::seed_from_u64(1),
    ];
    let (r0, rest) = rngs_b.split_at_mut(1);
    let (r1, r2) = rest.split_at_mut(1);
    let mut reqs_a = vec![
        ScheduledProposalRequest {
            seq_id: prompts_a[0].0,
            anchor: prompts_a[0].3,
            max_drafts: 7,
            params: &greedy_d3,
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_a[1].0,
            anchor: prompts_a[1].3,
            max_drafts: 7,
            params: &greedy_d3,
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_a[2].0,
            anchor: prompts_a[2].3,
            max_drafts: 7,
            params: &greedy_d3,
            rng: &mut r2[0],
            confidence: false,
        },
    ];
    let batch_a: Vec<Vec<i32>> = chained_batch
        .propose_mtp_batch(&mut reqs_a)
        .into_iter()
        .map(|r| r.unwrap().draft_ids)
        .collect();
    assert_eq!(
        batch_a, host_a,
        "GPU-chained W=3 batch must match host-embedded bit-for-bit"
    );
    for (seq, _, _, _) in &prompts_a {
        assert_eq!(
            chained_batch.mtp.draft_bits(*seq).unwrap(),
            host_ref.mtp.draft_bits(*seq).unwrap()
        );
    }

    // Also verify quantized `Q8_0` direct resident `token_embd.weight` solo vs batch bit-exact parity.
    {
        let mut q8_solo = open_inline_mtp_inner_direct(&q8_mtp_path);
        let mut q8_batch = open_inline_mtp_inner_direct(&q8_mtp_path);
        for (seq, prompt, h, _) in &prompts_a {
            assert!(q8_solo.begin_mtp(*seq, 0).unwrap());
            assert!(q8_batch.begin_mtp(*seq, 0).unwrap());
            q8_solo.observe_mtp(*seq, prompt, h).unwrap();
            q8_batch.observe_mtp(*seq, prompt, h).unwrap();
        }
        let q8_solo_out: Vec<Vec<i32>> = prompts_a
            .iter()
            .map(|(seq, _, _, anchor)| {
                q8_solo
                    .propose_mtp(*seq, *anchor, 7, &greedy_d3, &mut rng_s, false)
                    .unwrap()
                    .draft_ids
            })
            .collect();
        let mut q8_reqs = vec![
            ScheduledProposalRequest {
                seq_id: prompts_a[0].0,
                anchor: prompts_a[0].3,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r0[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: prompts_a[1].0,
                anchor: prompts_a[1].3,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r1[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: prompts_a[2].0,
                anchor: prompts_a[2].3,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r2[0],
                confidence: false,
            },
        ];
        let q8_batch_out: Vec<Vec<i32>> = q8_batch
            .propose_mtp_batch(&mut q8_reqs)
            .into_iter()
            .map(|r| r.unwrap().draft_ids)
            .collect();
        assert_eq!(q8_batch_out, q8_solo_out);
        for (seq, _, _, _) in &prompts_a {
            assert_eq!(
                q8_batch.mtp.draft_bits(*seq).unwrap(),
                q8_solo.mtp.draft_bits(*seq).unwrap()
            );
        }
    }

    // Part B: `has_anchor_candidate == true`:
    // - Lane 10: verified 6-gram + draft1 HIT (short-circuits at step 0).
    // - Lane 11: 6-gram candidate MATCH, but ring[match_end + 1] != draft1
    //   (false-positive candidate: step-0 sync, miss, then GPU-chains steps 1..3).
    // - Lane 12: no CopyHistory candidate, depth = 2 (GPU-chains step 1).
    let anchor_hit = 13u32;
    let mut hit_prompt = vec![
        2, 3, 4, 5, 6, anchor_hit, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6,
    ];
    let hit_h = make_hidden(500, hit_prompt.len());
    let mut converged = None;
    for _ in 0..8 {
        let mut probe = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        assert!(probe.begin_mtp(99, 0).unwrap());
        probe.observe_mtp(99, &hit_prompt, &hit_h).unwrap();
        let pred = probe
            .propose_mtp(99, anchor_hit, 1, &greedy_d1, &mut rng_s, false)
            .unwrap()
            .draft_ids[0] as u32;
        if hit_prompt[6] == pred {
            converged = Some(pred);
            break;
        }
        hit_prompt[6] = pred;
    }
    let exact_draft1 = converged.expect("CopyHistory fixed point should converge");

    // False-positive candidate: identical 6-gram prefix & anchor, wrong follower.
    let mut miss_prompt = hit_prompt.clone();
    miss_prompt[6] = (exact_draft1 + 1) % 64;
    let miss_h = make_hidden(500, miss_prompt.len());

    let mut host_b = open_inline_mtp_inner(&bf16_mtp_path);
    let mut solo_b = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
    let mut batch_b = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
    let prompts_b: [(
        u32,
        Vec<u32>,
        Vec<MxArray>,
        u32,
        &mlx_core::engine::params::ChatParams,
        usize,
    ); 3] = [
        (10, hit_prompt, hit_h, anchor_hit, &greedy_d3, 7),
        (11, miss_prompt, miss_h, anchor_hit, &greedy_d3, 7),
        (12, vec![1, 2, 3], make_hidden(600, 3), 4, &greedy_d2, 2),
    ];
    for (seq, prompt, h, _, _, _) in &prompts_b {
        assert!(host_b.begin_mtp(*seq, 0).unwrap());
        assert!(solo_b.begin_mtp(*seq, 0).unwrap());
        assert!(batch_b.begin_mtp(*seq, 0).unwrap());
        host_b.observe_mtp(*seq, prompt, h).unwrap();
        solo_b.observe_mtp(*seq, prompt, h).unwrap();
        batch_b.observe_mtp(*seq, prompt, h).unwrap();
    }

    let host_b_out: Vec<Vec<i32>> = prompts_b
        .iter()
        .map(|(seq, _, _, anchor, params, cap)| {
            host_b
                .propose_mtp(*seq, *anchor, *cap, params, &mut rng_h, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    let solo_b_out: Vec<Vec<i32>> = prompts_b
        .iter()
        .map(|(seq, _, _, anchor, params, cap)| {
            solo_b
                .propose_mtp(*seq, *anchor, *cap, params, &mut rng_s, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    assert_eq!(solo_b_out[0], vec![exact_draft1 as i32, 14, 15]);
    assert_eq!(solo_b_out[1].len(), 3);
    assert_eq!(solo_b_out[2].len(), 2);
    assert_eq!(solo_b_out, host_b_out);

    let mut reqs_b = vec![
        ScheduledProposalRequest {
            seq_id: prompts_b[0].0,
            anchor: prompts_b[0].3,
            max_drafts: prompts_b[0].5,
            params: prompts_b[0].4,
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_b[1].0,
            anchor: prompts_b[1].3,
            max_drafts: prompts_b[1].5,
            params: prompts_b[1].4,
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: prompts_b[2].0,
            anchor: prompts_b[2].3,
            max_drafts: prompts_b[2].5,
            params: prompts_b[2].4,
            rng: &mut r2[0],
            confidence: false,
        },
    ];
    let batch_b_out: Vec<Vec<i32>> = batch_b
        .propose_mtp_batch(&mut reqs_b)
        .into_iter()
        .map(|r| r.unwrap().draft_ids)
        .collect();
    assert_eq!(
        batch_b_out, host_b_out,
        "CopyHistory hit + false-positive miss GPU-chained batch must match host reference"
    );
    for (seq, _, _, _, _, _) in &prompts_b {
        assert_eq!(
            solo_b.mtp.draft_bits(*seq).unwrap(),
            host_b.mtp.draft_bits(*seq).unwrap()
        );
        assert_eq!(
            batch_b.mtp.draft_bits(*seq).unwrap(),
            host_b.mtp.draft_bits(*seq).unwrap()
        );
    }
}

/// Plain `WordLevel` tokenizer (`t0..t{vocab-1}`) for end-to-end
/// `HybridSchedulerState` inline MTP verification tests.
fn plain_word_tokenizer(vocab: usize) -> std::sync::Arc<mlx_core::tokenizer::Qwen3Tokenizer> {
    let dir = TempDir::new("qwen4-plain-word-tok");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}"}"#,
    )
    .unwrap();
    let words: serde_json::Map<String, serde_json::Value> = (0..vocab)
        .map(|id| (format!("t{id}"), serde_json::json!(id)))
        .collect();
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": words, "unk_token": "t2"}
    });
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    std::sync::Arc::new(
        mlx_core::tokenizer::Qwen3Tokenizer::load_from_file_sync(path.to_str().unwrap()).unwrap(),
    )
}

type TurnReply = tokio::sync::oneshot::Receiver<napi::Result<mlx_core::engine::types::ChatResult>>;

fn start_turn_with(
    owner: &str,
    prompt: &[u32],
    config: ChatConfig,
) -> (mlx_core::engine::model_command::ModelCommand, TurnReply) {
    let content = prompt
        .iter()
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ");
    let message: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": content})).unwrap();
    let config = ChatConfig {
        cache_owner_id: Some(owner.to_string()),
        ..config
    };
    let (reply, rx) = tokio::sync::oneshot::channel();
    let command = mlx_core::engine::cmd::ChatCmd::SessionStart {
        messages: vec![message],
        config,
        reply,
        cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    (
        mlx_core::engine::model_command::ModelCommand::from_chat(command),
        rx,
    )
}

fn drive_turns(
    state: &mut mlx_core::engine::hybrid_scheduler::HybridSchedulerState<Inner>,
    receiver: &mut tokio::sync::mpsc::UnboundedReceiver<
        mlx_core::engine::model_command::ModelCommand,
    >,
    replies: &mut [TurnReply],
) -> Vec<napi::Result<mlx_core::engine::types::ChatResult>> {
    let mut done: Vec<Option<napi::Result<mlx_core::engine::types::ChatResult>>> =
        replies.iter().map(|_| None).collect();
    for _ in 0..4096 {
        for (slot, rx) in done.iter_mut().zip(replies.iter_mut()) {
            if slot.is_none()
                && let Ok(result) = rx.try_recv()
            {
                *slot = Some(result);
            }
        }
        if done.iter().all(Option::is_some) {
            return done.into_iter().map(Option::unwrap).collect();
        }
        assert!(matches!(
            state.drive(receiver),
            mlx_core::model_thread::LoopControl::Continue
        ));
    }
    panic!("scheduled turns did not finish");
}

/// Tokenizer with `t0..t{vocab-3}`, `<think>` (`vocab-2`), `</think>` (`vocab-1`)
/// whose chat template opens `<think> ` so `thinking_token_budget` triggers a
/// real `ThinkingCut` inside `HybridSchedulerState`.
fn thinking_word_tokenizer(vocab: usize) -> std::sync::Arc<mlx_core::tokenizer::Qwen3Tokenizer> {
    let dir = TempDir::new("qwen4-thinking-word-tok");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}<think> "}"#,
    )
    .unwrap();
    let mut words = serde_json::Map::new();
    for id in 0..vocab - 2 {
        words.insert(format!("t{id}"), serde_json::json!(id));
    }
    words.insert("<think>".into(), serde_json::json!(vocab - 2));
    words.insert("</think>".into(), serde_json::json!(vocab - 1));
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": vocab - 2, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": vocab - 1, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": words, "unk_token": "t2"}
    });
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    let tok =
        mlx_core::tokenizer::Qwen3Tokenizer::load_from_file_sync(path.to_str().unwrap()).unwrap();
    assert_eq!(tok.think_end_id(), Some((vocab - 1) as u32));
    std::sync::Arc::new(tok)
}

/// Test 3: Batched sampled & mixed (greedy + sampled) `propose_mtp_batch`
/// (`W = 4`, `depth = 1..3`, `temp = 0.7`, `top_p = 0.9`, `min_p = 0.05`,
/// `top_k = 0`, `top_k = 20`, `top_k = 5`), valid `DeviceSparseRows`,
/// `draft_bits` parity vs solo, AND full `HybridSchedulerState` verify
/// acceptance via BOTH `SampledRows` (no penalties, batched) and
/// `DenseSampledLane` (penalties active + `ThinkingCut`).
#[test]
fn batched_sampled_and_mixed_inline_mtp_sparse_rows_and_scheduler_verify() {
    use mlx_core::engine::dspark_turn::{
        TEST_SAMPLED_ACCEPTS, TEST_SAMPLED_ROWS, TEST_SAMPLED_ROWS_BATCHED_DISPATCHES,
    };
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-batched-sampled-mtp");
    let mtp_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), None);

    let mut solo = open_inline_mtp_inner_direct(&mtp_path);
    let mut batched = open_inline_mtp_inner_direct(&mtp_path);
    assert!(HybridSchedulerBackend::scheduled_sampled_rows(&batched));
    assert!(batched.decoder.weights.has_row_bank("token_embd.weight"));
    let vocab = batched.decoder.config.vocab_size;
    assert_eq!(vocab, 64);

    let p_k0_d3 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: Some(0.05),
        top_k: Some(0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let p_k20_d2 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: Some(0.05),
        top_k: Some(20),
        mtp_depth: Some(2),
        ..Default::default()
    });
    let p_k5_d3 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: Some(0.05),
        top_k: Some(5),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let p_k0_d1 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: Some(0.05),
        top_k: Some(0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let p_greedy_d3 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });

    let hc = solo.decoder.config.hc_count * solo.decoder.config.hidden_size;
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

    // Part A: W = 4 all-sampled heterogeneous depths [1, 2, 3, 3] and top_k [0, 20, 5, 0].
    let lanes_a: [(
        u32,
        Vec<u32>,
        Vec<MxArray>,
        u32,
        &mlx_core::engine::params::ChatParams,
        usize,
        usize,
    ); 4] = [
        (1, vec![1, 2], make_hidden(10, 2), 3, &p_k0_d1, 1, 16),
        (2, vec![4, 5, 6], make_hidden(20, 3), 7, &p_k20_d2, 2, 16),
        (
            3,
            vec![8, 9, 10, 11],
            make_hidden(30, 4),
            12,
            &p_k5_d3,
            3,
            5,
        ),
        (4, vec![13, 14, 15], make_hidden(40, 3), 16, &p_k0_d3, 3, 16),
    ];
    for (seq, prompt, h, _, _, _, _) in &lanes_a {
        assert!(solo.begin_mtp(*seq, 0).unwrap());
        assert!(batched.begin_mtp(*seq, 0).unwrap());
        solo.observe_mtp(*seq, prompt, h).unwrap();
        batched.observe_mtp(*seq, prompt, h).unwrap();
    }

    let mut solo_props = Vec::new();
    for (idx, (seq, _, _, anchor, params, depth, exp_k)) in lanes_a.iter().enumerate() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(100 + idx as u64);
        let prop = solo
            .propose_mtp(*seq, *anchor, *depth, params, &mut rng, false)
            .unwrap();
        assert_valid_sparse_proposal(&prop, *depth, *exp_k, vocab);
        solo_props.push(prop);
    }

    // Verify `top_k = 5` selected the genuine TOP-5 highest-logit tokens (not
    // bottom-5 of top-16): the greedy argmax token at step 0 must be in the
    // 5-entry support of lane 3!
    {
        let mut greedy_probe = open_inline_mtp_inner_direct(&mtp_path);
        assert!(greedy_probe.begin_mtp(3, 0).unwrap());
        greedy_probe
            .observe_mtp(3, &lanes_a[2].1, &lanes_a[2].2)
            .unwrap();
        let mut rng_p = rand::rngs::StdRng::seed_from_u64(0);
        let argmax_tok = greedy_probe
            .propose_mtp(3, lanes_a[2].3, 1, &p_greedy_d3, &mut rng_p, false)
            .unwrap()
            .draft_ids[0];
        let k5_row0 = &solo_props[2]
            .device_draft_sparse
            .as_ref()
            .unwrap()
            .ids
            .to_int32()
            .unwrap()[0..5];
        assert!(
            k5_row0.contains(&argmax_tok),
            "top_k=5 support {k5_row0:?} must contain the step-0 argmax token {argmax_tok} (verifies ascending topk16 tail slice)"
        );
    }

    let mut rngs_a = [
        rand::rngs::StdRng::seed_from_u64(100),
        rand::rngs::StdRng::seed_from_u64(101),
        rand::rngs::StdRng::seed_from_u64(102),
        rand::rngs::StdRng::seed_from_u64(103),
    ];
    let (r0, rest) = rngs_a.split_at_mut(1);
    let (r1, rest) = rest.split_at_mut(1);
    let (r2, r3) = rest.split_at_mut(1);
    let mut reqs_a = vec![
        ScheduledProposalRequest {
            seq_id: lanes_a[0].0,
            anchor: lanes_a[0].3,
            max_drafts: lanes_a[0].5,
            params: lanes_a[0].4,
            rng: &mut r0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes_a[1].0,
            anchor: lanes_a[1].3,
            max_drafts: lanes_a[1].5,
            params: lanes_a[1].4,
            rng: &mut r1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes_a[2].0,
            anchor: lanes_a[2].3,
            max_drafts: lanes_a[2].5,
            params: lanes_a[2].4,
            rng: &mut r2[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes_a[3].0,
            anchor: lanes_a[3].3,
            max_drafts: lanes_a[3].5,
            params: lanes_a[3].4,
            rng: &mut r3[0],
            confidence: false,
        },
    ];
    let batched_props: Vec<_> = batched
        .propose_mtp_batch(&mut reqs_a)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    for (idx, (prop, (seq, _, _, _, _, depth, exp_k))) in
        batched_props.iter().zip(lanes_a.iter()).enumerate()
    {
        assert_valid_sparse_proposal(prop, *depth, *exp_k, vocab);
        assert_eq!(
            batched.mtp.draft_bits(*seq).unwrap(),
            solo.mtp.draft_bits(*seq).unwrap(),
            "sampled lane {idx} (seq {seq}) draft_bits must match solo bit-for-bit"
        );
    }

    // Part B: W = 4 mixed (greedy + sampled) wave: lanes 0 & 2 greedy, lanes 1 & 3 sampled.
    let mut solo_m = open_inline_mtp_inner_direct(&mtp_path);
    let mut batch_m = open_inline_mtp_inner_direct(&mtp_path);
    let lanes_m: [(
        u32,
        Vec<u32>,
        Vec<MxArray>,
        u32,
        &mlx_core::engine::params::ChatParams,
        usize,
        bool,
    ); 4] = [
        (
            21,
            vec![1, 2, 3],
            make_hidden(210, 3),
            4,
            &p_greedy_d3,
            3,
            true,
        ),
        (22, vec![5, 6], make_hidden(220, 2), 7, &p_k0_d3, 3, false),
        (
            23,
            vec![8, 9, 10],
            make_hidden(230, 3),
            11,
            &p_greedy_d3,
            2,
            true,
        ),
        (
            24,
            vec![12, 13, 14, 15],
            make_hidden(240, 4),
            16,
            &p_k20_d2,
            2,
            false,
        ),
    ];
    for (seq, prompt, h, _, _, _, _) in &lanes_m {
        assert!(solo_m.begin_mtp(*seq, 0).unwrap());
        assert!(batch_m.begin_mtp(*seq, 0).unwrap());
        solo_m.observe_mtp(*seq, prompt, h).unwrap();
        batch_m.observe_mtp(*seq, prompt, h).unwrap();
    }
    let mut solo_m_out = Vec::new();
    for (idx, (seq, _, _, anchor, params, depth, _)) in lanes_m.iter().enumerate() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(300 + idx as u64);
        solo_m_out.push(
            solo_m
                .propose_mtp(*seq, *anchor, *depth, params, &mut rng, false)
                .unwrap(),
        );
    }
    let mut rngs_m = [
        rand::rngs::StdRng::seed_from_u64(300),
        rand::rngs::StdRng::seed_from_u64(301),
        rand::rngs::StdRng::seed_from_u64(302),
        rand::rngs::StdRng::seed_from_u64(303),
    ];
    let (m0, mrest) = rngs_m.split_at_mut(1);
    let (m1, mrest) = mrest.split_at_mut(1);
    let (m2, m3) = mrest.split_at_mut(1);
    let mut reqs_m = vec![
        ScheduledProposalRequest {
            seq_id: lanes_m[0].0,
            anchor: lanes_m[0].3,
            max_drafts: lanes_m[0].5,
            params: lanes_m[0].4,
            rng: &mut m0[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes_m[1].0,
            anchor: lanes_m[1].3,
            max_drafts: lanes_m[1].5,
            params: lanes_m[1].4,
            rng: &mut m1[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes_m[2].0,
            anchor: lanes_m[2].3,
            max_drafts: lanes_m[2].5,
            params: lanes_m[2].4,
            rng: &mut m2[0],
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: lanes_m[3].0,
            anchor: lanes_m[3].3,
            max_drafts: lanes_m[3].5,
            params: lanes_m[3].4,
            rng: &mut m3[0],
            confidence: false,
        },
    ];
    let batch_m_out: Vec<_> = batch_m
        .propose_mtp_batch(&mut reqs_m)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    for (idx, ((bp, sp), (seq, _, _, _, _, depth, is_greedy))) in batch_m_out
        .iter()
        .zip(solo_m_out.iter())
        .zip(lanes_m.iter())
        .enumerate()
    {
        if *is_greedy {
            assert!(bp.device_draft_sparse.is_none());
            assert_eq!(
                bp.draft_ids, sp.draft_ids,
                "mixed batch greedy lane {idx} must match solo greedy draft_ids"
            );
        } else {
            assert_valid_sparse_proposal(bp, *depth, 16, vocab);
        }
        assert_eq!(
            batch_m.mtp.draft_bits(*seq).unwrap(),
            solo_m.mtp.draft_bits(*seq).unwrap(),
            "mixed batch lane {idx} (seq {seq}) draft_bits must match solo bit-for-bit"
        );
    }

    // Part C1: Full `HybridSchedulerState` verify acceptance via `SampledRows`
    // (2 concurrent sampled turns, no penalties -> batched `SampledRows`).
    {
        let mut inner = open_inline_mtp_inner_direct(&mtp_path);
        std::sync::Arc::make_mut(&mut inner.decoder.config).eos_token_id = vocab as u32;
        inner.defaults.eos_token_ids.clear();
        inner.tokenizer = plain_word_tokenizer(vocab);
        let mut state = HybridSchedulerState::new(inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let cfg = ChatConfig {
            max_new_tokens: Some(10),
            temperature: Some(0.7),
            top_p: Some(0.9),
            min_p: Some(0.05),
            top_k: Some(20),
            enable_mtp: Some(true),
            mtp_depth: Some(3),
            mtp_adaptive_depth: Some(false),
            ..Default::default()
        };
        let (cmd0, r0) = start_turn_with("s0", &[1, 2, 3, 4], cfg.clone());
        let (cmd1, r1) = start_turn_with("s1", &[5, 6, 7, 8], cfg);
        tx.send(cmd0).unwrap();
        tx.send(cmd1).unwrap();
        TEST_SAMPLED_ROWS.with(|c| c.set(0));
        TEST_SAMPLED_ROWS_BATCHED_DISPATCHES.with(|c| c.set(0));
        TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
        let outs = drive_turns(&mut state, &mut rx, &mut [r0, r1]);
        for (i, res) in outs.into_iter().enumerate() {
            let r = res.unwrap();
            assert_eq!(
                r.finish_reason, "length",
                "sampled turn {i} should hit length"
            );
            assert_eq!(r.num_tokens, 10, "sampled turn {i} should emit 10 tokens");
        }
        if unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() } {
            assert!(
                TEST_SAMPLED_ROWS.with(|c| c.get()) > 0,
                "inline MTP sampled turns without penalties must take fused SampledRows"
            );
            assert!(
                TEST_SAMPLED_ROWS_BATCHED_DISPATCHES.with(|c| c.get()) > 0,
                "concurrent homogeneous inline MTP sampled turns must take batched SampledRows"
            );
            assert_eq!(
                TEST_SAMPLED_ACCEPTS.with(|c| c.get()),
                (0, 0),
                "unpenalized uncut sampled turns must not fall back to DenseSampledLane"
            );
        }
    }

    // Part C2: Full `HybridSchedulerState` verify acceptance via `DenseSampledLane`
    // (penalties active + `ThinkingCut` from `thinking_token_budget`).
    {
        let mut inner = open_inline_mtp_inner_direct(&mtp_path);
        std::sync::Arc::make_mut(&mut inner.decoder.config).eos_token_id = vocab as u32;
        inner.defaults.eos_token_ids.clear();
        inner.tokenizer = thinking_word_tokenizer(vocab);
        let mut state = HybridSchedulerState::new(inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let cfg = ChatConfig {
            max_new_tokens: Some(10),
            temperature: Some(0.7),
            top_p: Some(0.9),
            // Tight min_p keeps sampling strictly deterministic on the top logit so
            // random draws cannot spuriously emit `</think>` before the budget cuts.
            min_p: Some(0.99),
            top_k: Some(0),
            repetition_penalty: Some(1.15),
            thinking_token_budget: Some(3),
            enable_mtp: Some(true),
            mtp_depth: Some(3),
            mtp_adaptive_depth: Some(false),
            ..Default::default()
        };
        let (cmd, r0) = start_turn_with("cut0", &[1, 2, 3, 4], cfg);
        tx.send(cmd).unwrap();
        TEST_SAMPLED_ROWS.with(|c| c.set(0));
        TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
        let res = drive_turns(&mut state, &mut rx, &mut [r0])
            .remove(0)
            .unwrap();
        assert_eq!(res.finish_reason, "length");
        assert_eq!(res.num_tokens, 10);
        assert_eq!(
            res.reasoning_close.as_deref(),
            Some("budget"),
            "thinking_token_budget must trigger a real ThinkingCut during inline MTP verify"
        );
        assert_eq!(
            TEST_SAMPLED_ROWS.with(|c| c.get()),
            0,
            "penalized sampled turn must bypass SampledRows"
        );
        assert!(
            TEST_SAMPLED_ACCEPTS.with(|c| c.get()).0 > 0,
            "penalized + ThinkingCut inline MTP turn must verify via DenseSampledLane(DeviceSparse)"
        );
    }
}

/// Test 4: Edge cases —
/// 1. Solo `cap == 0` preserves `owner.cache` & `owner.rows`, AND `max_drafts == 0`
///    in a mixed batch `[3, 0, 2]` partitions out cleanly without forcing serial fallback.
/// 2. Mid-chain cancellation on GPU-chained solo `propose_mtp` AND batched
///    `propose_mtp_batch` atomically rolls back `owner.cache` & `owner.rows`.
/// 3. `MLX_MTP_DRAFT_TEMPERATURE=0` on a sampled turn emits point-mass `[depth, 1]`
///    `DeviceSparseRows` (verified in a fresh child subprocess so `OnceLock` reads the env).
/// 4. `vocab < 16` (`vocab = 8`) fallback (`arange` for `top_k = 0` & `argpartition`
///    for `top_k = 4`) across both solo & batched sampled waves.
#[test]
fn inline_mtp_edge_cases_cap0_midchain_cancel_draft_temp0_and_small_vocab() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-inline-mtp-edges");
    let mtp_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), None);

    let mut solo = open_inline_mtp_inner_direct(&mtp_path);
    let mut batched = open_inline_mtp_inner_direct(&mtp_path);
    assert!(solo.decoder.weights.has_row_bank("token_embd.weight"));
    assert!(batched.decoder.weights.has_row_bank("token_embd.weight"));

    let greedy_d3 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let greedy_d2 = solo.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(2),
        ..Default::default()
    });
    let hc = solo.decoder.config.hc_count * solo.decoder.config.hidden_size;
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

    // Edge 1a: Solo `cap == 0` preserves existing cached & waiting rows.
    let mut rng_s = rand::rngs::StdRng::seed_from_u64(77);
    assert!(solo.begin_mtp(1, 0).unwrap());
    solo.observe_mtp(1, &[1, 2, 3], &make_hidden(10, 3))
        .unwrap();
    // Prime cache with 1 draft step so `owner.cache` is non-empty, then add waiting rows.
    solo.propose_mtp(1, 4, 1, &greedy_d3, &mut rng_s, false)
        .unwrap();
    solo.observe_mtp(1, &[4, 5], &make_hidden(20, 2)).unwrap();
    assert_eq!(solo.mtp.draft_rows(1), Some((2, 2)));
    let before_cap0 = solo.mtp.draft_bits(1).unwrap();
    let empty_prop = solo
        .propose_mtp(1, 6, 0, &greedy_d3, &mut rng_s, false)
        .unwrap();
    assert!(empty_prop.draft_ids.is_empty());
    assert!(empty_prop.device_draft_sparse.is_none());
    assert_eq!(
        solo.mtp.draft_bits(1).unwrap(),
        before_cap0,
        "solo cap == 0 must preserve owner.cache and owner.rows without dropping cache"
    );

    // Edge 1b: Mixed `max_drafts == 0` in W = 3 batch (`[3, 0, 2]`).
    let mut ref_mix = open_inline_mtp_inner_direct(&mtp_path);
    let mix_lanes: [(u32, Vec<u32>, Vec<MxArray>, u32); 3] = [
        (10, vec![1, 2, 3], make_hidden(100, 3), 4),
        (11, vec![5, 6, 7], make_hidden(110, 3), 8),
        (12, vec![9, 10], make_hidden(120, 2), 11),
    ];
    for (seq, prompt, h, _) in &mix_lanes {
        assert!(ref_mix.begin_mtp(*seq, 0).unwrap());
        assert!(batched.begin_mtp(*seq, 0).unwrap());
        ref_mix.observe_mtp(*seq, prompt, h).unwrap();
        batched.observe_mtp(*seq, prompt, h).unwrap();
    }
    let lane1_before = batched.mtp.draft_bits(11).unwrap();
    let ref_l0 = ref_mix
        .propose_mtp(10, 4, 3, &greedy_d3, &mut rng_s, false)
        .unwrap()
        .draft_ids;
    let ref_l2 = ref_mix
        .propose_mtp(12, 11, 2, &greedy_d2, &mut rng_s, false)
        .unwrap()
        .draft_ids;
    let mut r0 = rand::rngs::StdRng::seed_from_u64(77);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(77);
    let mut r2 = rand::rngs::StdRng::seed_from_u64(77);
    let mut mix_reqs = vec![
        ScheduledProposalRequest {
            seq_id: 10,
            anchor: 4,
            max_drafts: 3,
            params: &greedy_d3,
            rng: &mut r0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 11,
            anchor: 8,
            max_drafts: 0,
            params: &greedy_d3,
            rng: &mut r1,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 12,
            anchor: 11,
            max_drafts: 2,
            params: &greedy_d2,
            rng: &mut r2,
            confidence: false,
        },
    ];
    let mix_out: Vec<_> = batched
        .propose_mtp_batch(&mut mix_reqs)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert_eq!(mix_out[0].draft_ids, ref_l0);
    assert!(mix_out[1].draft_ids.is_empty());
    assert_eq!(mix_out[2].draft_ids, ref_l2);
    assert_eq!(
        batched.mtp.draft_bits(11).unwrap(),
        lane1_before,
        "max_drafts == 0 lane in mixed batch must preserve cache & waiting rows"
    );
    assert_eq!(
        batched.mtp.draft_bits(10).unwrap(),
        ref_mix.mtp.draft_bits(10).unwrap()
    );
    assert_eq!(
        batched.mtp.draft_bits(12).unwrap(),
        ref_mix.mtp.draft_bits(12).unwrap()
    );

    // Edge 2: Mid-chain cancellation on GPU-chained solo & batched proposals
    // rolls back `owner.cache` & `owner.rows` atomically (step 0 was NOT
    // committed before step 1 cancelled!).
    let mut c_solo = open_inline_mtp_inner_direct(&mtp_path);
    assert!(c_solo.begin_mtp(30, 0).unwrap());
    c_solo
        .observe_mtp(30, &[1, 2, 3, 4], &make_hidden(300, 4))
        .unwrap();
    let solo_before_cancel = c_solo.mtp.draft_bits(30).unwrap();
    c_solo.decoder.cancelled = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        false,
    )));
    {
        // Check #1 (step 0 loop) passes; check #2 (step 0 draft_rows_window)
        // passes and trips flag -> check #3 (step 1 loop) aborts mid-chain!
        let _guard = decoder::trip_cancel_after_checks(2);
        let err = c_solo.propose_mtp(30, 5, 3, &greedy_d3, &mut rng_s, false);
        assert!(err.is_err(), "mid-chain solo cancel must return Err");
    }
    c_solo.decoder.cancelled = None;
    assert_eq!(
        c_solo.mtp.draft_bits(30).unwrap(),
        solo_before_cancel,
        "mid-chain cancel on GPU-chained solo must atomically roll back owner.cache & owner.rows"
    );

    let mut c_batch = open_inline_mtp_inner_direct(&mtp_path);
    for (seq, prompt, seed) in [(31u32, vec![1, 2, 3], 310u64), (32, vec![4, 5, 6, 7], 320)] {
        assert!(c_batch.begin_mtp(seq, 0).unwrap());
        c_batch
            .observe_mtp(seq, &prompt, &make_hidden(seed, prompt.len()))
            .unwrap();
    }
    let b31_before = c_batch.mtp.draft_bits(31).unwrap();
    let b32_before = c_batch.mtp.draft_bits(32).unwrap();
    c_batch.decoder.cancelled = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        false,
    )));
    {
        // Check #1 (Path 1 entry) passes; check #2 (step 0 draft_step_mixed_window_batch)
        // passes and trips flag -> check #3 (step 1 loop) aborts mid-chain!
        let _guard = decoder::trip_cancel_after_checks(2);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 31,
                anchor: 8,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 32,
                anchor: 9,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r1,
                confidence: false,
            },
        ];
        let res = c_batch.propose_mtp_batch(&mut reqs);
        assert!(res.iter().all(Result::is_err));
    }
    c_batch.decoder.cancelled = None;
    assert_eq!(
        c_batch.mtp.draft_bits(31).unwrap(),
        b31_before,
        "mid-chain cancel on GPU-chained batch must roll back lane 31 cache & waiting rows"
    );
    assert_eq!(
        c_batch.mtp.draft_bits(32).unwrap(),
        b32_before,
        "mid-chain cancel on GPU-chained batch must roll back lane 32 cache & waiting rows"
    );

    // Edge 3: `MLX_MTP_DRAFT_TEMPERATURE=0` on a sampled turn (`temperature = 0.7`)
    // executed in a fresh child process so `OnceLock` picks up the env override.
    let child_out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fix1_mtp_speed_tests::inline_mtp_draft_temp_zero_child_worker",
            "--nocapture",
        ])
        .env("MLX_MTP_DRAFT_TEMP0_CHILD", "1")
        .env("MLX_MTP_DRAFT_TEMPERATURE", "0")
        .output()
        .expect("spawn child test for MLX_MTP_DRAFT_TEMPERATURE=0");
    let child_stdout = String::from_utf8_lossy(&child_out.stdout);
    let child_stderr = String::from_utf8_lossy(&child_out.stderr);
    assert!(
        child_out.status.success(),
        "MLX_MTP_DRAFT_TEMPERATURE=0 child test failed:\nstdout:\n{child_stdout}\nstderr:\n{child_stderr}",
    );
    assert!(
        child_stdout.contains("INLINE_MTP_DRAFT_TEMP0_CHILD_OK"),
        "MLX_MTP_DRAFT_TEMPERATURE=0 child worker did not execute (0-test match guard):\nstdout:\n{child_stdout}\nstderr:\n{child_stderr}",
    );

    // Edge 4: `vocab < 16` (`vocab = 8`) fallback (`arange` for top_k=0 and
    // `argpartition` for top_k=4) across solo & batched sampled waves.
    let small_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), Some(8));
    let mut small_solo = open_inline_mtp_inner_direct(&small_path);
    let mut small_batch = open_inline_mtp_inner_direct(&small_path);
    assert_eq!(small_solo.decoder.config.vocab_size, 8);
    assert!(small_solo.decoder.weights.has_row_bank("token_embd.weight"));
    let p_small_k0 = small_solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.95),
        min_p: Some(0.05),
        top_k: Some(0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let p_small_k4 = small_solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.95),
        min_p: Some(0.05),
        top_k: Some(4),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let small_lanes: [(
        u32,
        Vec<u32>,
        Vec<MxArray>,
        u32,
        &mlx_core::engine::params::ChatParams,
        usize,
    ); 2] = [
        (41, vec![1, 2, 3], make_hidden(410, 3), 4, &p_small_k0, 8),
        (42, vec![5, 6], make_hidden(420, 2), 7, &p_small_k4, 4),
    ];
    for (seq, prompt, h, _, _, _) in &small_lanes {
        assert!(small_solo.begin_mtp(*seq, 0).unwrap());
        assert!(small_batch.begin_mtp(*seq, 0).unwrap());
        small_solo.observe_mtp(*seq, prompt, h).unwrap();
        small_batch.observe_mtp(*seq, prompt, h).unwrap();
    }
    for (idx, (seq, _, _, anchor, params, exp_k)) in small_lanes.iter().enumerate() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(500 + idx as u64);
        let prop = small_solo
            .propose_mtp(*seq, *anchor, 3, params, &mut rng, false)
            .unwrap();
        assert_valid_sparse_proposal(&prop, 3, *exp_k, 8);
    }
    let mut sr0 = rand::rngs::StdRng::seed_from_u64(500);
    let mut sr1 = rand::rngs::StdRng::seed_from_u64(501);
    let mut small_reqs = vec![
        ScheduledProposalRequest {
            seq_id: 41,
            anchor: 4,
            max_drafts: 3,
            params: &p_small_k0,
            rng: &mut sr0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 42,
            anchor: 7,
            max_drafts: 3,
            params: &p_small_k4,
            rng: &mut sr1,
            confidence: false,
        },
    ];
    let small_batch_out: Vec<_> = small_batch
        .propose_mtp_batch(&mut small_reqs)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert_valid_sparse_proposal(&small_batch_out[0], 3, 8, 8);
    assert_valid_sparse_proposal(&small_batch_out[1], 3, 4, 8);
    for (seq, _, _, _, _, _) in &small_lanes {
        assert_eq!(
            small_batch.mtp.draft_bits(*seq).unwrap(),
            small_solo.mtp.draft_bits(*seq).unwrap()
        );
    }
}

/// Child-process worker invoked by `inline_mtp_edge_cases_*` with
/// `MLX_MTP_DRAFT_TEMPERATURE=0` so `mtp_decode::mtp_draft_temperature_override`
/// initializes cleanly in a fresh process.
#[test]
fn inline_mtp_draft_temp_zero_child_worker() {
    use rand::SeedableRng;

    if std::env::var("MLX_MTP_DRAFT_TEMP0_CHILD").ok().as_deref() != Some("1") {
        return;
    }
    let dir = TempDir::new("qwen4-draft-temp0-child");
    let mtp_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), None);
    let mut greedy_ref = open_inline_mtp_inner_direct(&mtp_path);
    let mut sampled_solo = open_inline_mtp_inner_direct(&mtp_path);
    let mut sampled_batch = open_inline_mtp_inner_direct(&mtp_path);

    let greedy_d3 = greedy_ref.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let sampled_d3 = sampled_solo.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: Some(0.05),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let hc = greedy_ref.decoder.config.hc_count * greedy_ref.decoder.config.hidden_size;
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
    let lanes: [(u32, Vec<u32>, Vec<MxArray>, u32); 2] = [
        (1, vec![1, 2, 3], make_hidden(10, 3), 4),
        (2, vec![5, 6], make_hidden(20, 2), 7),
    ];
    for (seq, prompt, h, _) in &lanes {
        assert!(greedy_ref.begin_mtp(*seq, 0).unwrap());
        assert!(sampled_solo.begin_mtp(*seq, 0).unwrap());
        assert!(sampled_batch.begin_mtp(*seq, 0).unwrap());
        greedy_ref.observe_mtp(*seq, prompt, h).unwrap();
        sampled_solo.observe_mtp(*seq, prompt, h).unwrap();
        sampled_batch.observe_mtp(*seq, prompt, h).unwrap();
    }

    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let ref_ids: Vec<Vec<i32>> = lanes
        .iter()
        .map(|(seq, _, _, anchor)| {
            greedy_ref
                .propose_mtp(*seq, *anchor, 3, &greedy_d3, &mut rng, false)
                .unwrap()
                .draft_ids
        })
        .collect();
    for (idx, (seq, _, _, anchor)) in lanes.iter().enumerate() {
        let prop = sampled_solo
            .propose_mtp(*seq, *anchor, 3, &sampled_d3, &mut rng, false)
            .unwrap();
        assert_valid_sparse_proposal(&prop, 3, 1, 64);
        assert_eq!(prop.draft_ids, ref_ids[idx]);
        let sp = prop.device_draft_sparse.as_ref().unwrap();
        assert_eq!(sp.ids.to_int32().unwrap().as_ref(), ref_ids[idx].as_slice());
        assert_eq!(sp.probs.to_float32().unwrap().as_ref(), &[1.0f32, 1.0, 1.0]);
    }

    let mut r0 = rand::rngs::StdRng::seed_from_u64(2);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(3);
    let mut reqs = vec![
        ScheduledProposalRequest {
            seq_id: 1,
            anchor: 4,
            max_drafts: 3,
            params: &sampled_d3,
            rng: &mut r0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 2,
            anchor: 7,
            max_drafts: 3,
            params: &sampled_d3,
            rng: &mut r1,
            confidence: false,
        },
    ];
    let batch_out: Vec<_> = sampled_batch
        .propose_mtp_batch(&mut reqs)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    for (idx, prop) in batch_out.iter().enumerate() {
        assert_valid_sparse_proposal(prop, 3, 1, 64);
        assert_eq!(prop.draft_ids, ref_ids[idx]);
        let sp = prop.device_draft_sparse.as_ref().unwrap();
        assert_eq!(sp.ids.to_int32().unwrap().as_ref(), ref_ids[idx].as_slice());
        assert_eq!(sp.probs.to_float32().unwrap().as_ref(), &[1.0f32, 1.0, 1.0]);
    }

    // Codex Round 6 Fix 2 regression: on a fused-head-eligible (`Q8_0`
    // `output.weight`, where `supports_lm_head_greedy() == true`) checkpoint,
    // `MLX_MTP_DRAFT_TEMPERATURE=0` on a sampled turn (`!lane_greedy`) MUST
    // NOT bypass the finite-score check via `lm_head_greedy`; it must emit
    // `-1` and reject non-finite logits BEFORE mutating `owner.cache` or
    // `owner.rows` across solo (Path A & Path C) and batched (Path 1 & Path 2)
    // execution, while real greedy turns (`temperature = 0.0`) still work.
    let write_q8_output_gguf = |q8_embd: bool, suffix: &str| -> std::path::PathBuf {
        let base_path = write_inline_mtp_test_gguf(dir.path());
        let parsed = parse_gguf(&base_path).unwrap();
        let file_bytes = std::fs::read(&base_path).unwrap();
        let metadata: Vec<(String, GgufMetaValue)> = parsed
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
        for t in &parsed.tensors {
            let start = (parsed.data_offset + t.offset) as usize;
            let size = t.data_size().unwrap() as usize;
            if t.name == "token_embd.weight" && q8_embd {
                let h = t.dims[0] as usize;
                let v = t.dims[1] as usize;
                let q8 = encode_q8_0_matrix(&det_f32(31415, v * h, 0.25));
                tensors.push((t.name.clone(), t.dims.clone(), GgufTensorType::Q8_0, q8));
            } else if t.name == "output.weight" {
                let h = t.dims[0] as usize;
                let v = t.dims[1] as usize;
                let q8 = encode_q8_0_matrix(&det_f32(27182, v * h, 0.25));
                tensors.push((t.name.clone(), t.dims.clone(), GgufTensorType::Q8_0, q8));
            } else {
                tensors.push((
                    t.name.clone(),
                    t.dims.clone(),
                    t.tensor_type,
                    file_bytes[start..start + size].to_vec(),
                ));
            }
        }
        let out_path = dir.path().join(suffix);
        let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let desc: Vec<_> = tensors
            .iter()
            .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
            .collect();
        std::fs::write(
            &out_path,
            mlx_core::utils::gguf_test_fixtures::build_minimal_gguf(&meta_refs, &desc),
        )
        .unwrap();
        out_path
    };
    let open_direct_q8_output = |path: &std::path::Path, expect_row_bank: bool| -> Inner {
        let _host = memory::scoped_fixture_host();
        let store = weights::Store::open_fixture(path, None).unwrap();
        let cfg = gguf::config(&store).unwrap();
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &cfg).unwrap();
        let mut decoder = decoder::Decoder::new(cfg.clone(), store).unwrap();
        super::tests::go_live(&mut decoder, 0);
        assert_eq!(
            decoder.weights.has_row_bank("token_embd.weight"),
            expect_row_bank,
            "unexpected token_embd.weight row-bank residency"
        );
        let out_bank = decoder
            .weights
            .resident_bank("output.weight")
            .expect("Q8_0 output.weight must be a resident bank for fused lm_head_greedy");
        assert!(out_bank.q8_symmetric_128);
        assert_eq!(out_bank.mode, "affine");
        assert_eq!(out_bank.bits, 8);
        assert_eq!(out_bank.group, 32);
        assert_eq!(
            out_bank.scales.as_ref().unwrap().dtype().unwrap(),
            DType::Float16
        );
        decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
        super::tests::inner_over(decoder, vision, true)
    };
    let assert_draft_bits_eq_bitwise = |actual: &mlx_core::models::qwen4_exp::mtp::DraftBits,
                                        expected: &mlx_core::models::qwen4_exp::mtp::DraftBits,
                                        label: &str| {
        let f32_bits = |xs: &[f32]| -> Vec<u32> { xs.iter().map(|v| v.to_bits()).collect() };
        assert_eq!(actual.rows, expected.rows, "{label}: rows mismatch");
        assert_eq!(actual.tokens, expected.tokens, "{label}: tokens mismatch");
        assert_eq!(
            actual.frontier, expected.frontier,
            "{label}: frontier mismatch"
        );
        assert_eq!(
            f32_bits(&actual.cached),
            f32_bits(&expected.cached),
            "{label}: cached KV bits mismatch"
        );
        assert_eq!(
            f32_bits(&actual.waiting),
            f32_bits(&expected.waiting),
            "{label}: waiting hidden bits mismatch"
        );
        assert_eq!(
            actual.seed.as_deref().map(f32_bits),
            expected.seed.as_deref().map(f32_bits),
            "{label}: seed bits mismatch"
        );
    };
    let make_nan_hidden = || -> MxArray {
        let h = MxArray::from_float32(&vec![f32::NAN; hc], &[1, 1, hc as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        h.eval();
        h
    };
    let greedy_d1 = greedy_ref.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let prime_nan_lane = |inner: &mut Inner, seq: u32| {
        let mut r = rand::rngs::StdRng::seed_from_u64(seq as u64);
        assert!(inner.begin_mtp(seq, 0).unwrap());
        inner
            .observe_mtp(seq, &[1, 2, 3], &make_hidden(100 + seq as u64, 3))
            .unwrap();
        inner
            .propose_mtp(seq, 4, 1, &greedy_d1, &mut r, false)
            .unwrap();
        let waiting_h = vec![
            make_hidden(200 + seq as u64, 1).pop().unwrap(),
            make_nan_hidden(),
        ];
        inner.observe_mtp(seq, &[4, 5], &waiting_h).unwrap();
        assert_eq!(inner.mtp.draft_rows(seq), Some((2, 2)));
    };

    let q8_fused_chain = write_q8_output_gguf(true, "inline_mtp_q8_fused_chain.gguf");
    let q8_fused_nochain = write_q8_output_gguf(false, "inline_mtp_q8_fused_nochain.gguf");

    // Verify real greedy (`temperature = 0.0`) still runs cleanly on the fused
    // head checkpoint and sampled (`MLX_MTP_DRAFT_TEMPERATURE=0`) matches it on
    // finite inputs.
    {
        let mut g_check = open_direct_q8_output(&q8_fused_chain, true);
        let mut s_check = open_direct_q8_output(&q8_fused_chain, true);
        let h_fin = make_hidden(700, 3);
        assert!(g_check.begin_mtp(1, 0).unwrap());
        assert!(s_check.begin_mtp(1, 0).unwrap());
        g_check.observe_mtp(1, &[1, 2, 3], &h_fin).unwrap();
        s_check.observe_mtp(1, &[1, 2, 3], &h_fin).unwrap();
        let mut r = rand::rngs::StdRng::seed_from_u64(70);
        let g_ids = g_check
            .propose_mtp(1, 4, 3, &greedy_d3, &mut r, false)
            .unwrap()
            .draft_ids;
        let s_prop = s_check
            .propose_mtp(1, 4, 3, &sampled_d3, &mut r, false)
            .unwrap();
        assert_valid_sparse_proposal(&s_prop, 3, 1, 64);
        assert_eq!(s_prop.draft_ids, g_ids);
    }

    // (1) Solo GPU-chained Path A & non-chained Path C on fused-head checkpoints.
    for (label, path, expect_row_bank) in [
        ("fused solo Path A (can_chain)", &q8_fused_chain, true),
        ("fused solo Path C (!can_chain)", &q8_fused_nochain, false),
    ] {
        let mut solo = open_direct_q8_output(path, expect_row_bank);
        prime_nan_lane(&mut solo, 1);
        let rows_before = solo.mtp.draft_rows(1);
        let bits_before = solo.mtp.draft_bits(1).unwrap();
        let mut r = rand::rngs::StdRng::seed_from_u64(1);
        let err = solo
            .propose_mtp(1, 6, 3, &sampled_d3, &mut r, false)
            .err()
            .unwrap_or_else(|| {
                panic!("{label}: MLX_MTP_DRAFT_TEMPERATURE=0 sampled turn must reject NaN logits")
            });
        assert!(
            err.reason.contains("no finite positive probability mass"),
            "{label}: unexpected error: {}",
            err.reason
        );
        assert_eq!(solo.mtp.draft_rows(1), rows_before, "{label}: rows mutated");
        assert_draft_bits_eq_bitwise(&solo.mtp.draft_bits(1).unwrap(), &bits_before, label);
    }

    // (2) Batched Path 1 (can_chain) & Path 2 (!can_chain): BOTH lanes are
    //     sampled with `MLX_MTP_DRAFT_TEMPERATURE=0` (`draft_greedy == true`).
    //     Lane 10 has NaN hidden state and must reject & roll back while
    //     healthy sampled sibling Lane 11 succeeds with K=1 point-mass sparse.
    for (label, path, expect_row_bank) in [
        ("fused batch Path 1 (can_chain)", &q8_fused_chain, true),
        ("fused batch Path 2 (!can_chain)", &q8_fused_nochain, false),
    ] {
        let mut batch = open_direct_q8_output(path, expect_row_bank);
        let mut sibling_ref = open_direct_q8_output(path, expect_row_bank);
        prime_nan_lane(&mut batch, 10);
        let h11 = make_hidden(311, 3);
        assert!(batch.begin_mtp(11, 0).unwrap());
        assert!(sibling_ref.begin_mtp(11, 0).unwrap());
        batch.observe_mtp(11, &[7, 8, 9], &h11).unwrap();
        sibling_ref.observe_mtp(11, &[7, 8, 9], &h11).unwrap();
        let mut r_ref = rand::rngs::StdRng::seed_from_u64(11);
        let ref_prop = sibling_ref
            .propose_mtp(11, 10, 3, &sampled_d3, &mut r_ref, false)
            .unwrap();

        let l10_rows_before = batch.mtp.draft_rows(10);
        let l10_bits_before = batch.mtp.draft_bits(10).unwrap();
        let mut r0 = rand::rngs::StdRng::seed_from_u64(10);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(11);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 10,
                anchor: 6,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 11,
                anchor: 10,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r1,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);
        let err10 = out[0].as_ref().err().unwrap_or_else(|| {
            panic!("{label}: NaN sampled lane with DRAFT_TEMPERATURE=0 must return Err")
        });
        assert!(
            err10.reason.contains("no finite positive probability mass"),
            "{label}: unexpected error: {}",
            err10.reason
        );
        assert_eq!(batch.mtp.draft_rows(10), l10_rows_before);
        assert_draft_bits_eq_bitwise(&batch.mtp.draft_bits(10).unwrap(), &l10_bits_before, label);

        let ok11 = out[1]
            .as_ref()
            .unwrap_or_else(|e| panic!("{label}: healthy sibling failed: {e}"));
        assert_valid_sparse_proposal(ok11, 3, 1, 64);
        assert_eq!(ok11.draft_ids, ref_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(11).unwrap(),
            sibling_ref.mtp.draft_bits(11).unwrap(),
            "{label}: healthy sibling cache mismatch"
        );
    }

    // (3) Batched Path 2 (`can_chain && any_copy_candidate`) on fused-head
    //     checkpoint: Lane 20 = greedy CopyHistory sibling, Lane 21 = NaN
    //     sampled lane (`MLX_MTP_DRAFT_TEMPERATURE=0`).
    {
        let anchor_hit = 13u32;
        let mut hit_prompt = vec![
            2, 3, 4, 5, 6, anchor_hit, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6,
        ];
        let hit_h = make_hidden(500, hit_prompt.len());
        let mut rng_probe = rand::rngs::StdRng::seed_from_u64(99);
        let mut exact_draft1 = None;
        for _ in 0..8 {
            let mut probe = open_direct_q8_output(&q8_fused_chain, true);
            assert!(probe.begin_mtp(99, 0).unwrap());
            probe.observe_mtp(99, &hit_prompt, &hit_h).unwrap();
            let pred = probe
                .propose_mtp(99, anchor_hit, 1, &greedy_d1, &mut rng_probe, false)
                .unwrap()
                .draft_ids[0] as u32;
            if hit_prompt[6] == pred {
                exact_draft1 = Some(pred);
                break;
            }
            hit_prompt[6] = pred;
        }
        let exact_draft1 = exact_draft1.expect("CopyHistory fixed point should converge");

        let mut batch = open_direct_q8_output(&q8_fused_chain, true);
        let mut greedy_ref2 = open_direct_q8_output(&q8_fused_chain, true);
        assert!(batch.begin_mtp(20, 0).unwrap());
        assert!(greedy_ref2.begin_mtp(20, 0).unwrap());
        batch.observe_mtp(20, &hit_prompt, &hit_h).unwrap();
        greedy_ref2.observe_mtp(20, &hit_prompt, &hit_h).unwrap();
        let mut r_g = rand::rngs::StdRng::seed_from_u64(20);
        let ref_g = greedy_ref2
            .propose_mtp(20, anchor_hit, 7, &greedy_d3, &mut r_g, false)
            .unwrap();
        assert_eq!(ref_g.draft_ids, vec![exact_draft1 as i32, 14, 15]);

        prime_nan_lane(&mut batch, 21);
        let l21_rows_before = batch.mtp.draft_rows(21);
        let l21_bits_before = batch.mtp.draft_bits(21).unwrap();
        let mut r0 = rand::rngs::StdRng::seed_from_u64(20);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(21);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 20,
                anchor: anchor_hit,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 21,
                anchor: 6,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r1,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);
        let ok20 = out[0]
            .as_ref()
            .expect("fused Path 2 CopyHistory greedy sibling must succeed");
        assert_eq!(ok20.draft_ids, ref_g.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(20).unwrap(),
            greedy_ref2.mtp.draft_bits(20).unwrap()
        );
        let err21 = out[1]
            .as_ref()
            .err()
            .expect("fused Path 2 NaN sampled lane with DRAFT_TEMPERATURE=0 must return Err");
        assert!(err21.reason.contains("no finite positive probability mass"));
        assert_eq!(batch.mtp.draft_rows(21), l21_rows_before);
        assert_draft_bits_eq_bitwise(
            &batch.mtp.draft_bits(21).unwrap(),
            &l21_bits_before,
            "fused batch Path 2 (can_chain + CopyHistory)",
        );
    }

    println!("INLINE_MTP_DRAFT_TEMP0_CHILD_OK");
}

/// Finding 1 regression: `Store::lookup_rows_device` dtype validation and
/// on-device bounds-checked zero-fill without host synchronization.
/// - Rejects unsupported dtypes (`Float32`, `Float16`, `BFloat16`, `Uint8`,
///   `Int8`, `Bool`, `Int64`) with `Status::InvalidArg` and does not bump
///   `lookup.lookups`.
/// - Rejects invalid 0-row banks with `Status::InvalidArg`.
/// - Clamps OOB/negative `Int32` (`-1`, `i32::MIN`, `row_count`, `i32::MAX`)
///   and OOB/narrowing-overflow `Uint32` (`row_count`, `i32::MAX + 1`, `u32::MAX`)
///   in the original dtype BEFORE any cast to `Int32`, matching `lookup_rows`
///   bit-for-bit on valid rows and returning exact zero rows for invalid IDs
///   across quantized (`Q8_0` -> `BFloat16`) and dense (`Float32`, `Float16`,
///   `BFloat16`) banks even when row 0 is non-zero.
#[test]
fn lookup_rows_device_dtype_validation_and_bounds_zero_fill() {
    let dir = TempDir::new("qwen4-lookup-device-bounds");
    let rows = 16usize;
    let width = 64usize;
    // Ensure row 0 is strictly non-zero so clamping OOB indices to row 0 MUST
    // still be masked to zero rather than leaking row 0's payload.
    let mut raw_f32 = det_f32(303, rows * width, 0.5);
    for v in &mut raw_f32[..width] {
        *v = 0.75;
    }
    let q8_bytes = encode_q8_0_matrix(&raw_f32);
    let trunk_norm = f32_bytes(&vec![1.0f32; width]);
    let gguf_bytes = qwen4_gguf(
        &[("qwen4exp.block_count", GgufMetaValue::Uint32(1))],
        &[
            (
                "output_norm.weight",
                &[width as u64],
                GgufTensorType::F32,
                &trunk_norm,
            ),
            (
                "token_embd.weight",
                &[width as u64, rows as u64],
                GgufTensorType::Q8_0,
                &q8_bytes,
            ),
        ],
    );
    let path = dir.path().join("lookup_device_bounds.gguf");
    std::fs::write(&path, &gguf_bytes).unwrap();

    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.plan_fixture_store().unwrap();
    store.plan.direct = true;
    store.prepare_fixture_hot().unwrap();
    assert!(store.has_row_bank("token_embd.weight"));

    // Install dense F32, F16, and BF16 resident banks with non-zero row 0.
    for (bank_name, dtype) in [
        ("dense_f32.weight", DType::Float32),
        ("dense_f16.weight", DType::Float16),
        ("dense_bf16.weight", DType::BFloat16),
    ] {
        let vals = MxArray::from_float32(&raw_f32, &[rows as i64, width as i64])
            .unwrap()
            .astype(dtype)
            .unwrap();
        vals.eval();
        store.install_test_bank(
            bank_name,
            vec![rows, width],
            weights::Weight {
                values: vals,
                dense_bf16: None,
                scales: None,
                biases: None,
                group: 0,
                bits: 0,
                mode: String::new(),
                q8_symmetric_128: false,
                qlinear: None,
            },
        );
    }

    // 1. Unsupported dtypes -> Err(Status::InvalidArg), lookup counter unchanged.
    let lookups_before = store.lookup.lookups();
    let bad_dtype_inputs: [(&str, MxArray); 7] = [
        ("Float32", MxArray::from_float32(&[0.0, 1.0], &[2]).unwrap()),
        (
            "Float16",
            MxArray::from_float32(&[0.0, 1.0], &[2])
                .unwrap()
                .astype(DType::Float16)
                .unwrap(),
        ),
        (
            "BFloat16",
            MxArray::from_float32(&[0.0, 1.0], &[2])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
        ("Uint8", MxArray::from_uint8(&[0u8, 1], &[2]).unwrap()),
        ("Int8", MxArray::from_int8(&[0i8, 1], &[2]).unwrap()),
        ("Bool", MxArray::from_bool(&[false, true], &[2]).unwrap()),
        (
            "Int64",
            MxArray::from_int64(&[0i64, (1i64 << 32) + 1, -1, i64::MAX, i64::MIN], &[5]).unwrap(),
        ),
    ];
    for (label, bad_ids) in &bad_dtype_inputs {
        let err = store
            .lookup_rows_device("token_embd.weight", bad_ids)
            .err()
            .unwrap_or_else(|| panic!("unsupported dtype {label} must return Err"));
        assert_eq!(
            err.status,
            napi::Status::InvalidArg,
            "unsupported dtype {label} must return Status::InvalidArg (got {err:?})"
        );
    }
    assert_eq!(
        store.lookup.lookups(),
        lookups_before,
        "rejected lookup_rows_device calls must not increment lookup.lookups"
    );

    // 2. Invalid 0-row bank -> Err(Status::InvalidArg).
    let empty_bank_vals = MxArray::zeros(&[0, width as i64], Some(DType::Float32)).unwrap();
    empty_bank_vals.eval();
    store.install_test_bank(
        "empty_rows.weight",
        vec![0, width],
        weights::Weight {
            values: empty_bank_vals,
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        },
    );
    let ok_id = MxArray::from_int32(&[0], &[1]).unwrap();
    let empty_err = store
        .lookup_rows_device("empty_rows.weight", &ok_id)
        .err()
        .expect("0-row bank must return Err");
    assert_eq!(empty_err.status, napi::Status::InvalidArg);

    // 3. Mixed valid + invalid Int32 and Uint32 IDs across quantized Q8_0 (BF16)
    //    and dense F32 / F16 / BF16 banks.
    let i32_mixed: Vec<i32> = vec![
        3,
        -1,
        0,
        i32::MIN,
        (rows - 1) as i32,
        rows as i32,
        7,
        i32::MAX,
    ];
    let i32_valid_slots: [(usize, usize); 4] = [(0, 3), (2, 0), (4, rows - 1), (6, 7)];
    let i32_invalid_slots: [usize; 4] = [1, 3, 5, 7];

    let u32_mixed: Vec<u32> = vec![
        5,
        rows as u32,
        0,
        (i32::MAX as u32) + 1,
        (rows - 1) as u32,
        u32::MAX,
        2,
    ];
    let u32_valid_slots: [(usize, usize); 4] = [(0, 5), (2, 0), (4, rows - 1), (6, 2)];
    let u32_invalid_slots: [usize; 3] = [1, 3, 5];

    let ids_i32 = MxArray::from_int32(&i32_mixed, &[i32_mixed.len() as i64]).unwrap();
    let ids_u32 = MxArray::from_uint32(&u32_mixed, &[u32_mixed.len() as i64]).unwrap();

    for (bank_name, expected_dtype) in [
        ("token_embd.weight", DType::BFloat16),
        ("dense_f32.weight", DType::Float32),
        ("dense_f16.weight", DType::Float16),
        ("dense_bf16.weight", DType::BFloat16),
    ] {
        for (tag, ids_arr, valid_slots, invalid_slots) in [
            (
                "Int32",
                &ids_i32,
                &i32_valid_slots[..],
                &i32_invalid_slots[..],
            ),
            (
                "Uint32",
                &ids_u32,
                &u32_valid_slots[..],
                &u32_invalid_slots[..],
            ),
        ] {
            let out = store
                .lookup_rows_device(bank_name, ids_arr)
                .unwrap()
                .expect("valid bank must return Some(MxArray)");
            assert_eq!(
                out.dtype().unwrap(),
                expected_dtype,
                "{bank_name} ({tag}) must preserve output dtype {expected_dtype:?}"
            );
            assert_eq!(
                out.shape().unwrap().as_ref(),
                &[ids_arr.shape_at(0).unwrap(), width as i64]
            );
            let valid_row_ids: Vec<usize> = valid_slots.iter().map(|&(_, id)| id).collect();
            let expected_valid = store.lookup_rows(bank_name, &valid_row_ids).unwrap();
            let expected_bytes = raw_bytes_of(&expected_valid);
            let elem_bytes = expected_dtype.byte_size();
            let row_bytes = width * elem_bytes;
            let got_bytes = raw_bytes_of(&out);
            let got_f32 = out.astype(DType::Float32).unwrap().to_float32().unwrap();

            for (v_idx, &(slot, row_id)) in valid_slots.iter().enumerate() {
                assert_eq!(
                    &got_bytes[slot * row_bytes..(slot + 1) * row_bytes],
                    &expected_bytes[v_idx * row_bytes..(v_idx + 1) * row_bytes],
                    "{bank_name} ({tag}) valid slot {slot} (row {row_id}) must match lookup_rows bit-for-bit"
                );
            }
            for &slot in invalid_slots {
                assert!(
                    got_bytes[slot * row_bytes..(slot + 1) * row_bytes]
                        .iter()
                        .all(|&b| b == 0),
                    "{bank_name} ({tag}) invalid slot {slot} must be exact zero bytes (not row 0)"
                );
                assert!(
                    got_f32[slot * width..(slot + 1) * width]
                        .iter()
                        .all(|&v| v == 0.0),
                    "{bank_name} ({tag}) invalid slot {slot} must be all 0.0f32"
                );
            }
        }
    }
}

/// Finding 3 regression: post-eval / pre-commit cancellation check on GPU-chained
/// solo `propose_mtp` (both Path A no-CopyHistory and Path B with CopyHistory)
/// and batched `propose_mtp_batch` (both Path 1 GPU-chained and Path 2 step-0 +
/// post-step-0 GPU-chained). Uses `take_waited_evals()` to prove GPU eval
/// actually executed before the post-eval `check_cancelled()` aborted and rolled
/// back `owner.cache` & `owner.rows`.
#[test]
fn gpu_chained_mtp_post_eval_pre_commit_cancel_rollback() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-post-eval-cancel");
    let bf16_mtp_path = write_inline_mtp_test_gguf(dir.path());
    let q8_mtp_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), None);

    let probe_inner = open_inline_mtp_inner_direct(&q8_mtp_path);
    let greedy_d1 = probe_inner.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let greedy_d3 = probe_inner.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let hc = probe_inner.decoder.config.hc_count * probe_inner.decoder.config.hidden_size;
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

    // 1. Solo GPU-chained Path A (`can_chain && !has_copy_candidate`, depth = 3):
    //    6 checks run during steps 0..2 (2 per step); check #6 trips `cancelled`
    //    so `eval_arrays_with_context("qwen4::mtp::draft")` + `to_int32()` run,
    //    then check #7 (post-eval / pre-commit) aborts and rolls back atomically.
    {
        let mut solo = open_inline_mtp_inner_direct(&q8_mtp_path);
        assert!(solo.decoder.weights.has_row_bank("token_embd.weight"));
        assert!(solo.begin_mtp(1, 0).unwrap());
        solo.observe_mtp(1, &[1, 2, 3, 4], &make_hidden(10, 4))
            .unwrap();
        let before = solo.mtp.draft_bits(1).unwrap();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        solo.decoder.cancelled = Some(std::sync::Arc::clone(&flag));
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let _ = mlx_core::array::take_waited_evals();
        let err = {
            let _guard = decoder::trip_cancel_after_checks(6);
            solo.propose_mtp(1, 5, 3, &greedy_d3, &mut rng, false)
                .err()
                .expect("solo Path A post-eval cancel must return Err")
        };
        let waited = mlx_core::array::take_waited_evals();
        solo.decoder.cancelled = None;
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        assert!(
            err.reason.contains("cancel"),
            "expected cancel error, got: {}",
            err.reason
        );
        assert!(
            waited.iter().any(|c| c == "qwen4::mtp::draft"),
            "solo Path A eval must have executed before post-eval cancel; waited={waited:?}"
        );
        assert_eq!(
            solo.mtp.draft_bits(1).unwrap(),
            before,
            "solo Path A post-eval cancel must roll back owner.cache & owner.rows atomically"
        );
    }

    // 2. Batched GPU-chained Path 1 (`can_chain && !any_copy_candidate`, W = 2, depth = 3):
    //    6 checks run during steps 0..2 (2 per step); check #6 trips `cancelled`
    //    so `eval_arrays_with_context("qwen4::mtp::draft_batch")` + `to_int32()` run,
    //    then check #7 (post-eval / pre-commit) aborts and rolls back ALL lanes.
    {
        let mut batch = open_inline_mtp_inner_direct(&q8_mtp_path);
        for (seq, prompt, seed) in [(11u32, vec![1, 2, 3], 110u64), (12, vec![4, 5, 6, 7], 120)] {
            assert!(batch.begin_mtp(seq, 0).unwrap());
            batch
                .observe_mtp(seq, &prompt, &make_hidden(seed, prompt.len()))
                .unwrap();
        }
        let b11_before = batch.mtp.draft_bits(11).unwrap();
        let b12_before = batch.mtp.draft_bits(12).unwrap();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        batch.decoder.cancelled = Some(std::sync::Arc::clone(&flag));
        let mut r0 = rand::rngs::StdRng::seed_from_u64(11);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(12);
        let _ = mlx_core::array::take_waited_evals();
        let res = {
            let _guard = decoder::trip_cancel_after_checks(6);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 11,
                    anchor: 8,
                    max_drafts: 3,
                    params: &greedy_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 12,
                    anchor: 9,
                    max_drafts: 3,
                    params: &greedy_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            batch.propose_mtp_batch(&mut reqs)
        };
        let waited = mlx_core::array::take_waited_evals();
        batch.decoder.cancelled = None;
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        for (i, r) in res.iter().enumerate() {
            let err = r
                .as_ref()
                .err()
                .unwrap_or_else(|| panic!("batch Path 1 lane {i} must return Err"));
            assert!(
                err.reason.contains("cancel"),
                "batch Path 1 lane {i} expected cancel error, got: {}",
                err.reason
            );
        }
        assert!(
            waited.iter().any(|c| c == "qwen4::mtp::draft_batch"),
            "batch Path 1 eval must have executed before post-eval cancel; waited={waited:?}"
        );
        assert_eq!(
            batch.mtp.draft_bits(11).unwrap(),
            b11_before,
            "batch Path 1 post-eval cancel must roll back lane 11"
        );
        assert_eq!(
            batch.mtp.draft_bits(12).unwrap(),
            b12_before,
            "batch Path 1 post-eval cancel must roll back lane 12"
        );
    }

    // Build verified CopyHistory hit & false-positive miss prompts on BF16 row bank.
    let anchor_hit = 13u32;
    let mut hit_prompt = vec![
        2, 3, 4, 5, 6, anchor_hit, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6,
    ];
    let hit_h = make_hidden(500, hit_prompt.len());
    let mut rng_probe = rand::rngs::StdRng::seed_from_u64(99);
    let mut exact_draft1 = None;
    for _ in 0..8 {
        let mut probe = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        assert!(probe.begin_mtp(99, 0).unwrap());
        probe.observe_mtp(99, &hit_prompt, &hit_h).unwrap();
        let pred = probe
            .propose_mtp(99, anchor_hit, 1, &greedy_d1, &mut rng_probe, false)
            .unwrap()
            .draft_ids[0] as u32;
        if hit_prompt[6] == pred {
            exact_draft1 = Some(pred);
            break;
        }
        hit_prompt[6] = pred;
    }
    let exact_draft1 = exact_draft1.expect("CopyHistory fixed point should converge");
    let mut miss_prompt = hit_prompt.clone();
    miss_prompt[6] = (exact_draft1 + 1) % 64;
    let miss_h = make_hidden(500, miss_prompt.len());

    // 3. Solo GPU-chained Path B (`can_chain && has_copy_candidate`, false-positive miss):
    //    (a) Step-0 post-eval cancel (`trip_cancel_after_checks(2)`) -> rolls back atomically.
    //    (b) Final `all_rem` post-eval cancel (`trip_cancel_after_checks(7)`) -> BOTH evals run,
    //        aborts before commit and rolls back atomically.
    for (label, checks_before_trip, expected_evals) in [
        ("solo Path B step-0 post-eval", 2usize, 1usize),
        ("solo Path B final all_rem post-eval", 7usize, 2usize),
    ] {
        let mut solo_b = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        assert!(solo_b.begin_mtp(21, 0).unwrap());
        solo_b.observe_mtp(21, &miss_prompt, &miss_h).unwrap();
        let before = solo_b.mtp.draft_bits(21).unwrap();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        solo_b.decoder.cancelled = Some(std::sync::Arc::clone(&flag));
        let mut rng = rand::rngs::StdRng::seed_from_u64(21);
        let _ = mlx_core::array::take_waited_evals();
        let err = {
            let _guard = decoder::trip_cancel_after_checks(checks_before_trip);
            solo_b
                .propose_mtp(21, anchor_hit, 7, &greedy_d3, &mut rng, false)
                .err()
                .unwrap_or_else(|| panic!("{label} must return Err"))
        };
        let waited = mlx_core::array::take_waited_evals();
        solo_b.decoder.cancelled = None;
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        assert!(
            err.reason.contains("cancel"),
            "{label} expected cancel error, got: {}",
            err.reason
        );
        let draft_eval_count = waited
            .iter()
            .filter(|c| c.as_str() == "qwen4::mtp::draft")
            .count();
        assert_eq!(
            draft_eval_count, expected_evals,
            "{label} must have run {expected_evals} eval(s) before post-eval cancel; waited={waited:?}"
        );
        assert_eq!(
            solo_b.mtp.draft_bits(21).unwrap(),
            before,
            "{label} must atomically roll back owner.cache & owner.rows"
        );
    }

    // 4. Batched GPU-chained Path 2 (`can_chain && any_copy_candidate`, W = 2):
    //    Lane 31 hits CopyHistory at step 0; Lane 32 misses CopyHistory and
    //    GPU-chains steps 1..2.
    //    (a) Step-0 post-eval cancel (`trip_cancel_after_checks(2)`):
    //        aborts before step-0 commit and rolls back BOTH lanes atomically.
    {
        let mut b2 = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        assert!(b2.begin_mtp(31, 0).unwrap());
        assert!(b2.begin_mtp(32, 0).unwrap());
        b2.observe_mtp(31, &hit_prompt, &hit_h).unwrap();
        b2.observe_mtp(32, &miss_prompt, &miss_h).unwrap();
        let b31_before = b2.mtp.draft_bits(31).unwrap();
        let b32_before = b2.mtp.draft_bits(32).unwrap();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        b2.decoder.cancelled = Some(std::sync::Arc::clone(&flag));
        let mut r0 = rand::rngs::StdRng::seed_from_u64(31);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(32);
        let _ = mlx_core::array::take_waited_evals();
        let res = {
            let _guard = decoder::trip_cancel_after_checks(2);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 31,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 32,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            b2.propose_mtp_batch(&mut reqs)
        };
        let waited = mlx_core::array::take_waited_evals();
        b2.decoder.cancelled = None;
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        for (i, r) in res.iter().enumerate() {
            let err = r
                .as_ref()
                .err()
                .unwrap_or_else(|| panic!("batch Path 2 step-0 cancel lane {i} must err"));
            assert!(err.reason.contains("cancel"));
        }
        assert!(
            waited.iter().any(|c| c == "qwen4::mtp::draft_batch"),
            "batch Path 2 step-0 eval must have executed before post-eval cancel; waited={waited:?}"
        );
        assert_eq!(b2.mtp.draft_bits(31).unwrap(), b31_before);
        assert_eq!(b2.mtp.draft_bits(32).unwrap(), b32_before);
    }

    //    (b) Post-step-0 GPU-chained `all_rem` post-eval cancel (`trip_cancel_after_checks(7)`):
    //        Checks #1..#3 pass step 0 (commits step 0, lane 31 finishes via CopyHistory),
    //        checks #4..#7 pass steps 1..2 on lane 32 and trip `cancelled`, `all_rem`
    //        evals on GPU, then check #8 (post-eval) fails ONLY lane 32 while lane 31
    //        succeeds and lane 32 preserves its exact step-0 committed cache.
    {
        let mut b2 = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        let mut b2_ref = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        assert!(b2.begin_mtp(31, 0).unwrap());
        assert!(b2.begin_mtp(32, 0).unwrap());
        assert!(b2_ref.begin_mtp(32, 0).unwrap());
        b2.observe_mtp(31, &hit_prompt, &hit_h).unwrap();
        b2.observe_mtp(32, &miss_prompt, &miss_h).unwrap();
        b2_ref.observe_mtp(32, &miss_prompt, &miss_h).unwrap();
        let mut rng_ref = rand::rngs::StdRng::seed_from_u64(32);
        b2_ref
            .propose_mtp(32, anchor_hit, 1, &greedy_d1, &mut rng_ref, false)
            .unwrap();

        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        b2.decoder.cancelled = Some(std::sync::Arc::clone(&flag));
        let mut r0 = rand::rngs::StdRng::seed_from_u64(31);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(32);
        let _ = mlx_core::array::take_waited_evals();
        let res = {
            let _guard = decoder::trip_cancel_after_checks(7);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 31,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 32,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            b2.propose_mtp_batch(&mut reqs)
        };
        let waited = mlx_core::array::take_waited_evals();
        b2.decoder.cancelled = None;
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        let batch_evals = waited
            .iter()
            .filter(|c| c.as_str() == "qwen4::mtp::draft_batch")
            .count();
        assert_eq!(
            batch_evals, 2,
            "batch Path 2 must have run step-0 AND post-step-0 chained evals; waited={waited:?}"
        );
        assert_eq!(
            res[0]
                .as_ref()
                .expect("lane 31 (CopyHistory hit at step 0) must still succeed")
                .draft_ids,
            vec![exact_draft1 as i32, 14, 15]
        );
        let err32 = res[1]
            .as_ref()
            .err()
            .expect("lane 32 (post-step-0 GPU-chained) must fail on post-eval cancel");
        assert!(
            err32.reason.contains("cancel"),
            "lane 32 expected cancel error, got: {}",
            err32.reason
        );
        assert_eq!(
            b2.mtp.draft_bits(32).unwrap(),
            b2_ref.mtp.draft_bits(32).unwrap(),
            "failed lane 32 must keep its exact step-0 committed cache without speculative leaks"
        );
    }
}

/// Codex Round 5 Finding 1 regression: reject zero-mass / non-finite sparse
/// inline MTP draft distributions (`MLX_MTP_DRAFT_TOP_K=1` +
/// `MLX_MTP_DRAFT_TOP_P=1e-8`) in a fresh child process so `OnceLock` env
/// overrides initialize cleanly.
#[test]
fn inline_mtp_rejects_zero_mass_sparse_draft_and_isolates_siblings() {
    let child_out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fix1_mtp_speed_tests::inline_mtp_zero_mass_draft_child_worker",
            "--nocapture",
        ])
        .env("MLX_MTP_ZERO_MASS_CHILD", "1")
        .env("MLX_MTP_DRAFT_TOP_K", "1")
        .env("MLX_MTP_DRAFT_TOP_P", "1e-8")
        .output()
        .expect("spawn child test for zero-mass inline MTP draft rejection");
    let child_stdout = String::from_utf8_lossy(&child_out.stdout);
    let child_stderr = String::from_utf8_lossy(&child_out.stderr);
    assert!(
        child_out.status.success(),
        "zero-mass inline MTP child test failed:\nstdout:\n{child_stdout}\nstderr:\n{child_stderr}",
    );
    assert!(
        child_stdout.contains("INLINE_MTP_ZERO_MASS_CHILD_OK"),
        "zero-mass inline MTP child worker did not execute (0-test match guard):\nstdout:\n{child_stdout}\nstderr:\n{child_stderr}",
    );
}

/// Child-process worker invoked by
/// `inline_mtp_rejects_zero_mass_sparse_draft_and_isolates_siblings` with
/// `MLX_MTP_DRAFT_TOP_K=1` and `MLX_MTP_DRAFT_TOP_P=1e-8`.
#[test]
fn inline_mtp_zero_mass_draft_child_worker() {
    use mlx_core::engine::dspark_turn::{TEST_SAMPLED_ACCEPTS, TEST_SAMPLED_ROWS};
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use rand::SeedableRng;

    if std::env::var("MLX_MTP_ZERO_MASS_CHILD").ok().as_deref() != Some("1") {
        return;
    }

    let dir = TempDir::new("qwen4-zero-mass-draft-child");
    let q8_mtp_path = write_inline_mtp_q8_embd_test_gguf(dir.path(), None);
    let bf16_mtp_path = write_inline_mtp_test_gguf(dir.path());

    let probe_inner = open_inline_mtp_inner_direct(&q8_mtp_path);
    let vocab = probe_inner.decoder.config.vocab_size;
    let hc = probe_inner.decoder.config.hc_count * probe_inner.decoder.config.hidden_size;
    let greedy_d1 = probe_inner.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let greedy_d3 = probe_inner.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let sampled_d3 = probe_inner.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.9),
        min_p: Some(0.0),
        top_k: Some(20),
        mtp_depth: Some(3),
        ..Default::default()
    });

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

    // (a) Solo `propose_mtp`: BOTH GPU-chained Path A (Q8 row bank) AND
    //     non-chained Path C (BF16 without row bank) return Err, roll back
    //     `owner.cache` & `owner.rows`, and never publish a draft.
    for (label, mut solo) in [
        (
            "solo Path A (GPU-chained)",
            open_inline_mtp_inner_direct(&q8_mtp_path),
        ),
        (
            "solo Path C (non-chained)",
            open_inline_mtp_inner(&bf16_mtp_path),
        ),
    ] {
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        assert!(solo.begin_mtp(1, 0).unwrap());
        solo.observe_mtp(1, &[1, 2, 3], &make_hidden(10, 3))
            .unwrap();
        // Prime cache with 1 greedy step, then append waiting rows so BOTH
        // `owner.cache` and `owner.rows` are non-empty before the failing draw.
        solo.propose_mtp(1, 4, 1, &greedy_d1, &mut rng, false)
            .unwrap();
        solo.observe_mtp(1, &[4, 5], &make_hidden(20, 2)).unwrap();
        let rows_before = solo.mtp.draft_rows(1);
        assert_eq!(rows_before, Some((2, 2)));
        let bits_before = solo.mtp.draft_bits(1).unwrap();

        let err = solo
            .propose_mtp(1, 6, 3, &sampled_d3, &mut rng, false)
            .err()
            .unwrap_or_else(|| panic!("{label}: zero-mass draft must return Err"));
        assert!(
            err.reason.contains("no finite positive probability mass"),
            "{label}: unexpected error reason: {}",
            err.reason
        );
        assert_eq!(
            solo.mtp.draft_rows(1),
            rows_before,
            "{label}: failed zero-mass draft must preserve owner.cache rows & waiting owner.rows"
        );
        assert_eq!(
            solo.mtp.draft_bits(1).unwrap(),
            bits_before,
            "{label}: failed zero-mass draft must roll back owner.cache bit-for-bit"
        );
    }

    // (b1) Batched `propose_mtp_batch` Path 1 (GPU-chained, no CopyHistory):
    //      Lane 10 = sampled (zero-mass), Lane 11 = healthy greedy sibling.
    //      Sampled lane rejects & rolls back while greedy sibling commits cleanly.
    {
        let mut batch = open_inline_mtp_inner_direct(&q8_mtp_path);
        let mut greedy_ref = open_inline_mtp_inner_direct(&q8_mtp_path);
        let h10 = make_hidden(100, 3);
        let h11 = make_hidden(110, 4);
        assert!(batch.begin_mtp(10, 0).unwrap());
        assert!(batch.begin_mtp(11, 0).unwrap());
        assert!(greedy_ref.begin_mtp(11, 0).unwrap());
        batch.observe_mtp(10, &[1, 2, 3], &h10).unwrap();
        batch.observe_mtp(11, &[5, 6, 7, 8], &h11).unwrap();
        greedy_ref.observe_mtp(11, &[5, 6, 7, 8], &h11).unwrap();

        let mut rng_ref = rand::rngs::StdRng::seed_from_u64(11);
        let ref_prop = greedy_ref
            .propose_mtp(11, 9, 3, &greedy_d3, &mut rng_ref, false)
            .unwrap();

        let l10_rows_before = batch.mtp.draft_rows(10);
        let l10_bits_before = batch.mtp.draft_bits(10).unwrap();
        let mut r0 = rand::rngs::StdRng::seed_from_u64(10);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(11);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 10,
                anchor: 4,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 11,
                anchor: 9,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r1,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);
        let err10 = out[0]
            .as_ref()
            .err()
            .expect("Path 1 sampled lane must reject zero-mass draft");
        assert!(
            err10.reason.contains("no finite positive probability mass"),
            "Path 1 sampled lane unexpected error: {}",
            err10.reason
        );
        assert_eq!(batch.mtp.draft_rows(10), l10_rows_before);
        assert_eq!(batch.mtp.draft_bits(10).unwrap(), l10_bits_before);

        let ok11 = out[1]
            .as_ref()
            .expect("Path 1 healthy greedy sibling must succeed");
        assert_eq!(ok11.draft_ids, ref_prop.draft_ids);
        assert!(ok11.device_draft_sparse.is_none());
        assert_eq!(
            batch.mtp.draft_bits(11).unwrap(),
            greedy_ref.mtp.draft_bits(11).unwrap(),
            "Path 1 healthy greedy sibling cache must match solo reference bit-for-bit"
        );
    }

    // (b2) Batched `propose_mtp_batch` Path 2 (`any_copy_candidate == true`,
    //      GPU-chained): Lane 21 = healthy greedy sibling with verified
    //      CopyHistory hit, Lane 22 = sampled lane hitting zero-mass at step 0.
    {
        let anchor_hit = 13u32;
        let mut hit_prompt = vec![
            2, 3, 4, 5, 6, anchor_hit, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6,
        ];
        let hit_h = make_hidden(500, hit_prompt.len());
        let mut rng_probe = rand::rngs::StdRng::seed_from_u64(99);
        let mut exact_draft1 = None;
        for _ in 0..8 {
            let mut probe = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
            assert!(probe.begin_mtp(99, 0).unwrap());
            probe.observe_mtp(99, &hit_prompt, &hit_h).unwrap();
            let pred = probe
                .propose_mtp(99, anchor_hit, 1, &greedy_d1, &mut rng_probe, false)
                .unwrap()
                .draft_ids[0] as u32;
            if hit_prompt[6] == pred {
                exact_draft1 = Some(pred);
                break;
            }
            hit_prompt[6] = pred;
        }
        let exact_draft1 = exact_draft1.expect("CopyHistory fixed point should converge");

        let mut batch = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        let mut greedy_ref = open_inline_mtp_inner_bf16_row_bank(&bf16_mtp_path);
        let h22 = make_hidden(220, 3);
        assert!(batch.begin_mtp(21, 0).unwrap());
        assert!(batch.begin_mtp(22, 0).unwrap());
        assert!(greedy_ref.begin_mtp(21, 0).unwrap());
        batch.observe_mtp(21, &hit_prompt, &hit_h).unwrap();
        batch.observe_mtp(22, &[1, 2, 3], &h22).unwrap();
        greedy_ref.observe_mtp(21, &hit_prompt, &hit_h).unwrap();

        let mut rng_ref = rand::rngs::StdRng::seed_from_u64(21);
        let ref_prop = greedy_ref
            .propose_mtp(21, anchor_hit, 7, &greedy_d3, &mut rng_ref, false)
            .unwrap();
        assert_eq!(ref_prop.draft_ids, vec![exact_draft1 as i32, 14, 15]);

        let l22_rows_before = batch.mtp.draft_rows(22);
        let l22_bits_before = batch.mtp.draft_bits(22).unwrap();
        let mut r0 = rand::rngs::StdRng::seed_from_u64(21);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(22);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 21,
                anchor: anchor_hit,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 22,
                anchor: 4,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r1,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);
        let ok21 = out[0]
            .as_ref()
            .expect("Path 2 CopyHistory greedy sibling must succeed");
        assert_eq!(ok21.draft_ids, ref_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(21).unwrap(),
            greedy_ref.mtp.draft_bits(21).unwrap()
        );

        let err22 = out[1]
            .as_ref()
            .err()
            .expect("Path 2 sampled lane must reject zero-mass draft");
        assert!(
            err22.reason.contains("no finite positive probability mass"),
            "Path 2 sampled lane unexpected error: {}",
            err22.reason
        );
        assert_eq!(batch.mtp.draft_rows(22), l22_rows_before);
        assert_eq!(batch.mtp.draft_bits(22).unwrap(), l22_bits_before);
    }

    // (b3) Batched `propose_mtp_batch` Path 2 (`!can_chain`, non-resident
    //      BF16 `token_embd`): Lane 31 = sampled (zero-mass), Lane 32 = healthy
    //      greedy sibling (depth 3).
    {
        let mut batch = open_inline_mtp_inner(&bf16_mtp_path);
        let mut greedy_ref = open_inline_mtp_inner(&bf16_mtp_path);
        assert!(!batch.decoder.weights.has_row_bank("token_embd.weight"));
        let h31 = make_hidden(310, 3);
        let h32 = make_hidden(320, 3);
        assert!(batch.begin_mtp(31, 0).unwrap());
        assert!(batch.begin_mtp(32, 0).unwrap());
        assert!(greedy_ref.begin_mtp(32, 0).unwrap());
        batch.observe_mtp(31, &[1, 2, 3], &h31).unwrap();
        batch.observe_mtp(32, &[4, 5, 6], &h32).unwrap();
        greedy_ref.observe_mtp(32, &[4, 5, 6], &h32).unwrap();

        let mut rng_ref = rand::rngs::StdRng::seed_from_u64(32);
        let ref_prop = greedy_ref
            .propose_mtp(32, 7, 3, &greedy_d3, &mut rng_ref, false)
            .unwrap();

        let l31_rows_before = batch.mtp.draft_rows(31);
        let l31_bits_before = batch.mtp.draft_bits(31).unwrap();
        let mut r0 = rand::rngs::StdRng::seed_from_u64(31);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(32);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 31,
                anchor: 4,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 32,
                anchor: 7,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r1,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);
        let err31 = out[0]
            .as_ref()
            .err()
            .expect("Path 2 (!can_chain) sampled lane must reject zero-mass draft");
        assert!(err31.reason.contains("no finite positive probability mass"));
        assert_eq!(batch.mtp.draft_rows(31), l31_rows_before);
        assert_eq!(batch.mtp.draft_bits(31).unwrap(), l31_bits_before);

        let ok32 = out[1]
            .as_ref()
            .expect("Path 2 (!can_chain) healthy greedy sibling must succeed");
        assert_eq!(ok32.draft_ids, ref_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(32).unwrap(),
            greedy_ref.mtp.draft_bits(32).unwrap()
        );
    }

    // (c) End-to-end through `HybridSchedulerState`: a scheduled sampled turn
    //     hitting zero-mass fails cleanly without accepting any bogus token
    //     from a zero-mass draft, while a concurrent greedy sibling completes.
    {
        let mut inner = open_inline_mtp_inner_direct(&q8_mtp_path);
        std::sync::Arc::make_mut(&mut inner.decoder.config).eos_token_id = vocab as u32;
        inner.defaults.eos_token_ids.clear();
        inner.tokenizer = plain_word_tokenizer(vocab);
        let mut state = HybridSchedulerState::new(inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let sampled_cfg = ChatConfig {
            max_new_tokens: Some(6),
            temperature: Some(0.7),
            top_p: Some(0.9),
            min_p: Some(0.0),
            top_k: Some(20),
            enable_mtp: Some(true),
            mtp_depth: Some(3),
            mtp_adaptive_depth: Some(false),
            ..Default::default()
        };
        let greedy_cfg = ChatConfig {
            max_new_tokens: Some(6),
            temperature: Some(0.0),
            enable_mtp: Some(true),
            mtp_depth: Some(3),
            mtp_adaptive_depth: Some(false),
            ..Default::default()
        };
        let (cmd_s, r_s) = start_turn_with("zero-mass-sampled", &[1, 2, 3, 4], sampled_cfg);
        let (cmd_g, r_g) = start_turn_with("healthy-greedy", &[5, 6, 7, 8], greedy_cfg);
        tx.send(cmd_s).unwrap();
        tx.send(cmd_g).unwrap();

        TEST_SAMPLED_ROWS.with(|c| c.set(0));
        TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
        let outs = drive_turns(&mut state, &mut rx, &mut [r_s, r_g]);

        let sampled_err = outs[0].as_ref().expect_err(
            "scheduled sampled turn must reject zero-mass draft instead of accepting bogus tokens",
        );
        assert!(
            sampled_err
                .reason
                .contains("no finite positive probability mass"),
            "unexpected scheduled sampled error: {}",
            sampled_err.reason
        );
        assert_eq!(
            TEST_SAMPLED_ROWS.with(|c| c.get()),
            0,
            "zero-mass draft must never reach SampledRows verification"
        );
        assert_eq!(
            TEST_SAMPLED_ACCEPTS.with(|c| c.get()),
            (0, 0),
            "zero-mass draft must never reach DenseSampledLane verification"
        );

        let greedy_ok = outs[1]
            .as_ref()
            .expect("concurrent healthy greedy sibling turn must still succeed");
        assert_eq!(greedy_ok.finish_reason, "length");
        assert_eq!(greedy_ok.num_tokens, 6);
    }

    println!("INLINE_MTP_ZERO_MASS_CHILD_OK");
}

/// Codex Round 6 Fix 1 regression: Batched Path 2 (`any_copy_candidate || !can_chain`)
/// must keep sampled lanes' step-0 `owner.cache` / `owner.rows` / `aligned` / `segments`
/// staged until ALL draft steps `0..depth` validate cleanly.
///
/// Forces a **valid step 0** and an **invalid step 1** (`-1` sentinel from
/// non-finite logits after embedding the valid step-0 token whose embedding row
/// is poisoned with BF16 NaN), plus step-1 cancellation, in BOTH Batched Path 2
/// variants (`can_chain` with a greedy CopyHistory sibling AND `!can_chain`),
/// verifying that:
/// - the failed sampled lane restores pre-call `draft_bits` (cache) and waiting
///   `rows` identically;
/// - healthy siblings (both greedy CopyHistory and healthy sampled lanes
///   continuing through steps `1..depth`) commit and match solo references
///   bit-for-bit.
#[test]
fn propose_mtp_batch_path2_defers_sampled_step0_commit_until_all_steps_validate() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-path2-defer-sampled-step0");
    let clean_path = write_inline_mtp_test_gguf(dir.path());
    let probe_clean = open_inline_mtp_inner(&clean_path);
    let vocab = probe_clean.decoder.config.vocab_size;
    let hc = probe_clean.decoder.config.hc_count * probe_clean.decoder.config.hidden_size;

    let greedy_d1 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let greedy_d3 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let sampled_d3 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.95),
        min_p: Some(0.0),
        top_k: Some(16),
        mtp_depth: Some(3),
        ..Default::default()
    });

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

    // Priming + waiting-row setup for the failing sampled lane so BOTH
    // `owner.cache` (2 rows) and `owner.rows` (2 waiting rows) are non-empty.
    let fail_prime_tokens = vec![20u32, 21, 22];
    let fail_prime_h = make_hidden(1000, fail_prime_tokens.len());
    let fail_prime_anchor = 23u32;
    let fail_wait_tokens = vec![24u32, 25];
    let fail_wait_h = make_hidden(1020, fail_wait_tokens.len());
    let fail_anchor = 26u32;
    let fail_used: std::collections::HashSet<u32> = fail_prime_tokens
        .iter()
        .chain(fail_wait_tokens.iter())
        .copied()
        .chain([fail_prime_anchor, fail_anchor])
        .collect();

    let setup_fail_sampled = |inner: &mut Inner, seq: u32| {
        let mut r_prime = rand::rngs::StdRng::seed_from_u64(1);
        assert!(inner.begin_mtp(seq, 0).unwrap());
        inner
            .observe_mtp(seq, &fail_prime_tokens, &fail_prime_h)
            .unwrap();
        inner
            .propose_mtp(seq, fail_prime_anchor, 1, &greedy_d1, &mut r_prime, false)
            .unwrap();
        inner
            .observe_mtp(seq, &fail_wait_tokens, &fail_wait_h)
            .unwrap();
        assert_eq!(inner.mtp.draft_rows(seq), Some((2, 2)));
    };

    // Find a deterministic RNG seed whose step-0 sampled token `poison_tok` is
    // disjoint from every token used during priming and step 0 of this lane.
    let (fail_seed, poison_tok) = (100u64..300)
        .find_map(|seed| {
            let mut probe = open_inline_mtp_inner(&clean_path);
            setup_fail_sampled(&mut probe, 1);
            let mut r = rand::rngs::StdRng::seed_from_u64(seed);
            let d0 = probe
                .propose_mtp(1, fail_anchor, 1, &sampled_d3, &mut r, false)
                .unwrap()
                .draft_ids[0] as u32;
            (!fail_used.contains(&d0)).then_some((seed, d0))
        })
        .expect("must find a step-0 sampled token disjoint from priming/waiting/anchor tokens");

    // Pick tokens strictly avoiding `poison_tok` for healthy siblings.
    let safe_tokens: Vec<u32> = (0..vocab as u32).filter(|&t| t != poison_tok).collect();

    // 1. Greedy CopyHistory sibling (disjoint from `poison_tok`).
    let mut copy_hit_setup = None;
    for anchor_idx in 5..12 {
        let anchor_hit = safe_tokens[anchor_idx];
        let mut hit_prompt = vec![
            safe_tokens[0],
            safe_tokens[1],
            safe_tokens[2],
            safe_tokens[3],
            safe_tokens[4],
            anchor_hit,
            safe_tokens[0],
            safe_tokens[12],
            safe_tokens[13],
            safe_tokens[14],
            safe_tokens[15],
            safe_tokens[16],
            safe_tokens[0],
            safe_tokens[1],
            safe_tokens[2],
            safe_tokens[3],
            safe_tokens[4],
        ];
        let hit_h = make_hidden(500 + anchor_idx as u64 * 30, hit_prompt.len());
        let mut r_probe = rand::rngs::StdRng::seed_from_u64(99);
        let mut converged = None;
        for _ in 0..8 {
            let mut probe = open_inline_mtp_inner_bf16_row_bank(&clean_path);
            assert!(probe.begin_mtp(99, 0).unwrap());
            probe.observe_mtp(99, &hit_prompt, &hit_h).unwrap();
            let pred = probe
                .propose_mtp(99, anchor_hit, 1, &greedy_d1, &mut r_probe, false)
                .unwrap()
                .draft_ids[0] as u32;
            if hit_prompt[6] == pred {
                converged = Some(pred);
                break;
            }
            hit_prompt[6] = pred;
        }
        if let Some(exact_draft1) = converged
            && exact_draft1 != poison_tok
        {
            copy_hit_setup = Some((
                hit_prompt,
                hit_h,
                anchor_hit,
                vec![
                    exact_draft1 as i32,
                    safe_tokens[12] as i32,
                    safe_tokens[13] as i32,
                ],
            ));
            break;
        }
    }
    let (hit_prompt, hit_h, anchor_hit, expected_copy_ids) =
        copy_hit_setup.expect("CopyHistory sibling avoiding poison_tok must converge");

    // 2. Healthy sampled sibling (depth 3, non-empty cache + waiting rows,
    //    never drawing `poison_tok` on steps 0..2).
    let healthy_s_prime = vec![safe_tokens[20], safe_tokens[21], safe_tokens[22]];
    let healthy_s_prime_h = make_hidden(2000, healthy_s_prime.len());
    let healthy_s_prime_anchor = safe_tokens[23];
    let healthy_s_wait = vec![safe_tokens[24], safe_tokens[25]];
    let healthy_s_wait_h = make_hidden(2020, healthy_s_wait.len());
    let healthy_s_anchor = safe_tokens[26];
    let setup_healthy_sampled = |inner: &mut Inner, seq: u32| {
        let mut r_prime = rand::rngs::StdRng::seed_from_u64(2);
        assert!(inner.begin_mtp(seq, 0).unwrap());
        inner
            .observe_mtp(seq, &healthy_s_prime, &healthy_s_prime_h)
            .unwrap();
        inner
            .propose_mtp(
                seq,
                healthy_s_prime_anchor,
                1,
                &greedy_d1,
                &mut r_prime,
                false,
            )
            .unwrap();
        inner
            .observe_mtp(seq, &healthy_s_wait, &healthy_s_wait_h)
            .unwrap();
        assert_eq!(inner.mtp.draft_rows(seq), Some((2, 2)));
    };
    let healthy_s_seed = (500u64..800)
        .find(|&seed| {
            let mut probe = open_inline_mtp_inner(&clean_path);
            setup_healthy_sampled(&mut probe, 2);
            let mut r = rand::rngs::StdRng::seed_from_u64(seed);
            let ids = probe
                .propose_mtp(2, healthy_s_anchor, 3, &sampled_d3, &mut r, false)
                .unwrap()
                .draft_ids;
            ids.iter().all(|&id| id as u32 != poison_tok)
        })
        .expect("must find a healthy sampled sibling seed avoiding poison_tok");

    // 3. Healthy greedy sibling (depth 3, never drawing `poison_tok` on steps 0..2).
    let (healthy_g_prompt, healthy_g_h, healthy_g_anchor) = (30usize..45)
        .find_map(|base| {
            let prompt = vec![
                safe_tokens[base],
                safe_tokens[base + 1],
                safe_tokens[base + 2],
            ];
            let h = make_hidden(3000 + base as u64 * 10, prompt.len());
            let anchor = safe_tokens[base + 3];
            let mut probe = open_inline_mtp_inner(&clean_path);
            assert!(probe.begin_mtp(3, 0).unwrap());
            probe.observe_mtp(3, &prompt, &h).unwrap();
            let mut r = rand::rngs::StdRng::seed_from_u64(3);
            let ids = probe
                .propose_mtp(3, anchor, 3, &greedy_d3, &mut r, false)
                .unwrap()
                .draft_ids;
            ids.iter()
                .all(|&id| id as u32 != poison_tok)
                .then_some((prompt, h, anchor))
        })
        .expect("must find a healthy greedy sibling avoiding poison_tok");

    // Write a GGUF copy where ONLY row `poison_tok` of `token_embd.weight` is
    // BF16 NaN (`0x7FC0`) so step 0 succeeds with `poison_tok` and step 1 hits
    // non-finite logits -> `-1` sentinel.
    let poisoned_path = {
        let parsed = parse_gguf(&clean_path).unwrap();
        let file_bytes = std::fs::read(&clean_path).unwrap();
        let metadata: Vec<(String, GgufMetaValue)> = parsed
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
        for t in &parsed.tensors {
            let start = (parsed.data_offset + t.offset) as usize;
            let size = t.data_size().unwrap() as usize;
            let mut bytes = file_bytes[start..start + size].to_vec();
            if t.name == "token_embd.weight" {
                let h = t.dims[0] as usize;
                let row_bytes = h * 2; // BF16
                let row_start = (poison_tok as usize) * row_bytes;
                for chunk in bytes[row_start..row_start + row_bytes]
                    .as_chunks_mut::<2>()
                    .0
                {
                    *chunk = 0x7FC0u16.to_le_bytes();
                }
            }
            tensors.push((t.name.clone(), t.dims.clone(), t.tensor_type, bytes));
        }
        let out_path = dir.path().join("inline_mtp_poisoned_step1.gguf");
        let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let desc: Vec<_> = tensors
            .iter()
            .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
            .collect();
        std::fs::write(
            &out_path,
            mlx_core::utils::gguf_test_fixtures::build_minimal_gguf(&meta_refs, &desc),
        )
        .unwrap();
        out_path
    };

    // Sanity proof: on the poisoned checkpoint, step 0 ALONE (`max_drafts = 1`)
    // succeeds with `[poison_tok]` on BOTH `can_chain` and `!can_chain`.
    for (label, mut probe) in [
        (
            "poisoned step-0 sanity (can_chain)",
            open_inline_mtp_inner_bf16_row_bank(&poisoned_path),
        ),
        (
            "poisoned step-0 sanity (!can_chain)",
            open_inline_mtp_inner(&poisoned_path),
        ),
    ] {
        setup_fail_sampled(&mut probe, 99);
        let mut r = rand::rngs::StdRng::seed_from_u64(fail_seed);
        let prop = probe
            .propose_mtp(99, fail_anchor, 1, &sampled_d3, &mut r, false)
            .unwrap_or_else(|e| panic!("{label}: step 0 must succeed: {e}"));
        assert_eq!(prop.draft_ids, vec![poison_tok as i32], "{label}");
    }

    // Variant A: Batched Path 2 (`can_chain && any_copy_candidate`), 3-lane wave:
    // - Lane 1: greedy CopyHistory sibling (commits & finishes at step 0)
    // - Lane 2: failing sampled lane (step 0 valid `poison_tok`, step 1 `-1`)
    // - Lane 3: healthy sampled sibling (continues in `rem_participants` steps 1..2)
    {
        let mut batch = open_inline_mtp_inner_bf16_row_bank(&poisoned_path);
        let mut ref_g = open_inline_mtp_inner_bf16_row_bank(&poisoned_path);
        let mut ref_s = open_inline_mtp_inner_bf16_row_bank(&poisoned_path);

        assert!(batch.begin_mtp(1, 0).unwrap());
        assert!(ref_g.begin_mtp(1, 0).unwrap());
        batch.observe_mtp(1, &hit_prompt, &hit_h).unwrap();
        ref_g.observe_mtp(1, &hit_prompt, &hit_h).unwrap();
        let mut r_g = rand::rngs::StdRng::seed_from_u64(1);
        let ref_g_prop = ref_g
            .propose_mtp(1, anchor_hit, 7, &greedy_d3, &mut r_g, false)
            .unwrap();
        assert_eq!(ref_g_prop.draft_ids, expected_copy_ids);

        setup_fail_sampled(&mut batch, 2);
        let l2_rows_before = batch.mtp.draft_rows(2);
        let l2_bits_before = batch.mtp.draft_bits(2).unwrap();

        setup_healthy_sampled(&mut batch, 3);
        setup_healthy_sampled(&mut ref_s, 3);
        let mut r_s_ref = rand::rngs::StdRng::seed_from_u64(healthy_s_seed);
        let ref_s_prop = ref_s
            .propose_mtp(3, healthy_s_anchor, 3, &sampled_d3, &mut r_s_ref, false)
            .unwrap();

        let mut r0 = rand::rngs::StdRng::seed_from_u64(1);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(fail_seed);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(healthy_s_seed);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: anchor_hit,
                max_drafts: 7,
                params: &greedy_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: fail_anchor,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 3,
                anchor: healthy_s_anchor,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r2,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);

        let ok1 = out[0]
            .as_ref()
            .expect("Path 2 (can_chain) CopyHistory greedy sibling must succeed");
        assert_eq!(ok1.draft_ids, ref_g_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(1).unwrap(),
            ref_g.mtp.draft_bits(1).unwrap()
        );

        let err2 = out[1]
            .as_ref()
            .err()
            .expect("Path 2 (can_chain) sampled lane failing at step 1 must return Err");
        assert!(
            err2.reason.contains("no finite positive probability mass"),
            "Path 2 (can_chain) unexpected error: {}",
            err2.reason
        );
        assert_eq!(
            batch.mtp.draft_rows(2),
            l2_rows_before,
            "Path 2 (can_chain) step-1 sampled failure must preserve pre-call cache & waiting rows"
        );
        assert_eq!(
            batch.mtp.draft_bits(2).unwrap(),
            l2_bits_before,
            "Path 2 (can_chain) step-1 sampled failure must restore pre-call draft_bits identically"
        );

        let ok3 = out[2]
            .as_ref()
            .expect("Path 2 (can_chain) healthy sampled sibling must succeed");
        assert_valid_sparse_proposal(ok3, 3, 16, vocab);
        assert_eq!(ok3.draft_ids, ref_s_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(3).unwrap(),
            ref_s.mtp.draft_bits(3).unwrap(),
            "Path 2 (can_chain) healthy sampled sibling must commit staged step-0 cache bit-for-bit"
        );
    }

    // Variant B: Batched Path 2 (`!can_chain`, non-resident BF16 `token_embd`),
    // 3-lane wave:
    // - Lane 11: failing sampled lane (step 0 valid `poison_tok`, step 1 `-1`)
    // - Lane 12: healthy sampled sibling (depth 3)
    // - Lane 13: healthy greedy sibling (depth 3)
    {
        let mut batch = open_inline_mtp_inner(&poisoned_path);
        let mut ref_s = open_inline_mtp_inner(&poisoned_path);
        let mut ref_g = open_inline_mtp_inner(&poisoned_path);
        assert!(!batch.decoder.weights.has_row_bank("token_embd.weight"));

        setup_fail_sampled(&mut batch, 11);
        let l11_rows_before = batch.mtp.draft_rows(11);
        let l11_bits_before = batch.mtp.draft_bits(11).unwrap();

        setup_healthy_sampled(&mut batch, 12);
        setup_healthy_sampled(&mut ref_s, 12);
        let mut r_s_ref = rand::rngs::StdRng::seed_from_u64(healthy_s_seed);
        let ref_s_prop = ref_s
            .propose_mtp(12, healthy_s_anchor, 3, &sampled_d3, &mut r_s_ref, false)
            .unwrap();

        assert!(batch.begin_mtp(13, 0).unwrap());
        assert!(ref_g.begin_mtp(13, 0).unwrap());
        batch
            .observe_mtp(13, &healthy_g_prompt, &healthy_g_h)
            .unwrap();
        ref_g
            .observe_mtp(13, &healthy_g_prompt, &healthy_g_h)
            .unwrap();
        let mut r_g_ref = rand::rngs::StdRng::seed_from_u64(13);
        let ref_g_prop = ref_g
            .propose_mtp(13, healthy_g_anchor, 3, &greedy_d3, &mut r_g_ref, false)
            .unwrap();

        let mut r0 = rand::rngs::StdRng::seed_from_u64(fail_seed);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(healthy_s_seed);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(13);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 11,
                anchor: fail_anchor,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 12,
                anchor: healthy_s_anchor,
                max_drafts: 3,
                params: &sampled_d3,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 13,
                anchor: healthy_g_anchor,
                max_drafts: 3,
                params: &greedy_d3,
                rng: &mut r2,
                confidence: false,
            },
        ];
        let out = batch.propose_mtp_batch(&mut reqs);

        let err11 = out[0]
            .as_ref()
            .err()
            .expect("Path 2 (!can_chain) sampled lane failing at step 1 must return Err");
        assert!(
            err11.reason.contains("no finite positive probability mass"),
            "Path 2 (!can_chain) unexpected error: {}",
            err11.reason
        );
        assert_eq!(
            batch.mtp.draft_rows(11),
            l11_rows_before,
            "Path 2 (!can_chain) step-1 sampled failure must preserve pre-call cache & waiting rows"
        );
        assert_eq!(
            batch.mtp.draft_bits(11).unwrap(),
            l11_bits_before,
            "Path 2 (!can_chain) step-1 sampled failure must restore pre-call draft_bits identically"
        );

        let ok12 = out[1]
            .as_ref()
            .expect("Path 2 (!can_chain) healthy sampled sibling must succeed");
        assert_valid_sparse_proposal(ok12, 3, 16, vocab);
        assert_eq!(ok12.draft_ids, ref_s_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(12).unwrap(),
            ref_s.mtp.draft_bits(12).unwrap(),
            "Path 2 (!can_chain) healthy sampled sibling must commit staged step-0 cache bit-for-bit"
        );

        let ok13 = out[2]
            .as_ref()
            .expect("Path 2 (!can_chain) healthy greedy sibling must succeed");
        assert_eq!(ok13.draft_ids, ref_g_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(13).unwrap(),
            ref_g.mtp.draft_bits(13).unwrap()
        );
    }

    // Variant C: Step-1 cancellation on a sampled lane in Batched Path 2
    // (both `can_chain` with CopyHistory sibling AND `!can_chain` with depth-1
    // greedy sibling): greedy sibling finishes at step 0 and succeeds, while the
    // cancelled sampled lane rolls back to pre-call `draft_rows` + `draft_bits`
    // (unlike greedy lanes whose step-0 commit survives step-1 cancel).
    {
        // (c1) `can_chain && any_copy_candidate`
        let mut c_chain = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        assert!(c_chain.begin_mtp(21, 0).unwrap());
        c_chain.observe_mtp(21, &hit_prompt, &hit_h).unwrap();
        setup_healthy_sampled(&mut c_chain, 22);
        let l22_rows_before = c_chain.mtp.draft_rows(22);
        let l22_bits_before = c_chain.mtp.draft_bits(22).unwrap();
        c_chain.decoder.cancelled = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )));
        let res = {
            let _guard = decoder::trip_cancel_after_checks(3);
            let mut r0 = rand::rngs::StdRng::seed_from_u64(21);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(healthy_s_seed);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 21,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 22,
                    anchor: healthy_s_anchor,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            c_chain.propose_mtp_batch(&mut reqs)
        };
        c_chain.decoder.cancelled = None;
        assert_eq!(
            res[0]
                .as_ref()
                .expect("step-1 cancel must not fail CopyHistory sibling finished at step 0")
                .draft_ids,
            expected_copy_ids
        );
        let err22 = res[1]
            .as_ref()
            .err()
            .expect("step-1 cancel must fail sampled lane continuing past step 0");
        assert!(err22.reason.contains("cancel"));
        assert_eq!(c_chain.mtp.draft_rows(22), l22_rows_before);
        assert_eq!(c_chain.mtp.draft_bits(22).unwrap(), l22_bits_before);

        // (c2) `!can_chain`
        let mut c_nochain = open_inline_mtp_inner(&clean_path);
        assert!(c_nochain.begin_mtp(31, 0).unwrap());
        c_nochain
            .observe_mtp(31, &healthy_g_prompt, &healthy_g_h)
            .unwrap();
        setup_healthy_sampled(&mut c_nochain, 32);
        let l32_rows_before = c_nochain.mtp.draft_rows(32);
        let l32_bits_before = c_nochain.mtp.draft_bits(32).unwrap();
        c_nochain.decoder.cancelled = Some(std::sync::Arc::new(
            std::sync::atomic::AtomicBool::new(false),
        ));
        let res = {
            let _guard = decoder::trip_cancel_after_checks(3);
            let mut r0 = rand::rngs::StdRng::seed_from_u64(31);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(healthy_s_seed);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 31,
                    anchor: healthy_g_anchor,
                    max_drafts: 1,
                    params: &greedy_d1,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 32,
                    anchor: healthy_s_anchor,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            c_nochain.propose_mtp_batch(&mut reqs)
        };
        c_nochain.decoder.cancelled = None;
        assert!(
            res[0].is_ok(),
            "depth-1 greedy sibling finished at step 0 must succeed on step-1 cancel"
        );
        let err32 = res[1]
            .as_ref()
            .err()
            .expect("step-1 cancel in !can_chain must fail sampled lane continuing past step 0");
        assert!(err32.reason.contains("cancel"));
        assert_eq!(c_nochain.mtp.draft_rows(32), l32_rows_before);
        assert_eq!(c_nochain.mtp.draft_bits(32).unwrap(), l32_bits_before);
    }
}

/// Codex Round 7 Finding 1 regression: GPU-chained `propose_mtp_batch` (both
/// Path 2 `can_chain && any_copy_candidate` and Path 1 `can_chain &&
/// !any_copy_candidate`) must isolate per-step build errors (`step >= 1`) to
/// ONLY the lanes in `active_indices` / `step_active`.
///
/// Verifies:
/// 1. Path 2 (`can_chain` + CopyHistory sibling + sampled lanes of depths 2 and 3):
///    injecting a step-2 build failure fails ONLY the depth-3 lane (rolling back
///    its `owner.cache` and `owner.rows`), while the CopyHistory sibling AND the
///    depth-2 sampled lane (whose step-1 graph already completed) evaluate,
///    validate, commit, and match solo references bit-for-bit.
/// 2. Path 2 all-continuation-lanes-fail edge case (`step == 1` fails for all
///    `rem_participants`): `eval_participants` is empty (never calls
///    `concat_axis0(&[])`), CopyHistory sibling succeeds, failed lanes roll back.
/// 3. Path 1 (`can_chain && !any_copy_candidate`, sampled lanes of depths 1, 2, 3):
///    injecting a step-2 build failure fails ONLY the depth-3 lane while the
///    depth-1 and depth-2 lanes commit and match solo references bit-for-bit.
/// 4. Path 1 all-lanes-fail edge case (`step == 1` fails for all lanes):
///    `eval_lanes` is empty (never calls `concat_axis0(&[])`) and every lane
///    rolls back cleanly.
#[test]
fn propose_mtp_batch_heterogeneous_depth_isolates_deeper_step_failure() {
    use rand::SeedableRng;

    let dir = TempDir::new("qwen4-hetero-depth-step-isolation");
    let clean_path = write_inline_mtp_test_gguf(dir.path());
    let probe_clean = open_inline_mtp_inner_bf16_row_bank(&clean_path);
    let vocab = probe_clean.decoder.config.vocab_size;
    let hc = probe_clean.decoder.config.hc_count * probe_clean.decoder.config.hidden_size;

    let greedy_d1 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let greedy_d3 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.0),
        mtp_depth: Some(3),
        ..Default::default()
    });
    let sampled_d1 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.95),
        min_p: Some(0.0),
        top_k: Some(16),
        mtp_depth: Some(1),
        ..Default::default()
    });
    let sampled_d2 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.95),
        min_p: Some(0.0),
        top_k: Some(16),
        mtp_depth: Some(2),
        ..Default::default()
    });
    let sampled_d3 = probe_clean.resolve_params(&ChatConfig {
        temperature: Some(0.7),
        top_p: Some(0.95),
        min_p: Some(0.0),
        top_k: Some(16),
        mtp_depth: Some(3),
        ..Default::default()
    });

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

    // Build verified CopyHistory sibling.
    let anchor_hit = 13u32;
    let mut hit_prompt = vec![
        2, 3, 4, 5, 6, anchor_hit, 0, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6,
    ];
    let hit_h = make_hidden(500, hit_prompt.len());
    let mut rng_probe = rand::rngs::StdRng::seed_from_u64(99);
    let mut exact_draft1 = None;
    for _ in 0..8 {
        let mut probe = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        assert!(probe.begin_mtp(99, 0).unwrap());
        probe.observe_mtp(99, &hit_prompt, &hit_h).unwrap();
        let pred = probe
            .propose_mtp(99, anchor_hit, 1, &greedy_d1, &mut rng_probe, false)
            .unwrap()
            .draft_ids[0] as u32;
        if hit_prompt[6] == pred {
            exact_draft1 = Some(pred);
            break;
        }
        hit_prompt[6] = pred;
    }
    let exact_draft1 = exact_draft1.expect("CopyHistory fixed point should converge");

    let prime_sampled_lane = |inner: &mut Inner, seq: u32, seed_base: u64, tok_base: u32| {
        let mut r = rand::rngs::StdRng::seed_from_u64(seed_base);
        assert!(inner.begin_mtp(seq, 0).unwrap());
        inner
            .observe_mtp(
                seq,
                &[tok_base, tok_base + 1, tok_base + 2],
                &make_hidden(seed_base * 10, 3),
            )
            .unwrap();
        inner
            .propose_mtp(seq, tok_base + 3, 1, &greedy_d1, &mut r, false)
            .unwrap();
        inner
            .observe_mtp(
                seq,
                &[tok_base + 4, tok_base + 5],
                &make_hidden(seed_base * 10 + 50, 2),
            )
            .unwrap();
        assert_eq!(inner.mtp.draft_rows(seq), Some((2, 2)));
    };

    // Part A: Batched Path 2 (`can_chain && any_copy_candidate`),
    // [CopyHistory greedy, sampled depth 2, sampled depth 3], inject step-2 error.
    {
        let mut batch = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        let mut ref_g = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        let mut ref_d2 = open_inline_mtp_inner_bf16_row_bank(&clean_path);

        assert!(batch.begin_mtp(1, 0).unwrap());
        assert!(ref_g.begin_mtp(1, 0).unwrap());
        batch.observe_mtp(1, &hit_prompt, &hit_h).unwrap();
        ref_g.observe_mtp(1, &hit_prompt, &hit_h).unwrap();
        let mut r_g = rand::rngs::StdRng::seed_from_u64(1);
        let ref_g_prop = ref_g
            .propose_mtp(1, anchor_hit, 7, &greedy_d3, &mut r_g, false)
            .unwrap();
        assert_eq!(ref_g_prop.draft_ids, vec![exact_draft1 as i32, 14, 15]);

        prime_sampled_lane(&mut batch, 2, 20, 20);
        prime_sampled_lane(&mut ref_d2, 2, 20, 20);
        let mut r_d2_ref = rand::rngs::StdRng::seed_from_u64(202);
        let ref_d2_prop = ref_d2
            .propose_mtp(2, 26, 2, &sampled_d2, &mut r_d2_ref, false)
            .unwrap();

        prime_sampled_lane(&mut batch, 3, 30, 30);
        let l3_rows_before = batch.mtp.draft_rows(3);
        let l3_bits_before = batch.mtp.draft_bits(3).unwrap();

        let out = {
            let _guard = mlx_core::models::qwen4_exp::mtp::fail_batch_chain_step(2);
            let mut r0 = rand::rngs::StdRng::seed_from_u64(1);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(202);
            let mut r2 = rand::rngs::StdRng::seed_from_u64(303);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 1,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 2,
                    anchor: 26,
                    max_drafts: 2,
                    params: &sampled_d2,
                    rng: &mut r1,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 3,
                    anchor: 36,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r2,
                    confidence: false,
                },
            ];
            batch.propose_mtp_batch(&mut reqs)
        };

        let ok1 = out[0]
            .as_ref()
            .expect("Path 2 CopyHistory sibling must succeed on step-2 error");
        assert_eq!(ok1.draft_ids, ref_g_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(1).unwrap(),
            ref_g.mtp.draft_bits(1).unwrap()
        );

        let ok2 = out[1].as_ref().expect(
            "Path 2 depth-2 sampled lane (complete after step 1) must survive step-2 failure",
        );
        assert_valid_sparse_proposal(ok2, 2, 16, vocab);
        assert_eq!(ok2.draft_ids, ref_d2_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(2).unwrap(),
            ref_d2.mtp.draft_bits(2).unwrap(),
            "Path 2 depth-2 sampled lane must commit staged step-0 cache bit-for-bit"
        );

        let err3 = out[2]
            .as_ref()
            .err()
            .expect("Path 2 depth-3 sampled lane must fail on injected step-2 build error");
        assert!(
            err3.reason
                .contains("injected GPU-chained batch step 2 build error"),
            "unexpected error: {}",
            err3.reason
        );
        assert_eq!(batch.mtp.draft_rows(3), l3_rows_before);
        assert_eq!(batch.mtp.draft_bits(3).unwrap(), l3_bits_before);
    }

    // Part B: Path 2 (`can_chain && any_copy_candidate`) where ALL continuation
    // lanes fail on step 1 -> `eval_participants` is empty (no `concat_axis0(&[])`).
    {
        let mut batch = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        assert!(batch.begin_mtp(1, 0).unwrap());
        batch.observe_mtp(1, &hit_prompt, &hit_h).unwrap();
        prime_sampled_lane(&mut batch, 2, 20, 20);
        prime_sampled_lane(&mut batch, 3, 30, 30);
        let l2_before = batch.mtp.draft_bits(2).unwrap();
        let l3_before = batch.mtp.draft_bits(3).unwrap();

        let out = {
            let _guard = mlx_core::models::qwen4_exp::mtp::fail_batch_chain_step(1);
            let mut r0 = rand::rngs::StdRng::seed_from_u64(1);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(202);
            let mut r2 = rand::rngs::StdRng::seed_from_u64(303);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 1,
                    anchor: anchor_hit,
                    max_drafts: 7,
                    params: &greedy_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 2,
                    anchor: 26,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r1,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 3,
                    anchor: 36,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r2,
                    confidence: false,
                },
            ];
            batch.propose_mtp_batch(&mut reqs)
        };
        assert_eq!(
            out[0]
                .as_ref()
                .expect("CopyHistory sibling finished at step 0 must succeed")
                .draft_ids,
            vec![exact_draft1 as i32, 14, 15]
        );
        for (idx, (seq, before)) in [(2u32, l2_before), (3u32, l3_before)]
            .into_iter()
            .enumerate()
        {
            let err = out[idx + 1]
                .as_ref()
                .err()
                .expect("all continuation lanes must fail on injected step-1 build error");
            assert!(
                err.reason
                    .contains("injected GPU-chained batch step 1 build error"),
                "unexpected error: {}",
                err.reason
            );
            assert_eq!(batch.mtp.draft_bits(seq).unwrap(), before);
        }
    }

    // Part C: Batched Path 1 (`can_chain && !any_copy_candidate`), heterogeneous
    // sampled depths [1, 2, 3], inject step-2 error -> depths 1 & 2 succeed and
    // commit bit-for-bit while depth 3 fails and rolls back cleanly.
    {
        let mut batch = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        let mut ref_d1 = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        let mut ref_d2 = open_inline_mtp_inner_bf16_row_bank(&clean_path);

        prime_sampled_lane(&mut batch, 11, 11, 10);
        prime_sampled_lane(&mut ref_d1, 11, 11, 10);
        let mut r11_ref = rand::rngs::StdRng::seed_from_u64(111);
        let ref_d1_prop = ref_d1
            .propose_mtp(11, 16, 1, &sampled_d1, &mut r11_ref, false)
            .unwrap();

        prime_sampled_lane(&mut batch, 12, 22, 20);
        prime_sampled_lane(&mut ref_d2, 12, 22, 20);
        let mut r12_ref = rand::rngs::StdRng::seed_from_u64(222);
        let ref_d2_prop = ref_d2
            .propose_mtp(12, 26, 2, &sampled_d2, &mut r12_ref, false)
            .unwrap();

        prime_sampled_lane(&mut batch, 13, 33, 30);
        let l13_rows_before = batch.mtp.draft_rows(13);
        let l13_bits_before = batch.mtp.draft_bits(13).unwrap();

        let out = {
            let _guard = mlx_core::models::qwen4_exp::mtp::fail_batch_chain_step(2);
            let mut r0 = rand::rngs::StdRng::seed_from_u64(111);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(222);
            let mut r2 = rand::rngs::StdRng::seed_from_u64(333);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 11,
                    anchor: 16,
                    max_drafts: 1,
                    params: &sampled_d1,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 12,
                    anchor: 26,
                    max_drafts: 2,
                    params: &sampled_d2,
                    rng: &mut r1,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 13,
                    anchor: 36,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r2,
                    confidence: false,
                },
            ];
            batch.propose_mtp_batch(&mut reqs)
        };

        let ok11 = out[0]
            .as_ref()
            .expect("Path 1 depth-1 lane must survive step-2 build failure");
        assert_valid_sparse_proposal(ok11, 1, 16, vocab);
        assert_eq!(ok11.draft_ids, ref_d1_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(11).unwrap(),
            ref_d1.mtp.draft_bits(11).unwrap()
        );

        let ok12 = out[1]
            .as_ref()
            .expect("Path 1 depth-2 lane must survive step-2 build failure");
        assert_valid_sparse_proposal(ok12, 2, 16, vocab);
        assert_eq!(ok12.draft_ids, ref_d2_prop.draft_ids);
        assert_eq!(
            batch.mtp.draft_bits(12).unwrap(),
            ref_d2.mtp.draft_bits(12).unwrap()
        );

        let err13 = out[2]
            .as_ref()
            .err()
            .expect("Path 1 depth-3 lane must fail on injected step-2 build error");
        assert!(
            err13
                .reason
                .contains("injected GPU-chained batch step 2 build error"),
            "unexpected error: {}",
            err13.reason
        );
        assert_eq!(batch.mtp.draft_rows(13), l13_rows_before);
        assert_eq!(batch.mtp.draft_bits(13).unwrap(), l13_bits_before);
    }

    // Part D: Batched Path 1 where ALL lanes fail on step 1 -> `eval_lanes` is
    // empty (never calls `concat_axis0(&[])`) and both roll back cleanly.
    {
        let mut batch = open_inline_mtp_inner_bf16_row_bank(&clean_path);
        prime_sampled_lane(&mut batch, 21, 21, 10);
        prime_sampled_lane(&mut batch, 22, 22, 20);
        let l21_before = batch.mtp.draft_bits(21).unwrap();
        let l22_before = batch.mtp.draft_bits(22).unwrap();

        let out = {
            let _guard = mlx_core::models::qwen4_exp::mtp::fail_batch_chain_step(1);
            let mut r0 = rand::rngs::StdRng::seed_from_u64(111);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(222);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 21,
                    anchor: 16,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 22,
                    anchor: 26,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            batch.propose_mtp_batch(&mut reqs)
        };
        for (idx, (seq, before)) in [(21u32, l21_before), (22u32, l22_before)]
            .into_iter()
            .enumerate()
        {
            let err = out[idx]
                .as_ref()
                .err()
                .expect("Path 1 lane must fail on injected step-1 build error");
            assert!(
                err.reason
                    .contains("injected GPU-chained batch step 1 build error"),
                "unexpected error: {}",
                err.reason
            );
            assert_eq!(batch.mtp.draft_bits(seq).unwrap(), before);
        }
    }
}

/// Codex Round 7 Finding 2 regression: `dflash2::topk16` skips `NaN` logits and
/// can emit `-1` (`0xffffffffu`) sentinel IDs when fewer than 16 non-`NaN`
/// entries survive, whereas real `-inf` logits (constrained decoding) always
/// receive their true token IDs (`-inf == -inf && token < 0xffffffffu`).
///
/// Verifies:
/// 1. Partially-`NaN` logits with `< 16` finite entries including `vocab - 1`
///    are rejected (`sampled_id == -1`) by `sparse_inline_mtp_sample` for both
///    `top_k = 0` (`eff_k = 16`) and `top_k = 4` (`eff_k = 4`) so `-1` never
///    reaches `DeviceSparseRows` / `put_along_axis` (which wraps `-1` ->
///    `vocab - 1`).
/// 2. Constrained-decoding `-inf` logits with `< 16` finite entries including
///    `vocab - 1` (and zero `NaN`s) succeed with 16 distinct in-range IDs in
///    `0..vocab`, preserve `vocab - 1`'s exact positive draft probability under
///    `put_along_axis`, and verify cleanly through penalized
///    `submit_dense_sampled_lane`.
/// 3. End-to-end `propose_mtp` (both `can_chain` and `!can_chain`) and
///    `propose_mtp_batch` reject a checkpoint whose `output.weight` produces
///    59 `NaN` logits and 5 finite logits (including `vocab - 1 = 63`) BEFORE
///    mutating `owner.cache` or `owner.rows`.
#[test]
fn sparse_inline_mtp_rejects_partial_nan_topk16_sentinel_and_preserves_last_vocab_prob() {
    use mlx_core::engine::backend::{DeviceSparseRows, DsparkProposal};
    use mlx_core::engine::dspark_turn::submit_dense_sampled_lane;
    use rand::SeedableRng;

    let vocab = 64usize;
    let finite_tail: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 4.0]; // vocab - 1 (63) has largest logit

    // Part 1: Partially-NaN logit rows (59 NaNs + 5 finite, 44 NaNs + 20 finite,
    // and 1 NaN + 63 finite, all with finite `vocab - 1`) MUST emit `-1` sentinel
    // identically across BOTH fused `topk16` AND fallback `argpartition` for
    // `top_k = None`, `top_k = Some(4)`, and `temperature = 0.0`.
    {
        let mut raw_5_fin = vec![f32::NAN; vocab];
        raw_5_fin[vocab - 5..vocab].copy_from_slice(&finite_tail);

        let mut raw_20_fin = vec![f32::NAN; vocab];
        for (i, slot) in raw_20_fin[vocab - 20..vocab].iter_mut().enumerate() {
            *slot = (i as f32) * 0.1;
        }
        raw_20_fin[vocab - 5..vocab].copy_from_slice(&finite_tail);

        let mut raw_1_nan = vec![0.1f32; vocab];
        raw_1_nan[0] = f32::NAN;
        raw_1_nan[vocab - 5..vocab].copy_from_slice(&finite_tail);

        for (case_label, raw) in [
            ("59_nan_5_fin", raw_5_fin),
            ("44_nan_20_fin", raw_20_fin),
            ("1_nan_63_fin", raw_1_nan),
        ] {
            let logits_1d = MxArray::from_float32(&raw, &[vocab as i64]).unwrap();
            logits_1d.eval();

            for allow_fused_topk16 in [true, false] {
                for (temp, top_k) in [(1.0, None), (1.0, Some(4)), (0.0, None)] {
                    let cfg = mlx_core::sampling::SamplingConfig {
                        temperature: Some(temp),
                        top_k,
                        top_p: Some(1.0),
                        min_p: Some(0.0),
                    };
                    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
                    let (sampled_id, _sp_ids, _sp_probs) =
                        mlx_core::models::qwen4_exp::mtp::test_sparse_inline_mtp_sample(
                            &logits_1d,
                            cfg,
                            &mut rng,
                            allow_fused_topk16,
                        )
                        .unwrap();
                    sampled_id.eval();
                    assert_eq!(
                        sampled_id.item_at_int32(0).unwrap(),
                        -1,
                        "{case_label} (allow_fused_topk16={allow_fused_topk16}, temp={temp}, top_k={top_k:?}) must emit -1 sentinel identically on GPU and fallback"
                    );
                }
            }
        }
    }

    // Part 2: Constrained-decoding `-inf` logit row (59 `-inf` + 5 finite entries
    // including `vocab - 1 = 63`, ZERO NaNs) must succeed identically on BOTH
    // fused `topk16` AND fallback `argpartition` (`top_k = None` and `top_k = Some(4)`),
    // preserve `q_dense[vocab - 1]` under `put_along_axis`, and pass penalized
    // `submit_dense_sampled_lane` without overwriting `vocab - 1` with `0.0`.
    {
        let mut raw = vec![f32::NEG_INFINITY; vocab];
        raw[vocab - 5..vocab].copy_from_slice(&finite_tail);
        let logits_1d = MxArray::from_float32(&raw, &[vocab as i64]).unwrap();
        logits_1d.eval();

        let dir = TempDir::new("qwen4-finding2-verify");
        let clean_path = write_inline_mtp_test_gguf(dir.path());
        let probe = open_inline_mtp_inner(&clean_path);
        let penalized_params = probe.resolve_params(&ChatConfig {
            temperature: Some(1.0),
            top_p: Some(1.0),
            min_p: Some(0.0),
            top_k: Some(0),
            repetition_penalty: Some(1.1),
            ..Default::default()
        });
        let mut target_row0 = vec![-100.0f32; vocab];
        target_row0[vocab - 2] = 0.5; // p_target[62] ≈ 0.62 > q_dense[62]
        target_row0[vocab - 1] = 0.0; // p_target[63] ≈ 0.38 < q_dense[63]
        let mut target_logits_vec = Vec::with_capacity(2 * vocab);
        target_logits_vec.extend_from_slice(&target_row0);
        target_logits_vec.extend_from_slice(&target_row0);
        let target_logits =
            MxArray::from_float32(&target_logits_vec, &[1, 2, vocab as i64]).unwrap();
        target_logits.eval();

        for (top_k, expected_width, expected_slice) in [
            (None, 16usize, &finite_tail[..]),
            (Some(4), 4usize, &finite_tail[1..]),
        ] {
            let max_v = expected_slice
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = expected_slice.iter().map(|&v| (v - max_v).exp()).collect();
            let exp_sum: f32 = exps.iter().sum();
            let expected_p_last = *exps.last().unwrap() / exp_sum;
            assert!(expected_p_last > 0.7);

            let mut q_dense_by_mode: Vec<Vec<f32>> = Vec::new();
            for allow_fused_topk16 in [true, false] {
                let cfg = mlx_core::sampling::SamplingConfig {
                    temperature: Some(1.0),
                    top_k,
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                };
                let mut rng = rand::rngs::StdRng::seed_from_u64(7);
                let (sampled_id, sp_ids, sp_probs) =
                    mlx_core::models::qwen4_exp::mtp::test_sparse_inline_mtp_sample(
                        &logits_1d,
                        cfg,
                        &mut rng,
                        allow_fused_topk16,
                    )
                    .unwrap();
                MxArray::eval_arrays_with_context(
                    &[&sampled_id, &sp_ids, &sp_probs],
                    "test_neg_inf",
                )
                .unwrap();

                let drawn = sampled_id.item_at_int32(0).unwrap();
                let min_valid_id = (vocab - expected_slice.len()) as i32;
                assert!(
                    (min_valid_id..vocab as i32).contains(&drawn),
                    "constrained-decoding -inf row (fused={allow_fused_topk16}, top_k={top_k:?}) must draw from finite tail {min_valid_id}..{vocab}, got {drawn}"
                );
                let ids_host = sp_ids.to_int32().unwrap().to_vec();
                let probs_host = sp_probs.to_float32().unwrap().to_vec();
                assert_eq!(ids_host.len(), expected_width);
                assert!(
                    ids_host.iter().all(|&id| id >= 0 && (id as usize) < vocab),
                    "constrained-decoding -inf row (fused={allow_fused_topk16}, top_k={top_k:?}) must contain only in-range IDs (no -1): {ids_host:?}"
                );
                let unique_ids: std::collections::HashSet<i32> = ids_host.iter().copied().collect();
                assert_eq!(
                    unique_ids.len(),
                    expected_width,
                    "sparse IDs must be strictly distinct (no collisions in put_along_axis)"
                );

                let slot_last = ids_host
                    .iter()
                    .position(|&id| id == (vocab - 1) as i32)
                    .expect("vocab - 1 must appear in sparse support");
                assert!(
                    (probs_host[slot_last] - expected_p_last).abs() < 1e-5,
                    "sparse prob for vocab - 1 (fused={allow_fused_topk16}, top_k={top_k:?}): got {}, expected {expected_p_last}",
                    probs_host[slot_last]
                );

                let q_dense = MxArray::zeros(&[1, vocab as i64], Some(DType::Float32))
                    .unwrap()
                    .put_along_axis(&sp_ids, &sp_probs, 1)
                    .unwrap();
                q_dense.eval();
                let q_dense_host = q_dense.to_float32().unwrap().to_vec();
                assert!(
                    (q_dense_host[vocab - 1] - expected_p_last).abs() < 1e-5,
                    "put_along_axis must preserve vocab - 1 draft prob ({expected_p_last}), got {}",
                    q_dense_host[vocab - 1]
                );
                q_dense_by_mode.push(q_dense_host);

                for seed in 90u64..106 {
                    let mut proposal = DsparkProposal {
                        draft_ids: vec![(vocab - 5) as i32],
                        device_draft_ids: None,
                        device_draft_sparse: Some(DeviceSparseRows {
                            ids: sp_ids.clone(),
                            probs: sp_probs.clone(),
                            vocab_size: vocab,
                        }),
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    };
                    let mut v_rng = rand::rngs::StdRng::seed_from_u64(seed);
                    let lane = submit_dense_sampled_lane(
                        &target_logits,
                        &proposal,
                        &[1, 2, 3],
                        &penalized_params,
                        &mut v_rng,
                        None,
                    )
                    .unwrap();
                    let mut ready = Vec::new();
                    lane.push_eval_arrays(&mut ready);
                    MxArray::eval_arrays_with_context(&ready, "test_verify_last").unwrap();
                    let (accepted, boundary) = lane.accept(&mut proposal).unwrap();
                    assert_eq!(accepted, 0);
                    assert_eq!(
                        boundary,
                        (vocab - 2) as u32,
                        "fused={allow_fused_topk16} top_k={top_k:?} seed={seed}: preserved q_dense[vocab - 1] must zero out residual on vocab - 1"
                    );
                }
            }

            // Fused `topk16` and fallback `argpartition` must produce identical dense
            // draft distributions on constrained-decoding `-inf` logits.
            for tok in 0..vocab {
                assert!(
                    (q_dense_by_mode[0][tok] - q_dense_by_mode[1][tok]).abs() < 1e-5,
                    "top_k={top_k:?} tok={tok}: fused vs fallback q_dense mismatch ({} vs {})",
                    q_dense_by_mode[0][tok],
                    q_dense_by_mode[1][tok]
                );
            }
        }
    }

    // Part 3: End-to-end `propose_mtp` (can_chain + !can_chain) and
    // `propose_mtp_batch` with `output.weight` producing 59 NaN logits and 5
    // finite logits (rows 59..64 including `vocab - 1 = 63`).
    {
        let dir = TempDir::new("qwen4-partial-nan-output");
        let base_path = write_inline_mtp_test_gguf(dir.path());
        let parsed = parse_gguf(&base_path).unwrap();
        let file_bytes = std::fs::read(&base_path).unwrap();
        let metadata: Vec<(String, GgufMetaValue)> = parsed
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
        for t in &parsed.tensors {
            let start = (parsed.data_offset + t.offset) as usize;
            let size = t.data_size().unwrap() as usize;
            let mut bytes = file_bytes[start..start + size].to_vec();
            if t.name == "output.weight" {
                let h = t.dims[0] as usize;
                let row_bytes = h * 2; // BF16
                // Poison rows 0..59 with BF16 NaN (`0x7FC0`), leaving rows 59..64
                // (including `vocab - 1 = 63`) completely finite.
                for chunk in bytes[0..(vocab - 5) * row_bytes].as_chunks_mut::<2>().0 {
                    *chunk = 0x7FC0u16.to_le_bytes();
                }
            }
            tensors.push((t.name.clone(), t.dims.clone(), t.tensor_type, bytes));
        }
        let partial_nan_path = dir.path().join("inline_mtp_partial_nan_output.gguf");
        let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let desc: Vec<_> = tensors
            .iter()
            .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
            .collect();
        std::fs::write(
            &partial_nan_path,
            mlx_core::utils::gguf_test_fixtures::build_minimal_gguf(&meta_refs, &desc),
        )
        .unwrap();

        let probe = open_inline_mtp_inner(&partial_nan_path);
        let hc = probe.decoder.config.hc_count * probe.decoder.config.hidden_size;
        let sampled_d3 = probe.resolve_params(&ChatConfig {
            temperature: Some(0.7),
            top_p: Some(0.95),
            min_p: Some(0.0),
            top_k: Some(16),
            mtp_depth: Some(3),
            ..Default::default()
        });
        let make_hidden = |seed: u64, n: usize| -> Vec<MxArray> {
            (0..n)
                .map(|j| {
                    let h = MxArray::from_float32(
                        &det_f32(seed + j as u64, hc, 0.03),
                        &[1, 1, hc as i64],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    h.eval();
                    h
                })
                .collect()
        };

        // Observe `prefill_chunk_size + 3` tokens so `drain_mtp_owner_windows`
        // flushes one full window into `owner.cache` and leaves 2 waiting rows
        // (plus 1 seed) in `owner.rows` without invoking `lm_head`.
        let n_obs = probe.decoder.prefill_chunk_size + 3;
        let obs_tokens: Vec<u32> = (0..n_obs).map(|i| (i % vocab) as u32).collect();
        let obs_h = make_hidden(900, obs_tokens.len());

        for (label, mut solo) in [
            (
                "partial-NaN output solo (can_chain)",
                open_inline_mtp_inner_bf16_row_bank(&partial_nan_path),
            ),
            (
                "partial-NaN output solo (!can_chain)",
                open_inline_mtp_inner(&partial_nan_path),
            ),
        ] {
            assert!(solo.begin_mtp(1, 0).unwrap());
            solo.observe_mtp(1, &obs_tokens, &obs_h).unwrap();
            let rows_before = solo.mtp.draft_rows(1);
            assert!(
                rows_before.is_some_and(|(cached, waiting)| cached > 0 && waiting > 0),
                "{label}: expected both cached and waiting rows > 0, got {rows_before:?}"
            );
            let bits_before = solo.mtp.draft_bits(1).unwrap();
            let mut rng = rand::rngs::StdRng::seed_from_u64(1);
            let err = solo
                .propose_mtp(1, 19, 3, &sampled_d3, &mut rng, false)
                .err()
                .unwrap_or_else(|| {
                    panic!("{label}: partially-NaN logits (<16 finite) must return Err")
                });
            assert!(
                err.reason.contains("no finite positive probability mass"),
                "{label}: unexpected error: {}",
                err.reason
            );
            assert_eq!(solo.mtp.draft_rows(1), rows_before);
            assert_eq!(solo.mtp.draft_bits(1).unwrap(), bits_before);
        }

        // Batched `propose_mtp_batch` (both Path 1 `can_chain` and Path 2 `!can_chain`).
        for (label, mut batch) in [
            (
                "partial-NaN output batch Path 1 (can_chain)",
                open_inline_mtp_inner_bf16_row_bank(&partial_nan_path),
            ),
            (
                "partial-NaN output batch Path 2 (!can_chain)",
                open_inline_mtp_inner(&partial_nan_path),
            ),
        ] {
            assert!(batch.begin_mtp(10, 0).unwrap());
            assert!(batch.begin_mtp(11, 0).unwrap());
            batch.observe_mtp(10, &obs_tokens, &obs_h).unwrap();
            batch.observe_mtp(11, &obs_tokens, &obs_h).unwrap();
            let l10_before = batch.mtp.draft_bits(10).unwrap();
            let l11_before = batch.mtp.draft_bits(11).unwrap();
            let mut r0 = rand::rngs::StdRng::seed_from_u64(10);
            let mut r1 = rand::rngs::StdRng::seed_from_u64(11);
            let mut reqs = vec![
                ScheduledProposalRequest {
                    seq_id: 10,
                    anchor: 19,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: 11,
                    anchor: 20,
                    max_drafts: 3,
                    params: &sampled_d3,
                    rng: &mut r1,
                    confidence: false,
                },
            ];
            let out = batch.propose_mtp_batch(&mut reqs);
            for (idx, (seq, before)) in [(10u32, l10_before), (11u32, l11_before)]
                .into_iter()
                .enumerate()
            {
                let err = out[idx]
                    .as_ref()
                    .err()
                    .unwrap_or_else(|| panic!("{label}: lane {seq} must reject partial-NaN"));
                assert!(
                    err.reason.contains("no finite positive probability mass"),
                    "{label}: unexpected error: {}",
                    err.reason
                );
                assert_eq!(batch.mtp.draft_bits(seq).unwrap(), before);
            }
        }
    }
}
