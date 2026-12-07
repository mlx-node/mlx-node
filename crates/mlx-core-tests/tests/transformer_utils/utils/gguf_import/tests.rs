use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use mlx_core::array::memory::get_active_memory;
use mlx_core::array::{DType, MxArray, clear_cache};
use mlx_core::models::quant_dispatch::kquant_tile_rows;
use mlx_core::utils::gguf::GgufTensorType::*;
use mlx_core::utils::gguf::{
    GgufFile, GgufLoadOptions, GgufMetaValue, GgufTensorInfo, GgufTensorType, NativeGgufFamily,
    load_gguf_tensors, parse_gguf,
};
use mlx_core::utils::gguf_cpu_repack::decode_affine_band_into;
use mlx_core::utils::gguf_gpu::test_hooks::gpu_kind_for;
use mlx_core::utils::gguf_gpu::{CudaDeviceBudget, gpu_repack_available};
use mlx_core::utils::gguf_import::gate::{
    self, GGUF_MAGIC, GGUF_VALUE_TYPE_STRING, GGUF_VALUE_TYPE_UINT32, GGUF_VERSION_3,
    fixup_qwen35_linear_attn, load_gguf_tensor, remap_keys,
};
use mlx_core::utils::gguf_import::{
    ConsumeGroups, CpuPool, Dst, GgufPreload, ImportEvent, ImportProbe, PreloadInput, RawTensors,
    ReadConfig, RepackBackend, Route, alloc_dst, collect_tensor, imported_dtypes, materialize,
    read_gguf_tensors, read_gguf_tensors_consuming, read_gguf_tensors_with, route_for,
    set_cpu_pool_spawn_failure_at, split_page_cache_mode, transform_imported,
};
use mlx_core::utils::gguf_plan::{ImportOptions, ImportPlan, OutputRole, plan_gguf_import};
use mlx_core::utils::gguf_read::test_hooks::{SLOTS, plan_reads};
use mlx_core::utils::gguf_read::{ALIGN, PageCacheMode, ReadAt};
use mlx_core::utils::gguf_source::{
    GgufFileHandle, GgufFileIdentity, GgufSourceSet, file_identity,
};
use mlx_core::utils::gguf_test_fixtures::{
    IMPORT_FIXTURE_NAMES, ImportFixture, ImportFixtureFamily, split_import_fixture,
    write_import_fixture,
};
use mlx_core::utils::safetensors::safetensors_test_hooks::load_bf16_tensor_sharded;
use mlx_core::utils::safetensors::save_safetensors;
use napi::{Error, Result};

const MIB: usize = 1 << 20;

/// A split GGUF takes one page-cache decision from the bytes of all its
/// parts, the decision of the one file it splits.
#[test]
fn split_reads_share_one_page_cache_decision() {
    let dir = std::env::temp_dir().join(format!("gguf-split-nocache-{}", uuid::Uuid::new_v4()));
    let fixture = write_import_fixture("qwen35-dense-untied", &dir.join("one"));
    let parts = split_import_fixture(&fixture.main, &dir.join("split"), "m", 3);
    let opened: Vec<(PathBuf, Arc<GgufFile>, GgufFileIdentity)> = parts
        .iter()
        .map(|path| {
            let header = Arc::new(parse_gguf(path).unwrap());
            let id = file_identity(path, &header, &fs::metadata(path).unwrap()).unwrap();
            (id.path.clone(), header, id)
        })
        .collect();
    let set = GgufSourceSet::open(
        &opened
            .iter()
            .map(|(p, h, id)| (p.as_path(), h.clone(), id))
            .collect::<Vec<_>>(),
        None,
    )
    .unwrap();
    let total: u64 = set.main.iter().map(|h| h.len - h.header.data_offset).sum();
    let largest = set
        .main
        .iter()
        .map(|h| h.len - h.header.data_offset)
        .max()
        .unwrap();
    // RAM where the whole GGUF is over half but every part is under it.
    let ram = total * 2 - 2;
    assert!(largest <= ram / 2);
    let ram = Some(ram);
    let mode = split_page_cache_mode(PageCacheMode::Auto, &set.main, ram);
    assert!(mode.nocache(largest, ram), "every part reads uncached");
    let mode = split_page_cache_mode(PageCacheMode::Auto, &set.main, Some(total * 4));
    assert!(
        !mode.nocache(largest, Some(total * 4)),
        "every part reads cached"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn cpu_pool_second_spawn_panic_closes_first_worker() {
    let (done, finished) = std::sync::mpsc::channel();
    let helper = std::thread::spawn(move || {
        set_cpu_pool_spawn_failure_at(Some(1));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            std::thread::scope(|scope| {
                CpuPool::start(scope, 2, 1);
            });
        }));
        let _ = done.send(result.is_err());
    });
    let panicked = finished
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("CpuPool startup deadlocked after the second spawn panic");
    helper.join().expect("CpuPool startup helper panicked");
    assert!(panicked, "second CpuPool spawn panic did not propagate");
}

fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// Block bytes for `ty`; dense types get finite values.
fn payload(ty: GgufTensorType, elements: usize, seed: u64) -> Vec<u8> {
    let small = |bits: u16| bits & 0x3BFF;
    match ty {
        F32 => random_bytes(elements * 2, seed)
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| (f32::from(u16::from_le_bytes(*c)) / 65536.0).to_le_bytes())
            .collect(),
        F16 | BF16 => random_bytes(elements * 2, seed)
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| small(u16::from_le_bytes(*c)).to_le_bytes())
            .collect(),
        _ => random_bytes(elements / ty.block_size() * ty.type_size(), seed),
    }
}

type Spec = (&'static str, Vec<u64>, GgufTensorType);

/// GGUF v3 bytes with tensor offsets aligned to `alignment`.
fn build_gguf(
    meta: &[(&str, GgufMetaValue)],
    tensors: &[Spec],
    alignment: u64,
    seed: u64,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        match value {
            GgufMetaValue::Uint32(v) => {
                buf.extend_from_slice(&(GGUF_VALUE_TYPE_UINT32).to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::String(s) => {
                buf.extend_from_slice(&(GGUF_VALUE_TYPE_STRING).to_le_bytes());
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            _ => panic!("unsupported metadata value"),
        }
    }
    let data: Vec<Vec<u8>> = tensors
        .iter()
        .enumerate()
        .map(|(i, (_, dims, ty))| {
            payload(*ty, dims.iter().product::<u64>() as usize, seed + i as u64)
        })
        .collect();
    let mut offsets = Vec::new();
    let mut at = 0u64;
    for d in &data {
        at = at.next_multiple_of(alignment);
        offsets.push(at);
        at += d.len() as u64;
    }
    for ((name, dims, ty), off) in tensors.iter().zip(&offsets) {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(*ty as u32).to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    buf.resize((buf.len() as u64).next_multiple_of(alignment) as usize, 0);
    let start = buf.len();
    for (d, off) in data.iter().zip(&offsets) {
        buf.resize(start + *off as usize, 0);
        buf.extend_from_slice(d);
    }
    buf
}

struct Fixture {
    dir: PathBuf,
    path: PathBuf,
    handle: GgufFileHandle,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn open_fixture(tag: &str, bytes: &[u8]) -> Fixture {
    let dir = std::env::temp_dir().join(format!("gguf-import-{tag}-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
    fs::write(&path, bytes).unwrap();
    let header = Arc::new(parse_gguf(&path).unwrap());
    let identity = file_identity(&path, &header, &fs::metadata(&path).unwrap()).unwrap();
    let handle = GgufSourceSet::open(&[(&path, header, &identity)], None)
        .unwrap()
        .main
        .remove(0);
    Fixture { dir, path, handle }
}

fn plan(tiled: &[&str]) -> ImportPlan {
    ImportPlan {
        role: OutputRole::Primary,
        import_k_quants: true,
        native_qwen35_layout: false,
        prism: false,
        tie_word_embeddings: false,
        preserve_dtype_keys: HashSet::new(),
        tiled_gguf_names: tiled.iter().map(|s| s.to_string()).collect(),
        tiled_prefixes: BTreeSet::new(),
        config: None,
        clef_head_config: None,
        asset_copies: Vec::new(),
        strict_asset_copies: false,
        muse_secondary: false,
        ple_shard: None,
        stop_token_ids: Vec::new(),
    }
}

#[test]
fn inkling2_mmproj_q8_0_dequantizes_to_bf16_and_preserves_f32_tensors() {
    // Build a deterministic Q8_0 block payload (2 rows x 64 cols = 4 blocks of 32).
    // Each Q8_0 block = 2-byte f16 scale + 32 signed i8 quants.
    let mut q8_bytes = Vec::new();
    let mut expected_f32 = Vec::new();
    let block_scales_f16: [u16; 4] = [
        0x3C00, // 1.0
        0x3800, // 0.5
        0x3400, // 0.25
        0x3E00, // 1.5
    ];
    let block_scales_f32: [f32; 4] = [1.0, 0.5, 0.25, 1.5];
    for b in 0..4usize {
        q8_bytes.extend_from_slice(&block_scales_f16[b].to_le_bytes());
        for j in 0..32i32 {
            let q = ((j * 7 + (b as i32) * 13) % 255 - 127) as i8;
            q8_bytes.push(q as u8);
            expected_f32.push(block_scales_f32[b] * f32::from(q));
        }
    }

    // Write a synthetic Inkling2 mmproj-Q8_0.gguf with:
    // - F32 `v.patch_embd.weight` [2, 2, 3, 4]
    // - F32 1D `v.pre_ln.weight` [4]
    // - F32 `v.position_embd.weight` [4, 4]
    // - Q8_0 2D `v.blk.0.attn_q.weight` [cols=64, rows=2]
    let meta = [
        ("general.architecture", "clip"),
        ("clip.vision.projector_type", "inkling2v"),
    ];
    let f32_patch: Vec<u8> = (0..(2 * 2 * 3 * 4))
        .flat_map(|i| ((i as f32) * 0.125 - 1.0).to_le_bytes())
        .collect();
    let f32_ln: Vec<u8> = [1.000123_f32, 0.999877, 1.123456, 0.876544]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let f32_pos: Vec<u8> = (0..16)
        .flat_map(|i| ((i as f32) * 0.03125 + 0.0001).to_le_bytes())
        .collect();

    let tensors: Vec<(&str, Vec<u64>, GgufTensorType, &[u8])> = vec![
        ("v.patch_embd.weight", vec![2, 2, 3, 4], F32, &f32_patch),
        ("v.pre_ln.weight", vec![4], F32, &f32_ln),
        ("v.position_embd.weight", vec![4, 4], F32, &f32_pos),
        ("v.blk.0.attn_q.weight", vec![64, 2], Q8_0, &q8_bytes),
    ];

    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, s) in meta {
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&(GGUF_VALUE_TYPE_STRING).to_le_bytes());
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    let mut offsets = Vec::new();
    let mut at = 0u64;
    for (_, _, _, data) in &tensors {
        at = at.next_multiple_of(32);
        offsets.push(at);
        at += data.len() as u64;
    }
    for ((name, dims, ty, _), off) in tensors.iter().zip(&offsets) {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(*ty as u32).to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    buf.resize((buf.len() as u64).next_multiple_of(32) as usize, 0);
    let start = buf.len();
    for ((_, _, _, data), off) in tensors.iter().zip(&offsets) {
        buf.resize(start + *off as usize, 0);
        buf.extend_from_slice(data);
    }

    let fix = open_fixture("inkling2-mmproj-q8", &buf);
    let opts = ImportOptions {
        dtype: Some(DType::BFloat16),
        import_k_quants: true,
        ..Default::default()
    };
    let comp_plan = plan_gguf_import(
        &fix.handle.header,
        &fix.path,
        &opts,
        OutputRole::Companion {
            filename: "vision.safetensors".to_string(),
        },
    )
    .expect("plan mmproj-Q8_0 companion");

    // Verify imported_dtypes reports BF16 for Q8_0 and Float32 for F32 tensors.
    let dtypes_map: HashMap<String, DType> = imported_dtypes(&fix.handle.header, &comp_plan, &opts)
        .into_iter()
        .collect();
    assert_eq!(
        dtypes_map.get("vision_tower.blocks.0.attn.q_proj.weight"),
        Some(&DType::BFloat16)
    );
    assert!(
        !dtypes_map.contains_key("vision_tower.blocks.0.attn.q_proj.scales"),
        "Q8_0 mmproj tensor must not emit .scales"
    );
    assert_eq!(
        dtypes_map.get("vision_tower.pre_ln.weight"),
        Some(&DType::Float32)
    );

    let budget = CudaDeviceBudget::for_current_device();
    let raw = read_gguf_tensors_consuming(
        &fix.handle.file,
        &fix.handle,
        &comp_plan,
        RepackBackend::CpuOnly,
        PageCacheMode::Off,
        &ReadConfig::default(),
        &ImportProbe::default(),
        None,
        &budget,
    )
    .expect("read mmproj-Q8_0");
    let mut imported =
        transform_imported(raw.map, &fix.handle.header, &comp_plan, &opts).expect("transform");
    materialize(&mut imported.weights, &imported.views, &budget).expect("materialize");

    // F32 tensors keep full Float32 precision (not truncated to BF16).
    for key in [
        "vision_tower.patch_embed.weight",
        "vision_tower.pre_ln.weight",
        "vision_tower.position_embedding.weight",
    ] {
        assert_eq!(
            imported.weights[key].dtype().unwrap(),
            DType::Float32,
            "{key} must stay Float32"
        );
    }
    let ln_vals = imported.weights["vision_tower.pre_ln.weight"]
        .to_float32()
        .unwrap();
    assert!((ln_vals[0] - 1.000123_f32).abs() < 1e-6);

    // Q8_0 tensor is dequantized to dense BF16 with no `.scales` or `.biases` left behind.
    assert!(
        !imported
            .weights
            .contains_key("vision_tower.blocks.0.attn.q_proj.scales")
    );
    assert!(
        !imported
            .weights
            .contains_key("vision_tower.blocks.0.attn.q_proj.biases")
    );
    let q_arr = &imported.weights["vision_tower.blocks.0.attn.q_proj.weight"];
    assert_eq!(q_arr.dtype().unwrap(), DType::BFloat16);
    assert_eq!(q_arr.shape().unwrap().as_ref(), &[2, 64]);
    let got_f32 = q_arr.astype(DType::Float32).unwrap().to_float32().unwrap();
    for (idx, (&got, &want)) in got_f32.iter().zip(&expected_f32).enumerate() {
        // BF16 has 7 mantissa bits (~0.4% relative precision).
        let tol = want.abs() * 0.01 + 1e-4;
        assert!(
            (got - want).abs() <= tol,
            "Q8_0 dequant mismatch at {idx}: got {got}, want {want} (tol {tol})"
        );
    }
}

#[test]
fn mxfp8_refused_at_route_planning() {
    let t = GgufTensorInfo {
        name: "per_layer_token_embd.weight".into(),
        n_dims: 2,
        dims: vec![256, 768_022_850],
        tensor_type: MXFP8,
        offset: 0,
    };
    for gpu in [false, true] {
        let err = route_for(&t, &plan(&[]), gpu).err().unwrap();
        assert!(err.reason.contains("gather-only"), "{err}");
    }
}

#[test]
fn mxfp8_non_engram_routes_to_cpu_affine_and_imports_bit_exact() {
    let name = "blk.20.ffn_down_exps.weight";
    let dims = vec![64u64, 32, 2]; // 3D [E=2, N=32, K=64]
    let info = GgufTensorInfo {
        name: name.into(),
        n_dims: 3,
        dims: dims.clone(),
        tensor_type: MXFP8,
        offset: 0,
    };
    assert!(matches!(
        route_for(&info, &plan(&[]), false).unwrap(),
        Route::CpuAffine
    ));
    assert!(matches!(
        route_for(&info, &plan(&[]), true).unwrap(),
        Route::CpuAffine
    ));

    let gguf_bytes = build_gguf(&[], &[(name, dims.clone(), MXFP8)], 32, 42);
    let fix = open_fixture("mxfp8-import", &gguf_bytes);
    let p = plan(&[]);
    let dtypes = imported_dtypes(&fix.handle.header, &p, &ImportOptions::default());
    assert!(
        dtypes
            .iter()
            .any(|(k, d)| k.ends_with(".scales") && *d == DType::Uint8)
    );
    assert!(
        dtypes
            .iter()
            .any(|(k, d)| k.ends_with(".weight") && *d == DType::Uint32)
    );

    let t_hdr = &fix.handle.header.tensors[0];
    let start = (fix.handle.header.data_offset + t_hdr.offset) as usize;
    let len = t_hdr.data_size().unwrap() as usize;
    let tensor_raw = &gguf_bytes[start..start + len];
    let probe = ImportProbe::default();
    let budget = CudaDeviceBudget::for_current_device();
    let mut dst = alloc_dst(t_hdr, Route::CpuAffine, &probe, &budget).unwrap();
    if let Dst::Repack { ptrs, .. } = &mut dst {
        decode_affine_band_into(MXFP8, tensor_raw, 0, 64, 64, ptrs).unwrap();
    } else {
        panic!("expected Dst::Repack for MXFP8");
    }
    let mut map = HashMap::new();
    let mut ple = None;
    collect_tensor(t_hdr, dst, &mut map, &mut ple).unwrap();

    let ref_loaded: HashMap<String, MxArray> = load_gguf_tensor(
        &mut std::io::Cursor::new(&gguf_bytes),
        &fix.handle.header,
        t_hdr,
        GgufLoadOptions::default(),
    )
    .unwrap()
    .into_iter()
    .collect();
    assert_eq!(
        map[name].to_uint32().unwrap().to_vec(),
        ref_loaded[name].to_uint32().unwrap().to_vec()
    );
    assert_eq!(
        map["blk.20.ffn_down_exps.scales"].to_uint8().unwrap(),
        ref_loaded["blk.20.ffn_down_exps.scales"]
            .to_uint8()
            .unwrap()
    );
}

fn small_slots(slots: usize) -> ReadConfig {
    ReadConfig {
        slot_bytes: MIB,
        slots,
        ..ReadConfig::default()
    }
}

fn require_gpu() -> bool {
    if cfg!(target_os = "macos") {
        assert!(gpu_repack_available(), "no GPU repack on macOS");
        true
    } else {
        false
    }
}

const GPU_SPECS: usize = 11;
const TILED: [&str; 4] = [
    "blk.0.q4k.weight",
    "blk.0.q6k.weight",
    "blk.0.iq4xs.weight",
    "blk.0.q2k.weight",
];

/// Every GPU type and every CPU type; `[k, rows]` dims.
fn every_type_specs() -> Vec<Spec> {
    vec![
        ("blk.0.q4k.weight", vec![5120, 512], Q4K),
        ("blk.0.q5k.weight", vec![768, 130], Q5K),
        ("blk.0.q6k.weight", vec![1024, 128], Q6K),
        ("blk.0.iq4xs.weight", vec![768, 64], IQ4XS),
        ("blk.0.q3k.weight", vec![512, 96], Q3K),
        ("blk.0.iq4nl.weight", vec![256, 70], IQ4NL),
        ("blk.0.iq3s.weight", vec![512, 64], IQ3S),
        ("blk.0.q8_0.weight", vec![96, 33], Q8_0),
        ("blk.0.mxfp4.weight", vec![64, 40], MXFP4),
        ("blk.0.q2k.weight", vec![512, 128], Q2K),
        ("blk.0.iq2s.weight", vec![256, 20], IQ2S),
        ("blk.0.iq1m.weight", vec![256, 12], IQ1M),
        ("blk.0.q4_0.weight", vec![4096, 1200], Q4_0),
        ("blk.0.q4_1.weight", vec![64, 9], Q4_1),
        ("blk.0.q5_0.weight", vec![96, 5], Q5_0),
        ("blk.0.q5_1.weight", vec![64, 11], Q5_1),
        ("blk.0.f16.weight", vec![64, 3], F16),
        ("blk.0.f32.weight", vec![17], F32),
        ("blk.0.bf16.weight", vec![32, 4], BF16),
    ]
}

fn every_type_fixture() -> Fixture {
    let bytes = build_gguf(
        &[("general.architecture", GgufMetaValue::String("test".into()))],
        &every_type_specs(),
        32,
        100,
    );
    open_fixture("every", &bytes)
}

fn le_bytes(a: &MxArray) -> Vec<u8> {
    MxArray::eval_arrays_with_context(&[a], "gguf_import test").unwrap();
    match a.dtype().unwrap() {
        DType::Uint32 => a
            .to_uint32()
            .unwrap()
            .to_vec()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        DType::Uint8 => a.to_uint8().unwrap(),
        DType::Int8 => a.to_int8().unwrap().into_iter().map(|v| v as u8).collect(),
        DType::Float16 | DType::BFloat16 => a
            .to_uint16_native()
            .unwrap()
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect(),
        DType::Float32 => a
            .to_float32()
            .unwrap()
            .to_vec()
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

/// `load_gguf_tensors` with the plan's Tiled64 tensors permuted like
/// `tile_kquant_weights_for_disk`.
fn oracle(fx: &Fixture, plan: &ImportPlan) -> HashMap<String, MxArray> {
    let header = &fx.handle.header;
    let options = GgufLoadOptions {
        verbose: false,
        import_k_quants: true,
    };
    let mut map = load_gguf_tensors(&fx.path, header, options).unwrap();
    for t in &header.tensors {
        if !plan.tiled_gguf_names.contains(&t.name) {
            continue;
        }
        let f = t.tensor_type.k_quant_format().unwrap();
        let prefix = t.name.strip_suffix(".weight").unwrap();
        for (key, unit) in [
            (t.name.clone(), f.bits()),
            (
                format!("{prefix}.scales"),
                f.super_ratio() * f.scale_bytes_per_group(),
            ),
            (format!("{prefix}.biases"), f.bias_entries_per_super_block()),
        ] {
            let tiled = kquant_tile_rows(&map[&key], unit as i64).unwrap();
            map.insert(key, tiled);
        }
    }
    map
}

fn assert_maps_equal(got: &HashMap<String, MxArray>, want: &HashMap<String, MxArray>, what: &str) {
    let mut gk: Vec<&String> = got.keys().collect();
    let mut wk: Vec<&String> = want.keys().collect();
    gk.sort();
    wk.sort();
    assert_eq!(gk, wk, "{what}: key sets");
    let mut bad = Vec::new();
    for (k, w) in want {
        let g = &got[k];
        let (gd, wd) = (g.dtype().unwrap(), w.dtype().unwrap());
        let (gs, ws) = (g.shape().unwrap().to_vec(), w.shape().unwrap().to_vec());
        let (gb, wb) = (le_bytes(g), le_bytes(w));
        let diff = gb.iter().zip(&wb).filter(|(a, b)| a != b).count();
        if gd != wd || gs != ws || gb.len() != wb.len() || diff > 0 {
            bad.push(format!(
                "{k}: dtype {gd:?}/{wd:?} shape {gs:?}/{ws:?} bytes {}/{} mismatched {diff}",
                gb.len(),
                wb.len()
            ));
        }
    }
    bad.sort();
    assert!(
        bad.is_empty(),
        "{what}: {} tensors differ:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

fn read_with(
    fx: &Fixture,
    plan: &ImportPlan,
    backend: RepackBackend,
    cfg: &ReadConfig,
    probe: &ImportProbe,
) -> Result<RawTensors> {
    read_gguf_tensors_with(
        &fx.handle.file,
        &fx.handle,
        plan,
        backend,
        PageCacheMode::On,
        cfg,
        probe,
    )
}

#[test]
fn consumed_groups_are_complete_before_reuse_and_equal_full_read() {
    require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&TILED);
    let want = oracle(&fx, &plan);
    for backend in [RepackBackend::Auto, RepackBackend::CpuOnly] {
        let probe = ImportProbe {
            record: true,
            ..ImportProbe::default()
        };
        let mut consumed = HashMap::new();
        let mut calls = 0;
        let mut consume = |map: HashMap<String, MxArray>| {
            // Reading every byte here checks the GPU/CPU completion
            // boundary, including tensors spanning multiple ring slots.
            for (key, array) in &map {
                assert_eq!(le_bytes(array), le_bytes(&want[key]), "{key}");
            }
            assert!(!probe.freed.load(Ordering::Acquire));
            calls += 1;
            consumed.extend(map);
            Ok(())
        };
        let mut groups = ConsumeGroups {
            groups: vec![vec![0, 1, 2], vec![3, 4], vec![12, 13, 14, 15]],
            ready: Vec::new(),
            consume: &mut consume,
        };
        let budget = CudaDeviceBudget::for_current_device();
        let raw = read_gguf_tensors_consuming(
            &fx.handle.file,
            &fx.handle,
            &plan,
            backend,
            PageCacheMode::On,
            &small_slots(2),
            &probe,
            Some(&mut groups),
            &budget,
        )
        .unwrap();
        assert!(consumed.keys().all(|key| !raw.map.contains_key(key)));
        consumed.extend(raw.map);
        assert_eq!(calls, 3);
        assert_maps_equal(&consumed, &want, "streamed groups");
        assert_eq!(
            guard_tail(&probe.events.lock().unwrap()),
            GUARD_ORDER.to_vec()
        );
    }
}

#[test]
fn consumer_failure_quiesces_readers_and_gpu_before_freeing() {
    require_gpu();
    let fx = every_type_fixture();
    let probe = ImportProbe {
        record: true,
        ..ImportProbe::default()
    };
    let mut mock = MockRead::new(&fx.handle.file, &probe);
    mock.sleep_ms = 10;
    let mut fail = |_| Err(Error::from_reason("injected residency failure"));
    let mut groups = ConsumeGroups {
        groups: vec![vec![0]],
        ready: Vec::new(),
        consume: &mut fail,
    };
    let budget = CudaDeviceBudget::for_current_device();
    let err = read_gguf_tensors_consuming(
        &mock,
        &fx.handle,
        &plan(&TILED),
        RepackBackend::Auto,
        PageCacheMode::On,
        &small_slots(SLOTS),
        &probe,
        Some(&mut groups),
        &budget,
    )
    .err()
    .expect("residency failure must abort preload");
    assert!(err.reason.contains("injected residency failure"));
    assert_eq!(mock.after_free.load(Ordering::SeqCst), 0);
    assert_eq!(
        guard_tail(&probe.events.lock().unwrap()),
        GUARD_ORDER.to_vec()
    );
}

#[test]
fn staged_read_equals_load_gguf_tensors() {
    let gpu = require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&TILED);
    let raw = read_with(
        &fx,
        &plan,
        RepackBackend::Auto,
        &small_slots(SLOTS),
        &ImportProbe::default(),
    )
    .unwrap();
    assert_maps_equal(&raw.map, &oracle(&fx, &plan), "staged read");
    let n = every_type_specs().len();
    let want_gpu = if gpu_repack_available() {
        every_type_specs()
            .iter()
            .filter(|(_, _, ty)| gpu_kind_for(*ty).is_some())
            .count()
    } else {
        0
    };
    if gpu {
        assert_eq!(want_gpu, GPU_SPECS);
    }
    assert_eq!(
        (raw.stats.gpu_tensors, raw.stats.cpu_tensors),
        (want_gpu, n - want_gpu),
        "(gpu, cpu) tensors"
    );
    assert!(raw.ple_shards.is_none());
    assert!(raw.stats.bytes >= fx.handle.len - fx.handle.header.data_offset);
}

#[test]
fn q5_1_source_flip_changes_no_collateral_tensor() {
    if !require_gpu() {
        return;
    }
    let bytes = build_gguf(
        &[("general.architecture", GgufMetaValue::String("test".into()))],
        &[
            ("blk.0.q5_1.weight", vec![96, 5], Q5_1),
            ("blk.0.q8_0.weight", vec![96, 4], Q8_0),
        ],
        32,
        511,
    );
    let fx = open_fixture("q5-1-flip", &bytes);
    let plan = plan(&[]);
    let clean = read_with(
        &fx,
        &plan,
        RepackBackend::Auto,
        &small_slots(SLOTS),
        &ImportProbe::default(),
    )
    .unwrap();
    assert_eq!(clean.stats.gpu_tensors, 2, "Q5_1 and Q8_0 GPU routes");
    assert_maps_equal(&clean.map, &oracle(&fx, &plan), "Q5_1 flip baseline");
    let probe = ImportProbe {
        flip: Some(("blk.0.q5_1.weight".to_string(), 8, 0)),
        ..ImportProbe::default()
    };
    let flipped = read_with(&fx, &plan, RepackBackend::Auto, &small_slots(SLOTS), &probe).unwrap();
    let before = gate::manifest(&clean.map);
    let after = gate::manifest(&flipped.map);
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>()
    );
    let changed: Vec<&String> = before
        .keys()
        .filter(|key| before[*key] != after[*key])
        .collect();
    assert_eq!(
        changed,
        vec!["blk.0.q5_1.weight"],
        "the Q5_1 qs flip changed an unexpected tensor or companion"
    );
}

#[test]
fn cpu_only_backend_equals_auto() {
    let gpu = require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&TILED);
    let cfg = small_slots(2);
    let auto = read_with(
        &fx,
        &plan,
        RepackBackend::Auto,
        &cfg,
        &ImportProbe::default(),
    )
    .unwrap();
    let cpu = read_with(
        &fx,
        &plan,
        RepackBackend::CpuOnly,
        &cfg,
        &ImportProbe::default(),
    )
    .unwrap();
    assert_maps_equal(&auto.map, &cpu.map, "Auto vs CpuOnly");
    assert_eq!(cpu.stats.gpu_tensors, 0);
    if gpu {
        assert!(auto.stats.gpu_tensors > 0, "Auto used no GPU kernel");
    }
}

#[test]
fn misaligned_tensor_uses_cpu() {
    require_gpu();
    let specs: Vec<Spec> = vec![("a.weight", vec![1], F16), ("b.weight", vec![256, 64], Q4K)];
    let mut tag = String::new();
    let fx = loop {
        let bytes = build_gguf(
            &[
                ("general.alignment", GgufMetaValue::Uint32(2)),
                ("general.name", GgufMetaValue::String(tag.clone())),
            ],
            &specs,
            2,
            7,
        );
        let fx = open_fixture("misaligned", &bytes);
        let h = &fx.handle.header;
        if !(h.data_offset + h.tensors[1].offset).is_multiple_of(16) {
            break fx;
        }
        tag.push('x');
    };
    assert_eq!(fx.handle.header.tensors[1].offset, 2);
    let plan = plan(&[]);
    let raw = read_with(
        &fx,
        &plan,
        RepackBackend::Auto,
        &small_slots(SLOTS),
        &ImportProbe::default(),
    )
    .unwrap();
    assert_maps_equal(&raw.map, &oracle(&fx, &plan), "misaligned");
    assert_eq!(
        (raw.stats.gpu_tensors, raw.stats.cpu_tensors),
        (0, 2),
        "(gpu, cpu) tensors"
    );
}

#[test]
fn cpu_inflight_bytes_bounded() {
    assert_eq!(ReadConfig::default().cpu_inflight_bytes, 256 * MIB);
    let bytes = build_gguf(
        &[],
        &[("blk.0.q4_0.weight", vec![4096, 32768], Q4_0)],
        32,
        9,
    );
    let fx = open_fixture("inflight", &bytes);
    let cfg = ReadConfig {
        slot_bytes: 16 * MIB,
        cpu_inflight_bytes: 4 * MIB,
        cpu_band_bytes: MIB,
        ..ReadConfig::default()
    };
    let probe = ImportProbe::default();
    let raw = read_with(&fx, &plan(&[]), RepackBackend::CpuOnly, &cfg, &probe).unwrap();
    let max = probe.max_cpu_inflight.load(Ordering::Relaxed);
    assert!(max > 0);
    assert!(
        max <= cfg.cpu_inflight_bytes,
        "max in-flight {max} > cap {}",
        cfg.cpu_inflight_bytes
    );
    assert_eq!(raw.stats.cpu_tensors, 1);
}

fn position(events: &[ImportEvent], e: &ImportEvent) -> Option<usize> {
    events.iter().position(|x| x == e)
}

#[test]
fn slot_reuse_waits_for_gpu() {
    let gpu = require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&TILED);
    for slots in [1usize, 2] {
        let probe = ImportProbe {
            record: true,
            ..ImportProbe::default()
        };
        let raw = read_with(&fx, &plan, RepackBackend::Auto, &small_slots(slots), &probe).unwrap();
        if gpu {
            assert!(raw.stats.gpu_tensors > 0);
        }
        let events = probe.events.lock().unwrap().clone();
        let n = events
            .iter()
            .filter(|e| matches!(e, ImportEvent::Submitted(_)))
            .count();
        assert!(n > 3, "only {n} windows");
        let mut early = Vec::new();
        for v in slots..n {
            let refill = position(&events, &ImportEvent::Submitted(v)).unwrap();
            match position(&events, &ImportEvent::Completed(v - slots)) {
                Some(done) if done < refill => {}
                _ => early.push(v),
            }
        }
        assert_eq!(
            early.len(),
            0,
            "slots {slots}: windows refilled before their slot's window completed: {early:?}"
        );
    }
}

#[test]
fn ple_dense_above_budget_is_sharded_at_alloc() {
    const NAME: &str = "per_layer_token_embd.weight";
    const KEY: &str = "embed_tokens_per_layer.weight";
    let (rows, cols, budget) = (512usize, 64usize, 9000usize);
    let rows_per_shard = (budget / (cols * 2)).max(1);
    let bytes = build_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("gemma4".into()),
        )],
        &[
            ("blk.0.attn_norm.weight", vec![64], F32),
            (NAME, vec![cols as u64, rows as u64], BF16),
        ],
        32,
        21,
    );
    let fx = open_fixture("ple", &bytes);
    let mut plan = plan(&[]);
    plan.ple_shard = Some((NAME.to_string(), rows_per_shard));
    let cfg = ReadConfig {
        slot_bytes: 2 * ALIGN as usize,
        ..ReadConfig::default()
    };
    let probe = ImportProbe::default();
    let raw = read_with(&fx, &plan, RepackBackend::Auto, &cfg, &probe).unwrap();
    assert!(!raw.map.contains_key(NAME));
    let (name, shards, rps) = raw.ple_shards.expect("no PLE shards");
    assert_eq!(name, NAME);
    let max_alloc = probe.max_alloc_bytes.load(Ordering::Relaxed);
    assert!(
        max_alloc <= cfg.slot_bytes.max(budget),
        "largest allocation {max_alloc} B"
    );

    let whole = load_gguf_tensors(&fx.path, &fx.handle.header, GgufLoadOptions::default()).unwrap();
    let mut st = HashMap::from([(KEY.to_string(), whole[NAME].clone())]);
    save_safetensors(fx.dir.join("model.safetensors"), &mut st, None).unwrap();
    let (want, want_rps) = load_bf16_tensor_sharded(&fx.dir, KEY, budget).unwrap();
    assert_eq!(
        (rps as i64, shards.len()),
        (want_rps, want.len()),
        "(rows per shard, shards)"
    );
    for (i, (g, w)) in shards.iter().zip(&want).enumerate() {
        assert!(g.nbytes() <= budget, "shard {i}: {} B", g.nbytes());
        assert_eq!(
            g.shape().unwrap().to_vec(),
            w.shape().unwrap().to_vec(),
            "shard {i} shape"
        );
        let (gb, wb) = (le_bytes(g), le_bytes(w));
        assert_eq!(
            gb.iter().zip(&wb).filter(|(a, b)| a != b).count(),
            0,
            "shard {i} bytes"
        );
    }
}

/// Reads through the fixture file; counts reads that end after the
/// import released its buffers and the event index at which each read
/// ended.
struct MockRead<'a> {
    file: &'a fs::File,
    probe: &'a ImportProbe,
    fail_at: Option<u64>,
    sleep_ms: u64,
    after_free: AtomicUsize,
    ended_at: Mutex<Vec<usize>>,
}

impl<'a> MockRead<'a> {
    fn new(file: &'a fs::File, probe: &'a ImportProbe) -> Self {
        Self {
            file,
            probe,
            fail_at: None,
            sleep_ms: 0,
            after_free: AtomicUsize::new(0),
            ended_at: Mutex::new(Vec::new()),
        }
    }
}

impl ReadAt for MockRead<'_> {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        if self.sleep_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.sleep_ms));
        }
        if self.fail_at == Some(off) {
            return Err(std::io::Error::other("injected read failure"));
        }
        let r = ReadAt::read_exact_at(self.file, buf, off);
        if self.probe.freed.load(Ordering::Acquire) {
            self.after_free.fetch_add(1, Ordering::SeqCst);
        }
        let at = self.probe.events.lock().unwrap().len();
        self.ended_at.lock().unwrap().push(at);
        r
    }
}

const GUARD_ORDER: [ImportEvent; 6] = [
    ImportEvent::Stopped,
    ImportEvent::ReadersIdle,
    ImportEvent::CpuJoined,
    ImportEvent::GpuSynced,
    ImportEvent::Freed,
    ImportEvent::CacheCleared,
];

fn guard_tail(events: &[ImportEvent]) -> Vec<ImportEvent> {
    events
        .iter()
        .filter(|e| !matches!(e, ImportEvent::Submitted(_) | ImportEvent::Completed(_)))
        .cloned()
        .collect()
}

#[test]
fn read_error_mid_import_frees_and_errs() {
    require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&[]);
    let cfg = small_slots(SLOTS);
    let windows = plan_reads(&fx.handle.header, fx.handle.len, cfg.slot_bytes, &|_| 1).unwrap();
    assert!(windows.len() > 4);
    let probe = ImportProbe {
        record: true,
        ..ImportProbe::default()
    };
    let mut mock = MockRead::new(&fx.handle.file, &probe);
    mock.fail_at = Some(windows[3].file_off);
    mock.sleep_ms = 30;
    clear_cache();
    let before = get_active_memory();
    let err = read_gguf_tensors_with(
        &mock,
        &fx.handle,
        &plan,
        RepackBackend::Auto,
        PageCacheMode::On,
        &cfg,
        &probe,
    )
    .err()
    .expect("read error must fail the import");
    let after = get_active_memory();
    let msg = err.reason.clone();
    assert!(
        msg.contains(&fx.handle.path.display().to_string()),
        "no path in: {msg}"
    );
    assert!(
        msg.contains(&format!("offset {}", windows[3].file_off)),
        "no offset in: {msg}"
    );
    assert_eq!(
        mock.after_free.load(Ordering::SeqCst),
        0,
        "reads ended after free"
    );
    assert_eq!(
        guard_tail(&probe.events.lock().unwrap()),
        GUARD_ORDER.to_vec()
    );
    assert!(
        after <= before + MIB as f64,
        "active memory {before} -> {after}"
    );
}

#[test]
fn gpu_error_mid_import_frees_after_readers_stop() {
    require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&[]);
    let probe = ImportProbe {
        record: true,
        gpu_error_at_window: Some(2),
        ..ImportProbe::default()
    };
    let mut mock = MockRead::new(&fx.handle.file, &probe);
    mock.sleep_ms = 150;
    let err = read_gguf_tensors_with(
        &mock,
        &fx.handle,
        &plan,
        RepackBackend::Auto,
        PageCacheMode::On,
        &small_slots(SLOTS),
        &probe,
    )
    .err()
    .expect("GPU error must fail the import");
    assert!(
        err.reason.contains("injected GPU repack failure"),
        "{}",
        err.reason
    );
    let events = probe.events.lock().unwrap().clone();
    assert_eq!(guard_tail(&events), GUARD_ORDER.to_vec());
    let idle = position(&events, &ImportEvent::ReadersIdle).unwrap();
    let ended = mock.ended_at.lock().unwrap().clone();
    let late = ended.iter().filter(|&&at| at > idle).count();
    assert!(ended.len() > 3, "only {} reads", ended.len());
    assert_eq!(
        late, 0,
        "reads ended after ReadersIdle (event {idle}): {ended:?}"
    );
    assert_eq!(
        mock.after_free.load(Ordering::SeqCst),
        0,
        "reads ended after free"
    );
}

#[test]
fn panic_mid_import_runs_guard() {
    require_gpu();
    let fx = every_type_fixture();
    let plan = plan(&TILED);
    let probe = ImportProbe {
        record: true,
        panic_at_window: Some(1),
        ..ImportProbe::default()
    };
    let mock = MockRead::new(&fx.handle.file, &probe);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        read_gguf_tensors_with(
            &mock,
            &fx.handle,
            &plan,
            RepackBackend::Auto,
            PageCacheMode::On,
            &small_slots(SLOTS),
            &probe,
        )
        .map(|_| ())
    }));
    assert!(r.is_err(), "the injected panic did not propagate");
    let events = probe
        .events
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(guard_tail(&events), GUARD_ORDER.to_vec());
    assert_eq!(
        mock.after_free.load(Ordering::SeqCst),
        0,
        "reads ended after free"
    );
}

fn import_golden_root() -> PathBuf {
    mlx_core_tests::mlx_core_dir().join("src/utils/testdata/gguf_import_golden")
}

fn import_work_dir(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("gguf-preload-{tag}-{}", uuid::Uuid::new_v4()))
}

fn fixture_family(f: &ImportFixture) -> NativeGgufFamily {
    match f.family {
        ImportFixtureFamily::Qwen35 => NativeGgufFamily::Qwen35,
        ImportFixtureFamily::Qwen35Moe => NativeGgufFamily::Qwen35Moe,
        ImportFixtureFamily::Gemma4 => NativeGgufFamily::Gemma4,
        ImportFixtureFamily::MuseGlimmer => NativeGgufFamily::MuseGlimmer,
    }
}

fn fixture_input(f: &ImportFixture, load_companion: bool) -> PreloadInput {
    gate::preload_input(
        &f.main,
        f.companion.as_deref(),
        fixture_family(f),
        load_companion,
    )
    .unwrap()
}

fn golden_manifest(name: &str, stem: &str) -> BTreeMap<String, serde_json::Value> {
    let path = import_golden_root()
        .join(name)
        .join(format!("{stem}.manifest.json"));
    serde_json::from_slice(&fs::read(&path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn assert_manifest(
    label: &str,
    got: &HashMap<String, MxArray>,
    want: &BTreeMap<String, serde_json::Value>,
) {
    let got = gate::manifest(got);
    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        want.keys().collect::<Vec<_>>(),
        "{label}: tensor names"
    );
    for (name, want) in want {
        assert_eq!(&got[name], want, "{label}: tensor {name}");
    }
}

#[test]
fn streamed_backbone_transform_equals_full_preload() {
    let work = import_work_dir("streamed-backbone");
    let fx = write_import_fixture("qwen35-dense-untied", &work);
    let input = fixture_input(&fx, false);
    let full = GgufPreload::load(&input).unwrap();
    let mut streamed = HashMap::new();
    let mut calls = 0;
    let rest = GgufPreload::load_clef(&input, &mut |layer, _| {
        assert!(layer.keys().all(|key| key.starts_with("model.layers.")));
        calls += 1;
        streamed.extend(layer);
        Ok(())
    })
    .unwrap();
    assert!(calls > 0, "backbone was not streamed");
    assert!(
        rest.main
            .keys()
            .all(|key| !key.starts_with("model.layers."))
    );
    streamed.extend(rest.main);
    assert_maps_equal(&streamed, &full.main, "streamed transformed backbone");
    assert_eq!(rest.identity, full.identity);
    assert_eq!(rest.stats.bytes, full.stats.bytes);
    assert_eq!(rest.stats.gpu_tensors, full.stats.gpu_tensors);
    assert_eq!(rest.stats.cpu_tensors, full.stats.cpu_tensors);
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn streamed_preload_rechecks_source_after_residency() {
    let work = import_work_dir("streamed-recheck");
    let fx = write_import_fixture("qwen35-dense-untied", &work);
    let input = fixture_input(&fx, false);
    let mut changed = false;
    let err = GgufPreload::load_clef(&input, &mut |_, _| {
        if !changed {
            let file = fs::OpenOptions::new().write(true).open(&fx.main).unwrap();
            file.set_len(file.metadata().unwrap().len() + 1).unwrap();
            changed = true;
        }
        Ok(())
    })
    .err()
    .expect("a source changed during residency must be rejected");
    assert!(changed, "residency callback did not run");
    assert!(
        err.reason.contains("changed during the load"),
        "{}",
        err.reason
    );
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn preload_equals_base_fixture_golden() {
    let work = import_work_dir("golden");
    for name in IMPORT_FIXTURE_NAMES {
        let fx = write_import_fixture(name, &work.join(name));
        let input = fixture_input(&fx, true);
        let preload = GgufPreload::load(&input).unwrap();
        assert_manifest(name, &preload.main, &golden_manifest(name, "model"));
        match fx.companion {
            Some(_) => {
                let stem = match fx.family {
                    ImportFixtureFamily::MuseGlimmer => "draft",
                    _ => "vision",
                };
                assert_manifest(
                    &format!("{name}/{stem}"),
                    &preload.companion,
                    &golden_manifest(name, stem),
                );
            }
            None => assert!(preload.companion.is_empty(), "{name}: companion"),
        }
        assert!(preload.clef_head.is_none(), "{name}: CLEF head");
        assert!(preload.ple_shards.is_none(), "{name}: PLE shards");
        assert_eq!(
            preload.identity.files.len(),
            1 + usize::from(fx.companion.is_some()),
            "{name}: identity files"
        );
    }
    fs::remove_dir_all(&work).ok();
}

/// The header-only dtypes the context estimate reads equal the
/// preload's for every key both make: the dense Q8_0 table's f16 scales,
/// the MoE Q6_K table's integer sub-scales, the norms after the bf16
/// dtype pass. Mutation CD3: affine scales reported BF16 → red.
#[test]
fn imported_dtypes_match_the_preload() {
    let work = import_work_dir("imported-dtypes");
    for name in [
        "qwen35-dense-untied",
        "qwen35-dense-tied",
        "qwen35moe-3d-experts",
    ] {
        let fx = write_import_fixture(name, &work.join(name));
        let input = fixture_input(&fx, false);
        let preload = GgufPreload::load(&input).unwrap();
        let mut compared = Vec::new();
        for (key, dtype) in imported_dtypes(&input.main.header, &input.main.plan, &input.opts) {
            if let Some(array) = preload.main.get(&key) {
                assert_eq!(array.dtype().unwrap(), dtype, "{name}: {key}");
                compared.push(key);
            }
        }
        for suffix in ["embed_tokens.scales", "model.norm.weight"] {
            assert!(
                compared.iter().any(|key| key.ends_with(suffix)),
                "{name}: {suffix} not compared in {compared:?}"
            );
        }
    }
    fs::remove_dir_all(&work).ok();
}

fn stream_device(a: &MxArray) -> i32 {
    // SAFETY: the handle is a live array.
    unsafe { mlx_sys::mlx_array_stream_device_type(a.as_raw_ptr()) }
}

#[test]
fn transform_cpu_ops_on_cpu_stream() {
    if !require_gpu() {
        return;
    }
    let work = import_work_dir("cpu-ops");
    let fx = write_import_fixture("qwen35-dense-untied", &work);
    let input = fixture_input(&fx, false);
    let (path, header, identity) = &input.main.parts[0];
    let plan = &input.main.plan;
    let set = GgufSourceSet::open(&[(path, header.clone(), identity)], None).unwrap();
    let read = || {
        read_gguf_tensors(&set.main[0], plan, RepackBackend::Auto, PageCacheMode::On)
            .unwrap()
            .map
    };
    let a_log = "model.layers.0.linear_attn.A_log";

    for native in [true, false] {
        // Only A_log: the fixture's packed projections do not fit the
        // non-native re-interleave.
        let mut weights: HashMap<String, MxArray> = remap_keys(read(), &header.metadata)
            .unwrap()
            .into_iter()
            .filter(|(k, _)| k == a_log)
            .collect();
        assert_eq!(weights.len(), 1, "fixture has no {a_log}");
        fixup_qwen35_linear_attn(&mut weights, &header.metadata, native).unwrap();
        assert_eq!(
            stream_device(&weights[a_log]),
            0,
            "A_log (native layout {native}) is not on the CPU stream"
        );
    }

    let raw = read();
    let raw_dtypes: HashMap<String, DType> = remap_keys(raw, &header.metadata)
        .unwrap()
        .iter()
        .map(|(k, a)| (k.clone(), a.dtype().unwrap()))
        .collect();
    let imported = transform_imported(read(), header, plan, &input.opts).unwrap();
    let mut converted = 0;
    for (key, a) in &imported.weights {
        if a.dtype().unwrap() != raw_dtypes[key] {
            converted += 1;
            assert_eq!(
                stream_device(a),
                0,
                "dtype pass on {key} is not on the CPU stream"
            );
        }
    }
    assert!(converted > 0, "the fixture exercised no dtype conversion");
    fs::remove_dir_all(&work).ok();
}

#[test]
fn preload_skips_companion_without_media() {
    let work = import_work_dir("media");
    let fx = write_import_fixture("gemma4-mmproj", &work);
    let off = GgufPreload::load(&fixture_input(&fx, false)).unwrap();
    let on = GgufPreload::load(&fixture_input(&fx, true)).unwrap();
    assert!(off.companion.is_empty(), "companion read with media off");
    assert!(!on.companion.is_empty(), "companion missing with media on");

    let input = fixture_input(&fx, false);
    let (path, header, identity) = &input.main.parts[0];
    let plan = &input.main.plan;
    let set = GgufSourceSet::open(&[(path, header.clone(), identity)], None).unwrap();
    let main_bytes = read_gguf_tensors(&set.main[0], plan, RepackBackend::Auto, PageCacheMode::On)
        .unwrap()
        .stats
        .bytes;
    assert_eq!(off.stats.bytes, main_bytes, "bytes read with media off");
    assert!(
        on.stats.bytes > main_bytes,
        "media on read no companion bytes"
    );
    assert_eq!(off.identity.files.len(), 2, "identity keeps the companion");
    fs::remove_dir_all(&work).ok();
}

#[test]
fn preload_flip_changes_one_tensor() {
    let work = import_work_dir("flip");
    let fx = write_import_fixture("qwen35-dense-untied", &work);
    let clean = GgufPreload::load(&fixture_input(&fx, false)).unwrap();
    let mut input = fixture_input(&fx, false);
    // Sign bit of the first F32 value: low mantissa bits vanish in the bf16 pass.
    input.flip = Some(("output_norm.weight".to_string(), 3, 7));
    let flipped = GgufPreload::load(&input).unwrap();
    let (a, b) = (gate::manifest(&clean.main), gate::manifest(&flipped.main));
    let differ: Vec<&String> = a.keys().filter(|k| a[*k] != b[*k]).collect();
    assert_eq!(
        differ,
        vec!["model.norm.weight"],
        "tensors changed by the flip"
    );
    fs::remove_dir_all(&work).ok();
}
