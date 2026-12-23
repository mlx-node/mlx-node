use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use mlx_core::array::DType;
use mlx_core::engine::checkpoint_source::{CheckpointSource, native_import_plans};
#[cfg(debug_assertions)]
use mlx_core::utils::gguf::{GgufConversionOptions, convert_gguf_to_safetensors};
use mlx_core::utils::gguf::{
    GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType, NativeGgufFamily, parse_gguf,
    preflight_muse_dflash_gguf,
};
#[cfg(debug_assertions)]
use mlx_core::utils::gguf_plan::debug_assert_tiled_plan_matches;
use mlx_core::utils::gguf_plan::test_hooks::{
    GGUF_MAGIC, GGUF_MAX_BLOCK_COUNT, GGUF_VERSION_3, native_gguf_preflight,
    native_gguf_preflight_with_mmproj, native_gguf_preflight_with_vision_options,
    prepare_gguf_assets_in, qwen35_mxfp8_dense_fixup_target,
};
use mlx_core::utils::gguf_plan::{
    ImportOptions, ImportPlan, OutputRole, annotate_gguf_header, plan_gguf_import,
    refuse_unread_qwen3_tensors, write_gguf_assets,
};
use mlx_core::utils::gguf_test_fixtures::{
    GgufParts, IMPORT_FIXTURE_NAMES, ImportFixture, ImportFixtureFamily, build_minimal_gguf,
    convert_import_fixture, import_golden_root as golden_root, safetensors_manifest, sha256_hex,
    t64_prefixes, write_import_fixture, write_split_gguf,
};
#[cfg(debug_assertions)]
use mlx_core::utils::gguf_test_fixtures::{fixture_payload, write_merged_gguf};
use napi::bindgen_prelude::Result;

fn work_dir(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mlx-gguf-plan-{tag}-{}", uuid::Uuid::new_v4()))
}

fn read_json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Writes fixture `name` and checks its bytes against the golden's
/// `fixture.json`, so a builder change cannot pass for a plan change.
fn checked_fixture(name: &str, dir: &Path) -> ImportFixture {
    let fixture = write_import_fixture(name, dir);
    let expected = read_json(&golden_root().join(name).join("fixture.json"));
    assert_eq!(
        expected["main"].as_str(),
        Some(sha256_hex(&fs::read(&fixture.main).unwrap()).as_str()),
        "{name}: fixture builder drifted from the golden"
    );
    let companion = fixture
        .companion
        .as_ref()
        .map(|p| sha256_hex(&fs::read(p).unwrap()));
    assert_eq!(
        expected["companion"].as_str(),
        companion.as_deref(),
        "{name}: companion fixture drifted"
    );
    fixture
}

struct Planned {
    gguf: GgufFile,
    plan: ImportPlan,
    companion: Option<(GgufFile, ImportPlan)>,
}

/// The plan native prepare's converter calls make: bf16, K-quant import,
/// sibling `config.json` authoritative when present, the companion with
/// the GGUF parent as its config source.
fn plan_like_prepare(
    main: &Path,
    native_qwen35_layout: bool,
    companion: Option<(&Path, &str)>,
) -> Planned {
    let parent = main.parent().unwrap();
    let opts = ImportOptions {
        dtype: Some(DType::BFloat16),
        import_k_quants: true,
        native_qwen35_layout,
        config_source_dir: parent
            .join("config.json")
            .is_file()
            .then(|| parent.to_path_buf()),
        ..Default::default()
    };
    let mut gguf = parse_gguf(main).unwrap();
    annotate_gguf_header(&mut gguf);
    let plan = plan_gguf_import(&gguf, main, &opts, OutputRole::Primary)
        .unwrap_or_else(|e| panic!("plan {}: {}", main.display(), e.reason));
    let companion = companion.map(|(path, filename)| {
        let opts = ImportOptions {
            dtype: Some(DType::BFloat16),
            import_k_quants: true,
            config_source_dir: Some(parent.to_path_buf()),
            ..Default::default()
        };
        let mut gguf = parse_gguf(path).unwrap();
        annotate_gguf_header(&mut gguf);
        let plan = plan_gguf_import(
            &gguf,
            path,
            &opts,
            OutputRole::Companion {
                filename: filename.to_string(),
            },
        )
        .unwrap_or_else(|e| panic!("plan {}: {}", path.display(), e.reason));
        (gguf, plan)
    });
    Planned {
        gguf,
        plan,
        companion,
    }
}

fn companion_filename(family: ImportFixtureFamily) -> &'static str {
    match family {
        ImportFixtureFamily::MuseGlimmer => "draft.safetensors",
        _ => "vision.safetensors",
    }
}

fn plan_fixture(fixture: &ImportFixture) -> Planned {
    let native = matches!(
        fixture.family,
        ImportFixtureFamily::Qwen35 | ImportFixtureFamily::Qwen35Moe
    );
    let filename = companion_filename(fixture.family);
    plan_like_prepare(
        &fixture.main,
        native,
        fixture.companion.as_deref().map(|p| (p, filename)),
    )
}

fn write_planned_assets(planned: &Planned, out: &Path) {
    fs::create_dir_all(out).unwrap();
    write_gguf_assets(
        &planned.plan,
        planned.companion.as_ref().map(|(g, p)| (p, g)),
        &planned.gguf,
        out,
    )
    .unwrap_or_else(|e| panic!("write_gguf_assets: {}", e.reason));
}

/// Regular, non-hidden file names of `dir` that `keep` accepts.
fn file_names(dir: &Path, keep: impl Fn(&str) -> bool) -> BTreeSet<String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| !n.starts_with('.') && keep(n))
        .collect()
}

fn is_fixture_golden_asset(name: &str) -> bool {
    name != "fixture.json" && name != "t64.json" && !name.ends_with(".manifest.json")
}

/// Byte equality of every asset file, and the same file set on both sides.
fn assert_assets_equal(tag: &str, golden: &Path, out: &Path, golden_keep: impl Fn(&str) -> bool) {
    let expected = file_names(golden, golden_keep);
    let written = file_names(out, |n| !n.ends_with(".safetensors"));
    assert_eq!(written, expected, "{tag}: asset file set");
    for name in &expected {
        let want = fs::read(golden.join(name)).unwrap();
        let got = fs::read(out.join(name)).unwrap();
        assert!(
            got == want,
            "{tag}: {name} differs ({} vs golden {} bytes)\n--- written\n{}\n--- golden\n{}",
            got.len(),
            want.len(),
            String::from_utf8_lossy(&got),
            String::from_utf8_lossy(&want)
        );
    }
}

#[tokio::test]
async fn header_tiled_set_equals_base_golden() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf_plan::tests::header_tiled_set_equals_base_golden",
    ) {
        return;
    }
    let work = work_dir("tiled");
    for name in IMPORT_FIXTURE_NAMES {
        let fixture = checked_fixture(name, &work.join("src").join(name));
        let planned = plan_fixture(&fixture);
        let golden: BTreeSet<String> =
            serde_json::from_value(read_json(&golden_root().join(name).join("t64.json"))).unwrap();
        assert!(!golden.is_empty(), "{name}: golden t64 set is empty");
        assert_eq!(
            planned.plan.tiled_prefixes, golden,
            "{name}: header t64 set vs base golden"
        );
        assert_eq!(
            planned.plan.tiled_gguf_names.len(),
            golden.len(),
            "{name}: tiled GGUF names {:?}",
            planned.plan.tiled_gguf_names
        );
        // The converter's marks are what tile_kquant_weights_for_disk tiled.
        let entry = convert_import_fixture(&fixture, &work.join("cache").join(name)).await;
        let live = t64_prefixes(&read_json(&entry.join("config.json")));
        assert_eq!(
            planned.plan.tiled_prefixes, live,
            "{name}: header t64 set vs the live disk tiler"
        );
    }
    fs::remove_dir_all(&work).ok();
}

#[test]
fn planned_assets_equal_base_golden() {
    let work = work_dir("assets");
    for name in IMPORT_FIXTURE_NAMES {
        let fixture = checked_fixture(name, &work.join("src").join(name));
        let planned = plan_fixture(&fixture);
        let out = work.join("out").join(name);
        write_planned_assets(&planned, &out);
        assert_assets_equal(
            name,
            &golden_root().join(name),
            &out,
            is_fixture_golden_asset,
        );
    }
    fs::remove_dir_all(&work).ok();
}

#[tokio::test]
async fn converter_output_equals_base_golden() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf_plan::tests::converter_output_equals_base_golden",
    ) {
        return;
    }
    let work = work_dir("convert");
    for name in IMPORT_FIXTURE_NAMES {
        let fixture = checked_fixture(name, &work.join("src").join(name));
        let entry = convert_import_fixture(&fixture, &work.join("cache").join(name)).await;
        let golden = golden_root().join(name);
        let manifests = file_names(&golden, |n| n.ends_with(".manifest.json"));
        let written = file_names(&entry, |n| n.ends_with(".safetensors"));
        assert_eq!(
            written
                .iter()
                .map(|n| n.replace(".safetensors", ".manifest.json"))
                .collect::<BTreeSet<_>>(),
            manifests,
            "{name}: safetensors file set"
        );
        for manifest in &manifests {
            let stem = manifest.trim_end_matches(".manifest.json");
            let want: BTreeMap<String, serde_json::Value> =
                serde_json::from_value(read_json(&golden.join(manifest))).unwrap();
            let got: BTreeMap<String, serde_json::Value> = serde_json::from_value(
                safetensors_manifest(&entry.join(format!("{stem}.safetensors"))),
            )
            .unwrap();
            assert_eq!(
                got.keys().collect::<Vec<_>>(),
                want.keys().collect::<Vec<_>>(),
                "{name}/{stem}: tensor names"
            );
            for (tensor, want) in &want {
                assert_eq!(&got[tensor], want, "{name}/{stem}: tensor {tensor}");
            }
        }
        assert_assets_equal(name, &golden, &entry, is_fixture_golden_asset);
        let t64: BTreeSet<String> =
            serde_json::from_value(read_json(&golden.join("t64.json"))).unwrap();
        assert_eq!(
            t64_prefixes(&read_json(&entry.join("config.json"))),
            t64,
            "{name}: converter t64 marks"
        );
    }
    fs::remove_dir_all(&work).ok();
}

/// The options native prepare passes to the converter for `fixture`.
#[cfg(debug_assertions)]
fn convert_options(fixture: &ImportFixture, out: &Path) -> GgufConversionOptions {
    let parent = fixture.main.parent().unwrap();
    GgufConversionOptions {
        input_path: fixture.main.to_string_lossy().into_owned(),
        output_dir: out.to_string_lossy().into_owned(),
        config_source_dir: parent
            .join("config.json")
            .is_file()
            .then(|| parent.to_string_lossy().into_owned()),
        dtype: Some("bfloat16".to_string()),
        verbose: None,
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: None,
        quant_mxfp: None,
        import_k_quants: Some(true),
        native_qwen35_layout: Some(matches!(
            fixture.family,
            ImportFixtureFamily::Qwen35 | ImportFixtureFamily::Qwen35Moe
        )),
    }
}

#[cfg(debug_assertions)]
#[tokio::test]
async fn converter_tiler_drift_debug_asserts() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf_plan::tests::converter_tiler_drift_debug_asserts",
    ) {
        return;
    }
    let work = work_dir("drift");
    let fixture = checked_fixture("qwen35-dense-untied", &work.join("src/untied"));
    let planned = plan_fixture(&fixture);
    let tiled = planned.plan.tiled_prefixes.clone();
    debug_assert_tiled_plan_matches(true, &planned.plan, &tiled);

    let extra = "language_model.model.layers.7.mlp.gate_proj";
    let mut drifted = planned.plan.clone();
    drifted.tiled_prefixes.insert(extra.to_string());
    drifted
        .tiled_gguf_names
        .insert("blk.7.ffn_gate.weight".to_string());
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        debug_assert_tiled_plan_matches(true, &drifted, &tiled)
    }))
    .expect_err("an extra header prefix must trip the check");
    let message = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(message.contains(extra), "panic names the prefix: {message}");
    debug_assert_tiled_plan_matches(false, &drifted, &tiled);

    // --vlm-key-prefix renames `lm_head.*`, so the tiler skips the lm_head
    // the header plan tiles; --quantize skips both sides. The converter
    // must not run the check for either.
    let out = work.join("out/vlm");
    let mut options = convert_options(&fixture, &out);
    options.vlm_key_prefix = Some(true);
    convert_gguf_to_safetensors(options)
        .await
        .unwrap_or_else(|e| panic!("vlm-key-prefix convert: {}", e.reason));
    assert!(
        planned
            .plan
            .tiled_prefixes
            .contains("language_model.model.lm_head")
            && !t64_prefixes(&read_json(&out.join("config.json")))
                .contains("language_model.model.lm_head"),
        "the --vlm-key-prefix case no longer separates the plan from the tiler"
    );
    let gemma = checked_fixture("gemma4-mmproj", &work.join("src/gemma"));
    let float_main = gemma.main.with_file_name("gemma4-float.gguf");
    let up = fixture_payload(GgufTensorType::F32, 256 * 64, 7);
    let norm = fixture_payload(GgufTensorType::F32, 256, 8);
    fs::write(
        &float_main,
        build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".into()),
            )],
            &[
                ("blk.0.ffn_up.weight", &[256, 64], GgufTensorType::F32, &up),
                ("blk.0.attn_norm.weight", &[256], GgufTensorType::F32, &norm),
            ],
        ),
    )
    .unwrap();
    let out = work.join("out/quantize");
    let mut options = convert_options(&gemma, &out);
    options.input_path = float_main.to_string_lossy().into_owned();
    options.quantize = Some(true);
    convert_gguf_to_safetensors(options)
        .await
        .unwrap_or_else(|e| panic!("--quantize convert: {}", e.reason));
    assert!(t64_prefixes(&read_json(&out.join("config.json"))).is_empty());
    fs::remove_dir_all(&work).ok();
}

/// `MLX_GATE_GOLDEN=<dir>` (real-file goldens) plus `gate1-files.txt` beside
/// it (or `MLX_GATE_FILES`); `MLX_GATE_ONLY=a,b` picks golden dirs. The
/// header-only plan of each real GGUF writes the golden assets byte for byte.
#[test]
#[ignore = "reads real GGUF headers; set MLX_GATE_GOLDEN"]
fn real_header_plan_matches_golden_config() {
    let golden_root = PathBuf::from(
        std::env::var_os("MLX_GATE_GOLDEN").expect("set MLX_GATE_GOLDEN=<golden dir>"),
    );
    let files = std::env::var_os("MLX_GATE_FILES")
        .map(PathBuf::from)
        .unwrap_or_else(|| golden_root.parent().unwrap().join("gate1-files.txt"));
    let only: Option<BTreeSet<String>> = std::env::var("MLX_GATE_ONLY")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let work = work_dir("real");
    let mut checked = 0;
    for line in fs::read_to_string(&files).unwrap().lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (dir, gguf, class, companion) = (cols[0], cols[1], cols[2], cols[3]);
        if only.as_ref().is_some_and(|o| !o.contains(dir)) {
            continue;
        }
        let native = matches!(class, "Qwen35Model" | "Qwen35MoeModel" | "ClefModel");
        let filename = if class == "MuseGlimmerModel" {
            "draft.safetensors"
        } else {
            "vision.safetensors"
        };
        let companion = (companion != "-").then(|| (Path::new(companion), filename));
        let planned = plan_like_prepare(Path::new(gguf), native, companion);
        let out = work.join(dir);
        write_planned_assets(&planned, &out);
        let golden = golden_root.join(dir);
        assert_assets_equal(dir, &golden, &out, |n| {
            !(n.starts_with("manifest") && n.ends_with(".json"))
        });
        println!(
            "PLAN_OK {dir} t64={} files={}",
            planned.plan.tiled_prefixes.len(),
            file_names(&out, |_| true).len()
        );
        checked += 1;
    }
    fs::remove_dir_all(&work).ok();
    assert!(checked > 0, "no golden rows matched");
}

const SPLIT_NAMES: [&str; 3] = [
    "tiny-00001-of-00003.gguf",
    "tiny-00002-of-00003.gguf",
    "tiny-00003-of-00003.gguf",
];

fn assert_names_parts(text: &str) {
    for name in SPLIT_NAMES {
        assert!(text.contains(name), "{text}");
    }
}

fn tiny_split(dir: &Path, architecture: &str) -> Vec<PathBuf> {
    write_split_gguf(
        dir,
        "tiny",
        &[(
            "general.architecture",
            GgufMetaValue::String(architecture.to_string()),
        )],
        &[("a.weight", &[4]), ("b.weight", &[4]), ("c.weight", &[4])],
        true,
    )
}

fn entries(dir: &Path) -> usize {
    fs::read_dir(dir).map(|d| d.count()).unwrap_or(0)
}

#[tokio::test]
async fn plan_refuses_a_lone_split_part() {
    let work = work_dir("split-plan");
    let parts = tiny_split(&work.join("src"), "qwen35");
    let gguf = parse_gguf(&parts[0]).unwrap();
    let Err(e) = plan_gguf_import(
        &gguf,
        &parts[0],
        &ImportOptions::default(),
        OutputRole::Primary,
    ) else {
        panic!("the plan read a lone split part");
    };
    assert_names_parts(&e.reason);
    let Err(e) = native_import_plans(NativeGgufFamily::Qwen35, (&parts[0], &gguf), None) else {
        panic!("native plans read a lone split part");
    };
    assert_names_parts(&e.reason);
    fs::remove_file(&parts[2]).unwrap();
    let root = work.join("cache");
    let Err(e) =
        CheckpointSource::resolve_in(&parts[0], NativeGgufFamily::Qwen35, Some(&root)).await
    else {
        panic!("native prepare read a split GGUF missing a part");
    };
    assert!(
        e.reason.contains(SPLIT_NAMES[2].trim_end_matches(".gguf")),
        "{}",
        e.reason
    );
    assert_eq!(entries(&root), 0, "refused after a cache write");
    fs::remove_dir_all(&work).ok();
}

#[tokio::test]
async fn a_later_part_is_refused_before_the_architecture_check() {
    let work = work_dir("split-family");
    let parts = tiny_split(&work.join("src"), "qwen35moe");
    let root = work.join("cache");
    let Err(e) =
        CheckpointSource::resolve_in(&parts[1], NativeGgufFamily::Qwen35Moe, Some(&root)).await
    else {
        panic!("native prepare read a lone split part");
    };
    assert!(
        e.reason.contains("part 2 of a split GGUF of 3 parts"),
        "{}",
        e.reason
    );
    assert!(
        e.reason.contains("pass its first part") && e.reason.contains(SPLIT_NAMES[0]),
        "{}",
        e.reason
    );
    assert_eq!(entries(&root), 0, "refused after a cache write");

    let Err(e) = preflight_muse_dflash_gguf(
        parts[0].to_string_lossy().into_owned(),
        work.to_string_lossy().into_owned(),
    ) else {
        panic!("the draft preflight read a lone split part");
    };
    assert_names_parts(&e.reason);
    fs::remove_dir_all(&work).ok();
}

#[cfg(debug_assertions)]
#[tokio::test]
async fn convert_refuses_a_lone_split_part() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf_plan::tests::convert_refuses_a_lone_split_part",
    ) {
        return;
    }
    let work = work_dir("split-convert");
    let metadata = [(
        "general.architecture",
        GgufMetaValue::String("gemma4".to_string()),
    )];
    let tensors: [(&str, &[u64]); 3] = [
        ("output_norm.weight", &[1]),
        ("blk.0.attn_q.weight", &[32, 1]),
        ("blk.0.attn_norm.weight", &[32]),
    ];
    let options = |input: &Path, out: &Path| GgufConversionOptions {
        input_path: input.to_string_lossy().into_owned(),
        output_dir: out.to_string_lossy().into_owned(),
        config_source_dir: None,
        dtype: None,
        verbose: Some(false),
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        output_filename: None,
        vlm_key_prefix: Some(false),
        quant_mxfp: Some(false),
        import_k_quants: Some(false),
        native_qwen35_layout: None,
    };
    let out = work.join("output");
    fs::create_dir_all(&out).unwrap();
    let sentinel = out.join("model.safetensors");
    fs::write(&sentinel, b"sentinel").unwrap();

    // The first set states no split.tensors.count: split.count alone refuses it.
    for (dir, tensors_count) in [("bare", false), ("split", true)] {
        let parts = write_split_gguf(&work.join(dir), "tiny", &metadata, &tensors, tensors_count);
        match convert_gguf_to_safetensors(options(&parts[0], &out)).await {
            Ok(result) => panic!(
                "{dir}: convert read a lone split part: {} tensors",
                result.num_tensors
            ),
            Err(e) => assert_names_parts(&e.reason),
        }
        assert_eq!(fs::read(&sentinel).unwrap(), b"sentinel", "{dir}");
    }

    let merged = work.join("merged").join("tiny.gguf");
    fs::create_dir_all(merged.parent().unwrap()).unwrap();
    write_merged_gguf(&merged, &metadata, &tensors);
    let result = convert_gguf_to_safetensors(options(&merged, &work.join("merged-out")))
        .await
        .unwrap_or_else(|e| panic!("the merged file must convert: {}", e.reason));
    assert_eq!(result.num_tensors, 3);
    fs::remove_dir_all(&work).ok();
}

fn dense_parts(dir: &Path) -> GgufParts {
    let fixture = write_import_fixture("qwen35-dense-untied", dir);
    let parts = GgufParts::read(&fixture.main);
    fs::remove_file(&fixture.main).unwrap();
    parts
}

fn plan_of(path: &Path) -> Result<ImportPlan> {
    let mut gguf = parse_gguf(path)?;
    annotate_gguf_header(&mut gguf);
    native_import_plans(NativeGgufFamily::Qwen35, (path, &gguf), None).map(|(_, plan, _)| plan)
}

fn plan_err(path: &Path) -> String {
    match plan_of(path) {
        Ok(_) => panic!("{}: the plan must refuse", path.display()),
        Err(e) => e.reason,
    }
}

fn stop_ids_written(path: &Path, out: &Path) -> Option<Vec<u32>> {
    let plan = plan_of(path).unwrap_or_else(|e| panic!("{}", e.reason));
    let gguf = parse_gguf(path).unwrap();
    fs::create_dir_all(out).unwrap();
    write_gguf_assets(&plan, None, &gguf, out).unwrap();
    out.join("generation_config.json")
        .exists()
        .then(|| mlx_core::engine::persistence::parse_generation_defaults(out).eos_token_ids)
}

#[test]
fn header_eog_ids_join_generation_config() {
    let work = work_dir("eog");
    let src = work.join("src");
    fs::create_dir_all(&src).unwrap();
    let base = dense_parts(&src);
    let path = src.join("m.gguf");

    base.write(&path);
    assert_eq!(stop_ids_written(&path, &work.join("plain")), None);

    let mut eog = dense_parts(&src);
    eog.set(
        "tokenizer.ggml.eog_token_ids",
        GgufMetaValue::ArrayI32(vec![7, 9]),
    );
    eog.write(&path);
    assert_eq!(stop_ids_written(&path, &work.join("eog")), Some(vec![7, 9]));

    fs::write(
        src.join("generation_config.json"),
        r#"{"eos_token_id": 9, "temperature": 0.6}"#,
    )
    .unwrap();
    let out = work.join("merged");
    assert_eq!(stop_ids_written(&path, &out), Some(vec![9, 7]));
    let merged = read_json(&out.join("generation_config.json"));
    assert_eq!(merged["temperature"], serde_json::json!(0.6));
    fs::remove_file(src.join("generation_config.json")).unwrap();

    let mut vocab = dense_parts(&src);
    vocab.set(
        "tokenizer.ggml.tokens",
        GgufMetaValue::ArrayString(vec![
            "a".into(),
            "<|im_end|>".into(),
            "<|endoftext|>".into(),
        ]),
    );
    vocab.write(&path);
    assert_eq!(
        stop_ids_written(&path, &work.join("vocab")),
        Some(vec![2]),
        "Splash Qwen .stopTokens: <|endoftext|> stops decode"
    );

    for bad in [
        GgufMetaValue::ArrayString(vec!["7".into()]),
        GgufMetaValue::ArrayI32(Vec::new()),
        GgufMetaValue::ArrayI32(vec![-1]),
    ] {
        let mut parts = dense_parts(&src);
        parts.set("tokenizer.ggml.eog_token_ids", bad.clone());
        parts.write(&path);
        let text = plan_err(&path);
        assert!(
            text.contains("invalid GGUF metadata: tokenizer.ggml.eog_token_ids"),
            "{bad:?}: {text}"
        );
    }
    fs::remove_dir_all(&work).ok();
}

#[tokio::test]
async fn plan_refuses_unread_qwen35_tensors() {
    use GgufTensorType::*;
    let work = work_dir("unread");
    let src = work.join("src");
    fs::create_dir_all(&src).unwrap();
    let path = src.join("m.gguf");

    dense_parts(&src).write(&path);
    plan_of(&path).unwrap_or_else(|e| panic!("plain fixture: {}", e.reason));

    let mut bias = dense_parts(&src);
    bias.add_tensor("blk.1.attn_q.bias", &[512], F32);
    bias.write(&path);
    let text = plan_err(&path);
    assert!(
        text.contains("GGUF tensors this build cannot load: attn_q.bias (unused) in 1 layer"),
        "{text}"
    );
    let root = work.join("cache");
    let Err(e) = CheckpointSource::resolve_in(&path, NativeGgufFamily::Qwen35, Some(&root)).await
    else {
        panic!("native prepare loaded a GGUF with an unread bias");
    };
    assert!(
        e.reason.contains("attn_q.bias (unused) in 1 layer"),
        "{}",
        e.reason
    );
    assert_eq!(
        fs::read_dir(&root)
            .map(|d| d
                .filter(|e| !e
                    .as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with('.'))
                .count())
            .unwrap_or(0),
        0,
        "refused after a cache write"
    );

    type Edit = Box<dyn Fn(&mut GgufParts)>;
    let cases: Vec<(&str, Edit)> = vec![
        (
            "attn_q.weight (unused) in 1 layer",
            Box::new(|p| p.add_tensor("blk.0.attn_q.weight", &[256, 512], F32)),
        ),
        (
            "rope_freqs.weight (unused)",
            Box::new(|p| p.add_tensor("rope_freqs.weight", &[64], F32)),
        ),
        (
            "attn_norm.weight (unused) in 1 layer",
            Box::new(|p| p.add_tensor("blk.2.attn_norm.weight", &[256], F32)),
        ),
        (
            "is 1 but the header holds no inline MTP block",
            Box::new(|p| p.set("qwen35.nextn_predict_layers", GgufMetaValue::Uint32(1))),
        ),
    ];
    for (want, edit) in &cases {
        let mut parts = dense_parts(&src);
        edit(&mut parts);
        parts.write(&path);
        let text = plan_err(&path);
        assert!(text.contains(want), "{want}: {text}");
    }

    let mtp = |nextn: Option<u32>, extra: Option<&str>| {
        let mut parts = dense_parts(&src);
        parts.set("qwen35.block_count", GgufMetaValue::Uint32(3));
        if let Some(nextn) = nextn {
            parts.set("qwen35.nextn_predict_layers", GgufMetaValue::Uint32(nextn));
        }
        parts.add_tensor("blk.2.nextn.eh_proj.weight", &[512, 256], F32);
        for name in [
            "blk.2.nextn.enorm.weight",
            "blk.2.nextn.hnorm.weight",
            "blk.2.nextn.shared_head_norm.weight",
            "blk.2.attn_norm.weight",
        ] {
            parts.add_tensor(name, &[256], F32);
        }
        parts.add_tensor("blk.2.attn_q.weight", &[256, 512], F32);
        if let Some(extra) = extra {
            parts.add_tensor(extra, &[256], F32);
        }
        parts.write(&path);
    };
    mtp(Some(1), None);
    plan_of(&path).unwrap_or_else(|e| panic!("the MTP block is exempt: {}", e.reason));
    mtp(Some(1), Some("blk.3.attn_norm.weight"));
    let text = plan_err(&path);
    assert!(
        text.contains("attn_norm.weight (unused) in 1 layer"),
        "{text}"
    );
    mtp(None, None);
    let text = plan_err(&path);
    assert!(
        text.contains("is 0 but the header holds an inline MTP block at blk.2"),
        "{text}"
    );

    let moe_dir = work.join("moe");
    let moe = write_import_fixture("qwen35moe-3d-experts", &moe_dir);
    let mut moe_parts = GgufParts::read(&moe.main);
    moe_parts.add_tensor("blk.0.ffn_gate_up_exps.weight", &[256, 128, 2], F32);
    moe_parts.write(&moe.main);
    let mut gguf = parse_gguf(&moe.main).unwrap();
    annotate_gguf_header(&mut gguf);
    let Err(e) = native_import_plans(NativeGgufFamily::Qwen35Moe, (&moe.main, &gguf), None) else {
        panic!("the MoE plan read a fused gate_up stack");
    };
    assert!(
        e.reason
            .contains("ffn_gate_up_exps.weight (unused) in 1 layer"),
        "{}",
        e.reason
    );
    fs::remove_dir_all(&work).ok();
}

#[test]
fn qwen35_native_mmproj_preflight_and_vision_config_synthesis() {
    let work = work_dir("qwen35-mmproj");
    fs::create_dir_all(&work).unwrap();

    // Build a minimal Qwen3.5 dense GGUF from the existing import fixture.
    let src_dir = work.join("src");
    let fixture = write_import_fixture("qwen35-dense-untied", &src_dir);
    let main_path = fixture.main;

    // Without any sibling mmproj-*.gguf, preflight returns companion = None.
    let (parts_no_mm, mm_none) =
        native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35).unwrap();
    assert_eq!(parts_no_mm.len(), 1);
    assert!(mm_none.is_none());

    // Read the fixture's backbone embedding_length so projector width validation matches.
    let main_header = parse_gguf(&main_path).unwrap();
    let backbone_hidden = main_header
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|v| v.as_u64())
        .expect("qwen35-dense-untied must declare qwen35.embedding_length")
        as u32;

    // A mismatched-width projector (e.g. 27B projector beside a 9B backbone) must be ignored.
    let wrong_meta: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("clip".to_string()),
        ),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".to_string()),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(backbone_hidden + 128),
        ),
    ];
    let mm_wrong = src_dir.join("mmproj-wrong-BF16.gguf");
    fs::write(&mm_wrong, build_minimal_gguf(&wrong_meta, &[])).unwrap();
    let (_, mm_mismatch) = native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35).unwrap();
    assert!(
        mm_mismatch.is_none(),
        "mismatched projection_dim projector must not attach"
    );
    fs::remove_file(&mm_wrong).unwrap();

    // Write two matching Qwen3.5 mmproj companions (F16 and BF16); preflight should
    // pick BF16 (higher dtype tier).
    let mm_meta: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("clip".to_string()),
        ),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".to_string()),
        ),
        ("clip.vision.embedding_length", GgufMetaValue::Uint32(1152)),
        (
            "clip.vision.feed_forward_length",
            GgufMetaValue::Uint32(4304),
        ),
        (
            "clip.vision.attention.head_count",
            GgufMetaValue::Uint32(16),
        ),
        ("clip.vision.block_count", GgufMetaValue::Uint32(27)),
        ("clip.vision.patch_size", GgufMetaValue::Uint32(16)),
        ("clip.vision.spatial_merge_size", GgufMetaValue::Uint32(2)),
        ("clip.vision.image_size", GgufMetaValue::Uint32(768)),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(backbone_hidden),
        ),
    ];
    let mm_f16 = src_dir.join("mmproj-F16.gguf");
    let mm_bf16 = src_dir.join("mmproj-BF16.gguf");
    let mm_bytes = build_minimal_gguf(&mm_meta, &[]);
    fs::write(&mm_f16, &mm_bytes).unwrap();
    fs::write(&mm_bf16, &mm_bytes).unwrap();

    let (_, mm_picked) = native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35).unwrap();
    let mm_picked = mm_picked.expect("should discover qwen35 mmproj companion");
    assert_eq!(
        mm_picked.file_name().and_then(|s| s.to_str()),
        Some("mmproj-BF16.gguf")
    );

    // Two matching projectors at the same best dtype tier must fail closed.
    let mm_bf16_dup = src_dir.join("mmproj-alt-BF16.gguf");
    fs::write(&mm_bf16_dup, &mm_bytes).unwrap();
    let err = native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35)
        .expect_err("ambiguous tie at same dtype tier must fail closed");
    assert!(
        err.reason.contains("Ambiguous Qwen3.5 mmproj"),
        "unexpected error: {}",
        err.reason
    );
    fs::remove_file(&mm_bf16_dup).unwrap();

    // Verify write_gguf_assets synthesizes vision_config into config.json.
    let out_dir = work.join("assets");
    fs::create_dir_all(&out_dir).unwrap();
    let planned = plan_like_prepare(&main_path, true, Some((&mm_picked, "mmproj.safetensors")));
    let (comp_gguf, comp_plan) = planned
        .companion
        .as_ref()
        .expect("companion plan must be present");
    write_gguf_assets(
        &planned.plan,
        Some((comp_plan, comp_gguf)),
        &planned.gguf,
        &out_dir,
    )
    .unwrap();

    let cfg = read_json(&out_dir.join("config.json"));
    let vc = cfg
        .get("vision_config")
        .and_then(|v| v.as_object())
        .expect("vision_config must be synthesized from mmproj");
    assert_eq!(vc.get("hidden_size").and_then(|v| v.as_u64()), Some(1152));
    assert_eq!(
        vc.get("intermediate_size").and_then(|v| v.as_u64()),
        Some(4304)
    );
    assert_eq!(vc.get("num_heads").and_then(|v| v.as_u64()), Some(16));
    assert_eq!(vc.get("depth").and_then(|v| v.as_u64()), Some(27));
    assert_eq!(vc.get("patch_size").and_then(|v| v.as_u64()), Some(16));
    assert_eq!(
        vc.get("spatial_merge_size").and_then(|v| v.as_u64()),
        Some(2)
    );
    assert_eq!(vc.get("image_size").and_then(|v| v.as_u64()), Some(768));
    assert_eq!(
        vc.get("out_hidden_size").and_then(|v| v.as_u64()),
        Some(u64::from(backbone_hidden))
    );

    fs::remove_dir_all(&work).ok();
}

#[test]
fn qwen35_mmproj_filename_matching_and_dotted_discovery() {
    use mlx_core::utils::gguf::is_qwen3vl_mmproj_filename;

    // Filename predicate accepts both `mmproj-*.gguf` and `*.mmproj-*.gguf` (case-insensitive).
    assert!(is_qwen3vl_mmproj_filename(
        "mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf"
    ));
    assert!(is_qwen3vl_mmproj_filename(
        "Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf"
    ));
    assert!(is_qwen3vl_mmproj_filename(
        "qwen-image-2.1-pe-i2i.MMPROJ-F16.GGUF"
    ));
    // Unrelated `.gguf` and non-`.gguf` files are rejected.
    assert!(!is_qwen3vl_mmproj_filename(
        "Qwen-Image-2.1-PE-I2I-Q4_K_M.gguf"
    ));
    assert!(!is_qwen3vl_mmproj_filename("model-mmproj-bf16.gguf"));
    assert!(!is_qwen3vl_mmproj_filename("mmproj-bf16.safetensors"));
    assert!(!is_qwen3vl_mmproj_filename("model.mmproj-bf16.bin"));

    // End-to-end discovery finds `*.mmproj-*.gguf` beside a Qwen3.5 GGUF and ignores unrelated `.gguf`.
    let work = work_dir("qwen35-mmproj-dotted");
    let src_dir = work.join("src");
    let fixture = write_import_fixture("qwen35-dense-untied", &src_dir);
    let main_path = fixture.main;
    let main_header = parse_gguf(&main_path).unwrap();
    let backbone_hidden = main_header
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|v| v.as_u64())
        .expect("qwen35-dense-untied must declare qwen35.embedding_length")
        as u32;

    let mm_meta: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("clip".to_string()),
        ),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".to_string()),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(backbone_hidden),
        ),
    ];
    let mm_bytes = build_minimal_gguf(&mm_meta, &[]);

    // Unrelated GGUF with valid projector metadata must NOT be picked when its filename does not match.
    let unrelated = src_dir.join("Qwen-Image-2.1-PE-I2I-BF16.gguf");
    fs::write(&unrelated, &mm_bytes).unwrap();
    let (_, mm_none) = native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35).unwrap();
    assert!(
        mm_none.is_none(),
        "unrelated .gguf filename must not be discovered as mmproj"
    );

    // Dotted `*.mmproj-*.gguf` IS discovered.
    let dotted = src_dir.join("Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf");
    fs::write(&dotted, &mm_bytes).unwrap();
    let (_, mm_found) = native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35).unwrap();
    assert_eq!(
        mm_found
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str()),
        Some("Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf")
    );

    fs::remove_dir_all(&work).ok();
}

#[test]
fn qwen35_mmproj_explicit_path_resolves_same_tier_tie_and_rejects_invalid() {
    let work = work_dir("qwen35-mmproj-explicit");
    let src_dir = work.join("src");
    let fixture = write_import_fixture("qwen35-dense-untied", &src_dir);
    let main_path = fixture.main;
    let main_header = parse_gguf(&main_path).unwrap();
    let backbone_hidden = main_header
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|v| v.as_u64())
        .expect("qwen35-dense-untied must declare qwen35.embedding_length")
        as u32;

    let mm_meta: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("clip".to_string()),
        ),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".to_string()),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(backbone_hidden),
        ),
    ];
    let mm_bytes = build_minimal_gguf(&mm_meta, &[]);

    // Put TWO valid same-tier BF16 projectors in the same directory.
    let prefixed = src_dir.join("mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf");
    let dotted = src_dir.join("Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf");
    fs::write(&prefixed, &mm_bytes).unwrap();
    fs::write(&dotted, &mm_bytes).unwrap();

    // Auto-discovery must fail closed on the same-tier BF16 tie.
    let err = native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35)
        .expect_err("auto-discovery must fail on two same-tier BF16 projectors");
    assert!(
        err.reason.contains("Ambiguous Qwen3.5 mmproj"),
        "unexpected auto-discovery error: {}",
        err.reason
    );

    // Explicit mmproj_path selects the exact requested projector without failing on the sibling tie.
    let (_, chosen_prefixed) =
        native_gguf_preflight_with_mmproj(&main_path, NativeGgufFamily::Qwen35, Some(&prefixed))
            .expect("explicit prefixed mmproj should succeed");
    assert_eq!(
        chosen_prefixed.as_deref(),
        Some(prefixed.canonicalize().unwrap().as_path())
    );

    let (_, chosen_dotted) =
        native_gguf_preflight_with_mmproj(&main_path, NativeGgufFamily::Qwen35, Some(&dotted))
            .expect("explicit dotted mmproj should succeed");
    assert_eq!(
        chosen_dotted.as_deref(),
        Some(dotted.canonicalize().unwrap().as_path())
    );

    // Missing explicit mmproj returns a clear error.
    let missing = src_dir.join("missing-mmproj.gguf");
    let missing_err =
        native_gguf_preflight_with_mmproj(&main_path, NativeGgufFamily::Qwen35, Some(&missing))
            .expect_err("missing explicit mmproj must fail");
    assert!(
        missing_err.reason.contains("does not exist"),
        "unexpected missing mmproj error: {}",
        missing_err.reason
    );

    // Invalid explicit mmproj (mismatched projection_dim) returns a clear error.
    let wrong_meta: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("clip".to_string()),
        ),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".to_string()),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(backbone_hidden + 128),
        ),
    ];
    let wrong = src_dir.join("mmproj-wrong-BF16.gguf");
    fs::write(&wrong, build_minimal_gguf(&wrong_meta, &[])).unwrap();
    let invalid_err =
        native_gguf_preflight_with_mmproj(&main_path, NativeGgufFamily::Qwen35, Some(&wrong))
            .expect_err("mismatched projection_dim explicit mmproj must fail");
    assert!(
        invalid_err.reason.contains("Invalid Qwen3.5 mmproj"),
        "unexpected invalid mmproj error: {}",
        invalid_err.reason
    );

    fs::remove_dir_all(&work).ok();
}

#[test]
fn qwen35_mmproj_disable_vision_skips_sibling_discovery_and_rejects_conflict() {
    let work = work_dir("qwen35-mmproj-disable-vision");
    let src_dir = work.join("src");
    let fixture = write_import_fixture("qwen35-dense-untied", &src_dir);
    let main_path = fixture.main;
    let main_header = parse_gguf(&main_path).unwrap();
    let backbone_hidden = main_header
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|v| v.as_u64())
        .expect("qwen35-dense-untied must declare qwen35.embedding_length")
        as u32;

    let mm_meta: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("clip".to_string()),
        ),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".to_string()),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(backbone_hidden),
        ),
    ];
    let mm_bytes = build_minimal_gguf(&mm_meta, &[]);

    // Put TWO valid same-tier BF16 projectors in the flat folder (simulating PE-T2I + PE-I2I).
    let proj_a = src_dir.join("mmproj-Qwen-Image-2.1-PE-T2I-BF16.gguf");
    let proj_b = src_dir.join("mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf");
    fs::write(&proj_a, &mm_bytes).unwrap();
    fs::write(&proj_b, &mm_bytes).unwrap();

    // Auto-discovery still fails closed on the tie.
    native_gguf_preflight(&main_path, NativeGgufFamily::Qwen35)
        .expect_err("auto-discovery must fail on two same-tier BF16 projectors");

    // disable_vision = true skips sibling discovery cleanly and returns companion = None.
    let (parts, companion) =
        native_gguf_preflight_with_vision_options(&main_path, NativeGgufFamily::Qwen35, None, true)
            .expect("disable_vision=true must skip sibling mmproj discovery cleanly");
    assert_eq!(parts.len(), 1);
    assert!(
        companion.is_none(),
        "disable_vision=true must return companion = None"
    );

    // disable_vision = true with an explicit mmproj_path must fail with a clear conflict error.
    let conflict_err = native_gguf_preflight_with_vision_options(
        &main_path,
        NativeGgufFamily::Qwen35,
        Some(&proj_a),
        true,
    )
    .expect_err("disable_vision=true + explicit mmproj_path must fail");
    assert!(
        conflict_err.reason.contains("disableVision") && conflict_err.reason.contains("mmprojPath"),
        "unexpected conflict error: {}",
        conflict_err.reason
    );

    fs::remove_dir_all(&work).ok();
}

#[test]
fn qwen35_non_native_mxfp8_linear_attn_rejected_at_header_preflight() {
    use std::collections::HashMap;

    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GgufMetaValue::String("qwen35".to_string()),
    );
    let gguf = GgufFile {
        version: 3,
        tensor_count: 1,
        metadata,
        tensors: vec![GgufTensorInfo {
            name: "blk.0.attn_gate.weight".to_string(),
            n_dims: 2,
            dims: vec![64, 64],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        }],
        data_offset: 0,
        alignment: 32,
    };
    // Non-native Qwen3.5 GGUF with MXFP8 linear_attn.in_proj_z.weight MUST fail preflight
    // so dense head reinterleave can never reorder packed codes without reordering scales.
    let err = plan_gguf_import(
        &gguf,
        Path::new("qwen35.gguf"),
        &ImportOptions::default(),
        OutputRole::Primary,
    )
    .unwrap_err();
    assert!(
        err.reason.contains("MXFP8") && err.reason.contains("linear_attn.in_proj_z.weight"),
        "unexpected preflight error: {err}"
    );
    // Native layout bypasses the non-native head-reinterleave fixup.
    assert!(qwen35_mxfp8_dense_fixup_target(&gguf).is_some());

    // Preserved non-engram MXFP8 combined with `--quantize` MUST fail preflight so
    // config.json never drops the explicit `mxfp8` profile for skipped packed tensors.
    let mut attn_q_gguf = gguf;
    attn_q_gguf.tensors[0].name = "blk.0.attn_q.weight".to_string();
    let q_opts = ImportOptions {
        quantize: true,
        native_qwen35_layout: true,
        ..ImportOptions::default()
    };
    let q_err = plan_gguf_import(
        &attn_q_gguf,
        Path::new("qwen35.gguf"),
        &q_opts,
        OutputRole::Primary,
    )
    .unwrap_err();
    assert!(
        q_err.reason.contains("MXFP8") && q_err.reason.contains("--quantize"),
        "unexpected --quantize preflight error: {q_err}"
    );
}

#[tokio::test]
async fn inkling2_mmproj_q8_0_plan_f32_preservation_and_text_only_fallback() {
    use std::collections::HashMap;

    let make_mmproj = |tensors: Vec<GgufTensorInfo>| -> GgufFile {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("clip".to_string()),
        );
        metadata.insert(
            "clip.vision.projector_type".to_string(),
            GgufMetaValue::String("inkling2v".to_string()),
        );
        GgufFile {
            version: 3,
            tensor_count: tensors.len() as u64,
            metadata,
            tensors,
            data_offset: 0,
            alignment: 32,
        }
    };

    // 1. Valid mmproj-Q8_0: F32 1D norms/biases/patch_embd + 2D Q8_0 matrices with cols % 32 == 0.
    let valid_q8 = make_mmproj(vec![
        GgufTensorInfo {
            name: "v.patch_embd.weight".to_string(),
            n_dims: 4,
            dims: vec![20, 20, 3, 64],
            tensor_type: GgufTensorType::F32,
            offset: 0,
        },
        GgufTensorInfo {
            name: "v.pre_ln.weight".to_string(),
            n_dims: 1,
            dims: vec![64],
            tensor_type: GgufTensorType::F32,
            offset: 0,
        },
        GgufTensorInfo {
            name: "v.blk.0.attn_q.weight".to_string(),
            n_dims: 2,
            dims: vec![64, 64],
            tensor_type: GgufTensorType::Q8_0,
            offset: 0,
        },
        GgufTensorInfo {
            name: "mm.1.weight".to_string(),
            n_dims: 2,
            dims: vec![128, 64],
            tensor_type: GgufTensorType::Q8_0,
            offset: 0,
        },
    ]);
    let opts = ImportOptions {
        dtype: Some(DType::BFloat16),
        import_k_quants: true,
        ..Default::default()
    };
    let plan = plan_gguf_import(
        &valid_q8,
        Path::new("mmproj-Q8_0.gguf"),
        &opts,
        OutputRole::Companion {
            filename: "vision.safetensors".to_string(),
        },
    )
    .expect("Inkling2 mmproj-Q8_0 with aligned 2D Q8_0 matrices must be accepted");
    assert!(
        plan.preserve_dtype_keys
            .contains("vision_tower.patch_embed.weight"),
        "F32 patch_embed must be preserved in preserve_dtype_keys"
    );
    assert!(
        plan.preserve_dtype_keys
            .contains("vision_tower.pre_ln.weight"),
        "F32 pre_ln.weight must be preserved in preserve_dtype_keys"
    );
    assert!(
        !plan
            .preserve_dtype_keys
            .contains("vision_tower.blocks.0.attn.q_proj.weight"),
        "Q8_0 weight is not F32"
    );

    // 2. Unsupported Q4_0, Q4_K, unaligned Q8_0 (cols % 32 != 0), and 1D Q8_0 are all rejected.
    let bad_cases: [(&str, Vec<u64>, GgufTensorType); 4] = [
        ("v.blk.0.attn_q.weight", vec![64, 64], GgufTensorType::Q4_0),
        ("v.blk.0.attn_q.weight", vec![256, 64], GgufTensorType::Q4K),
        ("v.patch_embd.weight", vec![1200, 64], GgufTensorType::Q8_0),
        ("v.pre_ln.weight", vec![64], GgufTensorType::Q8_0),
    ];
    for (name, dims, ty) in bad_cases {
        let bad = make_mmproj(vec![GgufTensorInfo {
            name: name.to_string(),
            n_dims: dims.len() as u32,
            dims,
            tensor_type: ty,
            offset: 0,
        }]);
        let err = plan_gguf_import(
            &bad,
            Path::new("mmproj-bad.gguf"),
            &opts,
            OutputRole::Companion {
                filename: "vision.safetensors".to_string(),
            },
        )
        .expect_err("unsupported mmproj tensor must fail planning");
        assert!(
            err.reason.contains("Inkling2 vision projector"),
            "unexpected error for {name} ({ty:?}): {err}"
        );
    }

    // 3. End-to-end CheckpointSource / prepare_gguf_assets_in soft fallback on unsupported Q4_0 mmproj
    //    and corrupt/ambiguous sibling mmproj files.
    let work = work_dir("inkling2-mmproj-fallback");
    let src = work.join("src");
    let cache = work.join("cache");
    fs::create_dir_all(&src).unwrap();
    let main_path = src.join("inkling2.gguf");
    let main_bytes = {
        let mut b = Vec::new();
        let main_meta: Vec<(&str, GgufMetaValue)> = vec![
            (
                "general.architecture",
                GgufMetaValue::String("inkling2".to_string()),
            ),
            ("inkling2.embedding_length", GgufMetaValue::Uint32(64)),
            ("inkling2.block_count", GgufMetaValue::Uint32(1)),
            ("inkling2.attention.head_count", GgufMetaValue::Uint32(2)),
            ("inkling2.attention.head_count_kv", GgufMetaValue::Uint32(2)),
            ("inkling2.attention.key_length", GgufMetaValue::Uint32(32)),
            ("inkling2.feed_forward_length", GgufMetaValue::Uint32(64)),
        ];
        let mut tmp = Vec::new();
        tmp.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        tmp.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        tmp.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        tmp.extend_from_slice(&(main_meta.len() as u64).to_le_bytes());
        for (k, v) in &main_meta {
            tmp.extend_from_slice(&(k.len() as u64).to_le_bytes());
            tmp.extend_from_slice(k.as_bytes());
            match v {
                GgufMetaValue::String(s) => {
                    tmp.extend_from_slice(&8u32.to_le_bytes());
                    tmp.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    tmp.extend_from_slice(s.as_bytes());
                }
                GgufMetaValue::Uint32(n) => {
                    tmp.extend_from_slice(&4u32.to_le_bytes());
                    tmp.extend_from_slice(&n.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        // token_embd.weight [64, 4] F32
        let tname = "token_embd.weight";
        tmp.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        tmp.extend_from_slice(tname.as_bytes());
        tmp.extend_from_slice(&2u32.to_le_bytes());
        tmp.extend_from_slice(&64u64.to_le_bytes());
        tmp.extend_from_slice(&4u64.to_le_bytes());
        tmp.extend_from_slice(&(GgufTensorType::F32 as u32).to_le_bytes());
        tmp.extend_from_slice(&0u64.to_le_bytes());
        tmp.resize(tmp.len().next_multiple_of(32), 0);
        tmp.extend(std::iter::repeat_n(0u8, 64 * 4 * 4));
        b.extend_from_slice(&tmp);
        b
    };
    fs::write(&main_path, &main_bytes).unwrap();

    // Write an unsupported Q4_0 mmproj companion beside inkling2.gguf.
    let bad_mmproj_path = src.join("mmproj-Q4_0.gguf");
    {
        let mut b = Vec::new();
        let meta = [
            ("general.architecture", "clip"),
            ("clip.vision.projector_type", "inkling2v"),
        ];
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, s) in meta {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        let tname = "v.blk.0.attn_q.weight";
        b.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        b.extend_from_slice(tname.as_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&64u64.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&(GgufTensorType::Q4_0 as u32).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend(std::iter::repeat_n(0u8, (64 * 4 / 32) * 18));
        fs::write(&bad_mmproj_path, &b).unwrap();
    }
    // Also place a corrupt sibling mmproj file in the same directory; preflight must skip it.
    let corrupt_mmproj_path = src.join("mmproj-corrupt.gguf");
    fs::write(&corrupt_mmproj_path, b"NOT_A_GGUF_FILE").unwrap();

    let ckpt = prepare_gguf_assets_in(&main_path, NativeGgufFamily::Inkling2, &cache)
        .await
        .expect("unsupported Q4_0 mmproj + corrupt sibling must fall back to text-only");
    assert!(
        ckpt.companion.is_none(),
        "unsupported companion must be dropped"
    );
    assert!(
        ckpt.plans.1.is_none(),
        "unsupported companion plan must be None"
    );
    let source_json = read_json(&ckpt.asset_dir.join("gguf-source.json"));
    assert!(
        source_json["companion"].is_null(),
        "gguf-source.json must record null companion after text-only fallback"
    );
    mlx_core::utils::gguf::native_gguf_unlease_in_use(&ckpt.asset_dir);

    // Ambiguous same-tier mmproj files also degrade cleanly to `None` in preflight.
    fs::remove_file(&bad_mmproj_path).unwrap();
    fs::remove_file(&corrupt_mmproj_path).unwrap();
    let make_valid_mmproj_bytes = || {
        let mut b = Vec::new();
        let meta = [
            ("general.architecture", "clip"),
            ("clip.vision.projector_type", "inkling2v"),
        ];
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, s) in meta {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        let tname = "v.pre_ln.weight";
        b.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        b.extend_from_slice(tname.as_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&16u64.to_le_bytes());
        b.extend_from_slice(&(GgufTensorType::F32 as u32).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend(std::iter::repeat_n(0u8, 16 * 4));
        b
    };
    let mm_bytes = make_valid_mmproj_bytes();
    fs::write(src.join("mmproj-a-BF16.gguf"), &mm_bytes).unwrap();
    fs::write(src.join("mmproj-b-BF16.gguf"), &mm_bytes).unwrap();
    let (_parts, amb_companion) = native_gguf_preflight(&main_path, NativeGgufFamily::Inkling2)
        .expect("ambiguous Inkling2 mmproj must degrade cleanly instead of erroring");
    assert!(amb_companion.is_none(), "ambiguous mmproj must return None");

    fs::remove_dir_all(&work).ok();
}

#[test]
fn refuse_unread_qwen3_tensors_rejects_unbounded_and_invalid_block_count() {
    use std::collections::HashMap;

    let make_gguf = |block_count: Option<GgufMetaValue>| {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen3".to_string()),
        );
        if let Some(bc) = block_count {
            metadata.insert("qwen3.block_count".to_string(), bc);
        }
        GgufFile {
            version: 3,
            tensor_count: 1,
            metadata,
            tensors: vec![GgufTensorInfo {
                name: "blk.0.attn_q.weight".to_string(),
                n_dims: 2,
                dims: vec![64, 64],
                tensor_type: GgufTensorType::F32,
                offset: 0,
            }],
            data_offset: 0,
            alignment: 32,
        }
    };

    for (tag, bad) in [
        ("missing", None),
        ("zero", Some(GgufMetaValue::Uint32(0))),
        ("neg_i32", Some(GgufMetaValue::Int32(-1))),
        ("neg_i64", Some(GgufMetaValue::Int64(-4))),
        ("non_int", Some(GgufMetaValue::String("2".to_string()))),
        (
            "over_cap",
            Some(GgufMetaValue::Uint64(GGUF_MAX_BLOCK_COUNT + 1)),
        ),
        ("u32_max", Some(GgufMetaValue::Uint32(u32::MAX))),
        ("billion", Some(GgufMetaValue::Uint64(1_000_000_000))),
    ] {
        let gguf = make_gguf(bad);
        let err = refuse_unread_qwen3_tensors(&gguf)
            .expect_err("invalid/unbounded qwen3.block_count must fail");
        assert!(
            err.reason.contains("qwen3.block_count"),
            "unexpected error ({tag}): {}",
            err.reason
        );
    }

    let valid = make_gguf(Some(GgufMetaValue::Uint32(1)));
    refuse_unread_qwen3_tensors(&valid).expect("valid block_count=1 must pass");
}

#[test]
fn qwen3_and_qwen3_moe_sidecar_config_layer_count_validation() {
    use std::collections::HashMap;

    let make_two_layer_gguf = |arch: &str, block_count_key: &str, has_output_weight: bool| {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String(arch.to_string()),
        );
        metadata.insert(block_count_key.to_string(), GgufMetaValue::Uint32(2));
        let mut tensors = vec![
            GgufTensorInfo {
                name: "blk.0.attn_q.weight".to_string(),
                n_dims: 2,
                dims: vec![64, 64],
                tensor_type: GgufTensorType::F32,
                offset: 0,
            },
            GgufTensorInfo {
                name: "blk.1.attn_q.weight".to_string(),
                n_dims: 2,
                dims: vec![64, 64],
                tensor_type: GgufTensorType::F32,
                offset: 0,
            },
        ];
        if has_output_weight {
            tensors.push(GgufTensorInfo {
                name: "output.weight".to_string(),
                n_dims: 2,
                dims: vec![64, 64],
                tensor_type: GgufTensorType::F32,
                offset: 0,
            });
        }
        GgufFile {
            version: 3,
            tensor_count: tensors.len() as u64,
            metadata,
            tensors,
            data_offset: 0,
            alignment: 32,
        }
    };

    let work = work_dir("qwen3-sidecar-layers");
    fs::create_dir_all(&work).unwrap();
    let cfg_path = work.join("config.json");
    let gguf_path = work.join("model.gguf");

    // 1. Dense Qwen3 (`qwen3.block_count = 2`).
    let dense_untied = make_two_layer_gguf("qwen3", "qwen3.block_count", true);
    let dense_tied = make_two_layer_gguf("qwen3", "qwen3.block_count", false);
    for (tag, body, want_key, want_val) in [
        (
            "fewer",
            r#"{"num_hidden_layers": 1}"#,
            "num_hidden_layers",
            "1",
        ),
        (
            "more",
            r#"{"num_hidden_layers": 3}"#,
            "num_hidden_layers",
            "3",
        ),
        (
            "zero",
            r#"{"num_hidden_layers": 0}"#,
            "num_hidden_layers",
            "0",
        ),
        ("missing", r#"{}"#, "num_hidden_layers", "missing"),
        (
            "null",
            r#"{"num_hidden_layers": null}"#,
            "num_hidden_layers",
            "null",
        ),
        (
            "null_masks_num_layers_alias",
            r#"{"num_hidden_layers": null, "num_layers": 2}"#,
            "num_hidden_layers",
            "null",
        ),
        (
            "null_masks_camel_alias",
            r#"{"num_hidden_layers": null, "numLayers": 2}"#,
            "num_hidden_layers",
            "null",
        ),
        (
            "null_num_layers_masks_camel_alias",
            r#"{"num_layers": null, "numLayers": 2}"#,
            "num_layers",
            "null",
        ),
        (
            "string",
            r#"{"num_hidden_layers": "2"}"#,
            "num_hidden_layers",
            "\"2\"",
        ),
        (
            "float",
            r#"{"num_hidden_layers": 2.0}"#,
            "num_hidden_layers",
            "2.0",
        ),
        (
            "negative",
            r#"{"num_hidden_layers": -2}"#,
            "num_hidden_layers",
            "-2",
        ),
        (
            "alias_num_layers_fewer",
            r#"{"num_layers": 1}"#,
            "num_layers",
            "1",
        ),
        ("alias_camel_more", r#"{"numLayers": 3}"#, "numLayers", "3"),
        ("non_object", r#"[]"#, "num_hidden_layers", "[]"),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let err = plan_gguf_import(
            &dense_untied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .expect_err(&format!(
            "dense qwen3 stale/invalid config ({tag}) must fail"
        ));
        assert!(
            err.reason.contains(want_key)
                && err.reason.contains(want_val)
                && err.reason.contains("qwen3.block_count")
                && err.reason.contains("(2)"),
            "unexpected dense error ({tag}): {}",
            err.reason
        );
    }

    // Untied dense GGUF (`output.weight` present): omitted / false accepted, true rejected.
    for (tag, body) in [
        (
            "num_hidden_layers_omitted_tie",
            r#"{"num_hidden_layers": 2}"#,
        ),
        (
            "num_hidden_layers_false_tie",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": false}"#,
        ),
        (
            "camel_false_tie",
            r#"{"num_hidden_layers": 2, "tieWordEmbeddings": false}"#,
        ),
        ("num_layers", r#"{"num_layers": 2}"#),
        ("numLayers", r#"{"numLayers": 2}"#),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let plan = plan_gguf_import(
            &dense_untied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .unwrap_or_else(|e| panic!("dense untied matching config ({tag}) must pass: {e}"));
        assert!(plan.config.is_some());
        assert!(!plan.tie_word_embeddings, "{tag}");
    }

    for (tag, body, want_output_mention) in [
        (
            "untied_with_tie_true",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": true}"#,
            true,
        ),
        (
            "untied_with_camel_tie_true",
            r#"{"num_hidden_layers": 2, "tieWordEmbeddings": true}"#,
            true,
        ),
        (
            "untied_with_null_fallback_camel_true",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": null, "tieWordEmbeddings": true}"#,
            true,
        ),
        (
            "untied_with_non_bool_tie",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": "false"}"#,
            false,
        ),
        (
            "untied_with_non_bool_camel_tie",
            r#"{"num_hidden_layers": 2, "tieWordEmbeddings": 1}"#,
            false,
        ),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let err = plan_gguf_import(
            &dense_untied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .expect_err(&format!("dense untied conflicting tie ({tag}) must fail"));
        assert!(
            err.reason.contains("tie_word_embeddings")
                && (!want_output_mention || err.reason.contains("output.weight")),
            "unexpected dense untied tie error ({tag}): {}",
            err.reason
        );
    }

    // Tied dense GGUF (`output.weight` absent): true / camelCase true accepted, false / omitted rejected.
    for (tag, body) in [
        (
            "tied_with_tie_true",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": true}"#,
        ),
        (
            "tied_with_camel_tie_true",
            r#"{"num_hidden_layers": 2, "tieWordEmbeddings": true}"#,
        ),
        (
            "tied_with_null_fallback_camel_true",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": null, "tieWordEmbeddings": true}"#,
        ),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let plan = plan_gguf_import(
            &dense_tied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .unwrap_or_else(|e| panic!("dense tied matching config ({tag}) must pass: {e}"));
        assert!(plan.config.is_some());
        assert!(plan.tie_word_embeddings, "{tag}");
    }

    for (tag, body) in [
        ("tied_with_tie_omitted", r#"{"num_hidden_layers": 2}"#),
        (
            "tied_with_tie_false",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": false}"#,
        ),
        (
            "tied_with_camel_tie_false",
            r#"{"num_hidden_layers": 2, "tieWordEmbeddings": false}"#,
        ),
        (
            "tied_with_tie_null",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": null}"#,
        ),
        (
            "tied_with_snake_false_overriding_camel_true",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": false, "tieWordEmbeddings": true}"#,
        ),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let err = plan_gguf_import(
            &dense_tied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .expect_err(&format!("dense tied conflicting tie ({tag}) must fail"));
        assert!(
            err.reason.contains("tie_word_embeddings") && err.reason.contains("output.weight"),
            "unexpected dense tied tie error ({tag}): {}",
            err.reason
        );
    }

    // 2. Qwen3-MoE (`qwen3moe.block_count = 2`).
    let moe_untied = make_two_layer_gguf("qwen3moe", "qwen3moe.block_count", true);
    let moe_tied = make_two_layer_gguf("qwen3moe", "qwen3moe.block_count", false);
    for (tag, body, want_val) in [
        ("fewer", r#"{"num_hidden_layers": 1}"#, "1"),
        ("more", r#"{"num_hidden_layers": 3}"#, "3"),
        ("zero", r#"{"num_hidden_layers": 0}"#, "0"),
        ("missing", r#"{}"#, "missing"),
        ("unsupported_alias", r#"{"num_layers": 2}"#, "missing"),
        ("null", r#"{"num_hidden_layers": null}"#, "null"),
        ("string", r#"{"num_hidden_layers": "2"}"#, "\"2\""),
        ("float", r#"{"num_hidden_layers": 2.0}"#, "2.0"),
        ("negative", r#"{"num_hidden_layers": -2}"#, "-2"),
        ("non_object", r#"[]"#, "[]"),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let err = plan_gguf_import(
            &moe_untied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .expect_err(&format!("qwen3moe stale/invalid config ({tag}) must fail"));
        assert!(
            err.reason.contains("num_hidden_layers")
                && err.reason.contains(want_val)
                && err.reason.contains("qwen3moe.block_count")
                && err.reason.contains("(2)"),
            "unexpected qwen3moe error ({tag}): {}",
            err.reason
        );
    }

    // Untied Qwen3-MoE (`output.weight` present): omitted / false accepted, true / non-bool rejected.
    for (tag, body) in [
        ("omitted_tie", r#"{"num_hidden_layers": 2}"#),
        (
            "false_tie",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": false}"#,
        ),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let moe_plan = plan_gguf_import(
            &moe_untied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .unwrap_or_else(|e| panic!("qwen3moe untied matching config ({tag}) must pass: {e}"));
        assert!(moe_plan.config.is_some());
        assert!(!moe_plan.tie_word_embeddings, "{tag}");
    }

    for (tag, body, want_output_mention) in [
        (
            "untied_with_tie_true",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": true}"#,
            true,
        ),
        (
            "untied_with_tie_null",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": null}"#,
            false,
        ),
        (
            "untied_with_non_bool_tie",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": "false"}"#,
            false,
        ),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let err = plan_gguf_import(
            &moe_untied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .expect_err(&format!(
            "qwen3moe untied conflicting tie ({tag}) must fail"
        ));
        assert!(
            err.reason.contains("tie_word_embeddings")
                && (!want_output_mention || err.reason.contains("output.weight")),
            "unexpected qwen3moe untied tie error ({tag}): {}",
            err.reason
        );
    }

    // Tied Qwen3-MoE (`output.weight` absent): true accepted, false / omitted / camelCase rejected.
    fs::write(
        &cfg_path,
        r#"{"num_hidden_layers": 2, "tie_word_embeddings": true}"#,
    )
    .unwrap();
    let moe_tied_plan = plan_gguf_import(
        &moe_tied,
        &gguf_path,
        &ImportOptions::default(),
        OutputRole::Primary,
    )
    .expect("qwen3moe tied matching config must pass");
    assert!(moe_tied_plan.config.is_some());
    assert!(moe_tied_plan.tie_word_embeddings);

    for (tag, body, want_output_mention) in [
        ("tied_with_tie_omitted", r#"{"num_hidden_layers": 2}"#, true),
        (
            "tied_with_tie_false",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": false}"#,
            true,
        ),
        (
            "tied_with_camel_only",
            r#"{"num_hidden_layers": 2, "tieWordEmbeddings": true}"#,
            true,
        ),
        (
            "tied_with_tie_null",
            r#"{"num_hidden_layers": 2, "tie_word_embeddings": null}"#,
            false,
        ),
    ] {
        fs::write(&cfg_path, body).unwrap();
        let err = plan_gguf_import(
            &moe_tied,
            &gguf_path,
            &ImportOptions::default(),
            OutputRole::Primary,
        )
        .expect_err(&format!("qwen3moe tied conflicting tie ({tag}) must fail"));
        assert!(
            err.reason.contains("tie_word_embeddings")
                && (!want_output_mention || err.reason.contains("output.weight")),
            "unexpected qwen3moe tied tie error ({tag}): {}",
            err.reason
        );
    }

    // 3. Explicit `--config-dir` with a stale config also fails closed for both families.
    let stale_dir = work.join("stale-config-dir");
    fs::create_dir_all(&stale_dir).unwrap();
    fs::write(stale_dir.join("config.json"), r#"{"num_hidden_layers": 1}"#).unwrap();
    let stale_opts = ImportOptions {
        config_source_dir: Some(stale_dir),
        ..Default::default()
    };
    let dense_err = plan_gguf_import(&dense_untied, &gguf_path, &stale_opts, OutputRole::Primary)
        .expect_err("dense --config-dir stale config must fail");
    assert!(
        dense_err.reason.contains("qwen3.block_count"),
        "{}",
        dense_err.reason
    );
    let moe_err = plan_gguf_import(&moe_untied, &gguf_path, &stale_opts, OutputRole::Primary)
        .expect_err("qwen3moe --config-dir stale config must fail");
    assert!(
        moe_err.reason.contains("qwen3moe.block_count"),
        "{}",
        moe_err.reason
    );

    fs::remove_dir_all(&work).ok();
}
