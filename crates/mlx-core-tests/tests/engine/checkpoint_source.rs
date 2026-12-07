mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};

    use mlx_core::array::DType;
    use mlx_core::engine::checkpoint_source::{
        CheckpointSource, GGUF_SOURCE_FILE, is_clairic_fp32_norm_hf_key, read_gguf_source_json,
    };
    #[cfg(unix)]
    use mlx_core::test_support::sweep_until_removed;
    #[cfg(unix)]
    use mlx_core::utils::gguf::sweep_native_gguf_cache;
    use mlx_core::utils::gguf::{
        NativeGgufFamily, native_gguf_unlease_in_use, parse_gguf, prepare_gguf_assets_in,
    };
    use mlx_core::utils::gguf_source::file_identity;
    use mlx_core::utils::gguf_test_fixtures::{
        IMPORT_FIXTURE_NAMES, ImportFixture, ImportFixtureFamily, write_import_fixture,
    };
    use serde_json::{Value, json};

    fn work_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("mlx-ckpt-src-{tag}-{}", uuid::Uuid::new_v4()))
    }

    fn golden_root() -> PathBuf {
        mlx_core_tests::mlx_core_dir().join("src/utils/testdata/gguf_import_golden")
    }

    fn family(fx: &ImportFixture) -> NativeGgufFamily {
        match fx.family {
            ImportFixtureFamily::Qwen35 => NativeGgufFamily::Qwen35,
            ImportFixtureFamily::Qwen35Moe => NativeGgufFamily::Qwen35Moe,
            ImportFixtureFamily::Gemma4 => NativeGgufFamily::Gemma4,
            ImportFixtureFamily::MuseGlimmer => NativeGgufFamily::MuseGlimmer,
        }
    }

    fn names(dir: &Path) -> BTreeSet<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    fn set_mtime(path: &Path, age_secs: u64) {
        let time = std::time::SystemTime::now() - std::time::Duration::from_secs(age_secs);
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(time))
            .unwrap();
    }

    #[cfg(unix)]
    const TWO_DAYS: u64 = 2 * 24 * 3600;

    #[tokio::test]
    async fn prepare_gguf_assets_writes_no_weights() {
        let work = work_dir("assets");
        for name in IMPORT_FIXTURE_NAMES {
            let fx = write_import_fixture(name, &work.join("src").join(name));
            let ckpt =
                prepare_gguf_assets_in(&fx.main, family(&fx), &work.join("cache").join(name))
                    .await
                    .unwrap_or_else(|e| panic!("{name}: {}", e.reason));
            let dir = ckpt.asset_dir.clone();
            let entry = dir.file_name().unwrap().to_string_lossy().into_owned();
            assert!(entry.contains("-v10-"), "{name}: entry key {entry}");
            let marker = fs::read_to_string(dir.join(".complete")).unwrap();
            assert!(
                marker.starts_with("format=10\n"),
                "{name}: marker\n{marker}"
            );

            let files = names(&dir);
            let weights: Vec<&String> = files
                .iter()
                .filter(|n| n.ends_with(".safetensors"))
                .collect();
            assert!(weights.is_empty(), "{name}: weight files {weights:?}");
            for required in ["config.json", GGUF_SOURCE_FILE, ".complete"] {
                assert!(
                    files.contains(required),
                    "{name}: no {required} in {files:?}"
                );
            }

            let golden = golden_root().join(name);
            let want: BTreeSet<String> = names(&golden)
                .into_iter()
                .filter(|n| {
                    n != "fixture.json" && n != "t64.json" && !n.ends_with(".manifest.json")
                })
                .collect();
            let got: BTreeSet<String> = files
                .iter()
                .filter(|n| !n.starts_with('.') && *n != GGUF_SOURCE_FILE)
                .cloned()
                .collect();
            assert_eq!(got, want, "{name}: asset file set");
            assert_eq!(
                got.contains("tokenizer.json"),
                golden.join("tokenizer.json").is_file(),
                "{name}: tokenizer.json"
            );
            for file in &want {
                assert!(
                    fs::read(dir.join(file)).unwrap() == fs::read(golden.join(file)).unwrap(),
                    "{name}: {file} differs from the base golden"
                );
            }
            ckpt.check_asset_config()
                .unwrap_or_else(|e| panic!("{name}: {}", e.reason));
            native_gguf_unlease_in_use(&dir);
        }
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn gguf_source_json_has_canonical_paths_and_identity() {
        let work = work_dir("source-json");
        for name in ["muse-draft", "qwen35-dense-untied"] {
            let fx = write_import_fixture(name, &work.join("src").join(name));
            let ckpt = prepare_gguf_assets_in(&fx.main, family(&fx), &work.join("cache"))
                .await
                .unwrap_or_else(|e| panic!("{name}: {}", e.reason));
            let record = read_gguf_source_json(&ckpt.asset_dir).unwrap();
            let raw: Value =
                serde_json::from_slice(&fs::read(ckpt.asset_dir.join(GGUF_SOURCE_FILE)).unwrap())
                    .unwrap();

            let expect = |path: &Path| {
                let canonical = path.canonicalize().unwrap();
                let header = parse_gguf(&canonical).unwrap();
                file_identity(&canonical, &header, &fs::metadata(&canonical).unwrap()).unwrap()
            };
            let main = expect(&fx.main);
            assert!(main.path.is_absolute(), "{name}: main path");
            assert_eq!(record.main, vec![main.clone()], "{name}: main identity");
            assert_eq!(
                raw["main"][0].as_str(),
                main.path.to_str(),
                "{name}: main path"
            );
            assert_eq!(
                ckpt.main.identities(),
                vec![main.clone()],
                "{name}: checkpoint main identity"
            );
            match &fx.companion {
                Some(companion) => {
                    let companion = expect(companion);
                    assert_eq!(
                        record.companion.as_ref(),
                        Some(&companion),
                        "{name}: companion identity"
                    );
                    assert_eq!(
                        raw["companion"].as_str(),
                        companion.path.to_str(),
                        "{name}: companion path"
                    );
                    assert!(raw["companion_identity"].is_object(), "{name}");
                }
                None => {
                    assert!(record.companion.is_none(), "{name}: companion");
                    assert!(raw["companion"].is_null(), "{name}: companion");
                    assert!(raw["companion_identity"].is_null(), "{name}");
                }
            }
            native_gguf_unlease_in_use(&ckpt.asset_dir);
        }
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn concurrent_prepare_assets_publish_one_entry() {
        let work = work_dir("concurrent");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let cache = work.join("cache");
        let (left, right) = tokio::join!(
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache),
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache)
        );
        let (left, right) = (left.unwrap(), right.unwrap());
        assert_eq!(left.asset_dir, right.asset_dir);
        assert!(left.asset_dir.join(".complete").is_file());
        assert!(left.asset_dir.join(GGUF_SOURCE_FILE).is_file());
        let entries = names(&cache);
        let dirs: Vec<&String> = entries
            .iter()
            .filter(|n| !n.starts_with('.') && cache.join(n).is_dir())
            .collect();
        assert_eq!(dirs.len(), 1, "published entries {dirs:?}");
        assert!(
            !entries.iter().any(|n| n.contains(".staging-")),
            "staging survived publication: {entries:?}"
        );
        native_gguf_unlease_in_use(&left.asset_dir);
        native_gguf_unlease_in_use(&right.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    // The std Mutex guard is held across awaits on purpose: it serializes
    // sidecar and sweep tests whose try-lock outcomes are timing-dependent.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn assets_lease_blocks_sweep() {
        let _env_guard = mlx_core::utils::gguf::sweep_env_lock().lock().unwrap();
        let work = work_dir("lease");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let cache = work.join("cache");
        let ckpt = prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache)
            .await
            .unwrap();
        let dir = ckpt.asset_dir.clone();
        assert!(ckpt.leased);
        // Source changed and the marker aged: stale unless leased.
        set_mtime(&fx.main, 3600);
        set_mtime(&dir.join(".complete"), TWO_DAYS);
        sweep_native_gguf_cache(&cache, "unrelated-key");
        assert!(dir.is_dir(), "the sweep removed a leased asset entry");
        native_gguf_unlease_in_use(&dir);
        assert!(
            sweep_until_removed(&cache, "unrelated-key", &[&dir]),
            "the stale entry survived without its lease"
        );
        fs::remove_dir_all(&work).ok();
    }

    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn sweep_removes_v9_and_keeps_v10_after_cutover() {
        let _env_guard = mlx_core::utils::gguf::sweep_env_lock().lock().unwrap();
        let work = work_dir("formats");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let cache = work.join("cache");
        let ckpt = prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache)
            .await
            .unwrap();
        let marker = fs::read_to_string(ckpt.asset_dir.join(".complete")).unwrap();
        assert!(marker.starts_with("format=10\n"), "{marker}");
        let entry = |format: u32| {
            let dir = cache.join(format!(
                "aged-1-1-v{format}-{}-{}",
                "a".repeat(64),
                "b".repeat(64)
            ));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), "{}").unwrap();
            let path = dir.join(".complete");
            fs::write(
                &path,
                marker.replacen("format=10\n", &format!("format={format}\n"), 1),
            )
            .unwrap();
            set_mtime(&path, TWO_DAYS);
            dir
        };
        let (v8, v9, v10) = (entry(8), entry(9), entry(10));
        sweep_until_removed(&cache, "unrelated-key", &[&v8, &v9]);
        assert!(!v8.exists(), "an aged v8 entry must be swept (control)");
        assert!(
            !v9.exists(),
            "an aged v9 entry (special USER_DEFINED tokenizer) must be swept"
        );
        assert!(v10.is_dir(), "a healthy aged v10 asset entry must survive");
        native_gguf_unlease_in_use(&ckpt.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    enum Want {
        Gguf,
        Dir,
        Err(&'static str),
    }

    async fn check(path: &Path, fam: NativeGgufFamily, cache: &Path, want: Want, label: &str) {
        let got = CheckpointSource::resolve_in(path, fam, Some(cache)).await;
        match (got, want) {
            (Ok(CheckpointSource::Dir(dir)), Want::Dir) => assert_eq!(dir, path, "{label}"),
            (Ok(CheckpointSource::Gguf(ckpt)), Want::Gguf) => {
                assert!(
                    ckpt.asset_dir.join(GGUF_SOURCE_FILE).is_file(),
                    "{label}: asset dir has no {GGUF_SOURCE_FILE}"
                );
                if path.is_dir() && path.join(GGUF_SOURCE_FILE).is_file() {
                    assert_eq!(ckpt.asset_dir, path, "{label}: asset dir");
                    assert!(!ckpt.leased, "{label}: a caller dir is not leased");
                } else {
                    assert!(ckpt.leased, "{label}: prepared entry lease");
                    native_gguf_unlease_in_use(&ckpt.asset_dir);
                }
            }
            (Err(e), Want::Err(text)) => {
                assert!(e.reason.contains(text), "{label}: {}", e.reason)
            }
            (Ok(CheckpointSource::Dir(_)), _) => panic!("{label}: resolved to Dir"),
            (Ok(CheckpointSource::Gguf(_)), _) => panic!("{label}: resolved to Gguf"),
            (Err(e), _) => panic!("{label}: {}", e.reason),
        }
    }

    #[tokio::test]
    async fn checkpoint_source_resolve_table() {
        use NativeGgufFamily::*;
        let work = work_dir("resolve");
        let cache = work.join("cache");
        let plain = work.join("plain");
        fs::create_dir_all(&plain).unwrap();
        fs::write(plain.join("config.json"), "{}").unwrap();
        let mut qwen_assets = None;
        for (name, fam, dir_scanned) in [
            ("qwen35-dense-untied", Qwen35, false),
            ("qwen35moe-3d-experts", Qwen35Moe, false),
            ("gemma4-mmproj", Gemma4, true),
            ("muse-draft", MuseGlimmer, true),
        ] {
            let src = work.join("src").join(name);
            let fx = write_import_fixture(name, &src);
            check(&fx.main, fam, &cache, Want::Gguf, &format!("{name}: .gguf")).await;
            let ckpt = prepare_gguf_assets_in(&fx.main, fam, &cache).await.unwrap();
            check(
                &ckpt.asset_dir,
                fam,
                &cache,
                Want::Gguf,
                &format!("{name}: gguf-source dir"),
            )
            .await;
            let scan = if dir_scanned { Want::Gguf } else { Want::Dir };
            check(
                &src,
                fam,
                &cache,
                scan,
                &format!("{name}: dir with one .gguf"),
            )
            .await;
            check(
                &plain,
                fam,
                &cache,
                Want::Dir,
                &format!("{name}: plain dir"),
            )
            .await;
            if fam == Qwen35 {
                qwen_assets = Some((fx.main.clone(), src.clone(), ckpt.asset_dir.clone()));
            } else {
                native_gguf_unlease_in_use(&ckpt.asset_dir);
            }
        }
        // No CLEF fixture: a non-CLEF GGUF reaching the family's header check
        // shows which branch ran.
        let (qwen_gguf, qwen_src, qwen_assets) = qwen_assets.unwrap();
        let clef = "CLEF load requires";
        check(&qwen_gguf, Clef, &cache, Want::Err(clef), "clef: .gguf").await;
        check(
            &qwen_assets,
            Clef,
            &cache,
            Want::Err(clef),
            "clef: gguf-source dir",
        )
        .await;
        check(
            &qwen_src,
            Clef,
            &cache,
            Want::Dir,
            "clef: dir with one .gguf",
        )
        .await;
        check(&plain, Clef, &cache, Want::Dir, "clef: plain dir").await;
        native_gguf_unlease_in_use(&qwen_assets);
        fs::remove_dir_all(&work).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn overlay_dir_config_wins_over_asset_config() {
        let work = work_dir("overlay-config");
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let prepared =
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::MuseGlimmer, &work.join("cache"))
                .await
                .unwrap();
        let overlay = work.join("overlay");
        fs::create_dir(&overlay).unwrap();
        fs::copy(
            prepared.asset_dir.join("config.json"),
            overlay.join("config.json"),
        )
        .unwrap();
        for entry in fs::read_dir(&prepared.asset_dir).unwrap() {
            let source = entry.unwrap().path();
            let name = source.file_name().unwrap();
            if name == "config.json" || !source.is_file() {
                continue;
            }
            std::os::unix::fs::symlink(&source, overlay.join(name)).unwrap();
        }

        // The prepared config is no longer a valid description of the import;
        // only the unchanged overlay copy agrees with the plan.
        let mut asset_config: Value =
            serde_json::from_slice(&fs::read(prepared.asset_dir.join("config.json")).unwrap())
                .unwrap();
        asset_config["quantization"]["overlay_must_win"] = json!({ "layout": "t64" });
        fs::write(
            prepared.asset_dir.join("config.json"),
            serde_json::to_vec_pretty(&asset_config).unwrap(),
        )
        .unwrap();

        let resolved = CheckpointSource::resolve_in(
            &overlay,
            NativeGgufFamily::MuseGlimmer,
            Some(&work.join("cache")),
        )
        .await
        .unwrap();
        let CheckpointSource::Gguf(ckpt) = &resolved else {
            panic!("the Muse overlay resolved to a plain directory");
        };
        assert_eq!(ckpt.asset_dir, overlay);
        assert!(!ckpt.leased, "the prepared lease stays with the caller");
        ckpt.check_asset_config().unwrap_or_else(|error| {
            panic!("the overlay config was not authoritative: {}", error.reason)
        });
        assert!(
            ckpt.preload_input(true).companion.is_some(),
            "the overlay lost the DFlash companion recorded by gguf-source.json"
        );
        native_gguf_unlease_in_use(&prepared.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn checkpoint_identity_matches_prepare() {
        let work = work_dir("identity");
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let ckpt =
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::MuseGlimmer, &work.join("cache"))
                .await
                .unwrap();
        let identity = |path: &Path| {
            let canonical = path.canonicalize().unwrap();
            let header = parse_gguf(&canonical).unwrap();
            file_identity(&canonical, &header, &fs::metadata(&canonical).unwrap()).unwrap()
        };
        let main = identity(&fx.main);
        let companion = identity(fx.companion.as_ref().unwrap());
        assert_eq!(ckpt.main.identities(), vec![main.clone()]);
        assert_eq!(ckpt.companion.as_ref().map(|c| &c.2), Some(&companion));
        let input = ckpt.preload_input(true);
        assert_eq!(input.main.parts[0].2, main, "preload main identity");
        assert_eq!(
            input.companion.as_ref().map(|c| &c.2),
            Some(&companion),
            "preload companion identity"
        );
        // A later change must not leak into the snapshot taken at prepare.
        set_mtime(&fx.main, 3600);
        assert_ne!(identity(&fx.main), main, "mtime change kept the identity");
        let input = ckpt.preload_input(true);
        assert_eq!(
            input.main.parts[0].2, main,
            "preload_input re-read the source"
        );
        native_gguf_unlease_in_use(&ckpt.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn split_gguf_loads_like_one_file() {
        use mlx_core::models::qwen3_5::load_plan::checkpoint_weight_bytes;
        use mlx_core::utils::gguf_import::{GgufPreload, gate::manifest};
        use mlx_core::utils::gguf_test_fixtures::split_import_fixture;
        let work = work_dir("split-load");
        for (name, family) in [
            ("qwen35-dense-untied", NativeGgufFamily::Qwen35),
            ("qwen35moe-3d-experts", NativeGgufFamily::Qwen35Moe),
        ] {
            let one = write_import_fixture(name, &work.join(name).join("one"));
            let split_dir = work.join(name).join("split");
            let parts = split_import_fixture(&one.main, &split_dir, "model", 3);

            let load = |source: &CheckpointSource| {
                let CheckpointSource::Gguf(ckpt) = source else {
                    panic!("{name}: not a GGUF checkpoint");
                };
                let input = ckpt.preload_input(false);
                let preload = GgufPreload::load(&input)
                    .unwrap_or_else(|e| panic!("{name}: preload: {}", e.reason));
                (manifest(&preload.main), input.identity().files.len())
            };
            let single =
                CheckpointSource::resolve_in(&one.main, family, Some(&work.join(name).join("c1")))
                    .await
                    .unwrap_or_else(|e| panic!("{name}: one file: {}", e.reason));
            let split =
                CheckpointSource::resolve_in(&parts[0], family, Some(&work.join(name).join("c2")))
                    .await
                    .unwrap_or_else(|e| panic!("{name}: split: {}", e.reason));
            let (want, one_files) = load(&single);
            let (got, files) = load(&split);
            assert_eq!(one_files, 1, "{name}");
            assert_eq!(files, 3, "{name}: identity covers every part");
            assert_eq!(
                got, want,
                "{name}: split load differs from the one-file load"
            );
            assert_eq!(
                checkpoint_weight_bytes(&split).unwrap(),
                parts
                    .iter()
                    .map(|p| fs::metadata(p).unwrap().len())
                    .sum::<u64>(),
                "{name}: checkpoint bytes"
            );

            let record = read_gguf_source_json(split.asset_dir()).unwrap();
            assert_eq!(record.main.len(), 3, "{name}: gguf-source.json parts");
            for (recorded, part) in record.main.iter().zip(&parts) {
                assert_eq!(recorded.path, part.canonicalize().unwrap(), "{name}");
            }
            let again = CheckpointSource::resolve_in(split.asset_dir(), family, None)
                .await
                .unwrap_or_else(|e| panic!("{name}: from_asset_dir: {}", e.reason));
            let (again, files) = load(&again);
            assert_eq!(files, 3, "{name}: from_asset_dir parts");
            assert_eq!(again, want, "{name}: from_asset_dir load");
            single.release_lease();
            split.release_lease();
        }
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn clairic_gguf_preload_preserves_fp32_rms_norm_weights() {
        use mlx_core::utils::gguf_import::GgufPreload;

        let work = work_dir("clairic-fp32-norms");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let source = CheckpointSource::resolve_in(
            &fx.main,
            NativeGgufFamily::Qwen35,
            Some(&work.join("cache")),
        )
        .await
        .expect("resolve qwen35 GGUF");
        let CheckpointSource::Gguf(ckpt) = &source else {
            panic!("expected GGUF checkpoint");
        };

        // Standard preload downcasts dense F32 norm weights to BFloat16.
        let std_preload = GgufPreload::load(&ckpt.preload_input(false)).expect("std preload");
        // Clairic preload preserves original F32 norm weights without BF16 rounding.
        let clairic_preload =
            GgufPreload::load(&ckpt.preload_input_with_preserved_norms(false, true))
                .expect("clairic preload");

        let norm_keys: Vec<&String> = clairic_preload
            .main
            .keys()
            .filter(|k| is_clairic_fp32_norm_hf_key(k))
            .collect();
        assert!(
            !norm_keys.is_empty(),
            "qwen35-dense-untied fixture must have RMSNorm keys"
        );
        for key in norm_keys {
            assert_eq!(
                clairic_preload.main[key].dtype().unwrap(),
                DType::Float32,
                "{key} must stay Float32 under Clairic GGUF preload"
            );
            assert_eq!(
                std_preload.main[key].dtype().unwrap(),
                DType::BFloat16,
                "{key} stays BFloat16 under standard Qwen3.5 preload"
            );
        }

        source.release_lease();
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn qwen3_and_qwen3_moe_prepared_overlay_validates_layer_count_and_tying() {
        use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
        use mlx_core::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};

        let work = work_dir("qwen3-overlay-validate");
        let cache = work.join("cache");

        let write_two_layer_gguf = |path: &Path, family: NativeGgufFamily, has_output: bool| {
            let (arch, extra_meta): (&str, Vec<(&str, GgufMetaValue)>) = match family {
                NativeGgufFamily::Qwen3 => (
                    "qwen3",
                    vec![
                        ("qwen3.vocab_size", GgufMetaValue::Uint32(64)),
                        ("qwen3.embedding_length", GgufMetaValue::Uint32(256)),
                        ("qwen3.block_count", GgufMetaValue::Uint32(2)),
                        ("qwen3.feed_forward_length", GgufMetaValue::Uint32(512)),
                        ("qwen3.attention.head_count", GgufMetaValue::Uint32(4)),
                        ("qwen3.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                        ("qwen3.attention.key_length", GgufMetaValue::Uint32(128)),
                        ("qwen3.context_length", GgufMetaValue::Uint32(4096)),
                        (
                            "qwen3.attention.layer_norm_rms_epsilon",
                            GgufMetaValue::Float32(1e-6),
                        ),
                        ("qwen3.rope.freq_base", GgufMetaValue::Float32(1_000_000.0)),
                    ],
                ),
                NativeGgufFamily::Qwen3Moe => (
                    "qwen3moe",
                    vec![
                        ("qwen3moe.vocab_size", GgufMetaValue::Uint32(64)),
                        ("qwen3moe.embedding_length", GgufMetaValue::Uint32(256)),
                        ("qwen3moe.block_count", GgufMetaValue::Uint32(2)),
                        ("qwen3moe.attention.head_count", GgufMetaValue::Uint32(4)),
                        ("qwen3moe.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                        ("qwen3moe.attention.key_length", GgufMetaValue::Uint32(128)),
                        ("qwen3moe.context_length", GgufMetaValue::Uint32(4096)),
                        ("qwen3moe.expert_count", GgufMetaValue::Uint32(4)),
                        ("qwen3moe.expert_used_count", GgufMetaValue::Uint32(2)),
                        (
                            "qwen3moe.expert_feed_forward_length",
                            GgufMetaValue::Uint32(256),
                        ),
                        (
                            "qwen3moe.attention.layer_norm_rms_epsilon",
                            GgufMetaValue::Float32(1e-6),
                        ),
                        (
                            "qwen3moe.rope.freq_base",
                            GgufMetaValue::Float32(1_000_000.0),
                        ),
                    ],
                ),
                other => panic!("unexpected family {other:?}"),
            };
            let mut metadata = vec![("general.architecture", GgufMetaValue::String(arch.into()))];
            metadata.extend(extra_meta);
            let t_emb = fixture_payload(GgufTensorType::Q4K, 256 * 64, 1);
            let t_norm = fixture_payload(GgufTensorType::F32, 256, 2);
            let t_q0 = fixture_payload(GgufTensorType::Q4K, 256 * 512, 3);
            let t_q1 = fixture_payload(GgufTensorType::Q4K, 256 * 512, 4);
            let t_out = fixture_payload(GgufTensorType::Q6K, 256 * 64, 5);
            let mut tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = vec![
                ("token_embd.weight", &[256, 64], GgufTensorType::Q4K, &t_emb),
                ("output_norm.weight", &[256], GgufTensorType::F32, &t_norm),
                (
                    "blk.0.attn_q.weight",
                    &[256, 512],
                    GgufTensorType::Q4K,
                    &t_q0,
                ),
                (
                    "blk.1.attn_q.weight",
                    &[256, 512],
                    GgufTensorType::Q4K,
                    &t_q1,
                ),
            ];
            if has_output {
                tensors.push(("output.weight", &[256, 64], GgufTensorType::Q6K, &t_out));
            }
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, build_minimal_gguf(&metadata, &tensors)).unwrap();
        };

        for (label, family, block_count_key, has_output) in [
            (
                "qwen3-untied",
                NativeGgufFamily::Qwen3,
                "qwen3.block_count",
                true,
            ),
            (
                "qwen3-tied",
                NativeGgufFamily::Qwen3,
                "qwen3.block_count",
                false,
            ),
            (
                "qwen3moe-untied",
                NativeGgufFamily::Qwen3Moe,
                "qwen3moe.block_count",
                true,
            ),
            (
                "qwen3moe-tied",
                NativeGgufFamily::Qwen3Moe,
                "qwen3moe.block_count",
                false,
            ),
        ] {
            let gguf_path = work.join("src").join(label).join("model.gguf");
            write_two_layer_gguf(&gguf_path, family, has_output);
            let prepared = prepare_gguf_assets_in(&gguf_path, family, &cache)
                .await
                .unwrap_or_else(|e| panic!("{label}: prepare failed: {}", e.reason));
            assert!(
                !prepared.plans.0.tiled_prefixes.is_empty(),
                "{label}: expected tiled prefixes in fixture"
            );

            // Host overlay directory carrying `gguf-source.json` and an edited
            // copy of `config.json` with identical `t64` markers.
            let overlay = work.join("overlay").join(label);
            fs::create_dir_all(&overlay).unwrap();
            fs::copy(
                prepared.asset_dir.join(GGUF_SOURCE_FILE),
                overlay.join(GGUF_SOURCE_FILE),
            )
            .unwrap();
            let base_config: Value =
                serde_json::from_slice(&fs::read(prepared.asset_dir.join("config.json")).unwrap())
                    .unwrap();
            let overlay_cfg_path = overlay.join("config.json");
            let write_overlay_cfg = |cfg: &Value| {
                fs::write(&overlay_cfg_path, serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
            };

            // 1. Overwrite ONLY `num_hidden_layers` from 2 to 1 -> must fail closed.
            let mut stale_layers = base_config.clone();
            stale_layers["num_hidden_layers"] = json!(1);
            write_overlay_cfg(&stale_layers);
            let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                .await
                .unwrap_or_else(|e| panic!("{label}: reopen stale layers: {}", e.reason));
            let CheckpointSource::Gguf(ckpt) = &reopened else {
                panic!("{label}: overlay resolved to Dir");
            };
            assert_eq!(ckpt.asset_dir, overlay);
            let err = ckpt.check_asset_config().expect_err(&format!(
                "{label}: stale overlay num_hidden_layers must fail"
            ));
            assert!(
                err.reason.contains(block_count_key) && err.reason.contains("(2)"),
                "{label}: unexpected layer mismatch error: {}",
                err.reason
            );

            // 2. Restore `num_hidden_layers: 2`, flip ONLY `tie_word_embeddings`
            //    to conflict with `output.weight` -> must fail closed.
            let mut bad_tie = base_config.clone();
            let gguf_tied = !has_output;
            bad_tie["tie_word_embeddings"] = json!(!gguf_tied);
            write_overlay_cfg(&bad_tie);
            let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                .await
                .unwrap_or_else(|e| panic!("{label}: reopen conflicting tie: {}", e.reason));
            let CheckpointSource::Gguf(ckpt) = &reopened else {
                panic!("{label}: overlay resolved to Dir");
            };
            let err = ckpt.check_asset_config().expect_err(&format!(
                "{label}: conflicting overlay tie_word_embeddings must fail"
            ));
            assert!(
                err.reason.contains("tie_word_embeddings") && err.reason.contains("output.weight"),
                "{label}: unexpected tying mismatch error: {}",
                err.reason
            );

            if !has_output {
                // Omitting `tie_word_embeddings` (defaults to false) on a tied
                // GGUF must also fail closed in an overlay.
                let mut omitted_tie = base_config.clone();
                omitted_tie
                    .as_object_mut()
                    .unwrap()
                    .remove("tie_word_embeddings");
                write_overlay_cfg(&omitted_tie);
                let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                    .await
                    .unwrap_or_else(|e| panic!("{label}: reopen omitted tie: {}", e.reason));
                let CheckpointSource::Gguf(ckpt) = &reopened else {
                    panic!("{label}: overlay resolved to Dir");
                };
                let err = ckpt.check_asset_config().expect_err(&format!(
                    "{label}: omitted overlay tie_word_embeddings on tied GGUF must fail"
                ));
                assert!(
                    err.reason.contains("tie_word_embeddings")
                        && err.reason.contains("output.weight"),
                    "{label}: unexpected omitted tie error: {}",
                    err.reason
                );
            }

            // 3. Restore matching overlay `config.json` -> must pass.
            write_overlay_cfg(&base_config);
            let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                .await
                .unwrap_or_else(|e| panic!("{label}: reopen restored: {}", e.reason));
            let CheckpointSource::Gguf(ckpt) = &reopened else {
                panic!("{label}: overlay resolved to Dir");
            };
            ckpt.check_asset_config().unwrap_or_else(|e| {
                panic!("{label}: matching overlay config must pass: {}", e.reason)
            });

            native_gguf_unlease_in_use(&prepared.asset_dir);
        }

        fs::remove_dir_all(&work).ok();
    }
}
