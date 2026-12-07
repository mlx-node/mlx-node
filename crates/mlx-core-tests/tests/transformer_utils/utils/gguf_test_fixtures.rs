use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mlx_core::utils::gguf_test_fixtures::{
    IMPORT_FIXTURE_NAMES, convert_import_fixture, safetensors_manifest, sha256_hex, t64_prefixes,
    write_import_fixture,
};

fn write_json(path: &Path, value: &serde_json::Value) {
    let mut text = serde_json::to_string_pretty(value).unwrap();
    text.push('\n');
    fs::write(path, text).unwrap();
}

/// With `MLX_CAPTURE_FIXTURE_GOLDEN=<dir>`, converts every import fixture
/// through the explicit converter oracle and writes, per fixture: every
/// non-weight file of the entry, one
/// `<stem>.manifest.json` per safetensors file, `t64.json`, and
/// `fixture.json` (sha256 of the fixture GGUFs, to catch builder drift).
#[tokio::test]
#[ignore = "writes goldens; set MLX_CAPTURE_FIXTURE_GOLDEN"]
async fn capture_base_fixture_goldens() {
    if !mlx_core::test_support::in_own_process(
        "utils::gguf_test_fixtures::capture_base_fixture_goldens",
    ) {
        return;
    }
    let Some(out_root) = std::env::var_os("MLX_CAPTURE_FIXTURE_GOLDEN").map(PathBuf::from) else {
        panic!("set MLX_CAPTURE_FIXTURE_GOLDEN=<golden dir>");
    };
    let work = std::env::temp_dir().join(format!("mlx-fixture-golden-{}", uuid::Uuid::new_v4()));
    for name in IMPORT_FIXTURE_NAMES {
        let fixture = write_import_fixture(name, &work.join("src").join(name));
        let entry = convert_import_fixture(&fixture, &work.join("cache").join(name)).await;
        let out = out_root.join(name);
        if out.exists() {
            fs::remove_dir_all(&out).unwrap();
        }
        fs::create_dir_all(&out).unwrap();
        let mut files: Vec<_> = fs::read_dir(&entry)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        for file in &files {
            let file_name = file.file_name().unwrap().to_string_lossy().into_owned();
            if file_name.starts_with('.') {
                continue;
            }
            if let Some(stem) = file_name.strip_suffix(".safetensors") {
                write_json(
                    &out.join(format!("{stem}.manifest.json")),
                    &safetensors_manifest(file),
                );
            } else {
                fs::copy(file, out.join(&file_name)).unwrap();
            }
        }
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(entry.join("config.json")).unwrap()).unwrap();
        write_json(
            &out.join("t64.json"),
            &serde_json::to_value(t64_prefixes(&config)).unwrap(),
        );
        let mut sources = BTreeMap::new();
        sources.insert(
            "main".to_string(),
            serde_json::json!(sha256_hex(&fs::read(&fixture.main).unwrap())),
        );
        sources.insert(
            "companion".to_string(),
            fixture
                .companion
                .as_ref()
                .map(|p| serde_json::json!(sha256_hex(&fs::read(p).unwrap())))
                .unwrap_or(serde_json::Value::Null),
        );
        write_json(
            &out.join("fixture.json"),
            &serde_json::to_value(sources).unwrap(),
        );
        println!("captured {name}: {} files", files.len());
    }
    fs::remove_dir_all(&work).ok();
}
