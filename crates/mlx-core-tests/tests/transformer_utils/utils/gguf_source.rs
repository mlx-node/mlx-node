use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mlx_core::utils::gguf::{GgufFile, GgufMetaValue, GgufTensorType, parse_gguf};
use mlx_core::utils::gguf_source::{
    GGUF_IMPORT_CONTRACT, GgufFileIdentity, GgufSourceSet, check_split_parts, check_tensor_bounds,
    file_identity, find_target_ggufs_allowing_missing_last, merge_split_headers, reject_split,
    resolve_main_parts,
};
use mlx_core::utils::gguf_test_fixtures::{
    build_minimal_gguf, write_merged_gguf, write_split_gguf,
};
use napi::Result;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("gguf-source-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn f32_bytes(n: usize, seed: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (seed + i as f32).to_le_bytes())
        .collect()
}

fn write_gguf(path: &Path, metadata: &[(&str, GgufMetaValue)], seed: f32) {
    let a = f32_bytes(64, seed);
    let b = f32_bytes(48, seed + 100.0);
    let bytes = build_minimal_gguf(
        metadata,
        &[
            ("a.weight", &[8, 8], GgufTensorType::F32, &a),
            ("b.weight", &[48], GgufTensorType::F32, &b),
        ],
    );
    fs::write(path, bytes).unwrap();
}

fn identity_of(path: &Path) -> (Arc<GgufFile>, GgufFileIdentity) {
    let header = Arc::new(parse_gguf(path).unwrap());
    let meta = fs::metadata(path).unwrap();
    let id = file_identity(path, &header, &meta).unwrap();
    (header, id)
}

fn err_text<T>(r: Result<T>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.reason.clone(),
    }
}

#[test]
fn truncated_file_rejected_at_open() {
    let dir = Temp::new();
    let path = dir.0.join("m.gguf");
    write_gguf(&path, &[], 1.0);
    let header = parse_gguf(&path).unwrap();
    let last_end = header
        .tensors
        .iter()
        .map(|t| header.data_offset + t.offset + t.data_size().unwrap())
        .max()
        .unwrap();
    check_tensor_bounds(&header, last_end, &path).unwrap();
    let text = err_text(check_tensor_bounds(&header, last_end - 1, &path));
    assert!(text.contains("truncated"), "{text}");

    let full = fs::read(&path).unwrap();
    fs::write(&path, &full[..usize::try_from(last_end - 1).unwrap()]).unwrap();
    let header = Arc::new(header);
    let meta = fs::metadata(&path).unwrap();
    let id = file_identity(&path, &header, &meta).unwrap();
    let text = err_text(GgufSourceSet::open(&[(&path, header, &id)], None));
    assert!(text.contains("truncated"), "{text}");
}

const TINY: [(&str, &[u64]); 3] = [("a.weight", &[4]), ("b.weight", &[4]), ("c.weight", &[4])];
const TINY_NAMES: [&str; 3] = [
    "tiny-00001-of-00003.gguf",
    "tiny-00002-of-00003.gguf",
    "tiny-00003-of-00003.gguf",
];

fn tiny_metadata() -> Vec<(&'static str, GgufMetaValue)> {
    vec![(
        "general.architecture",
        GgufMetaValue::String("qwen35".to_string()),
    )]
}

fn split_err(path: &Path) -> String {
    err_text(reject_split(&parse_gguf(path).unwrap(), path))
}

#[test]
fn a_lone_split_part_names_its_parts() {
    let dir = Temp::new();
    let parts = write_split_gguf(&dir.0, "tiny", &tiny_metadata(), &TINY, true);

    let text = split_err(&parts[0]);
    assert!(text.contains("part 1 of a split GGUF of 3 parts"), "{text}");
    for name in TINY_NAMES {
        assert!(text.contains(name), "{text}");
    }
    assert!(text.contains("llama-gguf-split --merge"), "{text}");
    let (header, id) = identity_of(&parts[0]);
    let text = err_text(GgufSourceSet::open(&[(&parts[0], header, &id)], None));
    for name in TINY_NAMES {
        assert!(text.contains(name), "load seam: {text}");
    }

    let text = split_err(&parts[1]);
    assert!(text.contains("part 2 of a split GGUF of 3 parts"), "{text}");
    assert!(text.contains(TINY_NAMES[0]), "{text}");

    let lonely = dir.0.join("lonely.gguf");
    fs::copy(&parts[0], &lonely).unwrap();
    let text = split_err(&lonely);
    assert!(text.contains("3 parts"), "{text}");
    assert!(text.contains("NAME-0000K-of-0000N"), "{text}");

    fs::remove_file(&parts[2]).unwrap();
    let text = split_err(&parts[0]);
    assert!(text.contains("tiny-00003-of-00003"), "{text}");
}

#[test]
fn a_merged_gguf_reads_as_one_file() {
    let dir = Temp::new();
    let merged = dir.0.join("tiny.gguf");
    write_merged_gguf(&merged, &tiny_metadata(), &TINY);
    let (header, id) = identity_of(&merged);
    reject_split(&header, &merged).unwrap();
    GgufSourceSet::open(&[(&merged, header, &id)], None).unwrap();

    let plain = dir.0.join("plain.gguf");
    write_gguf(&plain, &[], 1.0);
    reject_split(&parse_gguf(&plain).unwrap(), &plain).unwrap();

    let short = dir.0.join("short.gguf");
    write_gguf(
        &short,
        &[
            ("split.count", GgufMetaValue::Uint32(1)),
            ("split.tensors.count", GgufMetaValue::Int32(5)),
        ],
        1.0,
    );
    let text = split_err(&short);
    assert!(text.contains("split.tensors.count is 5"), "{text}");

    // Splash keeps only integer keys: a String split.count is absent, an Int16 one is read.
    let text_count = dir.0.join("text-count.gguf");
    write_gguf(
        &text_count,
        &[("split.count", GgufMetaValue::String("3".to_string()))],
        1.0,
    );
    reject_split(&parse_gguf(&text_count).unwrap(), &text_count).unwrap();
    let short_count = dir.0.join("short-count.gguf");
    write_gguf(
        &short_count,
        &[("split.count", GgufMetaValue::Int16(3))],
        1.0,
    );
    let text = split_err(&short_count);
    assert!(text.contains("of 3 parts"), "{text}");
    let short_total = dir.0.join("short-total.gguf");
    write_gguf(
        &short_total,
        &[("split.tensors.count", GgufMetaValue::Int16(5))],
        1.0,
    );
    let text = split_err(&short_total);
    assert!(text.contains("split.tensors.count is 5"), "{text}");
}

#[test]
fn open_rejects_changed_source() {
    let dir = Temp::new();
    let path = dir.0.join("m.gguf");
    write_gguf(&path, &[], 1.0);
    let (header, id) = identity_of(&path);
    let set = GgufSourceSet::open(&[(&path, header.clone(), &id)], None).unwrap();
    set.recheck().unwrap();
    assert_eq!(set.identity().files, vec![id.clone()]);
    assert_eq!(set.identity().contract, GGUF_IMPORT_CONTRACT);
    drop(set);

    let other = dir.0.join("other.gguf");
    write_gguf(&other, &[], 7.0);
    fs::rename(&other, &path).unwrap();
    let text = err_text(GgufSourceSet::open(&[(&path, header.clone(), &id)], None));
    assert!(text.contains("changed since prepare"), "{text}");

    let (header, id) = identity_of(&path);
    let set = GgufSourceSet::open(&[(&path, header, &id)], None).unwrap();
    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
    }
    let text = err_text(set.recheck());
    assert!(text.contains("changed during the load"), "{text}");
}

#[test]
fn source_identity_changes_on_touch_and_len() {
    let dir = Temp::new();
    let path = dir.0.join("m.gguf");
    write_gguf(&path, &[], 1.0);
    let (header, before) = identity_of(&path);

    std::thread::sleep(std::time::Duration::from_millis(20));
    let f = fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_modified(std::time::SystemTime::now()).unwrap();
    drop(f);
    let touched = file_identity(&path, &header, &fs::metadata(&path).unwrap()).unwrap();
    assert_ne!(before.source_identity, touched.source_identity);
    assert_eq!(before.header_digest, touched.header_digest);

    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
    }
    let appended = file_identity(&path, &header, &fs::metadata(&path).unwrap()).unwrap();
    assert_ne!(touched.source_identity, appended.source_identity);
}

#[test]
fn data_bytes_counts_payload_after_header() {
    let dir = Temp::new();
    let path = dir.0.join("m.gguf");
    write_gguf(&path, &[], 1.0);
    let (header, id) = identity_of(&path);
    let set = GgufSourceSet::open(&[(&path, header.clone(), &id)], None).unwrap();
    assert_eq!(
        set.data_bytes(),
        fs::metadata(&path).unwrap().len() - header.data_offset
    );
}

fn check_files(paths: &[PathBuf]) -> Result<()> {
    let headers: Vec<GgufFile> = paths.iter().map(|p| parse_gguf(p).unwrap()).collect();
    check_split_parts(
        &paths
            .iter()
            .map(PathBuf::as_path)
            .zip(&headers)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn split_parts_follow_the_gguf_file_rules() {
    use mlx_core::utils::gguf_test_fixtures::GgufParts;
    let dir = Temp::new();
    let parts = write_split_gguf(&dir.0, "tiny", &tiny_metadata(), &TINY, true);
    let canonical: Vec<PathBuf> = parts.iter().map(|p| p.canonicalize().unwrap()).collect();
    assert_eq!(resolve_main_parts(&parts[0]).unwrap(), canonical);
    check_files(&parts).unwrap();
    let merged = {
        let headers: Vec<GgufFile> = parts.iter().map(|p| parse_gguf(p).unwrap()).collect();
        merge_split_headers(
            &parts
                .iter()
                .map(PathBuf::as_path)
                .zip(&headers)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    assert_eq!(merged.tensors.len(), 3);
    assert!(merged.metadata.keys().all(|k| !k.starts_with("split.")));
    reject_split(&merged, &parts[0]).unwrap();

    let text = err_text(resolve_main_parts(&parts[1]));
    assert!(text.contains("pass its first part"), "{text}");
    assert!(text.contains(TINY_NAMES[0]), "{text}");

    // A Hugging Face snapshot links each part to a blob of another name.
    let blobs = dir.0.join("blobs");
    let snapshot = dir.0.join("snapshot");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snapshot).unwrap();
    for (i, part) in parts.iter().enumerate() {
        let blob = blobs.join(format!("blob{i}"));
        fs::copy(part, &blob).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob, snapshot.join(TINY_NAMES[i])).unwrap();
        #[cfg(windows)]
        std::os::windows::fs::symlink_file(&blob, snapshot.join(TINY_NAMES[i])).unwrap();
    }
    let linked = resolve_main_parts(&snapshot.join(TINY_NAMES[0])).unwrap();
    assert_eq!(linked.len(), 3);
    assert_eq!(linked[2], blobs.join("blob2").canonicalize().unwrap());

    let edit = |part: usize, change: &dyn Fn(&mut GgufParts)| -> Vec<PathBuf> {
        let case = dir.0.join(format!("case-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&case).unwrap();
        parts
            .iter()
            .enumerate()
            .map(|(i, src)| {
                let mut file = GgufParts::read(src);
                if i == part {
                    change(&mut file);
                }
                let path = case.join(TINY_NAMES[i]);
                file.write(&path);
                path
            })
            .collect()
    };
    let swapped = {
        let mut set = edit(1, &|p| p.set("split.no", GgufMetaValue::Uint16(2)));
        let third = edit(2, &|p| p.set("split.no", GgufMetaValue::Uint16(1)));
        set[2] = third[2].clone();
        set
    };
    let text = err_text(check_files(&swapped));
    assert!(text.contains("is out of order"), "{text}");

    let duplicate = edit(1, &|p| p.tensors[0].0 = "a.weight".into());
    let text = err_text(check_files(&duplicate));
    assert!(text.contains("duplicate GGUF tensor: a.weight"), "{text}");

    let short = edit(0, &|p| {
        p.set("split.tensors.count", GgufMetaValue::Int32(4))
    });
    let text = err_text(check_files(&short));
    assert!(text.contains("split.tensors.count"), "{text}");

    let wide = edit(1, &|p| p.set("split.no", GgufMetaValue::Int32(1)));
    let text = err_text(check_files(&wide));
    assert!(text.contains("invalid split.no"), "{text}");

    let unnumbered = edit(1, &|p| p.metadata.retain(|(k, _)| k != "split.no"));
    check_files(&unnumbered).unwrap();

    let text = err_text(check_files(&parts[..2]));
    assert!(
        text.contains("split.count does not match its 2 files"),
        "{text}"
    );

    let plain = dir.0.join("plain.gguf");
    write_gguf(&plain, &[], 1.0);
    let (main_header, main_id) = identity_of(&plain);
    let (part_header, part_id) = identity_of(&parts[0]);
    let text = err_text(GgufSourceSet::open(
        &[(&plain, main_header, &main_id)],
        Some((&parts[0], part_header, &part_id)),
    ));
    assert!(
        text.contains("part 1 of a split GGUF of 3 parts"),
        "companion: {text}"
    );

    fs::remove_file(&parts[2]).unwrap();
    let text = err_text(resolve_main_parts(&parts[0]));
    assert!(text.contains("tiny-00003-of-00003"), "{text}");
}

#[test]
fn find_target_ggufs_allowing_missing_last_handles_prefixes_and_rejects_gaps() {
    let dir = Temp::new();

    // Single non-split file -> missing_last = false.
    let single_dir = dir.0.join("single");
    fs::create_dir_all(&single_dir).unwrap();
    let single = single_dir.join("model.gguf");
    fs::write(&single, b"").unwrap();
    assert_eq!(
        find_target_ggufs_allowing_missing_last(&single_dir).unwrap(),
        (vec![single], false)
    );

    // Single 1-of-2 shard -> missing_last = true.
    let one_of_two = dir.0.join("one-of-two");
    fs::create_dir_all(&one_of_two).unwrap();
    let p1_2 = one_of_two.join("m-00001-of-00002.gguf");
    fs::write(&p1_2, b"").unwrap();
    assert_eq!(
        find_target_ggufs_allowing_missing_last(&one_of_two).unwrap(),
        (vec![p1_2], true)
    );

    // Single 1-of-3 shard -> missing multiple shards, so missing_last = false.
    let one_of_three = dir.0.join("one-of-three");
    fs::create_dir_all(&one_of_three).unwrap();
    let p1_3 = one_of_three.join("m-00001-of-00003.gguf");
    fs::write(&p1_3, b"").unwrap();
    assert_eq!(
        find_target_ggufs_allowing_missing_last(&one_of_three).unwrap(),
        (vec![p1_3], false)
    );

    // Sequential 1..2 of 3 -> missing_last = true; adding 3 of 3 -> missing_last = false.
    let three = dir.0.join("three");
    fs::create_dir_all(&three).unwrap();
    let t1 = three.join("m-00001-of-00003.gguf");
    let t2 = three.join("m-00002-of-00003.gguf");
    let t3 = three.join("m-00003-of-00003.gguf");
    fs::write(&t1, b"").unwrap();
    fs::write(&t2, b"").unwrap();
    assert_eq!(
        find_target_ggufs_allowing_missing_last(&three).unwrap(),
        (vec![t1.clone(), t2.clone()], true)
    );
    fs::write(&t3, b"").unwrap();
    assert_eq!(
        find_target_ggufs_allowing_missing_last(&three).unwrap(),
        (vec![t1.clone(), t2.clone(), t3.clone()], false)
    );

    // Gap (1 and 3 of 3) -> original error.
    fs::remove_file(&t2).unwrap();
    let gap_err = err_text(find_target_ggufs_allowing_missing_last(&three));
    assert!(
        gap_err.contains("not the parts of one split GGUF"),
        "{gap_err}"
    );

    // Missing multiple shards (1 and 2 of 4) -> original error.
    let four = dir.0.join("four");
    fs::create_dir_all(&four).unwrap();
    fs::write(four.join("m-00001-of-00004.gguf"), b"").unwrap();
    fs::write(four.join("m-00002-of-00004.gguf"), b"").unwrap();
    let four_err = err_text(find_target_ggufs_allowing_missing_last(&four));
    assert!(
        four_err.contains("not the parts of one split GGUF"),
        "{four_err}"
    );

    // Mixed stems (a-00001-of-00003 + b-00002-of-00003) -> original mixed error.
    let mixed = dir.0.join("mixed");
    fs::create_dir_all(&mixed).unwrap();
    fs::write(mixed.join("a-00001-of-00003.gguf"), b"").unwrap();
    fs::write(mixed.join("b-00002-of-00003.gguf"), b"").unwrap();
    let mixed_err = err_text(find_target_ggufs_allowing_missing_last(&mixed));
    assert!(
        mixed_err.contains("mixes the parts of several split GGUFs"),
        "{mixed_err}"
    );
}
