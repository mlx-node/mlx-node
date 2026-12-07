use mlx_core::{array::MxArray, models::qwen3_tts::weights::*};
#[cfg(unix)]
use std::ffi::CString;
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
};

mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "qwen3_tts_weights_{label}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_synthetic_safetensors(
        path: &Path,
        header: &serde_json::Value,
        payload_len: usize,
    ) -> u64 {
        let header_bytes = serde_json::to_vec(header).expect("serialize header");
        let header_len = header_bytes.len() as u64;
        let mut f = File::create(path).expect("create safetensors");
        f.write_all(&header_len.to_le_bytes()).unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&vec![0u8; payload_len]).unwrap();
        8 + header_len
    }

    #[test]
    fn safetensors_prefix_byte_ranges_selects_and_coalesces_only_matching_tensors() {
        let dir = temp_dir("prefix_ranges");
        let st_path = dir.join("model.safetensors");

        // Layout inside data section (contiguous valid safetensors):
        //   [0, 1024)                 -> decoder.a.weight
        //   [1024, 2048)              -> encoder.small.weight (1 KiB gap <= 64 KiB -> coalesced)
        //   [2048, 4096)              -> decoder.b.weight
        //   [4096, 4096 + 131072)     -> encoder.weight       (128 KiB > 64 KiB -> excluded!)
        //   [135168, 139264)          -> decoder.c.weight     (separate range after encoder)
        let enc_start = 4096u64;
        let enc_end = enc_start + 131_072;
        let dec_c_start = enc_end;
        let dec_c_end = dec_c_start + 4096;
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "decoder.a.weight": {"dtype": "F32", "shape": [256], "data_offsets": [0, 1024]},
            "encoder.small.weight": {"dtype": "F32", "shape": [256], "data_offsets": [1024, 2048]},
            "decoder.b.weight": {"dtype": "F32", "shape": [512], "data_offsets": [2048, 4096]},
            "encoder.weight": {"dtype": "F32", "shape": [32768], "data_offsets": [enc_start, enc_end]},
            "decoder.c.weight": {"dtype": "F32", "shape": [1024], "data_offsets": [dec_c_start, dec_c_end]},
        });
        let data_start = write_synthetic_safetensors(&st_path, &header, dec_c_end as usize);

        let mut f = File::open(&st_path).unwrap();
        let dec_ranges =
            safetensors_prefix_byte_ranges(&mut f, "decoder.").expect("valid safetensors");
        assert_eq!(
            dec_ranges,
            vec![
                (data_start, data_start + 4096),
                (data_start + dec_c_start, data_start + dec_c_end),
            ],
            "must coalesce adjacent decoder.* ranges and skip encoder.* gap"
        );
        // Verify encoder range is completely disjoint from returned decoder ranges.
        let enc_abs = (data_start + enc_start, data_start + enc_end);
        for &(s, e) in &dec_ranges {
            assert!(
                e <= enc_abs.0 || s >= enc_abs.1,
                "decoder prewarm range [{s}, {e}) must not overlap encoder [{}, {})",
                enc_abs.0,
                enc_abs.1
            );
        }

        // Loading via Weights::load_with_prefix retains only decoder.* keys and prewarms cleanly.
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let w = Weights::load_with_prefix(&dir, Some("decoder.")).unwrap();
        assert!(w.tensors.contains_key("decoder.a.weight"));
        assert!(w.tensors.contains_key("decoder.b.weight"));
        assert!(w.tensors.contains_key("decoder.c.weight"));
        assert!(!w.tensors.contains_key("encoder.weight"));

        // Malformed/truncated/oversized headers return None gracefully without panicking.
        for (name, bytes) in [
            ("empty.safetensors", Vec::<u8>::new()),
            ("short.safetensors", vec![1u8, 2, 3]),
            ("zero_hdr.safetensors", 0u64.to_le_bytes().to_vec()),
            (
                "oversized_hdr.safetensors",
                (MAX_SAFETENSORS_HEADER_BYTES + 1).to_le_bytes().to_vec(),
            ),
            (
                "truncated_hdr.safetensors",
                [128u64.to_le_bytes().as_slice(), b"{\"decoder.x\":{}"].concat(),
            ),
            (
                "bad_json.safetensors",
                [4u64.to_le_bytes().as_slice(), b"nope"].concat(),
            ),
            (
                "non_object_json.safetensors",
                [2u64.to_le_bytes().as_slice(), b"[]"].concat(),
            ),
        ] {
            let bad = dir.join(name);
            std::fs::write(&bad, &bytes).unwrap();
            let mut bf = File::open(&bad).unwrap();
            assert_eq!(
                safetensors_prefix_byte_ranges(&mut bf, "decoder."),
                None,
                "malformed file {name} must return None without panicking"
            );
        }

        // Best-effort prewarm ignores malformed files and missing directories without panicking.
        prewarm_tts_checkpoint(&dir, Some("decoder."));
        prewarm_tts_checkpoint(&dir, None);
        prewarm_tts_checkpoint(&dir.join("does_not_exist"), Some("decoder."));
        prewarm_tts_checkpoint(&dir.join("does_not_exist"), None);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prewarm_tts_checkpoint_uses_canonical_files_and_skips_non_regular_files() {
        let dir = temp_dir("canonical_and_fifo");
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        let canonical_header = serde_json::json!({
            "decoder.a.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "encoder.x.weight": {"dtype": "F32", "shape": [4], "data_offsets": [16, 32]},
        });
        write_synthetic_safetensors(&dir.join("model.safetensors"), &canonical_header, 32);

        // Stray non-canonical safetensors file containing a `decoder.*` key must be ignored.
        let stray_header = serde_json::json!({
            "decoder.stray.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        });
        write_synthetic_safetensors(&dir.join("stray.safetensors"), &stray_header, 16);

        // On Unix, also place a real FIFO named `stray_fifo.safetensors` alongside
        // the canonical checkpoint; opening a FIFO without a writer would block
        // indefinitely, so both `Weights::load_with_prefix` (prefixed) and
        // `Weights::load` (full `tensor_prefix = None`) must ignore it completely
        // and return immediately.
        #[cfg(unix)]
        {
            let stray_fifo = dir.join("stray_fifo.safetensors");
            let c_path = CString::new(stray_fifo.as_os_str().as_encoded_bytes()).unwrap();
            let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
            assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
        }

        let w_prefixed = Weights::load_with_prefix(&dir, Some("decoder.")).unwrap();
        assert!(w_prefixed.tensors.contains_key("decoder.a.weight"));
        assert!(!w_prefixed.tensors.contains_key("decoder.stray.weight"));
        assert!(!w_prefixed.tensors.contains_key("encoder.x.weight"));

        // Full load (`tensor_prefix = None`) must also complete immediately
        // without blocking on the stray FIFO and load only the canonical file.
        let w_full = Weights::load(&dir).unwrap();
        assert!(w_full.tensors.contains_key("decoder.a.weight"));
        assert!(w_full.tensors.contains_key("encoder.x.weight"));
        assert!(!w_full.tensors.contains_key("decoder.stray.weight"));
        std::fs::remove_dir_all(&dir).ok();

        // Even when a canonical-named entry (`model.safetensors`) is itself a FIFO,
        // the `metadata().is_file()` guard must skip it before `File::open` without
        // blocking for both prefixed and full (`None`) prewarming.
        #[cfg(unix)]
        {
            let fifo_dir = temp_dir("canonical_fifo");
            let fifo_path = fifo_dir.join("model.safetensors");
            let c_path = CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
            let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
            assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
            prewarm_tts_checkpoint(&fifo_dir, Some("decoder."));
            prewarm_tts_checkpoint(&fifo_dir, None);
            std::fs::remove_dir_all(&fifo_dir).ok();
        }
    }

    #[test]
    fn rejects_out_of_bounds_ranges_and_corrupt_canonical_checkpoint() {
        let dir = temp_dir("oob_and_corrupt");
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        // 1. `safetensors_prefix_byte_ranges` must return `None` when any matching
        //    tensor's declared `data_offsets` exceed `file_len` (rather than clamping
        //    to EOF and reading partial/corrupt data).
        let oob_end_path = dir.join("oob_end.safetensors");
        let oob_end_header = serde_json::json!({
            "decoder.a.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "decoder.oob.weight": {"dtype": "F32", "shape": [1020], "data_offsets": [16, 4096]},
        });
        write_synthetic_safetensors(&oob_end_path, &oob_end_header, 32);
        let mut oob_end_file = File::open(&oob_end_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut oob_end_file, "decoder."),
            None,
            "matching tensor whose data_offsets end exceeds file_len must return None"
        );

        let oob_start_path = dir.join("oob_start.safetensors");
        let oob_start_header = serde_json::json!({
            "decoder.past_eof.weight": {"dtype": "F32", "shape": [16], "data_offsets": [64, 128]},
        });
        write_synthetic_safetensors(&oob_start_path, &oob_start_header, 32);
        let mut oob_start_file = File::open(&oob_start_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut oob_start_file, "decoder."),
            None,
            "matching tensor whose data_offsets start >= file_len must return None"
        );

        let inverted_path = dir.join("inverted.safetensors");
        let inverted_header = serde_json::json!({
            "decoder.inverted.weight": {"dtype": "F32", "shape": [4], "data_offsets": [32, 16]},
        });
        write_synthetic_safetensors(&inverted_path, &inverted_header, 64);
        let mut inverted_file = File::open(&inverted_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut inverted_file, "decoder."),
            None,
            "inverted data_offsets must return None"
        );

        let overflow_path = dir.join("overflow.safetensors");
        let overflow_header = serde_json::json!({
            "decoder.overflow.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, u64::MAX]},
        });
        write_synthetic_safetensors(&overflow_path, &overflow_header, 32);
        let mut overflow_file = File::open(&overflow_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut overflow_file, "decoder."),
            None,
            "overflowing data_offsets must return None"
        );

        // 2. Both `Weights::load` and `Weights::load_with_prefix(..., Some("decoder."))`
        //    must reject a corrupt canonical `model.safetensors` immediately at header
        //    validation before any prewarm happens.
        let canonical = dir.join("model.safetensors");
        let bad_header = b"not valid json!!";
        let mut corrupt_bytes = Vec::new();
        corrupt_bytes.extend_from_slice(&(bad_header.len() as u64).to_le_bytes());
        corrupt_bytes.extend_from_slice(bad_header);
        corrupt_bytes.extend_from_slice(&[0u8; 64]);
        std::fs::write(&canonical, &corrupt_bytes).unwrap();

        let err_full = match Weights::load(&dir) {
            Ok(_) => panic!("Weights::load must reject corrupt canonical model.safetensors"),
            Err(e) => e,
        };
        assert!(
            err_full.reason.contains("Failed to load safetensors"),
            "unexpected error for full load of corrupt safetensors: {}",
            err_full.reason
        );

        let err_prefixed = match Weights::load_with_prefix(&dir, Some("decoder.")) {
            Ok(_) => {
                panic!("Weights::load_with_prefix must reject corrupt canonical model.safetensors")
            }
            Err(e) => e,
        };
        assert!(
            err_prefixed.reason.contains("Failed to load safetensors"),
            "unexpected error for prefixed load of corrupt safetensors: {}",
            err_prefixed.reason
        );

        // Also verify truncated-payload canonical `model.safetensors` (header declares
        // data_offsets beyond EOF) is rejected immediately by both entry points.
        write_synthetic_safetensors(&canonical, &oob_end_header, 32);
        let err_trunc_full = match Weights::load(&dir) {
            Ok(_) => panic!("Weights::load must reject truncated canonical model.safetensors"),
            Err(e) => e,
        };
        assert!(
            err_trunc_full.reason.contains("Failed to load safetensors"),
            "unexpected error for full load of truncated safetensors: {}",
            err_trunc_full.reason
        );

        let err_trunc_prefixed = match Weights::load_with_prefix(&dir, Some("decoder.")) {
            Ok(_) => panic!(
                "Weights::load_with_prefix must reject truncated canonical model.safetensors"
            ),
            Err(e) => e,
        };
        assert!(
            err_trunc_prefixed
                .reason
                .contains("Failed to load safetensors"),
            "unexpected error for prefixed load of truncated safetensors: {}",
            err_trunc_prefixed.reason
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_prefix_bounds_prewarm_to_declared_ranges_and_load_defers_reads() {
        // 1. Trailing junk bytes past the last declared tensor must be ignored
        //    both by `safetensors_prefix_byte_ranges(..., "")` and by full
        //    (`tensor_prefix = None`) `prewarm_tts_checkpoint`.
        let trailing_dir = temp_dir("trailing_junk");
        let trailing_path = trailing_dir.join("model.safetensors");
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "decoder.a.weight": {"dtype": "F32", "shape": [256], "data_offsets": [0, 1024]},
            "encoder.b.weight": {"dtype": "F32", "shape": [256], "data_offsets": [1024, 2048]},
        });
        let declared_bytes = 2048u64;
        let trailing_junk = 131_072usize;
        let data_start = write_synthetic_safetensors(
            &trailing_path,
            &header,
            declared_bytes as usize + trailing_junk,
        );

        let mut f = File::open(&trailing_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut f, ""),
            Some(vec![(data_start, data_start + declared_bytes)]),
            "empty prefix must cover only declared tensor byte ranges and ignore trailing bytes"
        );
        let _ = take_prewarm_log_for_test();
        let bytes_read = prewarm_tts_checkpoint(&trailing_dir, None);
        assert_eq!(
            bytes_read, declared_bytes,
            "full prewarm must read only declared tensor bytes, never trailing bytes"
        );
        assert_eq!(
            take_prewarm_log_for_test(),
            vec![(trailing_dir.clone(), declared_bytes)]
        );

        // Out-of-bounds declared tensor extents must also bail out under empty prefix `""`.
        let oob_path = trailing_dir.join("oob.safetensors");
        let oob_header = serde_json::json!({
            "a.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b.weight": {"dtype": "F32", "shape": [1020], "data_offsets": [16, 4096]},
        });
        write_synthetic_safetensors(&oob_path, &oob_header, 32);
        let mut oob_f = File::open(&oob_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut oob_f, ""),
            None,
            "empty prefix must reject files with out-of-bounds declared tensor extents"
        );
        std::fs::remove_dir_all(&trailing_dir).ok();

        // 2. `Weights::load` and `Weights::load_with_prefix` must defer page-cache
        //    prewarming and keep tensor payloads lazy until `prewarm()` or GPU eval.
        let dir = temp_dir("deferred_prewarm");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        write_synthetic_safetensors(
            &dir.join("model.safetensors"),
            &header,
            declared_bytes as usize,
        );

        let _ = take_prewarm_log_for_test();
        let w = Weights::load(&dir).unwrap();
        assert!(
            take_prewarm_log_for_test().is_empty(),
            "Weights::load must not prewarm checkpoint payloads eagerly"
        );
        for (name, arr) in &w.tensors {
            assert!(
                !arr.is_available(),
                "tensor {name} must stay lazy until prewarm/eval"
            );
        }
        w.prewarm();
        assert_eq!(
            take_prewarm_log_for_test(),
            vec![(dir.clone(), declared_bytes)],
            "Weights::prewarm must read declared bytes once explicitly invoked"
        );
        let refs: Vec<&MxArray> = w.tensors.values().collect();
        eval_chunks(&refs).unwrap();
        for (name, arr) in &w.tensors {
            assert!(
                arr.is_available(),
                "tensor {name} must be available after eval_chunks"
            );
        }

        let _ = take_prewarm_log_for_test();
        let w_pref = Weights::load_with_prefix(&dir, Some("decoder.")).unwrap();
        assert!(
            take_prewarm_log_for_test().is_empty(),
            "Weights::load_with_prefix must not prewarm eagerly"
        );
        for (name, arr) in &w_pref.tensors {
            assert!(
                !arr.is_available(),
                "prefixed tensor {name} must stay lazy until eval"
            );
        }
        w_pref.prewarm();
        assert_eq!(
            take_prewarm_log_for_test(),
            vec![(dir.clone(), 1024)],
            "prefixed Weights::prewarm must read only matching tensor bytes"
        );

        let w_test = Weights::from_tensors_for_test(HashMap::new());
        w_test.prewarm();
        assert!(take_prewarm_log_for_test().is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }
}
