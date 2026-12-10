mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use mlx_core::array::memory::WeightsResident;
    #[cfg(target_os = "macos")]
    use mlx_core::cold_tier::{AlignedDigestBuf, DIGEST_IO_ALIGN};
    use mlx_core::cold_tier::{
        COLD_CACHE_DIR_ENV, CheckpointFiles, CheckpointLoadGuard, ColdSidecarCounters,
        ColdSidecarTelemetry, ColdTierGeometry, DOUBLE_BUFFER_CHUNK_BYTES,
        DOUBLE_BUFFER_THRESHOLD_BYTES, DOWNLOAD_COMPLETE_MARKER, DownloadManifest, StreamingSha256,
        build_model_fingerprint, cold_cache_stats, cold_cache_stats_snapshot,
        cold_restore_families, cold_restore_supported, cold_sidecar_counters, cold_sidecar_stats,
        cold_sidecar_telemetry, full_shard_digest, full_shard_digest_with_params,
        global_cold_cache, read_download_manifest, resolve_persist_cold, sidecar_counter_test_lock,
        try_install_cold_sidecar,
    };
    #[cfg(unix)]
    use mlx_core::cold_tier::{MANAGED_SUBDIR, open_managed_cold_cache};
    use mlx_core::utils::gguf_source::GgufIdentity;
    use mlx_paged_attn::{ColdCacheFingerprint, ColdGroup, ColdSidecar, ColdSidecarLayout};
    use sha2::{Digest, Sha256};

    fn unique_tmp(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("mlx-{tag}-{}-{n}-{nanos}", std::process::id()))
    }

    #[test]
    fn checkpoint_load_guard_tracks_the_full_snapshot_bracket() {
        let stable = unique_tmp("checkpoint-guard-stable");
        std::fs::create_dir_all(&stable).unwrap();
        std::fs::write(stable.join("model.safetensors"), b"one").unwrap();
        let mut guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&stable), true);
        guard.record_read();
        assert!(guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&stable);

        let omitted = unique_tmp("checkpoint-guard-omitted");
        std::fs::create_dir_all(&omitted).unwrap();
        std::fs::write(omitted.join("model.safetensors"), b"one").unwrap();
        let guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&omitted), true);
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&omitted);

        let before_changed = unique_tmp("checkpoint-guard-before-changed");
        std::fs::create_dir_all(&before_changed).unwrap();
        let shard = before_changed.join("model.safetensors");
        std::fs::write(&shard, b"one").unwrap();
        let mut guard =
            CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&before_changed), true);
        std::fs::write(&shard, b"different-length").unwrap();
        guard.record_read();
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&before_changed);

        let after_changed = unique_tmp("checkpoint-guard-after-changed");
        std::fs::create_dir_all(&after_changed).unwrap();
        let shard = after_changed.join("model.safetensors");
        std::fs::write(&shard, b"one").unwrap();
        let mut guard =
            CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&after_changed), true);
        guard.record_read();
        std::fs::write(&shard, b"different-length").unwrap();
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&after_changed);

        let missing = unique_tmp("checkpoint-guard-missing");
        let _ = std::fs::remove_dir_all(&missing);
        let mut guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&missing), true);
        guard.record_read();
        assert!(!guard.stable_after_fingerprint());

        let disabled = unique_tmp("checkpoint-guard-disabled");
        let mut guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&disabled), false);
        std::fs::create_dir_all(&disabled).unwrap();
        std::fs::write(disabled.join("model.safetensors"), b"one").unwrap();
        guard.record_read();
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&disabled);
    }

    fn geometry() -> ColdTierGeometry {
        ColdTierGeometry {
            block_size: 16,
            num_layers: 24,
            num_kv_heads: 2,
            head_size: 128,
            cache_dtype: "BFloat16".to_string(),
        }
    }

    /// Write a minimal but well-formed safetensors file: the 8-byte LE header
    /// length prefix, the JSON header, then the raw data payload.
    fn write_safetensors(path: &Path, header: &str, data: &[u8]) {
        let header_bytes = header.as_bytes();
        let mut bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_bytes);
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    /// Shared header: two finetunes of the same base carry the identical
    /// tensor layout (names/shapes/offsets), so their headers and total byte
    /// sizes match — only the weight bytes differ.
    const SHARED_HEADER: &str = r#"{"w":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}"#;

    /// A witness standing in for a real `materialize_weights` pass. Its counts
    /// only have to be non-zero: `build_model_fingerprint` refuses a witness
    /// that materialized nothing, and every identity test here is about the
    /// shard bytes, not the pass size.
    fn materialized() -> WeightsResident {
        WeightsResident::for_test(1, 4096)
    }

    fn restored_sidecar(layout: ColdSidecarLayout) -> ColdSidecar {
        let fingerprint = ColdCacheFingerprint::from_components([b"aux-install".as_slice()]);
        let key = mlx_paged_attn::ColdCacheKey::chain(
            layout.group,
            fingerprint,
            None,
            &[1, 2, 3, 4],
            &[],
            0,
            0,
        );
        let tensor_count = layout.tensor_count().unwrap_or(0);
        let bytes_per_tensor = layout.bytes_per_tensor;
        ColdSidecar {
            key,
            fingerprint,
            layout,
            tensors: vec![vec![0xA5; bytes_per_tensor]; tensor_count],
        }
    }

    #[test]
    fn cold_sidecar_transaction_validates_once_and_commits_only_after_seating() {
        let _guard = sidecar_counter_test_lock();
        let layout = ColdSidecarLayout {
            group: ColdGroup::ConvState,
            boundary_tokens: 32,
            num_layers: 2,
            tensors_per_layer: 2,
            dtype: "BFloat16".to_string(),
            dims: vec![2, 4],
            bytes_per_tensor: 16,
        };
        let before = cold_sidecar_telemetry();
        let mut seated = false;
        let installed = try_install_cold_sidecar(
            Some(restored_sidecar(layout.clone())),
            &layout,
            |tensors, boundary| {
                assert_eq!(boundary, 32);
                assert_eq!(tensors.len(), 4);
                assert_eq!(
                    cold_sidecar_telemetry().installed,
                    before.installed,
                    "the transaction must not commit before the family seats state"
                );
                seated = true;
                Ok::<_, napi::Error>(Some(boundary))
            },
        )
        .expect("matching restored sidecar");
        assert!(seated);
        assert_eq!(installed, Some(32));
        assert_eq!(cold_sidecar_telemetry().installed, before.installed + 1);

        let mut wrong_layout = layout.clone();
        wrong_layout.dims = vec![4, 2];
        let mut rejected_callback_ran = false;
        assert!(
            try_install_cold_sidecar(
                Some(restored_sidecar(layout.clone())),
                &wrong_layout,
                |_tensors, _boundary| {
                    rejected_callback_ran = true;
                    Ok::<_, napi::Error>(Some(()))
                },
            )
            .expect("layout mismatch is a cache miss")
            .is_none(),
            "loaded-model geometry mismatch must fail closed"
        );
        assert!(!rejected_callback_ran);
        let mut wrong_group = layout.clone();
        wrong_group.group = ColdGroup::SlidingWindow;
        assert!(
            try_install_cold_sidecar(
                Some(restored_sidecar(layout.clone())),
                &wrong_group,
                |_tensors, _boundary| Ok::<_, napi::Error>(Some(())),
            )
            .expect("group mismatch is a cache miss")
            .is_none(),
            "a payload from another auxiliary group must fail closed"
        );
        let mut wrong_boundary = layout.clone();
        wrong_boundary.boundary_tokens = 16;
        assert!(
            try_install_cold_sidecar(
                Some(restored_sidecar(layout.clone())),
                &wrong_boundary,
                |_tensors, _boundary| Ok::<_, napi::Error>(Some(())),
            )
            .expect("boundary mismatch is a cache miss")
            .is_none(),
            "a payload at another token boundary must fail closed"
        );
        let decode_error = try_install_cold_sidecar(
            Some(restored_sidecar(layout.clone())),
            &layout,
            |_tensors, _boundary| Err::<Option<()>, _>(napi::Error::from_reason("decode failed")),
        )
        .expect_err("family decode error must escape the transaction");
        assert_eq!(decode_error.reason, "decode failed");
        let declined = try_install_cold_sidecar(
            Some(restored_sidecar(layout.clone())),
            &layout,
            |_tensors, _boundary| Ok::<_, napi::Error>(None::<()>),
        )
        .expect("family decline is a cache miss");
        assert!(declined.is_none());
        assert_eq!(
            cold_sidecar_telemetry().installed,
            before.installed + 1,
            "rejected, failed, and declined payloads must not advance telemetry"
        );
    }

    fn build(dir: &Path) -> Option<ColdCacheFingerprint> {
        build_with_witness(dir, &materialized())
    }

    fn build_with_witness(dir: &Path, weights: &WeightsResident) -> Option<ColdCacheFingerprint> {
        let config = br#"{"model_type":"qwen3","hidden_size":1024}"#;
        build_model_fingerprint(
            "qwen3",
            CheckpointFiles::Dir(dir),
            Some(config),
            &geometry(),
            weights,
        )
    }

    /// Pin a shard file's modification time. The cheap manifest path now folds
    /// mtime into the fingerprint, so tests that assert cross-dir EQUALITY of
    /// the cheap path must equalize the shard mtime across the two dirs.
    fn set_shard_mtime(path: &Path, time: std::time::SystemTime) {
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(time)
            .unwrap();
    }

    #[test]
    fn cold_restore_allowlist_covers_gated_families_only() {
        // Dense: the pool holds the whole prefix.
        assert!(cold_restore_supported("qwen3"));
        // Gemma4 restores full and sliding groups at one exact boundary.
        assert!(cold_restore_supported("gemma4"));
        assert!(resolve_persist_cold("gemma4", Some("1"), Some(true)));
        assert!(cold_restore_supported("muse_glimmer"));
        assert!(resolve_persist_cold("muse_glimmer", Some("1"), Some(true)));
        // A DFlash2 load keeps its cold KV only under a state object of its
        // own tier (`crate::disk_tier`), never the process tier.
        assert!(!cold_restore_supported("qwen3_5"));
        assert!(!cold_restore_supported("qwen3_5_moe"));
        // LFM2 dense and MoE share the same exact-boundary ShortConv codec.
        assert!(cold_restore_supported("lfm2"));
        assert!(cold_restore_supported("lfm2_moe"));
        // Unknown spellings still fail closed.
        for family in [
            // Fails closed on anything unrecognized, including near-misses.
            "Qwen3",
            "qwen3 ",
            "qwen3_dense",
            "Qwen3_5",
            "qwen3_5 ",
            "Gemma4",
            "gemma4_text",
            "Muse_Glimmer",
            "muse_glimmer_text",
            "",
        ] {
            assert!(
                !cold_restore_supported(family),
                "{family:?} must not be cold-restorable"
            );
        }
        // The napi surface a TypeScript test compares against must expose the
        // same list, not a superset.
        assert_eq!(
            cold_restore_families(),
            vec![
                "qwen3".to_string(),
                "gemma4".to_string(),
                "muse_glimmer".to_string(),
                "lfm2".to_string(),
                "lfm2_moe".to_string()
            ]
        );
    }

    /// A default `mlx serve` / `mlx agent` / desktop host writes
    /// `MLX_PERSIST_PAGED_CACHE=1` and `--no-persist-cache` writes `0`; a
    /// load with no config of its own follows it for every family here.
    #[test]
    fn host_switch_reaches_every_cold_family() {
        for family in cold_restore_families() {
            assert!(resolve_persist_cold(&family, Some("1"), None), "{family}");
            assert!(!resolve_persist_cold(&family, Some("0"), None), "{family}");
            assert!(!resolve_persist_cold(&family, None, None), "{family}");
        }
    }

    #[test]
    fn fingerprint_binds_to_full_content_beyond_sampled_windows() {
        // Regression for the sampling gap the round-1 fix left open: identical
        // config, identical shard filename, identical shard SIZE, and bytes
        // that match inside the old head/middle/tail 256 KiB windows — they
        // differ ONLY at an offset BETWEEN the windows. Fixed-window sampling
        // returned EQUAL here (silent cross-model KV restore); a full content
        // digest must return DIFFERENT. Data region is 2 MiB so the three
        // 256 KiB windows leave uncovered gaps; the mutated offset (500_000)
        // sits in the first gap `[256 KiB, ~896 KiB)`.
        const DATA_LEN: usize = 2 * 1024 * 1024;
        const GAP_OFFSET: usize = 500_000;
        let base = unique_tmp("cold-fp-gap");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let mut data_a = vec![0u8; DATA_LEN];
        let mut data_b = vec![0u8; DATA_LEN];
        // Mutate ONE byte deep in the sampling gap; everything the old windows
        // covered (first/middle/last 256 KiB) stays byte-identical.
        data_a[GAP_OFFSET] = 0x11;
        data_b[GAP_OFFSET] = 0x22;
        write_safetensors(&dir_a.join("model.safetensors"), SHARED_HEADER, &data_a);
        write_safetensors(&dir_b.join("model.safetensors"), SHARED_HEADER, &data_b);

        let size_a = std::fs::metadata(dir_a.join("model.safetensors"))
            .unwrap()
            .len();
        let size_b = std::fs::metadata(dir_b.join("model.safetensors"))
            .unwrap()
            .len();
        assert_eq!(size_a, size_b, "test fixture must keep shard sizes equal");

        let fp_a = build(&dir_a).expect("fingerprint a");
        let fp_b = build(&dir_b).expect("fingerprint b");
        assert_ne!(
            fp_a, fp_b,
            "a byte differing only OUTSIDE the sampled windows must still split the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Reference legacy shard digest computed directly with `sha2::Sha256` over
    /// `b"mlx-node:cold-shard-full:v1\0" || size.to_le_bytes() || file_bytes`.
    fn legacy_shard_digest_ref(path: &Path) -> (u64, [u8; 32]) {
        let bytes = std::fs::read(path).expect("read shard for legacy reference digest");
        let size = bytes.len() as u64;
        let mut hasher = Sha256::new();
        hasher.update(b"mlx-node:cold-shard-full:v1\0");
        hasher.update(size.to_le_bytes());
        hasher.update(&bytes);
        (size, hasher.finalize().into())
    }

    #[test]
    fn full_shard_digest_matches_legacy_sha256_for_small_and_double_buffered_shards() {
        const THRESHOLD: u64 = 64 * 1024;
        const CHUNK: usize = 32 * 1024;

        let base = unique_tmp("cold-fp-legacy-parity");
        std::fs::create_dir_all(&base).unwrap();

        // 1. Small shard (single-threaded path <= threshold).
        let small = base.join("small.safetensors");
        let small_data: Vec<u8> = (0..16_384usize)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        write_safetensors(&small, SHARED_HEADER, &small_data);
        assert_eq!(
            full_shard_digest(&small).expect("small digest"),
            legacy_shard_digest_ref(&small),
            "small shard digest must be bit-for-bit identical to legacy SHA-256"
        );

        // 2. Double-buffered path on both exact chunk-multiple and non-multiple lengths.
        for (name, len) in [
            ("exact.safetensors", 256 * 1024usize),
            ("odd.safetensors", 256 * 1024 + 77),
        ] {
            let path = base.join(name);
            let data: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(17) ^ (i >> 8)) as u8)
                .collect();
            let header =
                format!(r#"{{"w":{{"dtype":"U8","shape":[{len}],"data_offsets":[0,{len}]}}}}"#);
            write_safetensors(&path, &header, &data);
            let expected = legacy_shard_digest_ref(&path);
            let actual = full_shard_digest_with_params(&path, THRESHOLD, CHUNK).expect(name);
            assert_eq!(
                actual, expected,
                "double-buffered digest ({name}) must be bit-for-bit identical to legacy SHA-256"
            );
        }

        // 3. Real >16 MiB shard exercising production double-buffered path + 1-byte mutations.
        const DATA_LEN: usize = 17 * 1024 * 1024;
        let large = base.join("large.safetensors");
        let header = r#"{"w":{"dtype":"U8","shape":[17825792],"data_offsets":[0,17825792]}}"#;
        let pinned_mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let mut data = vec![0x42u8; DATA_LEN];
        write_safetensors(&large, header, &data);
        set_shard_mtime(&large, pinned_mtime);
        let orig_len = std::fs::metadata(&large).unwrap().len();
        assert!(
            orig_len > DOUBLE_BUFFER_THRESHOLD_BYTES,
            "fixture must exceed DOUBLE_BUFFER_THRESHOLD_BYTES ({orig_len} <= {DOUBLE_BUFFER_THRESHOLD_BYTES})"
        );
        let dig_orig = full_shard_digest(&large).expect("original >16 MiB digest");
        assert_eq!(
            dig_orig,
            legacy_shard_digest_ref(&large),
            ">16 MiB shard digest must be bit-for-bit identical to legacy SHA-256"
        );

        // Mutate 1 byte mid-file and restore exact mtime.
        let mid_offset = 8 * 1024 * 1024 + 12345;
        data[mid_offset] ^= 0x01;
        write_safetensors(&large, header, &data);
        set_shard_mtime(&large, pinned_mtime);
        assert_eq!(std::fs::metadata(&large).unwrap().len(), orig_len);
        let dig_mid = full_shard_digest(&large).expect("mutated mid-file digest");
        assert_ne!(
            dig_orig, dig_mid,
            "mutating 1 mid-file byte in a >16 MiB shard with identical size/header/mtime must split digest"
        );
        assert_eq!(dig_mid, legacy_shard_digest_ref(&large));

        // Restore mid byte and mutate 1 byte past 16 MiB, restoring exact mtime.
        data[mid_offset] ^= 0x01;
        let tail_offset = 16 * 1024 * 1024 + 4096;
        data[tail_offset] ^= 0x80;
        write_safetensors(&large, header, &data);
        set_shard_mtime(&large, pinned_mtime);
        assert_eq!(std::fs::metadata(&large).unwrap().len(), orig_len);
        let dig_tail = full_shard_digest(&large).expect("mutated >16 MiB tail digest");
        assert_ne!(
            dig_orig, dig_tail,
            "mutating 1 byte past 16 MiB with identical size/header/mtime must split digest"
        );
        assert_eq!(dig_tail, legacy_shard_digest_ref(&large));

        // Missing file fails safe to None.
        assert!(full_shard_digest(&base.join("missing.safetensors")).is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn full_shard_digest_zero_ubc_mincore_single_and_double_buffered() {
        use std::os::unix::io::AsRawFd;

        fn count_resident_pages(path: &Path) -> (usize, usize) {
            let file = std::fs::File::open(path).expect("open for mincore");
            let file_len = file.metadata().expect("metadata").len() as usize;
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let n_pages = file_len.div_ceil(page_size);
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    file_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
            let mut vec = vec![0u8; n_pages];
            let rc = unsafe { libc::mincore(ptr, file_len, vec.as_mut_ptr() as *mut libc::c_char) };
            assert_eq!(rc, 0, "mincore failed");
            unsafe {
                libc::munmap(ptr, file_len);
            }
            (vec.iter().filter(|&&b| (b & 1) != 0).count(), n_pages)
        }

        fn write_clean_aligned_file(path: &Path, total_bytes: usize, seed: u8) -> [u8; 32] {
            assert_eq!(total_bytes % DIGEST_IO_ALIGN, 0);
            let file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(path)
                .expect("create clean shard");
            let fd = file.as_raw_fd();
            unsafe {
                assert_eq!(libc::fcntl(fd, libc::F_NOCACHE, 1), 0);
                let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
            }
            let mut hasher = Sha256::new();
            hasher.update(b"mlx-node:cold-shard-full:v1\0");
            hasher.update((total_bytes as u64).to_le_bytes());

            let mut chunk = AlignedDigestBuf::new(1024 * 1024).unwrap();
            let mut written = 0usize;
            while written < total_bytes {
                let take = (total_bytes - written).min(chunk.len());
                for (i, byte) in chunk.as_mut_slice()[..take].iter_mut().enumerate() {
                    *byte = ((written + i).wrapping_mul(31) as u8) ^ seed;
                }
                hasher.update(&chunk.as_slice()[..take]);
                let mut off = 0usize;
                while off < take {
                    let n = unsafe {
                        libc::pwrite(
                            fd,
                            chunk.as_slice().as_ptr().add(off) as *const libc::c_void,
                            take - off,
                            (written + off) as libc::off_t,
                        )
                    };
                    assert!(n > 0, "pwrite failed");
                    off += n as usize;
                }
                written += take;
            }
            file.sync_all().expect("sync_all");
            hasher.finalize().into()
        }

        let base = unique_tmp("cold-fp-nocache-mincore");
        std::fs::create_dir_all(&base).unwrap();

        // 1. Single-buffer path (2 MiB <= 16 MiB threshold).
        let small_path = base.join("small.safetensors");
        let small_expected = write_clean_aligned_file(&small_path, 2 * 1024 * 1024, 0x3A);
        let (pre_small, small_pages) = count_resident_pages(&small_path);
        assert_eq!(
            pre_small, 0,
            "small fixture must start with 0 resident pages"
        );
        let (sz_s, dig_s) = full_shard_digest(&small_path).expect("small digest");
        assert_eq!(sz_s, 2 * 1024 * 1024);
        assert_eq!(dig_s, small_expected);
        let (post_small, _) = count_resident_pages(&small_path);
        assert_eq!(
            post_small, 0,
            "single-buffer full_shard_digest must leave 0/{small_pages} pages in UBC (got {post_small})"
        );

        // 2. Double-buffer ping-pong path (20 MiB > 16 MiB threshold).
        let large_path = base.join("large.safetensors");
        let large_expected = write_clean_aligned_file(&large_path, 20 * 1024 * 1024, 0x7C);
        let (pre_large, large_pages) = count_resident_pages(&large_path);
        assert_eq!(
            pre_large, 0,
            "large fixture must start with 0 resident pages"
        );
        let (sz_l, dig_l) = full_shard_digest(&large_path).expect("large digest");
        assert_eq!(sz_l, 20 * 1024 * 1024);
        assert_eq!(dig_l, large_expected);
        let (post_large, _) = count_resident_pages(&large_path);
        assert_eq!(
            post_large, 0,
            "double-buffered full_shard_digest must leave 0/{large_pages} pages in UBC (got {post_large})"
        );

        // 3. Positive control: normal cached read of small_path MUST populate UBC.
        let ctrl_expected = legacy_shard_digest_ref(&small_path);
        assert_eq!(ctrl_expected, (2 * 1024 * 1024, small_expected));
        let (post_ctrl, _) = count_resident_pages(&small_path);
        assert!(
            post_ctrl > 0,
            "positive control cached read must populate UBC (got 0/{small_pages})"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn fingerprint_preserves_legacy_cache_identity_for_large_local_checkpoint() {
        // Prove zero cache invalidation across upgrade for unchanged local checkpoints
        // (>16 MiB shard without a download manifest): `build_model_fingerprint` must
        // reproduce the exact legacy `ColdCacheFingerprint` built with `sha2::Sha256`.
        const DATA_LEN: usize = 17 * 1024 * 1024;
        let dir = unique_tmp("cold-fp-legacy-upgrade");
        std::fs::create_dir_all(&dir).unwrap();
        let shard_name = "model.safetensors";
        let shard_path = dir.join(shard_name);
        let header = r#"{"w":{"dtype":"U8","shape":[17825792],"data_offsets":[0,17825792]}}"#;
        let data = vec![0x5Au8; DATA_LEN];
        write_safetensors(&shard_path, header, &data);

        let (size, legacy_digest) = legacy_shard_digest_ref(&shard_path);
        let config = br#"{"model_type":"qwen3","hidden_size":1024}"#;
        let geom = geometry();
        let legacy_components: Vec<Vec<u8>> = vec![
            b"qwen3".to_vec(),
            config.to_vec(),
            b"cold-identity:full-digest:v1\0".to_vec(),
            shard_name.as_bytes().to_vec(),
            size.to_le_bytes().to_vec(),
            legacy_digest.to_vec(),
            geom.block_size.to_le_bytes().to_vec(),
            geom.num_layers.to_le_bytes().to_vec(),
            geom.num_kv_heads.to_le_bytes().to_vec(),
            geom.head_size.to_le_bytes().to_vec(),
            geom.cache_dtype.clone().into_bytes(),
        ];
        let legacy_fp =
            ColdCacheFingerprint::from_components(legacy_components.iter().map(Vec::as_slice));

        let actual_fp = build(&dir).expect("current fingerprint for >16 MiB checkpoint");
        assert_eq!(
            actual_fp, legacy_fp,
            "upgraded fingerprint must match legacy cold-shard-full:v1 identity bit-for-bit"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shard_parallel_dir_identity_matches_sequential_legacy_fingerprint() {
        let dir = unique_tmp("cold-fp-multi-shard");
        std::fs::create_dir_all(&dir).unwrap();

        // Create 4 shards out of sorted order with distinct sizes and contents.
        let shards = [
            ("model-00003-of-00004.safetensors", 32 * 1024usize, 0x33u8),
            ("model-00001-of-00004.safetensors", 16 * 1024usize, 0x11u8),
            ("model-00004-of-00004.safetensors", 48 * 1024usize, 0x44u8),
            ("model-00002-of-00004.safetensors", 24 * 1024usize, 0x22u8),
        ];
        for (name, len, fill) in shards {
            let header =
                format!(r#"{{"w":{{"dtype":"U8","shape":[{len}],"data_offsets":[0,{len}]}}}}"#);
            write_safetensors(&dir.join(name), &header, &vec![fill; len]);
        }

        // Compute the sequential legacy fingerprint in sorted shard-name order.
        let mut sorted_names: Vec<&str> = shards.iter().map(|(n, _, _)| *n).collect();
        sorted_names.sort();
        let config = br#"{"model_type":"qwen3","hidden_size":1024}"#;
        let geom = geometry();
        let mut expected_components: Vec<Vec<u8>> = vec![
            b"qwen3".to_vec(),
            config.to_vec(),
            b"cold-identity:full-digest:v1\0".to_vec(),
        ];
        for name in &sorted_names {
            let (size, digest) = legacy_shard_digest_ref(&dir.join(name));
            expected_components.push(name.as_bytes().to_vec());
            expected_components.push(size.to_le_bytes().to_vec());
            expected_components.push(digest.to_vec());
        }
        expected_components.push(geom.block_size.to_le_bytes().to_vec());
        expected_components.push(geom.num_layers.to_le_bytes().to_vec());
        expected_components.push(geom.num_kv_heads.to_le_bytes().to_vec());
        expected_components.push(geom.head_size.to_le_bytes().to_vec());
        expected_components.push(geom.cache_dtype.clone().into_bytes());
        let expected_fp =
            ColdCacheFingerprint::from_components(expected_components.iter().map(Vec::as_slice));

        let actual_fp = build(&dir).expect("parallel multi-shard fingerprint");
        assert_eq!(
            actual_fp, expected_fp,
            "parallel multi-shard push_dir_identity must match sequential legacy fingerprint exactly"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_sha256_matches_sha2_reference_and_reports_throughput() {
        // Verify empty, small, and chunked inputs match `sha2::Sha256` exactly.
        for sample in [&[][..], b"a", b"mlx-node:cold-shard-full:v1\0hello-world"] {
            let mut streaming = StreamingSha256::new();
            #[cfg(windows)]
            assert!(
                streaming.is_cng(),
                "Windows StreamingSha256 must initialize Win32 CNG provider"
            );
            streaming.update(sample);
            let actual = streaming.finalize().expect("streaming finalize");
            let expected: [u8; 32] = Sha256::digest(sample).into();
            assert_eq!(actual, expected);
        }

        // Verify 64 MiB streaming digest across 4 MiB chunks and measure throughput.
        const BUF_LEN: usize = 64 * 1024 * 1024;
        let data = vec![0xA5u8; BUF_LEN];
        let start = std::time::Instant::now();
        let mut streaming = StreamingSha256::new();
        for chunk in data.chunks(DOUBLE_BUFFER_CHUNK_BYTES) {
            streaming.update(chunk);
        }
        let actual = streaming.finalize().expect("64 MiB streaming finalize");
        let elapsed = start.elapsed();
        let gb_per_sec = (BUF_LEN as f64 / (1024.0 * 1024.0 * 1024.0)) / elapsed.as_secs_f64();
        eprintln!(
            "[bench] StreamingSha256 64 MiB: {:.2} ms ({:.2} GB/s)",
            elapsed.as_secs_f64() * 1000.0,
            gb_per_sec
        );

        let expected: [u8; 32] = Sha256::digest(&data).into();
        assert_eq!(
            actual, expected,
            "64 MiB StreamingSha256 digest must match sha2::Sha256 bit-for-bit"
        );
    }

    #[test]
    fn fingerprint_is_deterministic_for_identical_bytes() {
        let base = unique_tmp("cold-fp-determinism");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[3u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[3u8; 4096],
        );

        let fp_a = build(&dir_a).expect("fingerprint a");
        let fp_b = build(&dir_b).expect("fingerprint b");
        assert_eq!(
            fp_a, fp_b,
            "identical bytes must yield identical fingerprints"
        );
        // Same directory re-read must reproduce the fingerprint (restart
        // determinism — persistence hinges on this).
        assert_eq!(fp_a, build(&dir_a).unwrap());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_shard_disables_persistence() {
        // A shard the full digest cannot read to completion (here a dangling
        // symlink whose `File::open` fails) means a COMPLETE identity cannot be
        // established, so the builder must fail-safe to `None` rather than bind
        // under a partial identity that could collide with another model.
        let dir = unique_tmp("cold-fp-unreadable");
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(
            dir.join("nonexistent-target"),
            dir.join("model.safetensors"),
        )
        .unwrap();
        assert!(
            build(&dir).is_none(),
            "an unreadable shard must disable persistence, not weaken the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_refuses_a_witness_that_materialized_nothing() {
        // The `WeightsResident` parameter is a compile-time ordering gate: the
        // identity read must run AFTER the loader's lazy `pread` of the shards.
        // A bare ZST gate would be launderable — `materialize_weights(&[])?`
        // above the attach mints a witness while reading nothing — so the
        // witness carries counts and a zero-coverage one is refused here.
        let dir = unique_tmp("cold-fp-empty-witness");
        std::fs::create_dir_all(&dir).unwrap();
        write_safetensors(&dir.join("model.safetensors"), SHARED_HEADER, &[7u8; 4096]);

        assert!(
            build_with_witness(&dir, &materialized()).is_some(),
            "a real materialize pass over this shard must yield a fingerprint"
        );
        assert!(
            build_with_witness(&dir, &WeightsResident::for_test(0, 0)).is_none(),
            "a witness that materialized nothing proves nothing about these shard \
             bytes, so persistence must stay off"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_shards_disables_persistence() {
        let dir = unique_tmp("cold-fp-noshards");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        assert!(
            build(&dir).is_none(),
            "a directory with no weight shard has no content to bind"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_revision_discriminates_identical_weights() {
        // Cheap manifest path: markers whose `files` cover the shard, so the
        // immutable repo+revision identifies the bytes without reading them.
        let base = unique_tmp("cold-fp-marker");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Byte-identical weights: without a marker they collide (intended —
        // truly identical checkpoints share persisted KV).
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[5u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[5u8; 4096],
        );
        assert_eq!(build(&dir_a).unwrap(), build(&dir_b).unwrap());

        // A differing pinned revision must split them even though every weight
        // byte matches.
        std::fs::write(
            dir_a.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#,
        )
        .unwrap();
        std::fs::write(
            dir_b.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","files":["config.json","model.safetensors"],"completedAt":"2026-01-02T00:00:00Z"}"#,
        )
        .unwrap();
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "a differing manifest revision must split identical weights"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn manifest_path_uses_provenance_not_weight_bytes() {
        // When the marker covers the shard, the fingerprint is driven by the
        // immutable repo+revision and NOT by the weight bytes. Two dirs with
        // the SAME marker but DIFFERENT shard bytes therefore fingerprint
        // EQUAL — observable proof the cheap path never reads the weights.
        let base = unique_tmp("cold-fp-marker-cheap");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Same size, DIFFERENT bytes — a full digest would split them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[1u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[2u8; 4096],
        );
        let marker = br#"{"repo":"acme/base","revision":"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        // Equalize the shard mtime so the ONLY difference is the weight bytes:
        // the cheap path folds in name+size+mtime+provenance, so proving it
        // still fingerprints EQUAL here proves it never read the weight bytes.
        let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        set_shard_mtime(&dir_a.join("model.safetensors"), mtime);
        set_shard_mtime(&dir_b.join("model.safetensors"), mtime);
        assert_eq!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "the manifest path must bind to repo+revision and skip reading weight bytes"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn manifest_mtime_discriminates_identical_provenance() {
        // Regression guard for the cheap-path mtime binding: two dirs identical
        // in marker (repo+revision), shard filename, shard BYTES, and size, but
        // with DIFFERENT shard mtimes, must fingerprint DIFFERENTLY. An
        // out-of-band in-place rewrite that preserves size still moves mtime, so
        // stale KV can no longer silently cross-restore under an unchanged
        // marker.
        let base = unique_tmp("cold-fp-marker-mtime");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Byte-identical, same size: only the differing mtime can split them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[7u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[7u8; 4096],
        );
        let marker = br#"{"repo":"acme/base","revision":"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        set_shard_mtime(
            &dir_a.join("model.safetensors"),
            std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000),
        );
        set_shard_mtime(
            &dir_b.join("model.safetensors"),
            std::time::UNIX_EPOCH + std::time::Duration::from_secs(2_000_000),
        );
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "the cheap path must fold in shard mtime so a same-size in-place rewrite splits the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn incomplete_manifest_falls_back_to_full_digest() {
        // A marker that does NOT list every on-disk shard cannot be trusted to
        // pin the bytes, so the builder falls back to the full digest — which
        // splits differing bytes even under an otherwise identical marker.
        let base = unique_tmp("cold-fp-marker-partial");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[3u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[4u8; 4096],
        );
        // `files` omits the shard -> not covered -> fallback path.
        let marker = br#"{"repo":"acme/base","revision":"cafef00dcafef00dcafef00dcafef00dcafef00d","files":["config.json"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "an incomplete marker must not suppress the full-digest split"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn subdir_manifest_entry_does_not_cover_top_level_shard() {
        // On-disk shards enumerate as top-level basenames. A marker whose
        // `files` list the real weight under a subdir names a DIFFERENT file, so
        // it must NOT cover a distinct top-level shard of the same basename:
        // coverage fails, the builder falls to the full digest, and
        // byte-different top-level shards of equal size fingerprint DIFFERENTLY
        // (no basename-collision cross-model KV restore).
        let base = unique_tmp("cold-fp-subdir");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Same size, DIFFERENT bytes: only the full digest can split them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[1u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[2u8; 4096],
        );
        // `files` lists the shard under a subdir -> does not cover the top-level
        // `model.safetensors` -> full-digest fallback.
        let marker = br#"{"repo":"acme/base","revision":"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef","files":["config.json","weights/model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "a subdir-prefixed manifest entry must not cover a distinct top-level shard"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn mutable_revision_marker_is_rejected() {
        // A legacy marker can pin a MUTABLE ref (e.g. "main") that could point
        // at different weights across downloads. `read_download_manifest` must
        // reject any non-40-hex revision, forcing the sound full-digest path.
        let base = unique_tmp("cold-fp-mutable-rev");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Same size, DIFFERENT bytes: the cheap path (same marker) would bind
        // them EQUAL; only a full digest splits them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[1u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[2u8; 4096],
        );
        // Otherwise valid marker (files cover the shard) but a mutable revision.
        let marker = br#"{"repo":"acme/base","revision":"main","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        assert!(
            read_download_manifest(&dir_a).is_none(),
            "a mutable (non-40-hex) revision must be rejected outright"
        );
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "a mutable-revision marker must not take the cheap path: full digest must split differing bytes"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn covers_all_shards_requires_single_component_basename() {
        let shards = vec!["model.safetensors".to_string()];
        let manifest = |files: &[&str]| DownloadManifest {
            repo: Some("acme/base".to_string()),
            revision: "deadbeef".to_string(),
            files: files.iter().map(|s| s.to_string()).collect(),
        };
        // Positive: the bare top-level basename covers (cheap path preserved).
        assert!(manifest(&["model.safetensors"]).covers_all_shards(&shards));
        // Negative: any directory prefix / absolute / dot segment names a
        // DIFFERENT (or malformed) file and must fall through to full digest.
        assert!(!manifest(&["weights/model.safetensors"]).covers_all_shards(&shards));
        assert!(!manifest(&["/model.safetensors"]).covers_all_shards(&shards));
        assert!(!manifest(&["../model.safetensors"]).covers_all_shards(&shards));
        assert!(!manifest(&["./model.safetensors"]).covers_all_shards(&shards));
        // Negative: a trailing slash/dot is a DIFFERENT raw string. `Path`
        // normalization would fold these back to `model.safetensors` and
        // wrongly report coverage; raw equality must reject them.
        assert!(!manifest(&["model.safetensors/"]).covers_all_shards(&shards));
        assert!(!manifest(&["model.safetensors/."]).covers_all_shards(&shards));
        assert!(!manifest(&["model.safetensors//"]).covers_all_shards(&shards));
    }

    #[test]
    fn manifest_timestamp_does_not_shift_fingerprint() {
        // Re-downloading the SAME snapshot rewrites `completedAt` but keeps
        // `repo`/`revision`; the fingerprint must not move (no false miss).
        let base = unique_tmp("cold-fp-marker-ts");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[9u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[9u8; 4096],
        );
        std::fs::write(
            dir_a.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"cccccccccccccccccccccccccccccccccccccccc","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#,
        )
        .unwrap();
        std::fs::write(
            dir_b.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"cccccccccccccccccccccccccccccccccccccccc","files":["config.json","model.safetensors"],"completedAt":"2026-07-20T12:34:56Z"}"#,
        )
        .unwrap();
        // Only the manifest `completedAt` differs; equalize the shard mtime so
        // the cheap-path fingerprint (name+size+mtime+provenance) is driven
        // purely by the identical repo+revision.
        let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        set_shard_mtime(&dir_a.join("model.safetensors"), mtime);
        set_shard_mtime(&dir_b.join("model.safetensors"), mtime);
        assert_eq!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "only the manifest timestamp differs — the fingerprint must be stable"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    // GLOBAL is a process-wide OnceLock, so this must stay the ONLY test in
    // the binary that initializes it: one test, ordered assertions.
    #[test]
    fn stats_reflect_env_overridden_init() {
        let before = cold_cache_stats();
        assert!(
            !before.enabled,
            "GLOBAL initialized before the only init test ran"
        );
        assert_eq!(before.hits, 0.0);
        assert!(before.root.is_empty());
        assert!(cold_cache_stats_snapshot().is_none());

        let dir = std::env::temp_dir().join(format!("mlx-cold-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let foreign_tmp = dir.join("foo.tmp");
        let foreign_data = dir.join("data.txt");
        std::fs::write(&foreign_tmp, b"foreign").unwrap();
        std::fs::write(&foreign_data, b"data").unwrap();
        #[cfg(unix)]
        let parent_mode = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o7777
        };

        // SAFETY: this is the only test in the binary touching
        // MLX_COLD_CACHE_DIR and nothing else reads it concurrently.
        unsafe { std::env::set_var(COLD_CACHE_DIR_ENV, &dir) };
        let manager = global_cold_cache().expect("temp-dir cold tier must open");
        assert_eq!(manager.root(), dir.join("mlx-paged-v1"));
        assert!(manager.root().is_dir());
        assert!(
            foreign_tmp.exists(),
            "init must not delete files in the user-supplied parent dir"
        );
        assert!(foreign_data.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&dir).unwrap().permissions().mode() & 0o7777,
                parent_mode,
                "init must not chmod the user-supplied parent dir"
            );
        }

        let after = cold_cache_stats();
        assert!(after.enabled);
        assert_eq!(after.root, manager.root().display().to_string());
        assert!(after.quota_bytes > 0.0);
        assert!(cold_cache_stats_snapshot().is_some());

        // SAFETY: see above.
        unsafe { std::env::remove_var(COLD_CACHE_DIR_ENV) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Uses the non-global helper only: never initializes GLOBAL and never
    // reads MLX_COLD_CACHE_DIR, so it stays independent of the single
    // OnceLock-initializing test above.
    #[cfg(unix)]
    #[test]
    fn managed_child_symlink_or_file_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("mlx-cold-symlink-{}", std::process::id()));
        let victim = base.join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        let marker = victim.join("marker.txt");
        let victim_tmp = victim.join("foo.tmp");
        std::fs::write(&marker, b"marker").unwrap();
        std::fs::write(&victim_tmp, b"tmp").unwrap();
        let victim_mode = std::fs::metadata(&victim).unwrap().permissions().mode() & 0o7777;

        let parent = base.join("parent");
        std::fs::create_dir_all(&parent).unwrap();
        std::os::unix::fs::symlink(&victim, parent.join(MANAGED_SUBDIR)).unwrap();
        assert!(
            open_managed_cold_cache(&parent).is_none(),
            "a symlinked managed child must be refused, not followed"
        );
        assert!(marker.exists());
        assert!(victim_tmp.exists());
        assert_eq!(
            std::fs::metadata(&victim).unwrap().permissions().mode() & 0o7777,
            victim_mode,
            "refusal must precede any chmod through the link"
        );

        let file_parent = base.join("parent-file");
        std::fs::create_dir_all(&file_parent).unwrap();
        std::fs::write(file_parent.join(MANAGED_SUBDIR), b"not a directory").unwrap();
        assert!(
            open_managed_cold_cache(&file_parent).is_none(),
            "a non-directory managed child must be refused"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    /// Each recorder must move its own counter and ONLY its own. Run against a
    /// fresh instance, so every count starts at zero and the whole snapshot can
    /// be compared exactly — a recorder wired to the wrong field, or bumping
    /// two at once, changes a field this asserts on.
    #[test]
    fn each_sidecar_recorder_moves_only_its_own_counter() {
        let counters = ColdSidecarCounters::default();
        assert_eq!(counters.snapshot(), ColdSidecarTelemetry::default());

        counters.record_capture_reached();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                ..Default::default()
            }
        );

        counters.record_chain_empty();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                ..Default::default()
            }
        );

        counters.record_boundary_skip();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                ..Default::default()
            }
        );

        counters.record_already_persisted();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                ..Default::default()
            }
        );

        counters.record_enqueued();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                enqueued: 1,
                ..Default::default()
            }
        );

        counters.record_queue_drop();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                enqueued: 1,
                queue_drops: 1,
                ..Default::default()
            }
        );

        counters.record_install();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                enqueued: 1,
                queue_drops: 1,
                installed: 1,
            }
        );
    }

    /// The process-wide instance the capture paths actually record into is the
    /// same type, so a call through the free function lands in the same field.
    #[test]
    fn the_process_wide_counters_are_the_ones_the_capture_paths_record_into() {
        let _serialized = sidecar_counter_test_lock();
        let before = cold_sidecar_telemetry();
        cold_sidecar_counters().record_boundary_skip();
        cold_sidecar_counters().record_capture_reached();
        let after = cold_sidecar_telemetry();
        assert_eq!(after.boundary_skips, before.boundary_skips + 1);
        assert_eq!(after.capture_reached, before.capture_reached + 1);
    }

    /// The napi mirror must carry each counter into the field of the SAME name.
    ///
    /// Asserted as a DELTA with a distinct increment per field, never as
    /// equality against a fixed snapshot: the counters are one process-wide
    /// static that earlier tests have already moved, so absolute values are not
    /// reproducible — and, more importantly, equal absolute values would let a
    /// cross-wired field (`capture_reached: telemetry.chain_empty`) pass
    /// whenever the two counters happened to agree. Distinct increments make
    /// every permutation observable.
    #[test]
    fn the_napi_sidecar_mirror_carries_each_counter_into_its_own_field() {
        let _serialized = sidecar_counter_test_lock();
        let before = cold_sidecar_stats();
        let counters = cold_sidecar_counters();
        for _ in 0..1 {
            counters.record_capture_reached();
        }
        for _ in 0..2 {
            counters.record_chain_empty();
        }
        for _ in 0..3 {
            counters.record_boundary_skip();
        }
        for _ in 0..4 {
            counters.record_already_persisted();
        }
        for _ in 0..5 {
            counters.record_enqueued();
        }
        for _ in 0..6 {
            counters.record_queue_drop();
        }
        for _ in 0..7 {
            counters.record_install();
        }
        let after = cold_sidecar_stats();
        assert_eq!(after.capture_reached - before.capture_reached, 1.0);
        assert_eq!(after.chain_empty - before.chain_empty, 2.0);
        assert_eq!(after.boundary_skips - before.boundary_skips, 3.0);
        assert_eq!(after.already_persisted - before.already_persisted, 4.0);
        assert_eq!(after.enqueued - before.enqueued, 5.0);
        assert_eq!(after.queue_drops - before.queue_drops, 6.0);
        assert_eq!(after.installed - before.installed, 7.0);

        // …and it must agree with the plain-Rust reader the parity harness
        // uses, so the two can never report different truths about the same
        // static.
        let telemetry = cold_sidecar_telemetry();
        let mirror = cold_sidecar_stats();
        assert_eq!(mirror.capture_reached, telemetry.capture_reached as f64);
        assert_eq!(mirror.chain_empty, telemetry.chain_empty as f64);
        assert_eq!(mirror.boundary_skips, telemetry.boundary_skips as f64);
        assert_eq!(mirror.already_persisted, telemetry.already_persisted as f64);
        assert_eq!(mirror.enqueued, telemetry.enqueued as f64);
        assert_eq!(mirror.queue_drops, telemetry.queue_drops as f64);
        assert_eq!(mirror.installed, telemetry.installed as f64);
    }

    /// A real manager, a real write failure, and the counter read back through
    /// the same `stats()` snapshot the napi mirror maps from.
    ///
    /// The point is that BOTH new block counters move only for their own
    /// event: the failed write must not register as a decline, and the two
    /// declines must not register as writes. Asserted with distinct counts (1
    /// vs 2) so a crossed pair cannot pass.
    #[cfg(unix)]
    #[test]
    fn a_failed_write_and_a_refused_restore_land_in_different_block_counters() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!(
            "mlx-cold-tier-block-counters-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let Ok(manager) = mlx_paged_attn::ColdCacheManager::open_at(root.clone(), 1 << 30, 0, 4)
        else {
            eprintln!("skipping block-counter test: cold cache root would not open");
            return;
        };

        // Revoke write permission on the already-open root, so the enqueued
        // sidecar fails against the real filesystem rather than a hook.
        let _ = std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o500));
        let key = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::ConvState,
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"counters".as_slice()]),
            None,
            &[1, 2, 3, 4],
            &[],
            0,
            0,
        );
        let layout = mlx_paged_attn::ColdSidecarLayout {
            group: mlx_paged_attn::ColdGroup::ConvState,
            boundary_tokens: 16,
            num_layers: 1,
            tensors_per_layer: 1,
            dtype: "BFloat16".to_string(),
            dims: vec![2, 2],
            bytes_per_tensor: 8,
        };
        let accepted = manager
            .enqueue_sidecar(mlx_paged_attn::ColdSidecar {
                key,
                fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                    b"counters".as_slice()
                ]),
                layout,
                tensors: vec![vec![0u8; 8]],
            })
            .unwrap_or(false);
        let durable = manager.drain(std::time::Duration::from_secs(10));

        manager.record_restore_decline();
        manager.record_restore_decline();

        let stats = manager.stats();
        // Every observation is taken before the root is made writable again,
        // and every assertion after it: a panic here must not unwind past the
        // restore and leave an undeletable directory in the temp dir.
        let _ = std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700));

        assert!(accepted, "the queue must accept the write it cannot land");
        assert!(
            !durable,
            "the drain must report the covered write as not durable"
        );
        assert_eq!(stats.write_errors, 1, "one write, refused by the disk");
        assert_eq!(stats.restore_declines, 2, "two restores, refused by policy");
        assert_eq!(stats.bytes_written, 0, "nothing landed");
        assert_eq!(stats.queue_drops, 0, "the queue was never full");
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);

        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_gguf_file(path: &Path, arch: &str, seed: u8) {
        let data = [seed; 64];
        let bytes = mlx_core::utils::gguf_test_fixtures::build_minimal_gguf(
            &[(
                "general.architecture",
                mlx_core::utils::gguf::GgufMetaValue::String(arch.to_string()),
            )],
            &[(
                "a.weight",
                &[16],
                mlx_core::utils::gguf::GgufTensorType::F32,
                &data,
            )],
        );
        std::fs::write(path, bytes).unwrap();
    }

    fn gguf_file_identity(path: &Path) -> mlx_core::utils::gguf_source::GgufFileIdentity {
        let header = mlx_core::utils::gguf::parse_gguf(path).unwrap();
        mlx_core::utils::gguf_source::file_identity(
            path,
            &header,
            &std::fs::metadata(path).unwrap(),
        )
        .unwrap()
    }

    fn build_gguf(identity: &GgufIdentity) -> Option<ColdCacheFingerprint> {
        build_model_fingerprint(
            "qwen3_5",
            CheckpointFiles::Gguf(identity),
            Some(br#"{"model_type":"qwen3_5"}"#),
            &geometry(),
            &materialized(),
        )
    }

    fn gguf_dir(tag: &str) -> PathBuf {
        let dir = unique_tmp(tag);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn gguf_fingerprint_is_some_for_asset_dir_without_safetensors() {
        let dir = gguf_dir("gguf-fp-asset-dir");
        let asset = dir.join("asset");
        std::fs::create_dir_all(&asset).unwrap();
        std::fs::write(asset.join("config.json"), b"{}").unwrap();
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);

        assert!(
            build(&asset).is_none(),
            "an asset dir has no shard, so the Dir identity stays off"
        );
        let files = CheckpointFiles::new(&asset, Some(&identity));
        assert!(
            build_model_fingerprint("qwen3_5", files, Some(b"{}"), &geometry(), &materialized())
                .is_some(),
            "a GGUF load must get a fingerprint from its GGUF files"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_stable_across_reopen() {
        let dir = gguf_dir("gguf-fp-reopen");
        let main = dir.join("main.gguf");
        let companion = dir.join("mmproj.gguf");
        write_gguf_file(&main, "qwen35", 1);
        write_gguf_file(&companion, "clip", 2);
        let first = build_gguf(&GgufIdentity::new(
            &[gguf_file_identity(&main)],
            Some(&gguf_file_identity(&companion)),
        ))
        .expect("first load");
        let second = build_gguf(&GgufIdentity::new(
            &[gguf_file_identity(&main)],
            Some(&gguf_file_identity(&companion)),
        ))
        .expect("second load");
        assert_eq!(
            first, second,
            "two loads of unchanged GGUFs must share the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_touch() {
        let dir = gguf_dir("gguf-fp-touch");
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);
        let before = build_gguf(&identity).expect("before");
        let mtime = std::fs::metadata(&main).unwrap().modified().unwrap();
        set_shard_mtime(&main, mtime - std::time::Duration::from_secs(10));
        let after = build_gguf(&identity).expect("after");
        assert_ne!(before, after, "a touched GGUF must change the fingerprint");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_len() {
        let dir = gguf_dir("gguf-fp-len");
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);
        let before = build_gguf(&identity).expect("before");
        let mtime = std::fs::metadata(&main).unwrap().modified().unwrap();
        {
            use std::io::Write;
            let mut file = std::fs::File::options().append(true).open(&main).unwrap();
            file.write_all(&[0u8; 32]).unwrap();
        }
        set_shard_mtime(&main, mtime);
        let after = build_gguf(&identity).expect("after");
        assert_ne!(
            before, after,
            "a GGUF of another length must change the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_companion_change() {
        let dir = gguf_dir("gguf-fp-companion");
        let main = dir.join("main.gguf");
        let first = dir.join("mmproj-a.gguf");
        let second = dir.join("mmproj-b.gguf");
        write_gguf_file(&main, "qwen35", 1);
        write_gguf_file(&first, "clip", 2);
        write_gguf_file(&second, "clip", 3);
        let main_identity = gguf_file_identity(&main);
        let with_first = build_gguf(&GgufIdentity::new(
            std::slice::from_ref(&main_identity),
            Some(&gguf_file_identity(&first)),
        ))
        .expect("first companion");
        let with_second = build_gguf(&GgufIdentity::new(
            std::slice::from_ref(&main_identity),
            Some(&gguf_file_identity(&second)),
        ))
        .expect("second companion");
        let without = build_gguf(&GgufIdentity::new(
            std::slice::from_ref(&main_identity),
            None,
        ))
        .expect("no companion");
        assert_ne!(
            with_first, with_second,
            "another companion must change the fingerprint"
        );
        assert_ne!(
            with_first, without,
            "dropping the companion must change the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_header_byte() {
        let dir = gguf_dir("gguf-fp-header");
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);
        write_gguf_file(&main, "qwen36", 1);
        let rewritten = gguf_file_identity(&main);
        assert_ne!(
            rewritten.header_digest, identity.files[0].header_digest,
            "the rewrite must change a header byte"
        );
        let mut same_stat = identity.clone();
        same_stat.files[0].header_digest = rewritten.header_digest;
        assert_ne!(
            build_gguf(&identity).expect("old header"),
            build_gguf(&same_stat).expect("new header"),
            "a GGUF with another header must change the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_guard_detects_swap_between_snapshots() {
        let dir = gguf_dir("gguf-guard-swap");
        let main = dir.join("main.gguf");
        let companion = dir.join("mmproj.gguf");
        write_gguf_file(&main, "qwen35", 1);
        write_gguf_file(&companion, "clip", 2);
        let identity = GgufIdentity::new(
            &[gguf_file_identity(&main)],
            Some(&gguf_file_identity(&companion)),
        );
        let files = CheckpointFiles::Gguf(&identity);

        let mut guard = CheckpointLoadGuard::before_read(files, true);
        guard.record_read();
        assert!(
            guard.stable_after_fingerprint(),
            "unchanged GGUFs are stable"
        );

        let swap = |path: &Path, arch: &str| {
            let staged = path.with_extension("staged");
            write_gguf_file(&staged, arch, 9);
            std::fs::rename(&staged, path).unwrap();
        };
        let mut guard = CheckpointLoadGuard::before_read(files, true);
        swap(&companion, "clip");
        guard.record_read();
        assert!(
            !guard.stable_after_fingerprint(),
            "a companion swapped during the load must keep cold persistence off"
        );

        let mut guard = CheckpointLoadGuard::before_read(files, true);
        guard.record_read();
        swap(&main, "qwen35");
        assert!(
            !guard.stable_after_fingerprint(),
            "a main GGUF swapped after the read must keep cold persistence off"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

mod cold_tier_shard_identity_tests {
    use std::fs;

    use mlx_core::cold_tier::{shard_identities_stable, snapshot_shard_identities};

    fn unique_tmp(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CTR: AtomicU64 = AtomicU64::new(0);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-shard-id-{}-{tag}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn missing_dir_fails_safe_to_none() {
        let dir =
            std::env::temp_dir().join(format!("mlx-qwen3-shard-id-missing-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(
            snapshot_shard_identities(&dir).is_none(),
            "an unreadable directory must fail safe (None → cold tier stays off)"
        );
    }

    #[test]
    fn stable_when_unchanged() {
        let dir = unique_tmp("stable");
        fs::write(dir.join("model.safetensors"), b"weights-v1").unwrap();
        let a = snapshot_shard_identities(&dir).expect("snapshot A");
        let b = snapshot_shard_identities(&dir).expect("snapshot B");
        assert!(a.contains_key("model.safetensors"));
        assert!(a == b, "two snapshots of an unchanged shard must be equal");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_reinstall_swap() {
        let dir = unique_tmp("reinstall");
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir).expect("before");

        // Simulate a reinstall: remove + recreate with different content, so
        // both the inode (unix) and the byte length change even if the OS
        // reuses the inode.
        fs::remove_file(&shard).unwrap();
        fs::write(&shard, b"weights-v2-different-length").unwrap();
        let after = snapshot_shard_identities(&dir).expect("after");

        assert!(
            before != after,
            "a mid-load shard swap must be detected as changed"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_added_shard() {
        let dir = unique_tmp("added");
        fs::write(dir.join("model-00001-of-00002.safetensors"), b"a").unwrap();
        let before = snapshot_shard_identities(&dir).expect("before");
        fs::write(dir.join("model-00002-of-00002.safetensors"), b"b").unwrap();
        let after = snapshot_shard_identities(&dir).expect("after");
        assert!(
            before != after,
            "a shard appearing during load must be detected as changed"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ignores_non_shard_files() {
        let dir = unique_tmp("ignore");
        fs::write(dir.join("model.safetensors"), b"w").unwrap();
        fs::write(dir.join("config.json"), b"{}").unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let snap = snapshot_shard_identities(&dir).expect("snap");
        assert_eq!(snap.len(), 1, "only .safetensors shards are tracked");
        assert!(snap.contains_key("model.safetensors"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_stable_across_all_three_snapshots() {
        let dir = unique_tmp("bracket-stable");
        fs::write(dir.join("model.safetensors"), b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir);
        let at_mmap = snapshot_shard_identities(&dir);
        let after_fp = snapshot_shard_identities(&dir);
        assert!(
            shard_identities_stable(&before, &at_mmap, &after_fp),
            "unchanged shards across the whole bracket must stay eligible for cold tier"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_swap_straddling_mmap_disables() {
        // Window 1: a swap between the before-mmap snapshot and the mmap makes
        // `at_mmap` differ from `before`, even though `at_mmap == after_fp`.
        let dir = unique_tmp("bracket-window1");
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir);
        fs::remove_file(&shard).unwrap();
        fs::write(&shard, b"weights-v2-different-length").unwrap();
        let at_mmap = snapshot_shard_identities(&dir);
        let after_fp = snapshot_shard_identities(&dir);
        assert!(
            at_mmap == after_fp,
            "identity is stable after the straddling swap"
        );
        assert!(
            !shard_identities_stable(&before, &at_mmap, &after_fp),
            "a swap straddling the mmap must disable cold persistence"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_swap_during_fingerprint_read_disables() {
        // Window 2: `before == at_mmap`, but a swap during the fingerprint read
        // makes the after-fingerprint snapshot differ → cold disabled.
        let dir = unique_tmp("bracket-window2");
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir);
        let at_mmap = snapshot_shard_identities(&dir);
        assert!(before == at_mmap, "no change before the fingerprint read");
        fs::remove_file(&shard).unwrap();
        fs::write(&shard, b"weights-v2-different-length").unwrap();
        let after_fp = snapshot_shard_identities(&dir);
        assert!(
            !shard_identities_stable(&before, &at_mmap, &after_fp),
            "a swap during the fingerprint read must disable cold persistence"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_unreadable_at_any_checkpoint_disables() {
        let dir = unique_tmp("bracket-none");
        fs::write(dir.join("model.safetensors"), b"w").unwrap();
        let snap = snapshot_shard_identities(&dir);
        assert!(snap.is_some());
        assert!(
            !shard_identities_stable(&None, &snap, &snap),
            "an unreadable before-mmap snapshot must fail safe"
        );
        assert!(
            !shard_identities_stable(&snap, &None, &snap),
            "an unreadable at-mmap snapshot must fail safe"
        );
        assert!(
            !shard_identities_stable(&snap, &snap, &None),
            "an unreadable after-fingerprint snapshot must fail safe"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batched_state_cold_restore_extend_is_bit_exact_and_cleans_up_on_incomplete_chain() {
        use std::sync::{Arc, Mutex};

        use mlx_core::disk_tier::TierHandle;
        use mlx_core::transformer::cold_tier::{
            ColdContextBacking, ColdTierContext, sync_restore_blocks,
        };
        use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{
            BlockAllocator, ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout,
            ColdCacheManager, ColdGroup, ColdLayerBlock, LayerKVPool, PagedAttentionConfig,
        };

        // Default (absent) TierHandle reports disabled all-zero ColdCacheStatsJs.
        let empty_stats = TierHandle::default().cold_cache_stats();
        assert!(!empty_stats.enabled);
        assert_eq!(empty_stats.hits, 0.0);
        assert_eq!(empty_stats.root, "");

        if !cfg!(target_os = "macos") && !mlx_core::accelerator::cuda_ops_available() {
            return;
        }

        let root = unique_tmp("batched-state-restore-extend");
        let _ = fs::remove_dir_all(&root);
        let manager = Arc::new(
            ColdCacheManager::open_at(root.clone(), 128 << 20, 0, 16)
                .expect("open temp ColdCacheManager"),
        );

        let block_size = 16u32;
        let num_layers = 2u32;
        let num_kv_heads = 2u32;
        let head_size = 64u32;
        let cfg = PagedAttentionConfig {
            block_size,
            num_kv_heads,
            head_size,
            num_layers,
            gpu_memory_mb: 64,
            max_seq_len: Some(512),
            max_batch_size: Some(2),
        };
        let pool_src = Arc::new(
            LayerKVPool::new_for_test(cfg.clone(), 8, num_layers, MetalDtype::BFloat16)
                .expect("pool_src"),
        );
        let (k_len, v_len) = pool_src.block_blob_bytes().expect("blob bytes");
        let fp = ColdCacheFingerprint::from_components([b"batched-state-restore-test".as_slice()]);

        let layout = ColdCacheLayout {
            block_size,
            num_layers,
            num_kv_heads,
            head_size,
            cache_dtype: "BFloat16".to_string(),
            key_bytes_per_layer: k_len as usize,
            value_bytes_per_layer: v_len as usize,
        };

        // Persist 4 full blocks (`64` tokens) with distinct per-block / per-layer byte patterns.
        let num_persisted = 4usize;
        let prompt_tokens: Vec<u32> = (1..=(num_persisted * block_size as usize + 1))
            .map(|t| t as u32)
            .collect();
        let mut expected_blocks: Vec<Vec<(Vec<u8>, Vec<u8>)>> = Vec::with_capacity(num_persisted);
        let mut parent_key: Option<ColdCacheKey> = None;
        for idx in 0..num_persisted {
            let toks = &prompt_tokens[idx * block_size as usize..(idx + 1) * block_size as usize];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, parent_key, toks, &[], 0, idx);
            let mut block_layers_expected = Vec::with_capacity(num_layers as usize);
            let mut cold_layers = Vec::with_capacity(num_layers as usize);
            for layer in 0..num_layers as usize {
                let keys: Vec<u8> = (0..k_len as usize)
                    .map(|i| ((idx * 53 + layer * 19 + i) & 0xFF) as u8)
                    .collect();
                let values: Vec<u8> = (0..v_len as usize)
                    .map(|i| ((idx * 71 + layer * 29 + i + 7) & 0xFF) as u8)
                    .collect();
                block_layers_expected.push((keys.clone(), values.clone()));
                cold_layers.push(ColdLayerBlock { keys, values });
            }
            expected_blocks.push(block_layers_expected);
            assert!(
                manager
                    .enqueue(ColdCacheBlock {
                        key,
                        fingerprint: fp,
                        tokens: toks.to_vec(),
                        layout: layout.clone(),
                        layers: cold_layers,
                    })
                    .expect("enqueue cold block")
            );
            parent_key = Some(key);
        }
        assert!(
            manager.drain(std::time::Duration::from_secs(10)),
            "all persisted blocks must land"
        );

        // 1. Happy path: batched state-backed restore_extend restores all 4 blocks bit-for-bit
        //    and bumps SYNC_RESTORE_BLOCKS by 4.
        let pool_dst = Arc::new(
            LayerKVPool::new_for_test(cfg.clone(), 8, num_layers, MetalDtype::BFloat16)
                .expect("pool_dst"),
        );
        let alloc_dst = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let mut adapter_dst =
            PagedKVCacheAdapter::new(Arc::clone(&alloc_dst), Arc::clone(&pool_dst), block_size)
                .expect("adapter_dst");
        adapter_dst.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: fp,
            backing: ColdContextBacking::StateOnly,
        });

        let sync_before = sync_restore_blocks();
        adapter_dst.reset_for_new_request(1).expect("reset req 1");
        adapter_dst.arm_state_restore((num_persisted * block_size as usize) as u32);
        let cached = adapter_dst
            .find_cached_prefix(&prompt_tokens, &[], 0, false)
            .expect("find_cached_prefix");
        assert_eq!(
            cached.cached_token_count,
            (num_persisted * block_size as usize) as u32
        );
        assert!(adapter_dst.state_restored());
        assert_eq!(
            sync_restore_blocks(),
            sync_before + num_persisted as u64,
            "batched state restore_extend must bump SYNC_RESTORE_BLOCKS by keys.len()"
        );
        let stats_after_hit = manager.stats();
        assert_eq!(stats_after_hit.hits, num_persisted as u64);
        assert!(stats_after_hit.bytes_restored > 0);
        let restored_ids: Vec<u32> = cached.blocks.iter().map(|b| b.block_id).collect();
        assert_eq!(restored_ids.len(), num_persisted);
        for (idx, block_id) in restored_ids.iter().copied().enumerate() {
            let actual = pool_dst
                .read_block_all_layers(block_id)
                .expect("read restored block");
            assert_eq!(
                actual, expected_blocks[idx],
                "restored block {idx} (phys {block_id}) must match persisted bytes bit-for-bit"
            );
        }

        // 2. Incomplete chain (5th block missing on disk): must decline with zero leaked blocks.
        let pool_miss = Arc::new(
            LayerKVPool::new_for_test(cfg.clone(), 8, num_layers, MetalDtype::BFloat16)
                .expect("pool_miss"),
        );
        let alloc_miss = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let mut adapter_miss =
            PagedKVCacheAdapter::new(Arc::clone(&alloc_miss), Arc::clone(&pool_miss), block_size)
                .expect("adapter_miss");
        adapter_miss.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: fp,
            backing: ColdContextBacking::StateOnly,
        });
        let longer_tokens: Vec<u32> = (1..=(5 * block_size as usize + 1))
            .map(|t| t as u32)
            .collect();
        adapter_miss.reset_for_new_request(2).expect("reset req 2");
        adapter_miss.arm_state_restore(5 * block_size);
        let cached_miss = adapter_miss
            .find_cached_prefix(&longer_tokens, &[], 0, false)
            .expect("find_cached_prefix incomplete");
        assert_eq!(cached_miss.cached_token_count, 0);
        assert!(cached_miss.blocks.is_empty());
        assert!(!adapter_miss.state_restored());
        assert_eq!(
            alloc_miss.lock().unwrap().num_free_blocks(),
            8,
            "incomplete state chain must leak zero blocks"
        );
        assert_eq!(manager.stats().restore_declines, 1);

        // 3. Insufficient pool capacity (only 2 blocks available for 4-block state):
        //    must decline cleanly with zero leaked blocks.
        let pool_small = Arc::new(
            LayerKVPool::new_for_test(cfg, 2, num_layers, MetalDtype::BFloat16)
                .expect("pool_small"),
        );
        let alloc_small = Arc::new(Mutex::new(BlockAllocator::new(2, 2, block_size)));
        let mut adapter_small = PagedKVCacheAdapter::new(
            Arc::clone(&alloc_small),
            Arc::clone(&pool_small),
            block_size,
        )
        .expect("adapter_small");
        adapter_small.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: fp,
            backing: ColdContextBacking::StateOnly,
        });
        adapter_small.reset_for_new_request(3).expect("reset req 3");
        adapter_small.arm_state_restore((num_persisted * block_size as usize) as u32);
        let cached_small = adapter_small
            .find_cached_prefix(&prompt_tokens, &[], 0, false)
            .expect("find_cached_prefix small pool");
        assert_eq!(cached_small.cached_token_count, 0);
        assert!(cached_small.blocks.is_empty());
        assert!(!adapter_small.state_restored());
        assert_eq!(
            alloc_small.lock().unwrap().num_free_blocks(),
            2,
            "reserve failure must leave all pool blocks free"
        );
        assert_eq!(manager.stats().restore_declines, 2);

        drop(adapter_dst);
        drop(adapter_miss);
        drop(adapter_small);
        drop(manager);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn state_cold_restore_missing_first_block_does_not_evict_hot_prefix_under_pressure() {
        use std::sync::{Arc, Mutex};

        use mlx_core::transformer::cold_tier::{ColdContextBacking, ColdTierContext};
        use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{
            BlockAllocator, ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout,
            ColdCacheManager, ColdGroup, ColdLayerBlock, LayerKVPool, PagedAttentionConfig,
        };

        if !cfg!(target_os = "macos") && !mlx_core::accelerator::cuda_ops_available() {
            return;
        }

        let root = unique_tmp("state-restore-decode-before-reserve");
        let _ = fs::remove_dir_all(&root);
        let manager = Arc::new(
            ColdCacheManager::open_at(root.clone(), 128 << 20, 0, 64)
                .expect("open temp ColdCacheManager"),
        );

        let block_size = 16u32;
        let num_layers = 2u32;
        let num_kv_heads = 2u32;
        let head_size = 64u32;
        let cfg = PagedAttentionConfig {
            block_size,
            num_kv_heads,
            head_size,
            num_layers,
            gpu_memory_mb: 64,
            max_seq_len: Some(1024),
            max_batch_size: Some(2),
        };
        let pool_probe = Arc::new(
            LayerKVPool::new_for_test(cfg.clone(), 4, num_layers, MetalDtype::BFloat16)
                .expect("pool_probe"),
        );
        let (k_len, v_len) = pool_probe.block_blob_bytes().expect("blob bytes");
        let fp = ColdCacheFingerprint::from_components([b"decode-before-reserve-test".as_slice()]);
        let layout = ColdCacheLayout {
            block_size,
            num_layers,
            num_kv_heads,
            head_size,
            cache_dtype: "BFloat16".to_string(),
            key_bytes_per_layer: k_len as usize,
            value_bytes_per_layer: v_len as usize,
        };

        let persist_chain = |base_token: u32, count: usize| -> (Vec<u32>, Vec<ColdCacheKey>) {
            let tokens: Vec<u32> = (0..(count * block_size as usize + 1))
                .map(|i| base_token + i as u32)
                .collect();
            let mut keys = Vec::with_capacity(count);
            let mut parent_key = None;
            for idx in 0..count {
                let toks = &tokens[idx * block_size as usize..(idx + 1) * block_size as usize];
                let key = ColdCacheKey::chain(ColdGroup::Kv, fp, parent_key, toks, &[], 0, idx);
                let mut layers = Vec::with_capacity(num_layers as usize);
                for layer in 0..num_layers as usize {
                    let k = vec![
                        ((base_token as usize + idx * 17 + layer) & 0xFF) as u8;
                        k_len as usize
                    ];
                    let v = vec![
                        ((base_token as usize + idx * 31 + layer + 3) & 0xFF) as u8;
                        v_len as usize
                    ];
                    layers.push(ColdLayerBlock { keys: k, values: v });
                }
                assert!(
                    manager
                        .enqueue(ColdCacheBlock {
                            key,
                            fingerprint: fp,
                            tokens: toks.to_vec(),
                            layout: layout.clone(),
                            layers,
                        })
                        .expect("enqueue")
                );
                keys.push(key);
                parent_key = Some(key);
            }
            assert!(
                manager.drain(std::time::Duration::from_secs(10)),
                "persisted blocks must drain to disk"
            );
            (tokens, keys)
        };

        // Persist two 4-block state chains: chain A (block 0 will be deleted) and
        // chain B (block 0 will be corrupted on disk while still indexed).
        let num_blocks = 4usize;
        let (cold_a_tokens, cold_a_keys) = persist_chain(100, num_blocks);
        let (cold_b_tokens, cold_b_keys) = persist_chain(500, num_blocks);
        assert!(manager.contains(&cold_a_keys[0]));
        assert!(manager.contains(&cold_b_keys[0]));

        // Small 4-block pool filled 100% by an unrelated hot cached prefix (`0` free blocks).
        let pool = Arc::new(
            LayerKVPool::new_for_test(
                cfg.clone(),
                num_blocks as u32,
                num_layers,
                MetalDtype::BFloat16,
            )
            .expect("small pool"),
        );
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks as u32,
            num_blocks as u32,
            block_size,
        )));
        let mut adapter =
            PagedKVCacheAdapter::new(Arc::clone(&alloc), Arc::clone(&pool), block_size)
                .expect("adapter");

        let hot_tokens: Vec<u32> = (10_000..(10_000 + num_blocks * block_size as usize + 1))
            .map(|t| t as u32)
            .collect();
        adapter.reset_for_new_request(1).expect("reset hot req");
        adapter
            .record_tokens(&hot_tokens[..num_blocks * block_size as usize])
            .expect("record hot prefix tokens");
        let hot_block_ids: Vec<u32> = adapter.block_table().unwrap().block_ids();
        assert_eq!(hot_block_ids.len(), num_blocks);
        assert_eq!(
            adapter
                .register_full_blocks_for_reuse(&[], 0)
                .expect("register hot prefix"),
            num_blocks as u32
        );
        adapter.release_request().expect("release hot req");
        assert_eq!(
            alloc.lock().unwrap().num_free_blocks(),
            0,
            "pool must have 0 free blocks (100% occupied by the unrelated hot prefix)"
        );

        // Attach cold tier AFTER populating the hot prefix so the hot prefix only lives in RAM.
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: fp,
            backing: ColdContextBacking::StateOnly,
        });

        // Case A: delete block 0's disk file while it remains in `manager`'s in-memory index.
        let file_a0 = root.join(format!("{}.safetensors", cold_a_keys[0].to_hex()));
        assert!(file_a0.exists(), "persisted block A[0] file must exist");
        fs::remove_file(&file_a0).expect("delete block A[0] file");
        assert!(
            manager.contains(&cold_a_keys[0]),
            "A[0] still indexed in memory"
        );

        adapter.arm_state_restore((num_blocks * block_size as usize) as u32);
        let plan_a = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens_and_chain(
                2,
                &cold_a_tokens,
                0,
                true,
                &[],
                0,
                false,
                (num_blocks * block_size as usize) as u32,
                None,
            )
            .expect("prepare_turn for missing block A[0]");
        assert_eq!(plan_a.cached_prefix_len, 0);
        assert!(!adapter.state_restored());
        adapter.release_request().expect("release req 2");

        // Case B: corrupt block 0's disk file while it remains in `manager`'s in-memory index.
        let file_b0 = root.join(format!("{}.safetensors", cold_b_keys[0].to_hex()));
        assert!(file_b0.exists(), "persisted block B[0] file must exist");
        fs::write(&file_b0, b"corrupted-safetensors-header").expect("corrupt block B[0] file");
        assert!(
            manager.contains(&cold_b_keys[0]),
            "B[0] still indexed in memory"
        );

        adapter.arm_state_restore((num_blocks * block_size as usize) as u32);
        let plan_b = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens_and_chain(
                3,
                &cold_b_tokens,
                0,
                true,
                &[],
                0,
                false,
                (num_blocks * block_size as usize) as u32,
                None,
            )
            .expect("prepare_turn for corrupt block B[0]");
        assert_eq!(plan_b.cached_prefix_len, 0);
        assert!(!adapter.state_restored());
        adapter.release_request().expect("release req 3");

        // The unrelated hot cached prefix MUST still be 100% resident & reusable (zero evictions)!
        assert_eq!(
            alloc.lock().unwrap().num_free_blocks(),
            0,
            "failed state-backed cold restores must not have evicted the unrelated hot prefix"
        );
        adapter
            .reset_for_new_request(4)
            .expect("reset hot reuse req");
        let hot_hit = adapter
            .find_cached_prefix(&hot_tokens, &[], 0, false)
            .expect("find_cached_prefix for unrelated hot prefix");
        assert_eq!(
            hot_hit.cached_token_count,
            (num_blocks * block_size as usize) as u32,
            "unrelated hot prefix must remain 100% resident and reusable"
        );
        let reused_ids: Vec<u32> = hot_hit.blocks.iter().map(|b| b.block_id).collect();
        assert_eq!(
            reused_ids, hot_block_ids,
            "unrelated hot prefix must reuse the exact same physical blocks"
        );
        assert_eq!(
            manager.stats().hits,
            0,
            "hot prefix reuse must be served entirely from RAM with zero cold hits"
        );
        adapter.release_request().expect("release req 4");

        // Also verify a multi-chunk state-backed chain (36 blocks > STATE_RESTORE_CHUNK=32)
        // restores bit-for-bit across multiple chunks with zero leaked blocks.
        let multi_blocks = 36usize;
        let (multi_tokens, _) = persist_chain(20_000, multi_blocks);
        let pool_multi = Arc::new(
            LayerKVPool::new_for_test(cfg, multi_blocks as u32, num_layers, MetalDtype::BFloat16)
                .expect("pool_multi"),
        );
        let alloc_multi = Arc::new(Mutex::new(BlockAllocator::new(
            multi_blocks as u32,
            multi_blocks as u32,
            block_size,
        )));
        let mut adapter_multi = PagedKVCacheAdapter::new(
            Arc::clone(&alloc_multi),
            Arc::clone(&pool_multi),
            block_size,
        )
        .expect("adapter_multi");
        adapter_multi.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: fp,
            backing: ColdContextBacking::StateOnly,
        });
        adapter_multi
            .reset_for_new_request(5)
            .expect("reset multi req");
        adapter_multi.arm_state_restore((multi_blocks * block_size as usize) as u32);
        let multi_hit = adapter_multi
            .find_cached_prefix(&multi_tokens, &[], 0, false)
            .expect("multi-chunk state restore");
        assert_eq!(
            multi_hit.cached_token_count,
            (multi_blocks * block_size as usize) as u32
        );
        assert!(adapter_multi.state_restored());
        assert_eq!(multi_hit.blocks.len(), multi_blocks);
        for (idx, block) in multi_hit.blocks.iter().enumerate() {
            let actual = pool_multi
                .read_block_all_layers(block.block_id)
                .expect("read multi restored block");
            for (layer, (got_k, got_v)) in actual.iter().enumerate() {
                let want_k = vec![((20_000usize + idx * 17 + layer) & 0xFF) as u8; k_len as usize];
                let want_v =
                    vec![((20_000usize + idx * 31 + layer + 3) & 0xFF) as u8; v_len as usize];
                assert_eq!(
                    got_k, &want_k,
                    "multi-chunk block {idx} layer {layer} K mismatch"
                );
                assert_eq!(
                    got_v, &want_v,
                    "multi-chunk block {idx} layer {layer} V mismatch"
                );
            }
        }

        drop(adapter);
        drop(adapter_multi);
        drop(pool_probe);
        drop(manager);
        let _ = fs::remove_dir_all(&root);
    }
}
