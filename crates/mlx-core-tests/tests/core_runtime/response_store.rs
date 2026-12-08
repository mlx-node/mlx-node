use mlx_core::response_store::ResponseStore;

#[test]
fn open_hardens_sqlite_permissions_and_pragmas() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build runtime");
    rt.block_on(async {
        let unique = format!(
            "mlx-response-store-hardening-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        let db_path = dir.join("responses.db");
        let store = ResponseStore::open(db_path.to_string_lossy().into_owned())
            .await
            .expect("open response store");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&db_path)
                .expect("db metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "SQLite DB file must be mode 0o600");
        }

        let (journal_mode, synchronous, busy_timeout, foreign_keys) = store
            .inspect_pragmas_for_test()
            .await
            .expect("query response store pragmas");
        assert_eq!(journal_mode.to_lowercase(), "wal");
        // PRAGMA synchronous=NORMAL reports 1 in SQLite.
        assert_eq!(synchronous, 1);
        assert_eq!(busy_timeout, 5_000);
        assert_eq!(foreign_keys, 1);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);

        // In-memory store also initializes cleanly without touching disk.
        let mem = ResponseStore::open(":memory:".to_string())
            .await
            .expect("open :memory: response store");
        let (_, _, _, fk) = mem
            .inspect_pragmas_for_test()
            .await
            .expect("query :memory: pragmas");
        assert_eq!(fk, 1);
    });
}
