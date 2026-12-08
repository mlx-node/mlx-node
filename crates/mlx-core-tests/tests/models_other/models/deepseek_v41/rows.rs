use std::io::Write;

use mlx_core::models::deepseek_v41::EngramConfig;
use mlx_core::models::deepseek_v41::engram::{EngramRows, ResidentTable, row_bytes};
use mlx_core::models::deepseek_v41::rows::PreadTable;
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};

#[test]
fn pooled_pread_table_cache_coalesce_evict_and_overwrite_guard() {
    const HD: usize = 64;
    let rb = row_bytes(HD); // 66 B
    let n_rows = 2048u64;
    let mut raw = vec![0u8; n_rows as usize * rb];
    for r in 0..n_rows as usize {
        for b in 0..(HD / 32) {
            let off = r * rb + b * 33;
            raw[off] = 127; // E8M0 scale = 1.0
            for j in 1..33 {
                // Valid non-NaN F8_E4M3 codes (avoid 0x7F / 0xFF).
                raw[off + j] = ((r * 13 + b * 7 + j) % 0x70) as u8;
            }
        }
    }
    let dir = std::env::temp_dir().join(format!(
        "mlx-dsv41-rows-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("engram.gguf");
    std::fs::write(&path, &raw).unwrap();

    let cfg = EngramConfig {
        layers: vec![1],
        max_ngram: 2,
        n_heads: 2,
        head_dim: HD,
        multipliers: vec![3, 5],
        head_offsets: vec![0, 1024],
        head_vocab_sizes: vec![1024, 1024],
        pad_token_id: 0,
        token_map: vec![0, 1, 2, 3],
        compressed_vocab_size: 4,
        vocab_size: None,
    };
    let info = GgufTensorInfo {
        name: "per_layer_token_embd.weight".into(),
        n_dims: 2,
        dims: vec![HD as u64, n_rows],
        tensor_type: GgufTensorType::MXFP8,
        offset: 0,
    };
    let resident = ResidentTable::new(raw, HD).unwrap();
    let table = PreadTable::open_with_options(&path, 0, &info, &cfg, 4, 1 << 20).unwrap();

    let ids = vec![5u32, 1029, 250, 1274, 5, 1029];
    let got = table.rows(0, &ids).unwrap();
    let want = resident.rows(0, &ids).unwrap();
    assert_eq!(
        got.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        want.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
    );
    assert_eq!(table.cache_len(), 4);
    assert_eq!(table.cache_stats(), (0, 4));
    let bytes_after_cold = table.read_bytes();
    assert!(bytes_after_cold > 0);

    // Repeat lookup hits LRU cache with zero disk reads.
    let got2 = table.rows(0, &ids).unwrap();
    assert_eq!(
        got2.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        want.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
    );
    assert_eq!(table.read_bytes(), bytes_after_cold);
    assert_eq!(table.cache_stats(), (4, 4));

    // evict_cache_to(0) frees memory and forces re-read on next lookup.
    let freed = table.evict_cache_to(0);
    assert!(freed > 0);
    assert_eq!(table.cache_len(), 0);
    let got3 = table.rows(0, &ids).unwrap();
    assert_eq!(
        got3.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        want.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
    );
    assert!(table.read_bytes() > bytes_after_cold);

    // In-place modification after cache eviction fails fast via fstat guard.
    table.evict_cache_to(0);
    {
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(path.metadata().unwrap().len() - 1).unwrap();
        f.write_all(&[0]).unwrap();
        f.sync_all().unwrap();
    }
    assert!(
        table.rows(0, &ids).is_err(),
        "in-place overwrite must fail fast on next disk fetch"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
