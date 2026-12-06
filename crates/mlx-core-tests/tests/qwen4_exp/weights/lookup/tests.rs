use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::engine::memory_plan::StorePlan;
use mlx_core::models::qwen4_exp::weights::Store;
use mlx_core::models::qwen4_exp::weights::lookup::*;
use std::path::PathBuf;

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("qwen4-lookup-{label}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_q5_1_rows_gguf(dir: &std::path::Path, rows: usize) -> PathBuf {
    let path = dir.join("rows.gguf");
    let name = "token_embd.weight";
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    let arch = "general.architecture";
    b.extend((arch.len() as u64).to_le_bytes());
    b.extend(arch.bytes());
    b.extend(8u32.to_le_bytes());
    let val = "qwen4exp";
    b.extend((val.len() as u64).to_le_bytes());
    b.extend(val.bytes());
    b.extend((name.len() as u64).to_le_bytes());
    b.extend(name.bytes());
    b.extend(2u32.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend((rows as u64).to_le_bytes());
    b.extend(7u32.to_le_bytes()); // Q5_1: 24 bytes/row for width 32
    b.extend(0u64.to_le_bytes());
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    for row in 0..rows {
        b.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
        b.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
        b.extend(((row as u32).wrapping_mul(7919)).to_le_bytes());
        b.extend([(row & 0xff) as u8; 16]);
    }
    std::fs::write(&path, &b).unwrap();
    path
}

#[test]
fn cuda_raw_rows_limit_scales_budget_cleanly() {
    const MIB: u64 = 1 << 20;
    // Unbounded (0) defaults to 256 MiB.
    assert_eq!(cuda_raw_rows_limit(0), 256 * MIB);
    // Tiny budgets (< 16 MiB) are respected verbatim so tight tests evict cleanly.
    assert_eq!(cuda_raw_rows_limit(96), 96);
    assert_eq!(cuda_raw_rows_limit(MIB), MIB);
    assert_eq!(cuda_raw_rows_limit(4 * MIB), 4 * MIB);
    assert_eq!(cuda_raw_rows_limit(16 * MIB), 16 * MIB);
    // Just above 16 MiB keeps the 16 MiB floor until 75% exceeds it.
    assert_eq!(cuda_raw_rows_limit(20 * MIB), 16 * MIB);
    assert_eq!(cuda_raw_rows_limit(24 * MIB), 18 * MIB);
    assert_eq!(cuda_raw_rows_limit(512 * MIB), 384 * MIB);
    assert_eq!(cuda_raw_rows_limit(1024 * MIB), 768 * MIB);
    // Spark row_cache_bytes = 1,664 MiB and higher budgets cap at 768 MiB without overflowing.
    assert_eq!(cuda_raw_rows_limit(1664 * MIB), 768 * MIB);
    assert_eq!(cuda_raw_rows_limit(2048 * MIB), 768 * MIB);
    assert_eq!(cuda_raw_rows_limit(8192 * MIB), 768 * MIB);
    assert_eq!(cuda_raw_rows_limit(u64::MAX), 768 * MIB);
}

#[test]
fn cuda_raw_rows_budget_respects_store_plan_and_cache_limit() {
    const MIB: u64 = 1 << 20;
    let dir = TempDir::new("budget");
    let path = write_q5_1_rows_gguf(&dir.0, 8);
    let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();

    // Planned store on Spark: cache_limit = fixed + experts + row_cache (~82.5 GiB),
    // row_cache_bytes = 1,664 MiB -> raw cache caps at 768 MiB.
    store.set_store_plan(
        StorePlan {
            whole: true,
            expert_cap_bytes: 76 << 30,
            row_cache_bytes: 1664 * MIB,
        },
        5 << 30,
    );
    assert_eq!(store.cuda_raw_rows_budget(), 768 * MIB);

    // Tighter planned row_cache_bytes (e.g. 384 MiB) never overshoots its share.
    store.set_store_plan(
        StorePlan {
            whole: false,
            expert_cap_bytes: 20 << 30,
            row_cache_bytes: 384 * MIB,
        },
        5 << 30,
    );
    assert_eq!(store.cuda_raw_rows_budget(), 288 * MIB);

    // Explicit small cache_limit overrides a larger store_plan.
    store.set_cache_limit(192);
    assert_eq!(store.cuda_raw_rows_budget(), 192);

    // Unplanned store uses cache_limit directly.
    store.store_plan = None;
    store.set_cache_limit(1664 * MIB);
    assert_eq!(store.cuda_raw_rows_budget(), 768 * MIB);
    store.set_cache_limit(0);
    assert_eq!(store.cuda_raw_rows_budget(), 256 * MIB);
}

#[test]
fn cuda_raw_rows_clock_eviction_keeps_hot_rows_and_tracks_bytes() {
    let dir = TempDir::new("clock");
    let path = write_q5_1_rows_gguf(&dir.0, 12);
    let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();
    let name = "token_embd.weight";
    let d = store.descriptor(name).unwrap().clone();
    let row_bytes = d.row_bytes().unwrap() as usize;
    assert_eq!(row_bytes, 24);

    // Capacity = exactly 4 rows (96 bytes).
    let cap_bytes = (4 * row_bytes) as u64;
    store.set_cache_limit(cap_bytes);
    assert_eq!(store.cuda_raw_rows_budget(), cap_bytes);

    let check_values = |actual: &MxArray, ids: &[usize]| {
        let expected: Vec<MxArray> = ids
            .iter()
            .map(|&id| d.import_rows(id, 1).unwrap().dense().unwrap())
            .collect();
        let expected = MxArray::concatenate_many(expected.iter().collect(), Some(0))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let got = actual
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_eq!(got, expected, "decoded mismatch for ids {ids:?}");
    };

    let check_accounting = |store: &Store| {
        let sum: u64 = store
            .cuda_raw_rows
            .values()
            .map(|e| e.bytes.len() as u64)
            .sum();
        assert_eq!(store.cuda_raw_rows_bytes, sum);
        assert!(store.cuda_raw_rows_bytes <= cap_bytes);
        assert_eq!(store.cuda_raw_rows_order.len(), store.cuda_raw_rows.len());
    };

    // 1. Fill cache to capacity with [0, 1, 2, 3].
    let batch0 = store
        .lookup_rows_cuda_batched(name, &[0, 1, 2, 3], 65535)
        .unwrap();
    check_values(&batch0, &[0, 1, 2, 3]);
    check_accounting(&store);
    assert_eq!(store.cuda_raw_rows.len(), 4);
    assert_eq!(store.cuda_raw_rows_bytes, cap_bytes);
    assert_eq!(store.lookup.misses(), 4);

    // 2. Hit row 0 -> marks row 0 referenced without incrementing misses.
    let hit0 = store
        .lookup_rows_cuda_batched(name, &[0, 0], 65535)
        .unwrap();
    check_values(&hit0, &[0, 0]);
    assert_eq!(store.lookup.misses(), 4);
    assert!(store.cuda_raw_rows[&(name.to_string(), 0)].referenced);

    // 3. Insert 2 cold rows [4, 5]: CLOCK gives row 0 a second chance and
    //    evicts unreferenced cold rows 1 and 2 instead.
    let batch1 = store
        .lookup_rows_cuda_batched(name, &[4, 5], 65535)
        .unwrap();
    check_values(&batch1, &[4, 5]);
    check_accounting(&store);
    assert!(
        raw_row_contains(&store.cuda_raw_rows, name, 0),
        "hot row 0 must survive CLOCK eviction"
    );
    assert!(
        !store.cuda_raw_rows[&(name.to_string(), 0)].referenced,
        "second chance clears the reference bit"
    );
    assert!(!raw_row_contains(&store.cuda_raw_rows, name, 1));
    assert!(!raw_row_contains(&store.cuda_raw_rows, name, 2));
    assert!(raw_row_contains(&store.cuda_raw_rows, name, 3));
    assert!(raw_row_contains(&store.cuda_raw_rows, name, 4));
    assert!(raw_row_contains(&store.cuda_raw_rows, name, 5));
    assert_eq!(store.lookup.misses(), 6);

    // 4. Touch row 0 again, then overflow with 3 cold rows [6, 7, 8]:
    //    unreferenced rows 3, 4, 5 are evicted while hot row 0 still survives.
    let hit0_again = store.lookup_rows_cuda_batched(name, &[0], 65535).unwrap();
    check_values(&hit0_again, &[0]);
    assert_eq!(store.lookup.misses(), 6);
    let batch2 = store
        .lookup_rows_cuda_batched(name, &[6, 7, 8], 65535)
        .unwrap();
    check_values(&batch2, &[6, 7, 8]);
    check_accounting(&store);
    assert!(raw_row_contains(&store.cuda_raw_rows, name, 0));
    assert!(!raw_row_contains(&store.cuda_raw_rows, name, 3));
    assert!(!raw_row_contains(&store.cuda_raw_rows, name, 4));
    assert!(!raw_row_contains(&store.cuda_raw_rows, name, 5));
    assert_eq!(store.cuda_raw_rows.len(), 4);

    // 5. Stop touching row 0 and flood with 4 fresh rows [9, 10, 11, 1]:
    //    row 0 is now cold and gets evicted cleanly (no permanent pinning).
    let batch3 = store
        .lookup_rows_cuda_batched(name, &[9, 10, 11, 1], 65535)
        .unwrap();
    check_values(&batch3, &[9, 10, 11, 1]);
    check_accounting(&store);
    assert!(!raw_row_contains(&store.cuda_raw_rows, name, 0));
    assert_eq!(store.cuda_raw_rows.len(), 4);
    assert_eq!(store.cuda_raw_rows_bytes, cap_bytes);
}
