use mlx_core::array::DType;
#[cfg(target_os = "macos")]
use mlx_core::array::memory::{
    anonymous_active_memory, get_active_memory, synchronize_and_clear_cache,
};
#[cfg(target_os = "macos")]
use mlx_core::array::page_size;
use mlx_core::array::purgeable::{PurgeableBank, reclaimable_purgeable_bytes};
#[cfg(target_os = "macos")]
use mlx_core::array::purgeable::{PurgeableState, run_chunk_workers};
use mlx_sys as sys;
#[cfg(target_os = "macos")]
use std::ffi::c_void;
#[cfg(target_os = "macos")]
use std::io::Write;
#[cfg(target_os = "macos")]
use std::sync::Mutex as TestMutex;
#[cfg(target_os = "macos")]
use std::sync::atomic::Ordering;

const BANK_BYTES: usize = 32 << 10;
#[cfg(target_os = "macos")]
static SERIAL: TestMutex<()> = TestMutex::new(());

#[cfg(target_os = "macos")]
fn require_metal() {
    assert!(
        unsafe { sys::mlx_metal_is_available() },
        "purgeable-bank Metal tests require a Metal device on macOS"
    );
}

#[cfg(target_os = "macos")]
struct TempFile(std::path::PathBuf);

#[cfg(target_os = "macos")]
impl TempFile {
    fn new(name: &str) -> (Self, Vec<u8>) {
        let path =
            std::env::temp_dir().join(format!("mlx-purgeable-{}-{name}.bin", std::process::id()));
        let source: Vec<u8> = (0..BANK_BYTES)
            .map(|i| {
                let half = if i < BANK_BYTES / 2 { 0x31 } else { 0xa7 };
                (i as u8).wrapping_mul(29) ^ half
            })
            .collect();
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&source).unwrap();
        file.sync_all().unwrap();
        (Self(path), source)
    }
}

#[cfg(target_os = "macos")]
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(target_os = "macos")]
fn read_two_halves(bank: &PurgeableBank, file: &std::fs::File) {
    use std::os::unix::fs::FileExt;
    // SAFETY: the bank is non-volatile, uniquely owned by this test, and
    // its 32 KiB allocation is alive until both positional reads return.
    let dst = unsafe { std::slice::from_raw_parts_mut(bank.data_ptr().0, BANK_BYTES) };
    let (first, second) = dst.split_at_mut(BANK_BYTES / 2);
    file.read_exact_at(first, 0).unwrap();
    file.read_exact_at(second, (BANK_BYTES / 2) as u64).unwrap();
}

#[cfg(target_os = "macos")]
unsafe fn bytes(bank: &PurgeableBank) -> &[u8] {
    // SAFETY: callers keep the bank alive and non-volatile for the read.
    unsafe { std::slice::from_raw_parts(bank.data_ptr().0, bank.nbytes()) }
}

#[cfg(target_os = "macos")]
fn resident_pages(bank: &PurgeableBank) -> Vec<u8> {
    let page = page_size();
    let mut resident = vec![0u8; bank.nbytes().div_ceil(page)];
    // SAFETY: the pointer is page-aligned and the range is inside the live
    // bank; mincore writes one status byte per page.
    let rc = unsafe {
        libc::mincore(
            bank.data_ptr().0.cast::<c_void>(),
            bank.nbytes(),
            resident.as_mut_ptr().cast(),
        )
    };
    assert_eq!(rc, 0, "mincore failed: {}", std::io::Error::last_os_error());
    resident
}

#[cfg(target_os = "macos")]
fn filled_bank(temp: &TempFile) -> PurgeableBank {
    let bank = PurgeableBank::new(&[BANK_BYTES as i64], DType::Uint8).unwrap();
    assert_eq!((bank.data_ptr().0 as usize) % page_size(), 0);
    read_two_halves(&bank, &std::fs::File::open(&temp.0).unwrap());
    bank
}

#[cfg(target_os = "macos")]
#[test]
fn two_aligned_reads_share_one_no_copy_bank() {
    require_metal();
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Flush `MetalAllocator::buffer_cache_` so `PurgeableBank::new` gets an
    // exact-size fresh `MTLBuffer` rather than an oversized cached buffer
    // left behind by an earlier test in this process.
    synchronize_and_clear_cache();
    let (temp, source) = TempFile::new("aligned");
    let active_before = get_active_memory();
    let reclaimable_before = reclaimable_purgeable_bytes();
    let bank = filled_bank(&temp);
    assert_eq!(bank.nbytes(), BANK_BYTES);
    assert_eq!(
        bank.array().storage_ptr(),
        bank.data_ptr().0.cast::<c_void>()
    );
    assert_eq!(unsafe { bytes(&bank) }, source);
    assert_eq!(bank.array().to_uint8().unwrap(), source);
    assert_eq!(get_active_memory() - active_before, BANK_BYTES as f64);
    assert_eq!(reclaimable_purgeable_bytes(), reclaimable_before);
    drop(bank);
    assert_eq!(get_active_memory(), active_before);
}

#[cfg(target_os = "macos")]
#[test]
fn purgeable_state_round_trip_preserves_unpurged_bytes() {
    require_metal();
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    synchronize_and_clear_cache();
    let (temp, source) = TempFile::new("round-trip");
    let bank = filled_bank(&temp);
    let reclaimable_before = reclaimable_purgeable_bytes();
    let active_before = anonymous_active_memory();

    assert_eq!(
        bank.set_purgeable(PurgeableState::Volatile).unwrap(),
        PurgeableState::NonVolatile
    );
    assert_eq!(
        reclaimable_purgeable_bytes(),
        reclaimable_before + BANK_BYTES as u64
    );
    assert_eq!(active_before - anonymous_active_memory(), BANK_BYTES as f64);
    assert_eq!(
        bank.set_purgeable(PurgeableState::NonVolatile).unwrap(),
        PurgeableState::Volatile
    );
    assert_eq!(reclaimable_purgeable_bytes(), reclaimable_before);
    assert_eq!(anonymous_active_memory(), active_before);
    assert_eq!(unsafe { bytes(&bank) }, source);
    let sum = bank
        .array()
        .astype(DType::Float32)
        .unwrap()
        .sum(None, None)
        .unwrap();
    let expected = source.iter().map(|&v| f32::from(v)).sum::<f32>();
    assert_eq!(sum.to_float32().unwrap()[0], expected);

    assert_eq!(
        bank.set_purgeable(PurgeableState::Volatile).unwrap(),
        PurgeableState::NonVolatile
    );
    assert_eq!(
        bank.set_purgeable(PurgeableState::Empty).unwrap(),
        PurgeableState::Volatile
    );
    assert_eq!(
        bank.set_purgeable(PurgeableState::NonVolatile).unwrap(),
        PurgeableState::Empty
    );
    read_two_halves(&bank, &std::fs::File::open(&temp.0).unwrap());
    assert_eq!(unsafe { bytes(&bank) }, source);
}

#[cfg(target_os = "macos")]
#[test]
fn empty_state_evicts_pages_and_valid_reads_refill_them() {
    require_metal();
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Flush `MetalAllocator::buffer_cache_` before allocating. Any
    // `MTLBuffer` previously bound to a GPU command buffer by an earlier
    // test stays kernel-wired in IOGPU's page-table cache even after
    // `PurgeableState::Empty`, so `mincore` keeps reporting resident pages.
    synchronize_and_clear_cache();
    let (temp, source) = TempFile::new("empty");
    let bank = filled_bank(&temp);
    assert!(resident_pages(&bank).iter().all(|&v| v & 1 != 0));
    bank.set_purgeable(PurgeableState::Volatile).unwrap();
    bank.set_purgeable(PurgeableState::Empty).unwrap();
    let started = std::time::Instant::now();
    while resident_pages(&bank).iter().any(|&v| v & 1 != 0) {
        assert!(
            started.elapsed() < std::time::Duration::from_secs(3),
            "empty bank stayed resident: {:?}",
            resident_pages(&bank)
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        bank.set_purgeable(PurgeableState::NonVolatile).unwrap(),
        PurgeableState::Empty
    );
    read_two_halves(&bank, &std::fs::File::open(&temp.0).unwrap());
    assert_eq!(unsafe { bytes(&bank) }, source);
    assert!(resident_pages(&bank).iter().all(|&v| v & 1 != 0));
}

#[cfg(target_os = "macos")]
struct Pressure {
    ptr: *mut c_void,
    len: usize,
}

#[cfg(target_os = "macos")]
impl Pressure {
    fn new(gib: usize) -> Self {
        let len = gib << 30;
        // SAFETY: anonymous private mapping with no file offset.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "pressure mmap failed");
        Self { ptr, len }
    }

    fn touch_gib(&self, chunk: usize) {
        let begin = (chunk - 1) << 30;
        let end = chunk << 30;
        let page = page_size();
        for offset in (begin..end).step_by(page) {
            // SAFETY: offset is inside the live mapping; one byte per page
            // makes the whole touched chunk physically resident.
            unsafe { self.ptr.cast::<u8>().add(offset).write(0x6b) };
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for Pressure {
    fn drop(&mut self) {
        // SAFETY: this is the intact mapping returned by `Pressure::new`.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "touches a 64 GiB bank and up to 40 GiB of pressure; run alone"]
fn volatile_pressure_probe_refills_only_when_empty() {
    require_metal();
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const LARGE_BYTES: usize = 64 << 30;
    let (temp, source) = TempFile::new("pressure");
    let bank = PurgeableBank::new(&[64, 1 << 30], DType::Uint8).unwrap();
    let page = page_size();
    for offset in (0..LARGE_BYTES).step_by(page) {
        // SAFETY: every offset addresses the last byte of one bank page.
        unsafe { bank.data_ptr().0.add(offset + page - 1).write(0x5a) };
    }
    read_two_halves(&bank, &std::fs::File::open(&temp.0).unwrap());
    let initial_resident = resident_pages(&bank)
        .iter()
        .filter(|&&v| v & 1 != 0)
        .count();
    assert!(initial_resident > 0);
    bank.set_purgeable(PurgeableState::Volatile).unwrap();
    let pressure = Pressure::new(40);
    let started = std::time::Instant::now();
    let mut touched_gib = 0;
    for chunk in 1..=40 {
        pressure.touch_gib(chunk);
        touched_gib = chunk;
        std::thread::sleep(std::time::Duration::from_millis(100));
        if resident_pages(&bank).iter().all(|&v| v & 1 == 0) {
            break;
        }
    }
    let elapsed = started.elapsed();
    let final_resident = resident_pages(&bank);
    let resident_count = final_resident.iter().filter(|&&v| v & 1 != 0).count();
    drop(pressure);
    let previous = bank.set_purgeable(PurgeableState::NonVolatile).unwrap();
    match previous {
        PurgeableState::Empty => {
            assert!(
                final_resident.iter().all(|&v| v & 1 == 0),
                "Metal reported Empty while mincore still reports resident pages"
            );
            read_two_halves(&bank, &std::fs::File::open(&temp.0).unwrap());
        }
        PurgeableState::Volatile => {
            assert_eq!(&unsafe { bytes(&bank) }[..BANK_BYTES], source);
        }
        PurgeableState::NonVolatile => {
            panic!("volatile transition was not adopted before pressure")
        }
    }
    eprintln!(
        "volatile pressure probe: initial_pages={initial_resident}, final_pages={resident_count}, previous={previous:?}, hog_gib={touched_gib}, elapsed={elapsed:?}"
    );
    assert_eq!(&unsafe { bytes(&bank) }[..BANK_BYTES], source);
    drop(bank);
    synchronize_and_clear_cache();
}

#[cfg(target_os = "macos")]
#[test]
fn reclaimable_accounting_lives_until_the_last_array_drops() {
    require_metal();
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (temp, _) = TempFile::new("lease");
    let bank = filled_bank(&temp);
    let before = reclaimable_purgeable_bytes();
    bank.set_purgeable(PurgeableState::Volatile).unwrap();
    let view = bank.array().clone();
    drop(bank);
    assert_eq!(reclaimable_purgeable_bytes(), before + BANK_BYTES as u64);
    drop(view);
    assert_eq!(reclaimable_purgeable_bytes(), before);
}

#[test]
fn invalid_shapes_are_rejected_before_allocation() {
    let before = reclaimable_purgeable_bytes();
    assert!(PurgeableBank::new(&[0], DType::Uint8).is_err());
    assert!(PurgeableBank::new(&[-1], DType::Uint8).is_err());
    assert!(PurgeableBank::new(&[i64::MAX, 2], DType::Uint8).is_err());
    assert_eq!(reclaimable_purgeable_bytes(), before);
}

#[test]
fn creation_matches_backend_availability_without_a_cpu_copy() {
    let before = reclaimable_purgeable_bytes();
    if unsafe { sys::mlx_metal_is_available() } {
        let bank = PurgeableBank::new(&[BANK_BYTES as i64], DType::Uint8).unwrap();
        assert!(!bank.data_ptr().0.is_null());
    } else {
        assert!(PurgeableBank::new(&[BANK_BYTES as i64], DType::Uint8).is_err());
    }
    assert_eq!(reclaimable_purgeable_bytes(), before);
}

#[cfg(target_os = "macos")]
#[test]
fn resident_bytes_batch_survives_helper_spawn_failure() {
    use std::sync::atomic::AtomicUsize;

    let chunks: Vec<(usize, usize)> = (0..128).map(|i| (i % 3, (i % 7) + 1)).collect();
    let mut expected = [0usize; 3];
    for &(bank_idx, pages) in &chunks {
        expected[bank_idx] += pages;
    }

    for allow_helpers in [1usize, 0usize] {
        let next = AtomicUsize::new(0);
        let visits: Vec<AtomicUsize> = (0..chunks.len()).map(|_| AtomicUsize::new(0)).collect();
        let page_counts = [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ];
        let mut attempts = 0usize;
        let mut spawned = 0usize;

        let drain = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(bank_idx, pages)) = chunks.get(i) else {
                    break;
                };
                visits[i].fetch_add(1, Ordering::Relaxed);
                page_counts[bank_idx].fetch_add(pages, Ordering::Relaxed);
            }
        };

        std::thread::scope(|scope| {
            run_chunk_workers(
                6,
                |work| {
                    attempts += 1;
                    if spawned < allow_helpers {
                        std::thread::Builder::new()
                            .name("mlx-mincore-test".into())
                            .spawn_scoped(scope, work)
                            .map(|_| {
                                spawned += 1;
                            })
                    } else {
                        Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
                    }
                },
                &drain,
            );
        });

        assert_eq!(spawned, allow_helpers);
        assert_eq!(attempts, allow_helpers + 1);
        assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        let got = page_counts.map(AtomicUsize::into_inner);
        assert_eq!(got, expected);
    }
}
