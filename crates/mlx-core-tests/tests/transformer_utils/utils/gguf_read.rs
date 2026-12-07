use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use mlx_core::array::alloc::SendPtr;
use mlx_core::utils::gguf::{GgufFile, GgufTensorInfo, GgufTensorType};
use mlx_core::utils::gguf_read::test_hooks::{
    CHUNK_BYTES, PageCacheMode, Reader, Span, open_file, plan_ranges, plan_reads, row_geometry,
    sampled_resident_fraction, set_reader_spawn_failure_at, slow_disk_rate,
};
use mlx_core::utils::gguf_read::{ALIGN, Batch, BatchRead, ReadAt};

fn header(
    alignment: u64,
    data_offset: u64,
    tensors: Vec<(Vec<u64>, GgufTensorType)>,
) -> (GgufFile, u64) {
    let mut offset = 0u64;
    let mut infos = Vec::new();
    for (i, (dims, tensor_type)) in tensors.into_iter().enumerate() {
        offset = offset.next_multiple_of(alignment);
        let info = GgufTensorInfo {
            name: format!("t{i}"),
            n_dims: dims.len() as u32,
            dims,
            tensor_type,
            offset,
        };
        offset += info.data_size().unwrap();
        infos.push(info);
    }
    let file_len = data_offset + offset;
    (
        GgufFile {
            version: 3,
            tensor_count: infos.len() as u64,
            metadata: HashMap::new(),
            tensors: infos,
            alignment,
            data_offset,
        },
        file_len,
    )
}

fn check_plan(h: &GgufFile, file_len: u64, slot: usize, multiple: &dyn Fn(usize) -> usize) {
    let windows = plan_reads(h, file_len, slot, multiple).unwrap();
    let mut covered: Vec<Vec<(usize, usize)>> = vec![Vec::new(); h.tensors.len()];
    for w in &windows {
        assert!(w.len <= slot, "window {w:?} longer than slot {slot}");
        assert!(w.file_off + w.len as u64 <= file_len);
        for b in &w.bands {
            assert!(
                b.src_off + b.bytes <= w.len,
                "band {b:?} outside window {w:?}"
            );
            let t = &h.tensors[b.tensor];
            let (rows, row_bytes, _) = row_geometry(h, b.tensor).unwrap();
            let abs = h.data_offset + t.offset + b.row0 as u64 * row_bytes;
            assert_eq!(w.file_off + b.src_off as u64, abs);
            assert_eq!(b.bytes as u64, b.rows as u64 * row_bytes);
            let unit = multiple(b.tensor).max(1);
            if b.row0 + b.rows < rows {
                assert!(
                    b.rows.is_multiple_of(unit),
                    "band {b:?} not a multiple of {unit}"
                );
            }
            covered[b.tensor].push((b.row0, b.rows));
        }
    }
    for (i, bands) in covered.iter_mut().enumerate() {
        let (rows, _, bytes) = row_geometry(h, i).unwrap();
        if bytes == 0 {
            continue;
        }
        bands.sort();
        let mut next = 0usize;
        for &(row0, n) in bands.iter() {
            assert_eq!(row0, next, "tensor {i}: gap or overlap at row {row0}");
            next += n;
        }
        assert_eq!(next, rows, "tensor {i}: covered {next} of {rows} rows");
    }
}

#[test]
fn read_plan_covers_every_byte_once() {
    const MIB: usize = 1 << 20;
    for alignment in [32u64, 2, 1] {
        let (h, len) = header(
            alignment,
            4096 + 7,
            vec![
                (vec![1], GgufTensorType::F16),
                (vec![1], GgufTensorType::F32),
                (vec![3], GgufTensorType::F16),
                (vec![256, 64], GgufTensorType::Q4K),
                (vec![5120, 640], GgufTensorType::Q4K),
                (vec![4096, 6400], GgufTensorType::F32),
                (vec![7], GgufTensorType::BF16),
                (vec![2048, 3000], GgufTensorType::Q6K),
                (vec![17, 5], GgufTensorType::F32),
            ],
        );
        assert_eq!(h.tensors[5].data_size().unwrap(), 100 * MIB as u64);
        check_plan(&h, len, MIB, &|_| 1);
        check_plan(&h, len, MIB, &|t| if t == 4 || t == 7 { 64 } else { 1 });
        check_plan(&h, len, 3 * MIB + 5, &|t| if t == 4 { 64 } else { 1 });
    }
}

#[test]
fn row_unit_larger_than_slot_is_an_error() {
    let (h, len) = header(32, 64, vec![(vec![1 << 20], GgufTensorType::F32)]);
    assert!(plan_reads(&h, len, 1 << 20, &|_| 1).is_err());
    let (h, len) = header(32, 64, vec![(vec![4096, 128], GgufTensorType::F32)]);
    assert!(plan_reads(&h, len, 1 << 20, &|_| 128).is_err());
    plan_reads(&h, len, 1 << 20, &|_| 32).unwrap();
}

#[test]
fn windows_are_16k_aligned() {
    let (h, len) = header(
        32,
        1000,
        vec![
            (vec![4096, 300], GgufTensorType::F32),
            (vec![9], GgufTensorType::F32),
            (vec![256, 999], GgufTensorType::Q5K),
        ],
    );
    let windows = plan_reads(&h, len, 1 << 20, &|_| 1).unwrap();
    assert!(windows.len() > 3);
    for w in &windows {
        assert_eq!(w.file_off % ALIGN, 0, "{w:?}");
        let end = w.file_off + w.len as u64;
        assert!(
            end == len || (w.len as u64).is_multiple_of(ALIGN),
            "{w:?} file_len {len}"
        );
    }
    assert_eq!(windows.last().map(|w| w.file_off + w.len as u64), Some(len));
}

/// Every band names its span's first byte, lies inside one read of its
/// batch, and no read or batch passes its limits.
fn check_ranges(spans: &[Span], file_len: u64, batch_bytes: usize) -> Vec<Batch> {
    let batches = plan_ranges(spans, file_len, batch_bytes).unwrap();
    let mut seen = vec![0usize; spans.len()];
    for batch in &batches {
        assert!(batch.len <= batch_bytes, "{batch:?}");
        for read in &batch.reads {
            assert_eq!(read.file_off % ALIGN, 0, "{read:?}");
            assert_eq!(read.buf_off as u64 % ALIGN, 0, "{read:?}");
            assert!(read.buf_off + read.len <= batch.len, "{read:?}");
        }
        for band in &batch.bands {
            let span = spans[band.tensor];
            seen[band.tensor] += 1;
            assert_eq!((band.bytes as u64, band.rows), (span.bytes, span.rows));
            let read = batch
                .reads
                .iter()
                .find(|r| {
                    band.src_off >= r.buf_off && band.src_off + band.bytes <= r.buf_off + r.len
                })
                .unwrap_or_else(|| panic!("band {band:?} lies in no read of {batch:?}"));
            assert_eq!(
                read.file_off + (band.src_off - read.buf_off) as u64,
                span.off,
                "band {band:?} does not start at its span's first byte"
            );
        }
    }
    assert!(
        seen.iter().all(|&n| n == 1),
        "each span is one band: {seen:?}"
    );
    batches
}

/// Two 1 MiB ranges 5 MiB apart are two reads of at most their rounded
/// bytes; two ranges that share a 16 KiB page are one read; a band starts
/// at its range's first byte wherever its read begins; batches stay at
/// their size and split only between reads.
/// MUTATION: merge ranges within 8 MiB -> one read of 6+ MiB -> red.
#[test]
fn ranges_merge_only_when_they_touch() {
    const MIB: u64 = 1 << 20;
    let file_len = 64 * MIB + 123;
    let apart = [
        Span {
            off: 6 * MIB + 100,
            bytes: MIB,
            rows: 4,
        },
        Span {
            off: 100,
            bytes: MIB,
            rows: 4,
        },
    ];
    let batches = check_ranges(&apart, file_len, 64 << 20);
    let reads: Vec<&BatchRead> = batches.iter().flat_map(|b| &b.reads).collect();
    assert_eq!(reads.len(), 2, "{batches:?}");
    let read_bytes: u64 = reads.iter().map(|r| r.len as u64).sum();
    assert!(read_bytes <= 2 * MIB + 2 * ALIGN, "{read_bytes} bytes read");

    let sharing = [
        Span {
            off: 3 * ALIGN + 1000,
            bytes: 20_000,
            rows: 2,
        },
        Span {
            off: 3 * ALIGN + 21_000,
            bytes: 30_000,
            rows: 3,
        },
    ];
    let batches = check_ranges(&sharing, file_len, 64 << 20);
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].reads.len(), 1, "{batches:?}");
    assert_eq!(batches[0].reads[0].file_off, 3 * ALIGN);

    // Nine 921,600-byte experts back to back (a page shared by each
    // pair) and one at the end of the file: batches of 4 MiB.
    let mut spans: Vec<Span> = (0..9)
        .map(|i| Span {
            off: 7 * ALIGN + 77 + i * 921_600,
            bytes: 921_600,
            rows: 640,
        })
        .collect();
    spans.push(Span {
        off: file_len - 5_000,
        bytes: 5_000,
        rows: 1,
    });
    let batches = check_ranges(&spans, file_len, 4 << 20);
    assert!(batches.len() >= 2, "{batches:?}");
    let last = batches.last().unwrap().reads.last().unwrap();
    assert_eq!(last.file_off + last.len as u64, file_len);
    let too_long = [Span {
        off: 0,
        bytes: (4 << 20) + 1,
        rows: 1,
    }];
    assert!(plan_ranges(&too_long, file_len, 4 << 20).is_err());
    let past_end = [Span {
        off: file_len - 10,
        bytes: 11,
        rows: 1,
    }];
    assert!(plan_ranges(&past_end, file_len, 4 << 20).is_err());
}

struct Bytes(Vec<u8>);
impl ReadAt for Bytes {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        let off = off as usize;
        let src = self
            .0
            .get(off..off + buf.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"))?;
        buf.copy_from_slice(src);
        Ok(())
    }
}

#[test]
fn reader_second_spawn_panic_closes_first_worker() {
    let (done, finished) = std::sync::mpsc::channel();
    let helper = std::thread::spawn(move || {
        let src = Bytes(Vec::new());
        let path = PathBuf::from("/reader-startup.gguf");
        set_reader_spawn_failure_at(Some(1));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            std::thread::scope(|scope| {
                Reader::start(scope, &src, &path, 2, CHUNK_BYTES);
            });
        }));
        let _ = done.send(result.is_err());
    });
    let panicked = finished
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("Reader startup deadlocked after the second spawn panic");
    helper.join().expect("Reader startup helper panicked");
    assert!(panicked, "second Reader spawn panic did not propagate");
}

#[test]
fn reader_matches_std_read() {
    let mut data = vec![0u8; 200 << 20];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for chunk in data.chunks_mut(8) {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bytes = state.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    let path = std::env::temp_dir().join(format!("gguf-read-{}.bin", uuid::Uuid::new_v4()));
    std::fs::write(&path, &data).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let mut out = vec![0u8; data.len() - 12345];
    let result = std::thread::scope(|scope| {
        let reader = Reader::start(scope, &file, &path, 8, CHUNK_BYTES);
        let half = out.len() / 2;
        let base = out.as_mut_ptr();
        reader.submit(1, SendPtr(base), half, 12345);
        reader.submit(
            2,
            SendPtr(base.wrapping_add(half)),
            out.len() - half,
            12345 + half as u64,
        );
        reader.wait(2).and_then(|()| reader.wait(1))
    });
    let _ = std::fs::remove_file(&path);
    result.unwrap();
    assert!(out == data[12345..], "reader bytes differ from the file");
}

struct FailFirst {
    reads: AtomicUsize,
    after_fail: AtomicUsize,
    failed: AtomicBool,
    fail_off: u64,
}
impl ReadAt for FailFirst {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if self.failed.load(Ordering::SeqCst) {
            self.after_fail.fetch_add(1, Ordering::SeqCst);
        }
        if off == self.fail_off {
            self.failed.store(true, Ordering::SeqCst);
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        buf.fill(1);
        Ok(())
    }
}

#[test]
fn reader_error_stops_workers_and_names_path_offset() {
    let threads = 4usize;
    let chunk = 4096usize;
    let chunks = 16 * threads;
    let src = FailFirst {
        reads: AtomicUsize::new(0),
        after_fail: AtomicUsize::new(0),
        failed: AtomicBool::new(false),
        fail_off: 1 << 20,
    };
    let path = PathBuf::from("/models/broken.gguf");
    let mut buf = vec![0u8; chunks * chunk];
    let (first, second) = std::thread::scope(|scope| {
        let reader = Reader::start(scope, &src, &path, threads, chunk);
        reader.submit(7, SendPtr(buf.as_mut_ptr()), buf.len(), 1 << 20);
        let first = reader.wait(7);
        reader.submit(8, SendPtr(buf.as_mut_ptr()), chunk, 0);
        let second = reader.wait(8);
        reader.wait_all_issued();
        (first, second)
    });
    let err = first.unwrap_err();
    assert_eq!(err.path, path);
    assert_eq!(err.offset, 1 << 20);
    assert_eq!(err.len, chunk);
    let text = err.to_string();
    assert!(text.contains("Input/output error"), "{text}");
    assert!(text.contains("/models/broken.gguf"), "{text}");
    let err = second.unwrap_err();
    assert_eq!(err.offset, 1 << 20);
    let after = src.after_fail.load(Ordering::SeqCst);
    assert!(after < threads, "{after} reads issued after the failure");
    assert!(src.reads.load(Ordering::SeqCst) <= threads);
}

#[test]
fn reader_stop_ends_pending_tickets() {
    let src = Bytes(vec![3u8; 1 << 20]);
    let path = PathBuf::from("/m.gguf");
    let mut buf = vec![0u8; 1 << 20];
    let result = std::thread::scope(|scope| {
        let reader = Reader::start(scope, &src, &path, 2, 4096);
        reader.stop();
        reader.submit(1, SendPtr(buf.as_mut_ptr()), buf.len(), 0);
        reader.wait_all_issued();
        reader.wait(1)
    });
    assert_eq!(
        result.unwrap_err().source.kind(),
        std::io::ErrorKind::Interrupted
    );
}

#[test]
fn page_cache_auto_threshold() {
    let ram = 64u64 << 30;
    assert!(!PageCacheMode::Auto.nocache(ram / 2, Some(ram)));
    assert!(PageCacheMode::Auto.nocache(ram / 2 + 1, Some(ram)));
    assert!(!PageCacheMode::Auto.nocache(u64::MAX, None));
    assert!(!PageCacheMode::On.nocache(u64::MAX, Some(ram)));
    assert!(PageCacheMode::Off.nocache(0, Some(ram)));
    assert_eq!(PageCacheMode::parse(None).unwrap(), PageCacheMode::Auto);
    assert_eq!(
        PageCacheMode::parse(Some("auto")).unwrap(),
        PageCacheMode::Auto
    );
    assert_eq!(PageCacheMode::parse(Some("ON")).unwrap(), PageCacheMode::On);
    assert_eq!(
        PageCacheMode::parse(Some("off")).unwrap(),
        PageCacheMode::Off
    );
    assert!(PageCacheMode::parse(Some("sometimes")).is_err());
}

#[test]
fn resident_fraction_in_unit_range() {
    let path = std::env::temp_dir().join(format!("gguf-resident-{}.bin", uuid::Uuid::new_v4()));
    std::fs::write(&path, vec![5u8; 8 << 20]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let fraction = sampled_resident_fraction(&file, 8 << 20);
    let empty = sampled_resident_fraction(&file, 0);
    let _ = std::fs::remove_file(&path);
    let fraction = fraction.unwrap();
    assert!((0.0..=1.0).contains(&fraction), "{fraction}");
    assert!(empty.is_none());
}

#[test]
fn slow_disk_hint_threshold() {
    assert!(slow_disk_rate(3 << 30, 10.0).is_none());
    assert!(slow_disk_rate(8 << 30, 0.1).is_none());
    assert!(slow_disk_rate(8 << 30, 1.0).is_some());
    assert!(slow_disk_rate(8 << 30, 0.0).is_none());
}

#[test]
fn open_file_reads_contents() {
    let data: Vec<u8> = (0..65_536u32)
        .map(|i| ((i * 31 + 7) & 0xff) as u8)
        .collect();
    let path = std::env::temp_dir().join(format!("gguf-open-seq-{}.bin", uuid::Uuid::new_v4()));
    std::fs::write(&path, &data).unwrap();
    let file = open_file(&path).unwrap();
    let mut got = vec![0u8; data.len()];
    file.read_exact_at(&mut got, 0).unwrap();
    drop(file);
    let _ = std::fs::remove_file(&path);
    assert_eq!(got, data);
}
