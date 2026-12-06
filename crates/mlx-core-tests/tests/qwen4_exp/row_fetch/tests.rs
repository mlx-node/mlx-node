use mlx_core::models::qwen4_exp::row_fetch::*;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("qwen4-rows-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn table(dir: &Temp) -> (Arc<File>, Vec<u8>) {
    let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 251) as u8).collect();
    let path = dir.0.join("table.bin");
    File::create(&path).unwrap().write_all(&bytes).unwrap();
    (Arc::new(File::open(&path).unwrap()), bytes)
}

fn job(file: &Arc<File>, row: usize) -> Job {
    Job {
        key: ("table".into(), row),
        file: file.clone(),
        path: None,
        offset: (row * 90) as u64,
        len: 90,
    }
}

#[test]
fn requested_rows_arrive_bit_exact_ready_or_read_by_the_taker() {
    let dir = Temp::new();
    let (file, bytes) = table(&dir);
    // Readers: every row ends up ready or awaited, never re-read wrongly.
    let fetcher = Fetcher::new(2, Arc::default()).unwrap();
    fetcher.request((0..17).map(|row| job(&file, row)).collect());
    for row in 0..17 {
        let (got, _) = fetcher.take(&("table".into(), row)).unwrap();
        assert_eq!(got.unwrap(), &bytes[row * 90..row * 90 + 90], "row {row}");
    }
    assert!(fetcher.take(&("table".into(), 3)).is_none(), "taken once");
    assert!(
        fetcher.take(&("other".into(), 0)).is_none(),
        "never requested"
    );
    // No readers: the taker finds its row queued and reads it itself.
    let alone = Fetcher::new(0, Arc::default()).unwrap();
    alone.request(vec![job(&file, 5), job(&file, 40)]);
    let (got, late) = alone.take(&("table".into(), 40)).unwrap();
    assert!(late);
    assert_eq!(got.unwrap(), &bytes[40 * 90..41 * 90]);
    let (got, late) = alone.take(&("table".into(), 5)).unwrap();
    assert!(late);
    assert_eq!(got.unwrap(), &bytes[5 * 90..6 * 90]);
    // A row past the end of the file fails at take, not silently.
    alone.request(vec![Job {
        key: ("table".into(), 99),
        file: file.clone(),
        path: None,
        offset: 4096 - 10,
        len: 90,
    }]);
    assert!(alone.take(&("table".into(), 99)).unwrap().0.is_err());
}

/// `pending` is what the SSD still owes the model: a queued row, a row a
/// worker reads, a row the taker reads itself; a ready row is not owed.
#[test]
fn pending_counts_the_rows_queued_running_or_read_by_the_taker() {
    let temp = Temp::new();
    let (file, _) = table(&temp);
    let pending = Arc::new(AtomicUsize::new(0));
    let alone = Fetcher::new(0, Arc::clone(&pending)).unwrap();
    alone.request((0..3).map(|row| job(&file, row)).collect());
    assert_eq!(pending.load(Ordering::Acquire), 3);
    alone.request(vec![job(&file, 1)]);
    assert_eq!(
        pending.load(Ordering::Acquire),
        3,
        "a queued key is counted once"
    );
    let (_, late) = alone.take(&("table".into(), 1)).unwrap();
    assert!(late);
    assert_eq!(
        pending.load(Ordering::Acquire),
        2,
        "the taker's own read is paid"
    );
    drop(alone);
    let fetcher = Fetcher::new(2, Arc::clone(&pending)).unwrap();
    fetcher.request((0..40).map(|row| job(&file, row)).collect());
    fetcher.wait_idle();
    assert_eq!(
        pending.load(Ordering::Acquire),
        2,
        "ready rows are not owed"
    );
    for row in 0..40 {
        let (_, late) = fetcher.take(&("table".into(), row)).unwrap();
        assert!(!late);
    }
    assert_eq!(pending.load(Ordering::Acquire), 2);
}

#[test]
fn a_key_already_pending_is_requested_once() {
    let dir = Temp::new();
    let (file, bytes) = table(&dir);
    let key: Key = ("table".into(), 9);
    // Ready in `done`: the second request is skipped, so the one take
    // drains the key and no second completion appears afterwards.
    let fetcher = Fetcher::new(2, Arc::default()).unwrap();
    fetcher.request(vec![job(&file, 9)]);
    fetcher.wait_idle();
    fetcher.request(vec![job(&file, 9)]);
    let (got, late) = fetcher.take(&key).unwrap();
    assert!(!late);
    assert_eq!(got.unwrap(), &bytes[9 * 90..10 * 90]);
    fetcher.wait_idle();
    assert!(
        fetcher.take(&key).is_none(),
        "a second job for a ready key must not have run"
    );
    // Still queued (no readers): the key repeated inside one batch and in
    // a later batch is one queued job, read once by the taker.
    let alone = Fetcher::new(0, Arc::default()).unwrap();
    alone.request(vec![job(&file, 9), job(&file, 9)]);
    alone.request(vec![job(&file, 9)]);
    let (got, late) = alone.take(&key).unwrap();
    assert!(late);
    assert_eq!(got.unwrap(), &bytes[9 * 90..10 * 90]);
    assert!(
        alone.take(&key).is_none(),
        "a second job for a queued key must not exist"
    );
}

#[test]
fn a_failed_spawn_stops_and_joins_the_workers_already_started() {
    let exited = Arc::new(AtomicUsize::new(0));
    let mut spawned = 0;
    let result = Fetcher::start(4, Arc::default(), |builder, body| {
        if spawned == 2 {
            return Err(std::io::Error::from(std::io::ErrorKind::WouldBlock));
        }
        spawned += 1;
        let exited = exited.clone();
        builder.spawn(move || {
            body();
            exited.fetch_add(1, Ordering::Release);
        })
    });
    assert_eq!(
        result.err().map(|e| e.kind()),
        Some(std::io::ErrorKind::WouldBlock)
    );
    assert_eq!(spawned, 2);
    assert_eq!(
        exited.load(Ordering::Acquire),
        2,
        "both started workers must have returned before the error came back"
    );
}

#[test]
fn take_many_delivers_large_batch_across_workers_without_loss() {
    let dir = Temp::new();
    let path = dir.0.join("big.bin");
    let row_len = 64usize;
    let nrows = 512usize;
    let bytes: Vec<u8> = (0..(nrows * row_len))
        .map(|i| ((i * 13 + 5) % 251) as u8)
        .collect();
    File::create(&path).unwrap().write_all(&bytes).unwrap();
    let file = Arc::new(File::open(&path).unwrap());
    let path_arc = Arc::new(path);
    let pending = Arc::new(AtomicUsize::new(0));
    let fetcher = Fetcher::new(8, Arc::clone(&pending)).unwrap();

    let jobs: Vec<Job> = (0..nrows)
        .map(|row| Job {
            key: ("big".into(), row),
            file: Arc::clone(&file),
            path: Some(Arc::clone(&path_arc)),
            offset: (row * row_len) as u64,
            len: row_len,
        })
        .collect();
    fetcher.request(jobs);

    // Query all 512 rows + 1 missing key + 1 duplicate key.
    let mut keys: Vec<Key> = (0..nrows).map(|row| ("big".into(), row)).collect();
    keys.push(("big".into(), 9999));
    keys.push(("big".into(), 42));
    let got = fetcher.take_many(&keys);
    assert_eq!(got.len(), nrows + 2);
    for (row, item) in got.iter().take(nrows).enumerate() {
        let (res, _) = item.as_ref().expect("requested row must arrive");
        let data = res.as_ref().expect("row read must succeed");
        assert_eq!(
            data,
            &bytes[row * row_len..(row + 1) * row_len],
            "row {row}"
        );
    }
    assert!(got[nrows].is_none(), "unrequested key must return None");
    assert!(got[nrows + 1].is_none(), "duplicate key must return None");
    fetcher.wait_idle();
    assert_eq!(pending.load(Ordering::Acquire), 0);
}
