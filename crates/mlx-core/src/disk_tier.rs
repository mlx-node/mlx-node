//! A loaded model's SSD cache tier for its stored states and their KV
//! chains (Splash `openDiskTier`, `DiskSpace`, `CacheDirectory`).
//!
//! Temporary by default: a locked directory under the temp root that the
//! model's `closeCache` removes at a clean stop and the next start sweeps
//! after a crash. The paged KV disk cache switch every family shares
//! (`persistPagedCache`, `--no-persist-cache`, `MLX_PERSIST_PAGED_CACHE`)
//! keeps it in a namespace directory of the cache root across restarts.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
#[cfg(unix)]
use std::os::{
    fd::AsRawFd,
    unix::fs::{MetadataExt, OpenOptionsExt},
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheManager, DEFAULT_QUEUE_DEPTH};
use sha2::{Digest, Sha256};

const GIB: u64 = 1 << 30;

/// Splash `kAutomaticCacheDiskBytes`.
pub(crate) const AUTOMATIC_CACHE_DISK_BYTES: u64 = 32 * GIB;

/// Splash `kStaleCache`: a namespace nobody used for this long goes at the
/// next start.
const STALE_CACHE: Duration = Duration::from_secs(14 * 24 * 60 * 60);

/// Splash `CacheDirectory::kNamespaceDigits`.
const NAMESPACE_DIGITS: usize = 32;

const LOCK_FILE: &str = "lock";
const TEMP_PREFIX: &str = "mlx-node-cache-";
const TEMP_CREATING_PREFIX: &str = ".mlx-node-cache-new-";
const NS_CREATING_PREFIX: &str = ".mlx-node-ns-new-";

/// Splash `kCacheLockWait`: a restarting server's new load can race the end
/// of the old one.
fn cache_lock_wait() -> Duration {
    if cfg!(any(test, feature = "test-hooks")) {
        Duration::ZERO
    } else {
        Duration::from_secs(20)
    }
}

/// `--max-cache-disk`: `auto`, a size, or `0` (off).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheDisk {
    #[default]
    Auto,
    Bytes(u64),
    Off,
}

impl CacheDisk {
    /// The load option's text: `auto`, or a decimal byte count (`0` = off).
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        if text == "auto" {
            return Ok(Self::Auto);
        }
        if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(format!(
                "cacheDisk must be 'auto' or a byte count, not {text:?}"
            ));
        }
        match text.parse::<u64>() {
            Ok(0) => Ok(Self::Off),
            Ok(bytes) => Ok(Self::Bytes(bytes)),
            Err(_) => Err(format!("cacheDisk {text:?} is out of range")),
        }
    }

    /// The quota the plan sets a state's staging aside for (Splash
    /// `cacheDiskBytes`: the automatic one at its nominal size).
    pub(crate) fn nominal_bytes(self) -> u64 {
        match self {
            Self::Auto => AUTOMATIC_CACHE_DISK_BYTES,
            Self::Bytes(bytes) => bytes,
            Self::Off => 0,
        }
    }
}

/// How a load keeps its SSD cache.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiskTierOptions {
    pub cache_disk: CacheDisk,
    /// Keep the cache across restarts: the resolved `persistPagedCache`.
    pub persistent: bool,
    /// `--cache-dir`, only with `persistent`.
    pub cache_dir: Option<PathBuf>,
    /// Where temporary caches go instead of the process temp directory.
    pub temp_root: Option<PathBuf>,
}

/// The `persistPagedCache` switch of a load: the load's own option, else
/// `MLX_PERSIST_PAGED_CACHE` (`cold_tier::parse_bool_env`), else off, the
/// precedence `cold_tier::resolve_persist_cold` gives the other families.
pub(crate) fn resolve_persist(option: Option<bool>, env_value: Option<&str>) -> bool {
    option
        .or_else(|| env_value.and_then(crate::cold_tier::parse_bool_env))
        .unwrap_or(false)
}

impl DiskTierOptions {
    /// The load options, refused as Splash `check_serve_arguments` refuses
    /// the flags. `persist` is the resolved switch; a tier
    /// `--max-cache-disk 0` turns off keeps nothing, so it is not persistent.
    pub fn from_load(
        cache_disk: Option<&str>,
        persist: bool,
        cache_dir: Option<String>,
    ) -> Result<Self, String> {
        let cache_disk = cache_disk.map_or(Ok(CacheDisk::Auto), CacheDisk::parse)?;
        if cache_dir.is_some() && cache_disk == CacheDisk::Off {
            return Err("--cache-dir needs the SSD cache --max-cache-disk 0 turns off".to_string());
        }
        if cache_dir.is_some() && !persist {
            return Err(
                "--cache-dir needs the persistent cache --no-persist-cache turns off".to_string(),
            );
        }
        Ok(Self {
            cache_disk,
            persistent: persist && cache_disk != CacheDisk::Off,
            cache_dir: cache_dir.map(PathBuf::from),
            temp_root: None,
        })
    }

    /// Whether the load reads its weights' identity: only a persistent tier
    /// keys anything by it.
    pub(crate) fn reads_identity(&self) -> bool {
        self.persistent && self.cache_disk != CacheDisk::Off
    }

    fn temp_root(&self) -> PathBuf {
        self.temp_root.clone().unwrap_or_else(std::env::temp_dir)
    }

    fn cache_root(&self) -> Option<PathBuf> {
        if cfg!(any(test, feature = "test-hooks")) {
            return self.cache_dir.clone();
        }
        self.cache_dir.clone().or_else(|| {
            mlx_paged_attn::default_cache_root()
                .ok()
                .map(|root| root.join("prefix-cache"))
        })
    }
}

/// Splash `diskFloorBytes`.
pub(crate) fn disk_floor_bytes(volume: u64) -> u64 {
    (10 * GIB).min(volume / 20)
}

/// Splash `diskRoomBytes`.
pub(crate) fn disk_room_bytes(available: u64, held: u64, floor: u64) -> u64 {
    available.saturating_add(held).saturating_sub(floor)
}

/// Splash `diskLimitBytes`: an automatic tier keeps a quarter of the room.
pub(crate) fn disk_limit_bytes(quota: u64, available: u64, held: u64, floor: u64) -> u64 {
    let room = disk_room_bytes(available, held, floor);
    quota.min(room / 4)
}

/// Splash `diskActiveLimitBytes`: a size may take all of the room.
pub(crate) fn disk_active_limit_bytes(quota: u64, available: u64, held: u64, floor: u64) -> u64 {
    quota.min(disk_room_bytes(available, held, floor))
}

/// Splash `DiskVolume`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Volume {
    pub available: u64,
    pub size: u64,
    pub local: bool,
    pub mount: String,
}

/// Splash `volumeOf`: the volume of `path`, or of its nearest existing
/// ancestor.
pub(crate) fn volume_of(path: &Path) -> Option<Volume> {
    #[cfg(test)]
    if let Some(volume) = VOLUMES.with(|volumes| {
        volumes
            .borrow()
            .iter()
            .find(|(root, _)| path.starts_with(root))
            .map(|(_, volume)| volume.clone())
    }) {
        return volume;
    }
    let mut directory = path.to_path_buf();
    loop {
        if directory.is_dir() {
            return measure_volume(&directory);
        }
        if !directory.pop() {
            return None;
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Volumes the tests give paths under these roots.
    pub(crate) static VOLUMES: std::cell::RefCell<Vec<(PathBuf, Option<Volume>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// The [`DiskTier::measure`] calls this thread made.
    pub static MEASURES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The writer's queue depth and free-space reserve the tiers a test
    /// opens take.
    pub static TEST_WRITER: std::cell::Cell<Option<(usize, u64)>> =
        const { std::cell::Cell::new(None) };
}

/// The writer's queue depth and its free-space reserve over a volume whose
/// floor is `floor`. `queue_depth` lets small-page families (e.g. Inkling2)
/// opt into deeper write-behind pipelining without enlarging global staging
/// budgets for large-page models.
fn writer_shape(queue_depth: Option<usize>, floor: u64) -> (usize, u64) {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(shape) = TEST_WRITER.with(std::cell::Cell::get) {
        return shape;
    }
    (queue_depth.unwrap_or(DEFAULT_QUEUE_DEPTH).max(1), floor)
}

#[cfg(target_os = "macos")]
fn measure_volume(directory: &Path) -> Option<Volume> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(directory.as_os_str().as_bytes()).ok()?;
    let mut status = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: `path` is NUL-terminated and `status` is writable statfs storage.
    if unsafe { libc::statfs(path.as_ptr(), status.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: statfs succeeded and filled `status`.
    let status = unsafe { status.assume_init() };
    let block = u64::from(status.f_bsize);
    // SAFETY: `f_mntonname` is a NUL-terminated C string from the kernel.
    let mount = unsafe { std::ffi::CStr::from_ptr(status.f_mntonname.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Some(Volume {
        available: status.f_bavail.saturating_mul(block),
        size: status.f_blocks.saturating_mul(block),
        local: status.f_flags & (libc::MNT_LOCAL as u32) != 0,
        mount,
    })
}

#[cfg(all(unix, not(target_os = "macos")))]
#[allow(clippy::unnecessary_cast)]
fn measure_volume(directory: &Path) -> Option<Volume> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(directory.as_os_str().as_bytes()).ok()?;
    let mut status = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `path` is NUL-terminated and `status` is writable statvfs storage.
    if unsafe { libc::statvfs(path.as_ptr(), status.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: statvfs succeeded and filled `status`.
    let status = unsafe { status.assume_init() };
    let block = status.f_frsize as u64;
    Some(Volume {
        available: (status.f_bavail as u64).saturating_mul(block),
        size: (status.f_blocks as u64).saturating_mul(block),
        local: true,
        mount: directory.display().to_string(),
    })
}

#[cfg(windows)]
fn measure_volume(directory: &Path) -> Option<Volume> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        GetDiskFreeSpaceExW, GetDriveTypeW, GetVolumePathNameW,
    };

    const DRIVE_FIXED: u32 = 3;
    const DRIVE_RAMDISK: u32 = 6;

    let abs = std::path::absolute(directory).ok()?;
    let mut wide: Vec<u16> = abs.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return None;
    }
    wide.push(0);

    let mut available = 0u64;
    let mut size = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 and `available`/`size` are valid
    // writable `u64` storage.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }

    let mut root_buf = vec![0u16; wide.len().max(260) + 1];
    // SAFETY: `wide` is NUL-terminated UTF-16 and `root_buf` holds `root_buf.len()`
    // writable `u16` elements.
    let got_root = unsafe {
        GetVolumePathNameW(
            wide.as_ptr(),
            root_buf.as_mut_ptr(),
            u32::try_from(root_buf.len()).ok()?,
        )
    };
    let (local, mount) = if got_root != 0 {
        let nul = root_buf
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(root_buf.len());
        let mount = String::from_utf16_lossy(&root_buf[..nul]);
        // SAFETY: `root_buf` is NUL-terminated UTF-16 written by `GetVolumePathNameW`.
        let drive_type = unsafe { GetDriveTypeW(root_buf.as_ptr()) };
        (matches!(drive_type, DRIVE_FIXED | DRIVE_RAMDISK), mount)
    } else {
        (false, directory.display().to_string())
    };

    Some(Volume {
        available,
        size,
        local,
        mount,
    })
}

fn gibibytes(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

/// Splash `automaticDiskRefusal`: why an automatic tier stays off on
/// `volume`, whose caches nobody holds come to `held` bytes.
pub(crate) fn automatic_disk_refusal(
    volume: Option<&Volume>,
    held: u64,
    minimum: u64,
) -> Option<String> {
    let Some(volume) = volume else {
        return Some("its volume cannot be measured".to_string());
    };
    if !volume.local {
        return Some(format!("{} is not a local volume", volume.mount));
    }
    let floor = disk_floor_bytes(volume.size);
    if disk_limit_bytes(AUTOMATIC_CACHE_DISK_BYTES, volume.available, held, floor) < minimum {
        return Some(format!(
            "{} available on {} is too little beyond the {} it keeps free",
            gibibytes(volume.available),
            volume.mount,
            gibibytes(floor)
        ));
    }
    None
}

/// The limit a tier of `cache_disk` keeps on `volume` (Splash `DiskSpace`):
/// an automatic one a quarter of the room, a size all of it; a volume the
/// tier does not follow leaves the size as it is.
fn tier_limit(cache_disk: CacheDisk, volume: Option<&Volume>, held: u64) -> u64 {
    let quota = cache_disk.nominal_bytes();
    match volume.filter(|volume| volume.local) {
        Some(volume) => {
            let floor = disk_floor_bytes(volume.size);
            match cache_disk {
                CacheDisk::Auto => disk_limit_bytes(quota, volume.available, held, floor),
                _ => disk_active_limit_bytes(quota, volume.available, held, floor),
            }
        }
        None => quota,
    }
}

/// Splash `persistentCacheNamespace`'s inputs.
pub(crate) struct CacheNamespace<'a> {
    pub target: ColdCacheFingerprint,
    /// The draft of a DFlash2 load; `None` for a load without one, whose
    /// states are the GDN cell alone.
    pub draft: Option<DraftNamespace>,
    /// Block size, layers, KV heads, head size and the cache dtype.
    pub kv: (u32, u32, u32, u32, &'a str),
    /// GDN layers, conv history, conv channels, value heads, value and key
    /// head dims; the recurrent state is fp32.
    pub gdn: [u32; 6],
}

/// A draft's part of a persistent namespace.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DraftNamespace {
    pub fingerprint: ColdCacheFingerprint,
    /// Draft layers, KV heads, head size and sliding window.
    pub geometry: (u32, u32, u32, u32),
    pub context_width: u32,
}

/// The `gdn`, `draft` and `context` lines: a state object's geometry.
/// `draft` is the draft's geometry and context width, `None` without one.
pub(crate) fn state_geometry(gdn: [u32; 6], draft: Option<((u32, u32, u32, u32), u32)>) -> String {
    let [layers, history, channels, groups, rows, cols] = gdn;
    let mut text = format!("gdn {layers} {history} {channels} {groups} {rows} {cols}\n");
    match draft {
        Some(((draft_layers, heads, head, window), context_width)) => {
            text.push_str(&format!("draft {draft_layers} {heads} {head} {window}\n"));
            text.push_str(&format!("context {context_width} q4 64\n"));
        }
        None => text.push_str("draft none\ncontext none\n"),
    }
    text
}

/// The canonical text Splash `persistentCacheNamespace` hashes.
pub(crate) fn cache_namespace_text(ns: &CacheNamespace<'_>) -> String {
    let (block, layers, heads, head, dtype) = ns.kv;
    let mut text = String::from("mlx-node-persistent-cache-v1\n");
    text.push_str(&ns.target.to_hex());
    text.push('\n');
    match ns.draft {
        Some(draft) => text.push_str(&draft.fingerprint.to_hex()),
        None => text.push_str("none"),
    }
    text.push('\n');
    text.push_str(&format!("kv {block} {layers} {heads} {head} {dtype}\n"));
    text.push_str(&state_geometry(
        ns.gdn,
        ns.draft.map(|draft| (draft.geometry, draft.context_width)),
    ));
    text
}

/// The namespace (32 hex digits of the text's SHA-256) and the fingerprint
/// every state object of a persistent tier is keyed by.
pub(crate) fn cache_namespace(ns: &CacheNamespace<'_>) -> (String, ColdCacheFingerprint) {
    let text = cache_namespace_text(ns);
    let digest = Sha256::digest(text.as_bytes());
    let mut name = String::with_capacity(NAMESPACE_DIGITS);
    for byte in digest.iter().take(NAMESPACE_DIGITS / 2) {
        name.push_str(&format!("{byte:02x}"));
    }
    (
        name,
        ColdCacheFingerprint::from_components([text.as_bytes()]),
    )
}

/// A temporary tier dies with its process, so it is keyed by random bytes
/// and hashes no weights.
fn temporary_fingerprint() -> ColdCacheFingerprint {
    let random = uuid::Uuid::new_v4();
    ColdCacheFingerprint::from_components([b"mlx-node-temp-tier".as_slice(), random.as_bytes()])
}

mod persistent_id {
    use mlx_paged_attn::ColdCacheFingerprint;

    /// A persistent tier's identity, built only when `persistPagedCache` asks
    /// for one.
    pub struct PersistentIdentity {
        pub namespace: String,
        pub state: ColdCacheFingerprint,
        pub kv: ColdCacheFingerprint,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use persistent_id::PersistentIdentity;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use persistent_id::PersistentIdentity;

enum TierHold {
    Temp { dir: PathBuf, _lock: File },
    Persistent { _lock: File },
}

/// One loaded model's open SSD tier.
#[allow(dead_code)]
pub struct DiskTier {
    pub manager: Arc<ColdCacheManager>,
    pub persistent: bool,
    /// The persistent namespace; empty for a temporary tier.
    pub namespace: String,
    pub limit: u64,
    /// The bytes of the root's caches nobody holds, this one's included.
    pub held: u64,
    pub state_fingerprint: ColdCacheFingerprint,
    pub kv_fingerprint: ColdCacheFingerprint,
    hold: Mutex<Option<TierHold>>,
    /// The root's other caches nobody held at open, oldest first; none for a
    /// temporary tier.
    others: Mutex<VecDeque<Idle>>,
    /// The source namespace a persistent tier holds from its open until
    /// [`Self::release_source`] or its close.
    source: Mutex<Option<source_hold::SourceHold>>,
}

impl DiskTier {
    /// Until [`Self::close`], and while no write failed for anything but
    /// room: the writer takes jobs.
    pub fn is_open(&self) -> bool {
        !self.is_closed() && self.manager.takes_tracked_writes()
    }

    /// True once [`Self::close`] has released the tier directory hold.
    pub(crate) fn is_closed(&self) -> bool {
        self.hold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_none()
    }

    /// Stops the writer and, for a temporary tier, removes its directory; a
    /// persistent tier first drains what it queued until `deadline`. Every
    /// write is refused afterwards. False when a persistent drain missed the
    /// deadline.
    pub(crate) fn close(&self, deadline: Instant) -> bool {
        let Some(hold) = self
            .hold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return true;
        };
        self.release_source();
        match hold {
            TierHold::Persistent { _lock } => {
                self.manager.hold_until_writer_exits(Box::new(_lock));
                self.manager
                    .close(deadline.saturating_duration_since(Instant::now()))
            }
            TierHold::Temp { dir, _lock } => {
                self.manager.close(Duration::ZERO);
                #[cfg(windows)]
                {
                    // Windows refuses to remove a directory while any handle inside
                    // it remains open. Mark `dir\lock` POSIX-delete-on-close and
                    // drop `_lock` before `remove_temp_dir` removes the directory.
                    let _ = mark_posix_delete_on_close(&_lock);
                    drop(_lock);
                }
                remove_temp_dir(&dir, deadline);
                true
            }
        }
    }

    /// Splash `DiskSpace::measure` over the root: one someone else removed
    /// stops counting, and while this tier and the others hold more than
    /// the limit the oldest other goes.
    pub(crate) fn measure(&self) {
        #[cfg(any(test, feature = "test-hooks"))]
        MEASURES.with(|count| count.set(count.get() + 1));
        let mut others = self
            .others
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if others.is_empty() {
            return;
        }
        others.retain(|cache| {
            !matches!(fs::symlink_metadata(&cache.path),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound)
        });
        let own = self.manager.total_bytes();
        let mut others_bytes = others.iter().map(|cache| cache.bytes).sum::<u64>();
        while own.saturating_add(others_bytes) > self.limit {
            let Some(oldest) = others.pop_front() else {
                break;
            };
            others_bytes = others_bytes.saturating_sub(oldest.bytes);
            if remove_idle(&oldest) {
                tracing::info!(
                    "Persistent cache: removed {} ({}), the oldest cache nobody holds, to keep \
                     the cache root within {}",
                    oldest.path.display(),
                    gibibytes(oldest.bytes),
                    gibibytes(self.limit)
                );
            }
        }
    }

    /// The namespace directory a persistent tier holds until its close;
    /// `None` for a temporary tier and after the close.
    pub(crate) fn open_namespace(&self) -> Option<String> {
        let hold = self
            .hold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        matches!(*hold, Some(TierHold::Persistent { .. })).then(|| self.namespace.clone())
    }

    /// `remove` while this tier still holds its directory, under the same
    /// lock its close takes: after a close this process removes nothing from
    /// a directory another process may hold by then.
    pub(crate) fn while_held<R>(&self, remove: impl FnOnce() -> R) -> Option<R> {
        let hold = self
            .hold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        hold.is_some().then(remove)
    }

    /// Lets go of the source namespace; true when this tier held one.
    pub(crate) fn release_source(&self) -> bool {
        self.source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .is_some()
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl DiskTier {
    pub fn dir(&self) -> PathBuf {
        self.manager.root().to_path_buf()
    }
}

/// What a model's napi object keeps of its state tier: a weak handle, so the
/// tier goes with the model thread's state.
#[derive(Clone, Default)]
pub struct TierHandle(Option<std::sync::Weak<DiskTier>>);

impl TierHandle {
    pub(crate) fn of(tier: Option<&Arc<DiskTier>>) -> Self {
        Self(tier.map(Arc::downgrade))
    }

    /// [`DiskTier::open_namespace`] while the tier lives.
    pub fn namespace(&self) -> Option<String> {
        self.0.as_ref()?.upgrade()?.open_namespace()
    }

    /// [`DiskTier::is_open`] while the tier lives.
    pub(crate) fn is_open(&self) -> bool {
        self.0
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|tier| tier.is_open())
    }

    /// Active mode of the state tier: `"persistent"` or `"temp"` while open,
    /// else `"off"` (absent, closed, dropped, or after a non-space write error).
    pub(crate) fn mode(&self) -> &'static str {
        match self.0.as_ref().and_then(std::sync::Weak::upgrade) {
            Some(tier) if tier.is_open() => {
                if tier.persistent {
                    "persistent"
                } else {
                    "temp"
                }
            }
            _ => "off",
        }
    }
}

impl Drop for DiskTier {
    fn drop(&mut self) {
        self.close(Instant::now());
    }
}

/// Removes a closed temporary tier's directory. The stopped writer may still
/// be finishing one write in it, so a removal that finds the directory
/// refilled tries again until `deadline`.
fn remove_temp_dir(dir: &Path, deadline: Instant) {
    let mut result = fs::remove_dir_all(dir);
    while let Err(error) = &result {
        if error.kind() == std::io::ErrorKind::NotFound || Instant::now() >= deadline {
            break;
        }
        std::thread::yield_now();
        result = fs::remove_dir_all(dir);
    }
    if let Err(error) = result
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            "SSD cache: could not remove {} ({error}); the next start removes it",
            dir.display()
        );
    }
}

#[cfg(windows)]
use mlx_paged_attn::win_security::{
    self, OwnerCheck, check_dir_owner, create_private_dir, create_private_dir_all,
};

#[cfg(unix)]
fn owned_by_me(_path: &Path, meta: &fs::Metadata) -> bool {
    // SAFETY: geteuid has no preconditions and cannot fail.
    meta.uid() == unsafe { libc::geteuid() }
}

#[cfg(windows)]
fn owned_by_me(path: &Path, meta: &fs::Metadata) -> bool {
    matches!(check_dir_owner(path, meta), OwnerCheck::Mine)
}

#[cfg(unix)]
fn is_plain_dir(meta: &fs::Metadata) -> bool {
    meta.is_dir() && !meta.file_type().is_symlink()
}

#[cfg(windows)]
fn is_plain_dir(meta: &fs::Metadata) -> bool {
    win_security::is_plain_dir(meta)
}

#[cfg(windows)]
fn win_file_info(
    file: &File,
) -> Option<windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
    // SAFETY: `file` owns a valid Windows handle for the call and `info` is
    // writable `BY_HANDLE_FILE_INFORMATION` storage.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `GetFileInformationByHandle` succeeded and initialized `info`.
    Some(unsafe { info.assume_init() })
}

#[cfg(windows)]
fn is_regular_file_handle(file: &File) -> bool {
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    };
    win_file_info(file).is_some_and(|info| {
        info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT) == 0
    })
}

#[cfg(windows)]
fn win_file_identity(file: &File) -> Option<(u32, u64)> {
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    };
    let info = win_file_info(file)?;
    if info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return None;
    }
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    Some((info.dwVolumeSerialNumber, index))
}

#[cfg(windows)]
fn win_path_file_identity(path: &Path) -> Option<(u32, u64)> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE,
    };
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(share)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .or_else(|_| {
            OpenOptions::new()
                .access_mode(0)
                .share_mode(share)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(path)
        })
        .ok()?;
    win_file_identity(&file)
}

#[cfg(windows)]
fn mark_posix_delete_on_close(file: &File) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_DISPOSITION_FLAG_DELETE, FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO,
        FILE_DISPOSITION_INFO_EX, FileDispositionInfo, FileDispositionInfoEx,
        SetFileInformationByHandle,
    };
    let info = FILE_DISPOSITION_INFO_EX {
        Flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
    };
    // SAFETY: `file` owns a valid Windows handle opened with `DELETE` access,
    // and `info` is an initialized `FILE_DISPOSITION_INFO_EX`.
    let posix_ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfoEx,
            (&raw const info).cast(),
            size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
        ) != 0
    };
    if posix_ok {
        return true;
    }
    // Fall back to standard delete-on-close on volumes without POSIX unlink
    // support (e.g., FAT32/exFAT) while still holding the exclusive lock.
    let basic = FILE_DISPOSITION_INFO { DeleteFile: 1 };
    // SAFETY: `file` owns a valid Windows handle opened with `DELETE` access,
    // and `basic` is an initialized `FILE_DISPOSITION_INFO`.
    unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfo,
            (&raw const basic).cast(),
            size_of::<FILE_DISPOSITION_INFO>() as u32,
        ) != 0
    }
}

#[cfg(windows)]
fn is_win_transient_open_or_rename_error(err: &std::io::Error) -> bool {
    use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;
    err.kind() == std::io::ErrorKind::PermissionDenied
        || err.raw_os_error() == Some(ERROR_SHARING_VIOLATION as i32)
}

#[cfg(windows)]
fn remove_dir_contents_except(dir: &Path, keep: &str) -> bool {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => return error.kind() == std::io::ErrorKind::NotFound,
    };
    let mut all_removed = true;
    for entry in entries {
        let Ok(entry) = entry else {
            all_removed = false;
            continue;
        };
        if entry.file_name() == keep {
            continue;
        }
        let path = entry.path();
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                all_removed = false;
                continue;
            }
        };
        let attrs = meta.file_attributes();
        let res = if attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            if attrs & FILE_ATTRIBUTE_DIRECTORY != 0 {
                fs::remove_dir(&path)
            } else {
                fs::remove_file(&path)
            }
        } else if meta.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        if let Err(error) = res
            && error.kind() != std::io::ErrorKind::NotFound
        {
            all_removed = false;
        }
    }
    all_removed
}

/// Removes `dir` while holding its exclusive, identity-checked `lock`.
///
/// Refuses unlocked removal (`lock == None`) so a concurrent opener can never
/// lose active files. On Windows a directory cannot be removed while any handle
/// inside it stays open, so non-lock entries are removed first under the lock,
/// `lock` is marked delete-on-close while still held and dropped, and only the
/// now-empty directory is removed via `remove_dir`. If any non-lock entry cannot
/// be removed, `lock` is kept intact so the namespace remains visible and retryable.
fn remove_locked_dir(dir: &Path, lock: Option<File>) -> bool {
    let Some(lock_file) = lock else {
        return false;
    };
    #[cfg(unix)]
    {
        let removed = named(dir, &lock_file) && fs::remove_dir_all(dir).is_ok();
        drop(lock_file);
        removed
    }
    #[cfg(windows)]
    {
        if !named(dir, &lock_file) {
            return false;
        }
        if !remove_dir_contents_except(dir, LOCK_FILE) {
            // Preserve `dir\lock` so the non-empty directory stays visible and
            // retryable on future evictions instead of becoming lock-less.
            return false;
        }
        let marked = mark_posix_delete_on_close(&lock_file);
        drop(lock_file);
        if !marked {
            // Never unlink `dir\lock` after releasing the exclusive lock:
            // another opener may already hold it.
            return false;
        }
        match fs::remove_dir(dir) {
            Ok(()) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
        }
    }
}

/// Takes `file`'s lock without waiting.
#[cfg(unix)]
fn try_lock(file: &File) -> bool {
    // SAFETY: the descriptor is open for the call's duration.
    unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

/// Takes `file`'s lock without waiting.
#[cfg(windows)]
fn try_lock(file: &File) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let mut overlapped = OVERLAPPED::default();
    // SAFETY: `file` owns a valid Windows handle for the call and `overlapped`
    // is zero-initialized (offset 0, no event). Locking byte [0, 1) succeeds
    // even on a zero-length lock file and provides per-handle exclusion.
    unsafe {
        LockFileEx(
            file.as_raw_handle(),
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            &mut overlapped,
        ) != 0
    }
}

/// The `lock` of the cache directory `dir` taken, when nobody holds it.
/// A directory whose lock is missing is nobody's.
enum Taken {
    Lock(File),
    NoLock,
    Held,
}

/// Splash `named`: a held lock gives its directory only while the
/// directory's path still names it. A removal of the namespace as a cache
/// nobody holds takes the lock away, so a process that held, or waited for,
/// the same lock may hold one that names nothing.
#[cfg(unix)]
pub(crate) fn named(dir: &Path, lock: &File) -> bool {
    let (Ok(held), Ok(current)) = (lock.metadata(), fs::symlink_metadata(dir.join(LOCK_FILE)))
    else {
        return false;
    };
    held.dev() == current.dev() && held.ino() == current.ino()
}

/// Splash `named` on Windows: compares volume serial number and 64-bit NTFS
/// file index via `GetFileInformationByHandle`, refusing reparse points.
#[cfg(windows)]
pub(crate) fn named(dir: &Path, lock: &File) -> bool {
    let Some(held) = win_file_identity(lock) else {
        return false;
    };
    let Some(current) = win_path_file_identity(&dir.join(LOCK_FILE)) else {
        return false;
    };
    held == current
}

#[cfg(unix)]
fn take_lock(dir: &Path) -> Taken {
    match OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(dir.join(LOCK_FILE))
    {
        Ok(file) if try_lock(&file) && named(dir, &file) => Taken::Lock(file),
        Ok(_) => Taken::Held,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Taken::NoLock,
        Err(_) => Taken::Held,
    }
}

#[cfg(windows)]
fn take_lock(dir: &Path) -> Taken {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ, FILE_GENERIC_WRITE,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    match OpenOptions::new()
        .read(true)
        .write(true)
        .access_mode(FILE_GENERIC_READ | FILE_GENERIC_WRITE | DELETE)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(dir.join(LOCK_FILE))
    {
        Ok(file) if is_regular_file_handle(&file) && try_lock(&file) && named(dir, &file) => {
            Taken::Lock(file)
        }
        Ok(_) => Taken::Held,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Taken::NoLock,
        Err(_) => Taken::Held,
    }
}

#[cfg(unix)]
fn open_or_create_lock(dir: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(dir.join(LOCK_FILE))
}

#[cfg(windows)]
fn open_or_create_lock(dir: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ, FILE_GENERIC_WRITE,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .access_mode(FILE_GENERIC_READ | FILE_GENERIC_WRITE | DELETE)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(dir.join(LOCK_FILE))?;
    if !is_regular_file_handle(&file) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cache lock is not a regular file",
        ));
    }
    Ok(file)
}

/// Acquires an exclusive, identity-checked lock on `dir`'s lock file, creating
/// `dir/lock` if missing inside an already-existing directory `dir`.
fn take_or_create_lock(dir: &Path) -> Option<File> {
    let file = open_or_create_lock(dir).ok()?;
    if try_lock(&file) && named(dir, &file) {
        Some(file)
    } else {
        None
    }
}

/// Removes every published temporary cache under `temp_root` whose lock
/// nobody holds (a crashed process's). A directory still being made has a
/// dot name and is never touched.
pub(crate) fn sweep_temp_leftovers(temp_root: &Path) -> usize {
    let Ok(entries) = fs::read_dir(temp_root) else {
        return 0;
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with(TEMP_PREFIX) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !is_plain_dir(&meta) || !owned_by_me(&path, &meta) {
            continue;
        }
        let Some(lock) = take_or_create_lock(&path) else {
            continue;
        };
        if remove_locked_dir(&path, Some(lock)) {
            removed += 1;
        }
    }
    removed
}

/// Makes a temporary cache: created under a dot name, its lock taken, then
/// published under the name a sweep matches.
#[cfg(unix)]
fn make_temp_dir(temp_root: &Path) -> Result<(PathBuf, File), String> {
    use std::os::unix::ffi::OsStrExt;
    let template = temp_root.join(format!("{TEMP_CREATING_PREFIX}XXXXXX"));
    let mut bytes = template.as_os_str().as_bytes().to_vec();
    bytes.push(0);
    // SAFETY: `bytes` is a writable NUL-terminated template mkdtemp fills in.
    let made = unsafe { libc::mkdtemp(bytes.as_mut_ptr().cast()) };
    if made.is_null() {
        return Err(format!(
            "make a temporary cache in {}: {}",
            temp_root.display(),
            std::io::Error::last_os_error()
        ));
    }
    bytes.pop();
    let creating = PathBuf::from(std::ffi::OsStr::from_bytes(&bytes));
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(creating.join(LOCK_FILE))
        .map_err(|error| format!("make the temporary cache's lock: {error}"))?;
    if !try_lock(&lock) {
        let _ = fs::remove_dir_all(&creating);
        return Err("lock the temporary cache".to_string());
    }
    let suffix = creating
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix(TEMP_CREATING_PREFIX))
        .ok_or_else(|| "temporary cache name".to_string())?
        .to_string();
    let published = temp_root.join(format!("{TEMP_PREFIX}{suffix}"));
    if let Err(error) = fs::rename(&creating, &published) {
        let _ = fs::remove_dir_all(&creating);
        return Err(format!("publish the temporary cache: {error}"));
    }
    Ok((published, lock))
}

/// Makes a temporary cache on Windows: creates the dot-prefixed staging dir
/// and its `lock` file, closes the handle before renaming to the published
/// name (Windows cannot rename a directory while any handle inside it is
/// open), then immediately locks and verifies identity, retrying if a
/// concurrent sweeper raced the empty published directory.
#[cfg(windows)]
fn make_temp_dir(temp_root: &Path) -> Result<(PathBuf, File), String> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    for attempt in 0..8usize {
        let suffix = uuid::Uuid::new_v4().simple().to_string();
        let creating = temp_root.join(format!("{TEMP_CREATING_PREFIX}{suffix}"));
        if let Err(error) = create_private_dir(&creating) {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                continue;
            }
            return Err(format!(
                "make a temporary cache in {}: {error}",
                temp_root.display()
            ));
        }
        let created_lock = OpenOptions::new()
            .create_new(true)
            .write(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .open(creating.join(LOCK_FILE));
        if let Err(error) = created_lock {
            let _ = fs::remove_dir_all(&creating);
            if is_win_transient_open_or_rename_error(&error) && attempt + 1 < 8 {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            return Err(format!("make the temporary cache's lock: {error}"));
        }
        // Close the lock handle before renaming `creating` -> `published`.
        drop(created_lock);

        let published = temp_root.join(format!("{TEMP_PREFIX}{suffix}"));
        if let Err(error) = fs::rename(&creating, &published) {
            let _ = fs::remove_dir_all(&creating);
            if is_win_transient_open_or_rename_error(&error) && attempt + 1 < 8 {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            return Err(format!("publish the temporary cache: {error}"));
        }
        if let Taken::Lock(lock) = take_lock(&published) {
            return Ok((published, lock));
        }
    }
    Err("lock the temporary cache".to_string())
}

/// A namespace directory of the cache root that nobody holds (Splash
/// `CacheDirectory::Idle`), with its lock taken while it is looked at.
struct Idle {
    path: PathBuf,
    bytes: u64,
    last_use: SystemTime,
}

fn namespace_name(name: &str) -> bool {
    name.len() == NAMESPACE_DIGITS
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Bytes and the newest modification time of the files in `dir`.
fn usage(dir: &Path) -> (u64, SystemTime) {
    let mut bytes = 0u64;
    let mut last_use = SystemTime::UNIX_EPOCH;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
                if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                    continue;
                }
            }
            if !meta.is_file() {
                continue;
            }
            if entry.file_name() != LOCK_FILE {
                bytes = bytes.saturating_add(meta.len());
            }
            if let Ok(modified) = meta.modified() {
                last_use = last_use.max(modified);
            }
        }
    }
    (bytes, last_use)
}

/// Splash `CacheDirectory::idle`: the root's namespaces whose lock is free.
fn idle_caches(root: &Path) -> Vec<Idle> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut idle = Vec::new();
    for entry in entries.flatten() {
        if !namespace_name(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !is_plain_dir(&meta) || !owned_by_me(&path, &meta) {
            continue;
        }
        if matches!(take_lock(&path), Taken::Held) {
            continue;
        }
        let (bytes, last_use) = usage(&path);
        idle.push(Idle {
            path,
            bytes,
            last_use,
        });
    }
    idle
}

/// Removes `cache` when its directory is still ours and we hold its exclusive,
/// identity-checked lock.
fn remove_idle(cache: &Idle) -> bool {
    let Ok(meta) = fs::symlink_metadata(&cache.path) else {
        return false;
    };
    if !is_plain_dir(&meta) || !owned_by_me(&cache.path, &meta) {
        return false;
    }
    let Some(lock) = take_or_create_lock(&cache.path) else {
        return false;
    };
    remove_locked_dir(&cache.path, Some(lock))
}

enum PersistentOpen {
    Open { dir: PathBuf, lock: File },
    Held(PathBuf),
    Failed(String),
}

struct StagingDir(Option<PathBuf>);

impl StagingDir {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

enum PublishNamespace {
    #[cfg(unix)]
    PublishedLocked(File),
    Ready,
    #[cfg(windows)]
    Retry(std::io::Error),
    Failed(String),
}

/// Ensures `dir` exists by publishing a dot-prefixed staging directory with
/// `lock` already present (and already locked on Unix) when `dir` is absent,
/// avoiding exposing a lock-less persistent directory on disk.
#[cfg(unix)]
fn publish_or_ensure_namespace(root: &Path, dir: &Path) -> PublishNamespace {
    match fs::symlink_metadata(dir) {
        Ok(_) => return PublishNamespace::Ready,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return PublishNamespace::Failed(format!("inspect {}: {error}", dir.display()));
        }
    }
    let staging_path = root.join(format!(
        "{NS_CREATING_PREFIX}{}",
        uuid::Uuid::new_v4().simple()
    ));
    if let Err(error) = fs::create_dir(&staging_path) {
        return PublishNamespace::Failed(format!("make {}: {error}", dir.display()));
    }
    let mut staging = StagingDir(Some(staging_path.clone()));
    let lock = match open_or_create_lock(&staging_path) {
        Ok(lock) => lock,
        Err(error) => return PublishNamespace::Failed(format!("open its lock: {error}")),
    };
    if !try_lock(&lock) {
        return PublishNamespace::Failed("lock the persistent cache".to_string());
    }
    match fs::rename(&staging_path, dir) {
        Ok(()) => {
            staging.disarm();
            PublishNamespace::PublishedLocked(lock)
        }
        Err(_) if fs::symlink_metadata(dir).is_ok() => PublishNamespace::Ready,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            PublishNamespace::Ready
        }
        Err(error) => PublishNamespace::Failed(format!("make {}: {error}", dir.display())),
    }
}

/// Ensures `dir` exists on Windows by staging `.mlx-node-ns-new-<uuid>` with
/// `lock` created inside it, closing the handle (Windows cannot rename a
/// directory while a handle inside it is open), and renaming into place.
#[cfg(windows)]
fn publish_or_ensure_namespace(root: &Path, dir: &Path) -> PublishNamespace {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    match fs::symlink_metadata(dir) {
        Ok(_) => return PublishNamespace::Ready,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) if is_win_transient_open_or_rename_error(&error) => {
            return PublishNamespace::Retry(error);
        }
        Err(error) => {
            return PublishNamespace::Failed(format!("inspect {}: {error}", dir.display()));
        }
    }

    let staging_path = root.join(format!(
        "{NS_CREATING_PREFIX}{}",
        uuid::Uuid::new_v4().simple()
    ));
    if let Err(error) = create_private_dir(&staging_path) {
        return PublishNamespace::Failed(format!("make {}: {error}", dir.display()));
    }
    let mut staging = StagingDir(Some(staging_path.clone()));
    let created_lock = OpenOptions::new()
        .create_new(true)
        .write(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .open(staging_path.join(LOCK_FILE));
    if let Err(error) = created_lock {
        if is_win_transient_open_or_rename_error(&error) {
            return PublishNamespace::Retry(error);
        }
        return PublishNamespace::Failed(format!("open its lock: {error}"));
    }
    drop(created_lock);

    match fs::rename(&staging_path, dir) {
        Ok(()) => {
            staging.disarm();
            PublishNamespace::Ready
        }
        Err(_) if fs::symlink_metadata(dir).is_ok() => PublishNamespace::Ready,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            PublishNamespace::Ready
        }
        Err(error) if is_win_transient_open_or_rename_error(&error) => {
            PublishNamespace::Retry(error)
        }
        Err(error) => PublishNamespace::Failed(format!("make {}: {error}", dir.display())),
    }
}

/// Splash `CacheDirectory::open`: the namespace's directory with its lock,
/// waiting up to [`cache_lock_wait`] for another process to let go.
fn open_persistent_dir(root: &Path, namespace: &str) -> PersistentOpen {
    open_persistent_dir_with_wait(root, namespace, cache_lock_wait())
}

fn open_persistent_dir_with_wait(root: &Path, namespace: &str, wait: Duration) -> PersistentOpen {
    #[cfg(windows)]
    let make_root = create_private_dir_all(root);
    #[cfg(not(windows))]
    let make_root = fs::create_dir_all(root);
    if let Err(error) = make_root {
        return PersistentOpen::Failed(format!("make {}: {error}", root.display()));
    }
    let dir = root.join(namespace);
    let deadline = Instant::now() + wait;
    #[cfg(windows)]
    let mut delete_pending_retries = 0u32;
    #[cfg(windows)]
    const MAX_DELETE_PENDING_RETRIES: u32 = 50;
    let lock = loop {
        // Another process that removes the namespace as a cache nobody holds
        // can take its directory away before this one opens its lock: the
        // next turn publishes it again, empty, with its lock already present.
        match publish_or_ensure_namespace(root, &dir) {
            #[cfg(unix)]
            PublishNamespace::PublishedLocked(lock) => {
                if named(&dir, &lock) {
                    break lock;
                }
                if Instant::now() >= deadline {
                    return PersistentOpen::Held(dir);
                }
                continue;
            }
            PublishNamespace::Ready => {}
            #[cfg(windows)]
            PublishNamespace::Retry(error) => {
                if delete_pending_retries < MAX_DELETE_PENDING_RETRIES && Instant::now() < deadline
                {
                    delete_pending_retries += 1;
                    std::thread::sleep(
                        Duration::from_millis(5)
                            .min(deadline.saturating_duration_since(Instant::now())),
                    );
                    continue;
                }
                return PersistentOpen::Failed(format!("make {}: {error}", dir.display()));
            }
            PublishNamespace::Failed(message) => return PersistentOpen::Failed(message),
        }
        match fs::symlink_metadata(&dir) {
            Ok(meta) if is_plain_dir(&meta) => {
                #[cfg(unix)]
                if !owned_by_me(&dir, &meta) {
                    return PersistentOpen::Failed(format!(
                        "{} belongs to another user or is not a directory",
                        dir.display()
                    ));
                }
                #[cfg(windows)]
                match check_dir_owner(&dir, &meta) {
                    OwnerCheck::Mine => {}
                    OwnerCheck::NotFound => {
                        if Instant::now() >= deadline {
                            return PersistentOpen::Held(dir);
                        }
                        continue;
                    }
                    OwnerCheck::AccessDenied => {
                        if delete_pending_retries < MAX_DELETE_PENDING_RETRIES
                            && Instant::now() < deadline
                        {
                            delete_pending_retries += 1;
                            std::thread::sleep(
                                Duration::from_millis(5)
                                    .min(deadline.saturating_duration_since(Instant::now())),
                            );
                            continue;
                        }
                        return PersistentOpen::Failed(format!(
                            "{} belongs to another user or is not a directory",
                            dir.display()
                        ));
                    }
                    OwnerCheck::Other => {
                        return PersistentOpen::Failed(format!(
                            "{} belongs to another user or is not a directory (on Windows, if an \
                             earlier elevated Administrator run created this folder, delete it to \
                             restore persistent caching)",
                            dir.display()
                        ));
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if Instant::now() >= deadline {
                    return PersistentOpen::Held(dir);
                }
                continue;
            }
            #[cfg(windows)]
            Err(error)
                if is_win_transient_open_or_rename_error(&error)
                    && delete_pending_retries < MAX_DELETE_PENDING_RETRIES
                    && Instant::now() < deadline =>
            {
                delete_pending_retries += 1;
                std::thread::sleep(
                    Duration::from_millis(5)
                        .min(deadline.saturating_duration_since(Instant::now())),
                );
                continue;
            }
            _ => {
                return PersistentOpen::Failed(format!(
                    "{} belongs to another user or is not a directory",
                    dir.display()
                ));
            }
        }
        let lock = match open_or_create_lock(&dir) {
            Ok(lock) => lock,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if Instant::now() >= deadline {
                    return PersistentOpen::Held(dir);
                }
                continue;
            }
            #[cfg(windows)]
            Err(error)
                if is_win_transient_open_or_rename_error(&error)
                    && delete_pending_retries < MAX_DELETE_PENDING_RETRIES
                    && Instant::now() < deadline =>
            {
                // Transient `STATUS_DELETE_PENDING` or AV sharing violation while
                // a concurrent `remove_idle` or scanner touches `dir\lock`.
                delete_pending_retries += 1;
                std::thread::sleep(
                    Duration::from_millis(5)
                        .min(deadline.saturating_duration_since(Instant::now())),
                );
                continue;
            }
            Err(error) => return PersistentOpen::Failed(format!("open its lock: {error}")),
        };
        while !try_lock(&lock) {
            if Instant::now() >= deadline {
                return PersistentOpen::Held(dir);
            }
            std::thread::sleep(
                Duration::from_millis(200).min(deadline.saturating_duration_since(Instant::now())),
            );
        }
        // A removal may have taken the lock away while this process waited
        // for it: the namespace is whoever holds the lock its path names now.
        if named(&dir, &lock) {
            break lock;
        }
        if Instant::now() >= deadline {
            return PersistentOpen::Held(dir);
        }
    };
    // The lock's time says when the namespace was last opened.
    let _ = lock.set_modified(SystemTime::now());
    PersistentOpen::Open { dir, lock }
}

/// Splash `openDiskTier`: the tier of a load whose state is `state_bytes`,
/// or `None` (logged) when it stays off. `identity` runs only when the
/// options read one ([`DiskTierOptions::reads_identity`]).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn open_disk_tier(
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    state_bytes: u64,
) -> Option<Arc<DiskTier>> {
    open_disk_tier_with_queue_depth(options, identity, state_bytes, None)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn open_disk_tier(
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    state_bytes: u64,
) -> Option<Arc<DiskTier>> {
    open_disk_tier_with_queue_depth(options, identity, state_bytes, None)
}

/// Like [`open_disk_tier`], allowing small-page families (e.g. Inkling2) to
/// opt into a deeper cold-writer queue without altering `DEFAULT_QUEUE_DEPTH`
/// for large-page models.
pub(crate) fn open_disk_tier_with_queue_depth(
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    state_bytes: u64,
    queue_depth: Option<usize>,
) -> Option<Arc<DiskTier>> {
    // The cache root's caches nobody holds, looked at once: room an
    // automatic persistent tier may take; after the open, which holds this
    // start's own, the stale ones go whatever the tier, and the rest share a
    // persistent tier's limit.
    let caches = options
        .cache_root()
        .map_or_else(Vec::new, |root| idle_caches(&root));
    let tier = (options.cache_disk != CacheDisk::Off)
        .then(|| open_tier(options, identity, state_bytes, &caches, queue_depth))
        .flatten();
    let mut others = remove_stale(caches);
    if let Some(tier) = tier.as_ref().filter(|tier| tier.persistent) {
        others.retain(|cache| cache.path != tier.manager.root());
        others.sort_by_key(|cache| cache.last_use);
        *tier
            .others
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = others.into();
        tier.measure();
    }
    tier
}

/// Splash `CacheDirectory::removeStale`: each cache unused for
/// [`STALE_CACHE`] goes while nobody holds it; the others are kept.
fn remove_stale(caches: Vec<Idle>) -> Vec<Idle> {
    let now = SystemTime::now();
    caches
        .into_iter()
        .filter(|cache| {
            let stale = now
                .duration_since(cache.last_use)
                .is_ok_and(|age| age > STALE_CACHE);
            if stale && remove_idle(cache) {
                tracing::info!(
                    "SSD cache: removed {}, unused for 14 days",
                    cache.path.display()
                );
            }
            !stale
        })
        .collect()
}

fn open_tier(
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    state_bytes: u64,
    caches: &[Idle],
    queue_depth: Option<usize>,
) -> Option<Arc<DiskTier>> {
    let persistent = options.reads_identity().then(identity).flatten();
    let temp_root = options.temp_root();
    sweep_temp_leftovers(&temp_root);
    let automatic = options.cache_disk == CacheDisk::Auto;
    let minimum = state_bytes.saturating_mul(2).saturating_add(GIB);
    let temp_volume = volume_of(&temp_root);
    let temporary_refusal = automatic
        .then(|| automatic_disk_refusal(temp_volume.as_ref(), 0, minimum))
        .flatten();

    let mut root_refusal = None;
    if options.persistent {
        match (options.cache_root(), persistent) {
            (Some(root), Some(identity)) => {
                let held: u64 = caches.iter().map(|cache| cache.bytes).sum();
                let root_volume = volume_of(&root);
                root_refusal = automatic
                    .then(|| automatic_disk_refusal(root_volume.as_ref(), held, minimum))
                    .flatten();
                if root_refusal.is_none() {
                    match open_persistent(
                        options,
                        &root,
                        identity,
                        held,
                        root_volume.as_ref(),
                        queue_depth,
                    ) {
                        Ok(tier) => return Some(tier),
                        Err(line) => tracing::warn!("{line}"),
                    }
                }
            }
            (None, _) => tracing::warn!(
                "Persistent cache disabled (no home directory for its root); this process \
                 keeps a temporary cache."
            ),
            (Some(_), None) => tracing::warn!(
                "Persistent cache disabled (the model's identity could not be read); this \
                 process keeps a temporary cache."
            ),
        }
    }
    if let Some(temporary) = temporary_refusal {
        let reason = match (&root_refusal, options.persistent) {
            (Some(root), _) => format!("for its root, {root}; for temporary files, {temporary}"),
            (None, true) => format!("for temporary files, {temporary}"),
            (None, false) => temporary,
        };
        tracing::warn!(
            "SSD cache off: {reason}; the state staging the plan set aside stays unused."
        );
        return None;
    }
    if let Some(root) = root_refusal {
        tracing::warn!("Persistent cache off: {root}; the SSD cache keeps temporary files.");
    }
    match open_temporary(options, &temp_root, temp_volume.as_ref(), queue_depth) {
        Ok(tier) => Some(tier),
        Err(error) => {
            tracing::warn!(
                "SSD cache off: {error}; the state staging the plan set aside stays unused."
            );
            None
        }
    }
}

fn open_temporary(
    options: &DiskTierOptions,
    temp_root: &Path,
    volume: Option<&Volume>,
    queue_depth: Option<usize>,
) -> Result<Arc<DiskTier>, String> {
    let limit = tier_limit(options.cache_disk, volume, 0);
    let (dir, lock) = make_temp_dir(temp_root)?;
    let (depth, reserve) = writer_shape(
        queue_depth,
        volume.map_or(0, |volume| disk_floor_bytes(volume.size)),
    );
    let manager = match ColdCacheManager::open_at(dir.clone(), limit, reserve, depth) {
        Ok(manager) => manager,
        Err(error) => {
            remove_locked_dir(&dir, Some(lock));
            return Err(error);
        }
    };
    let fingerprint = temporary_fingerprint();
    tracing::info!(
        "SSD cache: temporary files in {}, limit {}",
        dir.display(),
        gibibytes(limit)
    );
    Ok(Arc::new(DiskTier {
        manager: Arc::new(manager),
        persistent: false,
        namespace: String::new(),
        limit,
        held: 0,
        state_fingerprint: fingerprint,
        kv_fingerprint: fingerprint,
        hold: Mutex::new(Some(TierHold::Temp { dir, _lock: lock })),
        others: Mutex::new(VecDeque::new()),
        source: Mutex::new(None),
    }))
}

fn open_persistent(
    options: &DiskTierOptions,
    root: &Path,
    identity: PersistentIdentity,
    held: u64,
    volume: Option<&Volume>,
    queue_depth: Option<usize>,
) -> Result<Arc<DiskTier>, String> {
    let (dir, lock) = match open_persistent_dir(root, &identity.namespace) {
        PersistentOpen::Open { dir, lock } => (dir, lock),
        PersistentOpen::Held(dir) => {
            return Err(format!(
                "Persistent cache {} is in use by another process; this one keeps a temporary \
                 cache.",
                dir.display()
            ));
        }
        PersistentOpen::Failed(error) => {
            return Err(format!(
                "Persistent cache disabled ({error}); this process keeps a temporary cache."
            ));
        }
    };
    let limit = tier_limit(options.cache_disk, volume, held);
    let (depth, reserve) = writer_shape(
        queue_depth,
        volume.map_or(0, |volume| disk_floor_bytes(volume.size)),
    );
    let manager =
        ColdCacheManager::open_at(dir.clone(), limit, reserve, depth).map_err(|error| {
            format!("Persistent cache disabled ({error}); this process keeps a temporary cache.")
        })?;
    tracing::info!(
        "SSD cache: persistent files in {}, limit {}",
        dir.display(),
        gibibytes(limit)
    );
    Ok(Arc::new(DiskTier {
        manager: Arc::new(manager),
        persistent: true,
        namespace: identity.namespace,
        limit,
        held,
        state_fingerprint: identity.state,
        kv_fingerprint: identity.kv,
        hold: Mutex::new(Some(TierHold::Persistent { _lock: lock })),
        others: Mutex::new(VecDeque::new()),
        source: Mutex::new(None),
    }))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod binary_codec;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod binary_codec;
pub(crate) mod plan;
pub mod prefix_disk;
pub(crate) mod sliding_cold;
pub(crate) mod source_hold;
pub mod state_disk;
pub mod store;

#[cfg(all(test, unix))]
mod tests;

#[cfg(test)]
mod mode_tests {
    use super::*;

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("mlx-disk-tier-mode-{tag}-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            VOLUMES.with(|volumes| volumes.borrow_mut().clear());
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn tier_handle_mode_tracks_default_open_close_and_drop() {
        assert_eq!(TierHandle::default().mode(), "off");
        assert_eq!(TierHandle::of(None).mode(), "off");

        let root = TempRoot::new("lifecycle");
        let tmp = root.join("tmp");
        let cache = root.join("cache");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache).unwrap();
        VOLUMES.with(|volumes| {
            volumes.borrow_mut().push((
                root.0.clone(),
                Some(Volume {
                    available: 200 * GIB,
                    size: 512 * GIB,
                    local: true,
                    mount: "/Volumes/Test".to_string(),
                }),
            ));
        });

        // Open temp -> "temp", then close -> "off".
        let temp_opts = DiskTierOptions {
            temp_root: Some(tmp.clone()),
            ..DiskTierOptions::default()
        };
        let temp_tier =
            open_disk_tier(&temp_opts, || None, 1024).expect("open temporary disk tier");
        let temp_handle = TierHandle::of(Some(&temp_tier));
        assert_eq!(temp_handle.mode(), "temp");
        assert!(temp_tier.close(Instant::now() + Duration::from_secs(2)));
        assert_eq!(temp_handle.mode(), "off");
        drop(temp_tier);
        assert_eq!(temp_handle.mode(), "off");

        // Open persistent -> "persistent", then close -> "off".
        let ns = "0123456789abcdef0123456789abcdef";
        let fp = ColdCacheFingerprint::from_components([ns.as_bytes()]);
        let persist_opts = DiskTierOptions {
            cache_disk: CacheDisk::Auto,
            persistent: true,
            cache_dir: Some(cache.clone()),
            temp_root: Some(tmp.clone()),
        };
        let persist_tier = open_disk_tier(
            &persist_opts,
            || {
                Some(PersistentIdentity {
                    namespace: ns.to_string(),
                    state: fp,
                    kv: fp,
                })
            },
            1024,
        )
        .expect("open persistent disk tier");
        let persist_handle = TierHandle::of(Some(&persist_tier));
        assert_eq!(persist_handle.mode(), "persistent");
        assert!(persist_tier.close(Instant::now() + Duration::from_secs(2)));
        assert_eq!(persist_handle.mode(), "off");
        drop(persist_tier);

        // Open temp then drop without explicit close -> weak upgrade fails -> "off".
        let drop_tier =
            open_disk_tier(&temp_opts, || None, 1024).expect("open temporary disk tier for drop");
        let drop_handle = TierHandle::of(Some(&drop_tier));
        assert_eq!(drop_handle.mode(), "temp");
        drop(drop_tier);
        assert_eq!(drop_handle.mode(), "off");
    }

    #[test]
    fn writer_shape_honors_default_and_override_queue_depth() {
        let prev = TEST_WRITER.with(|cell| cell.replace(None));
        let default_shape = writer_shape(None, 4096);
        let custom_shape = writer_shape(Some(32), 4096);
        TEST_WRITER.with(|cell| cell.set(prev));
        assert_eq!(DEFAULT_QUEUE_DEPTH, 8);
        assert_eq!(default_shape, (8, 4096));
        assert_eq!(custom_shape, (32, 4096));
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use std::sync::mpsc;

    use mlx_paged_attn::{
        ColdCacheKey, ColdGroup, ColdStateLabel, ColdStateLayout, ColdStateObject, EnqueueRefused,
        Landed, MakeRoom,
    };

    use super::*;

    const NS: &str = "0123456789abcdef0123456789abcdef";
    const NS_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const NS_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    struct WinRoot(PathBuf);

    impl WinRoot {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("mlx-disk-tier-win-{tag}-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for WinRoot {
        fn drop(&mut self) {
            VOLUMES.with(|volumes| volumes.borrow_mut().clear());
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn test_volume(size_gib: u64, available_gib: u64) -> Volume {
        Volume {
            available: available_gib * GIB,
            size: size_gib * GIB,
            local: true,
            mount: r"C:\".to_string(),
        }
    }

    fn set_volume(root: &Path, volume: Option<Volume>) {
        VOLUMES.with(|volumes| volumes.borrow_mut().push((root.to_path_buf(), volume)));
    }

    fn identity(namespace: &str) -> Option<PersistentIdentity> {
        let fp = ColdCacheFingerprint::from_components([namespace.as_bytes()]);
        Some(PersistentIdentity {
            namespace: namespace.to_string(),
            state: fp,
            kv: fp,
        })
    }

    fn plant_namespace(cache: &Path, name: &str, bytes: u64, age: Duration) -> PathBuf {
        let dir = cache.join(name);
        fs::create_dir_all(&dir).unwrap();
        let when = SystemTime::now() - age;
        for file in [LOCK_FILE, "object.safetensors"] {
            let handle = File::create(dir.join(file)).unwrap();
            if file != LOCK_FILE {
                handle.set_len(bytes).unwrap();
            }
            handle.set_modified(when).unwrap();
        }
        dir
    }

    fn tiny_state(
        fingerprint: ColdCacheFingerprint,
        payload_bytes: usize,
        salt: u32,
    ) -> ColdStateObject {
        let tokens: Vec<u32> = (salt..salt + 16).collect();
        let key = ColdCacheKey::chain(
            ColdGroup::DFlash2State,
            fingerprint,
            None,
            &tokens,
            &[],
            0,
            0,
        );
        ColdStateObject {
            key,
            fingerprint,
            layout: ColdStateLayout {
                boundary_tokens: 16,
                spans: vec![payload_bytes as u64 - 64, 64],
                geometry: "gdn 1 3 14 2 4 3\n".to_string(),
            },
            label: ColdStateLabel {
                tokens,
                extra_keys: Vec::new(),
                salt: 0,
                last_used: 1,
                checkpoint: false,
            },
            payload: vec![7u8; payload_bytes],
        }
    }

    fn release(tier: Arc<DiskTier>) {
        let dir = tier.persistent.then(|| tier.dir());
        drop(tier);
        let Some(dir) = dir else { return };
        let deadline = Instant::now() + Duration::from_secs(10);
        while matches!(take_lock(&dir), Taken::Held) {
            assert!(
                Instant::now() < deadline,
                "closed persistent tier's writer must release its lock"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn windows_measure_volume_returns_local_fixed_volume() {
        let temp = std::env::temp_dir();
        let vol = volume_of(&temp).expect("temp_dir must sit on a measurable Windows volume");
        assert!(vol.size > 0);
        assert!(vol.available <= vol.size);
        assert!(vol.local, "local temp volume must be reported local");
        assert!(!vol.mount.is_empty());

        // Non-local volume is rejected by `automatic_disk_refusal`.
        let remote = Volume {
            local: false,
            mount: r"\\server\share\".to_string(),
            ..vol
        };
        assert_eq!(
            automatic_disk_refusal(Some(&remote), 0, GIB).as_deref(),
            Some(r"\\server\share\ is not a local volume")
        );
    }

    #[test]
    fn windows_temp_tier_open_write_close_and_sweep() {
        let root = WinRoot::new("temp");
        let tmp = root.join("tmp");
        fs::create_dir_all(&tmp).unwrap();
        set_volume(&root.0, Some(test_volume(1024, 200)));

        let options = DiskTierOptions {
            temp_root: Some(tmp.clone()),
            ..DiskTierOptions::default()
        };
        let tier = open_disk_tier(&options, || None, 160).expect("temporary tier");
        assert!(!tier.persistent);
        assert!(tier.is_open());
        assert_eq!(tier.open_namespace(), None);
        let dir = tier.dir();
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(TEMP_PREFIX), "{name}");
        assert!(matches!(take_lock(&dir), Taken::Held));
        let names: Vec<String> = fs::read_dir(&tmp)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec![name], "no dot-prefixed staging dir may remain");

        let (tx, rx) = mpsc::channel();
        let object = tiny_state(tier.state_fingerprint, 160, 0);
        let key = object.key;
        tier.manager
            .enqueue_state(object, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Landed::State { ok: true, .. }
        ));
        assert!(tier.manager.contains_in(&key, ColdGroup::DFlash2State));

        assert!(tier.while_held(|| 42) == Some(42));
        let held = Arc::clone(&tier);
        assert!(held.close(Instant::now() + Duration::from_secs(5)));
        assert!(!tier.is_open());
        assert_eq!(tier.while_held(|| 42), None);
        assert!(
            !dir.exists(),
            "closing a temporary tier on Windows must remove its directory"
        );
        let refused = tier.manager.enqueue_state(
            tiny_state(tier.state_fingerprint, 160, 1),
            MakeRoom::Evict,
            tx,
        );
        assert!(matches!(refused, Err(EnqueueRefused::Gone(_))));
        drop(held);
        drop(tier);

        // Sweep removes crashed dirs while sparing live locked and dot-creating dirs.
        let plant = |dir_name: &str| {
            let d = tmp.join(dir_name);
            fs::create_dir_all(&d).unwrap();
            File::create(d.join(LOCK_FILE)).unwrap();
            fs::write(d.join("payload.bin"), b"stale").unwrap();
            d
        };
        let crashed = plant("mlx-node-cache-crashed");
        let live = plant("mlx-node-cache-live");
        let Taken::Lock(live_lock) = take_lock(&live) else {
            panic!("must acquire lock on live dir");
        };
        let creating = plant(".mlx-node-cache-new-staging");

        assert_eq!(sweep_temp_leftovers(&tmp), 1);
        assert!(!crashed.exists(), "unlocked temp leftover must be swept");
        assert!(live.exists(), "locked temp dir must be spared");
        assert!(creating.exists(), "dot-prefixed staging dir must be spared");
        drop(live_lock);
    }

    #[test]
    fn windows_persistent_namespace_locking_stale_and_quota_eviction() {
        let root = WinRoot::new("persistent");
        let tmp = root.join("tmp");
        let cache = root.join("cache");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache).unwrap();
        set_volume(&root.0, Some(test_volume(4096, 2048)));

        let options = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(1 << 20),
            persistent: true,
            cache_dir: Some(cache.clone()),
            temp_root: Some(tmp.clone()),
        };

        // First open takes the persistent namespace; second falls back to temp.
        let first = open_disk_tier(&options, || identity(NS), 160).expect("persistent tier");
        assert!(first.persistent);
        assert_eq!(first.open_namespace().as_deref(), Some(NS));
        assert_eq!(first.dir(), cache.join(NS));
        let second = open_disk_tier(&options, || identity(NS), 160).expect("fallback tier");
        assert!(
            !second.persistent,
            "held namespace must fall back to temporary tier"
        );
        assert_ne!(second.dir(), first.dir());
        drop(second);
        release(first);

        // Stale (>14d) namespace is swept on open; fresh sibling stays.
        let day = Duration::from_secs(24 * 60 * 60);
        let stale = plant_namespace(&cache, NS_A, 200 << 10, 15 * day);
        let fresh = plant_namespace(&cache, NS_B, 100 << 10, day);
        let tier = open_disk_tier(&options, || identity(NS), 160).expect("persistent tier");
        assert!(tier.persistent);
        assert!(!stale.exists(), "14-day stale namespace must be removed");
        assert!(fresh.exists());
        release(tier);

        // Growing tier evicts oldest unlocked idle sibling while sparing locked sibling.
        let older = plant_namespace(&cache, NS_A, 600 << 10, 2 * day);
        let tier = open_disk_tier(&options, || identity(NS), 160).expect("persistent tier");
        assert!(older.exists() && fresh.exists());

        let (tx, rx) = mpsc::channel();
        tier.manager
            .enqueue_state(
                tiny_state(tier.state_fingerprint, 600 << 10, 0),
                MakeRoom::Evict,
                tx.clone(),
            )
            .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Landed::State { ok: true, .. }
        ));
        tier.measure();
        assert!(
            !older.exists(),
            "oldest unlocked idle sibling must be evicted"
        );
        assert!(fresh.exists());

        let Taken::Lock(held_sibling) = take_lock(&fresh) else {
            panic!("lock fresh sibling");
        };
        tier.manager
            .enqueue_state(
                tiny_state(tier.state_fingerprint, 340 << 10, 100),
                MakeRoom::Evict,
                tx,
            )
            .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Landed::State { ok: true, .. }
        ));
        tier.measure();
        assert!(fresh.exists(), "locked sibling must be spared by measure");
        drop(held_sibling);
        release(tier);
    }

    #[test]
    fn windows_named_detects_missing_and_replaced_lock() {
        let root = WinRoot::new("named");
        let dir = root.join(NS);
        fs::create_dir_all(&dir).unwrap();
        let held = open_or_create_lock(&dir).unwrap();
        assert!(named(&dir, &held));

        // Unlink `lock` via POSIX disposition while `held` remains open.
        let deleter = open_or_create_lock(&dir).unwrap();
        assert!(mark_posix_delete_on_close(&deleter));
        drop(deleter);
        assert!(!named(&dir, &held), "unlinked lock must no longer match");

        // Creating a fresh `lock` allocates a distinct NTFS file index.
        let replacement = open_or_create_lock(&dir).unwrap();
        assert!(
            !named(&dir, &held),
            "replaced lock at same path must not match stale handle"
        );
        assert!(named(&dir, &replacement));
        drop(replacement);
        drop(held);
    }

    #[test]
    fn windows_owned_by_me_accepts_current_user_dir_and_rejects_other_or_missing() {
        let root = WinRoot::new("owned");
        let meta = fs::symlink_metadata(&root.0).unwrap();
        assert!(
            owned_by_me(&root.0, &meta),
            "current user's temp directory must pass owned_by_me"
        );

        let file_path = root.join("regular.txt");
        fs::write(&file_path, b"payload").unwrap();
        let file_meta = fs::symlink_metadata(&file_path).unwrap();
        assert!(
            !owned_by_me(&file_path, &file_meta),
            "regular file must fail owned_by_me"
        );

        // Missing path must fail closed even when passed valid directory metadata.
        assert!(
            !owned_by_me(&root.join("does-not-exist"), &meta),
            "missing path must fail closed"
        );

        // `C:\Windows` is owned by `NT SERVICE\TrustedInstaller` on standard
        // Windows installs, never by a normal/admin user account.
        let win_dir = Path::new(r"C:\Windows");
        if let Ok(win_meta) = fs::symlink_metadata(win_dir) {
            assert!(
                !owned_by_me(win_dir, &win_meta),
                "C:\\Windows must not be reported as owned by the current user"
            );
        }
    }

    #[test]
    fn windows_disk_tier_dirs_have_private_protected_dacl_and_preserve_parent() {
        use mlx_paged_attn::win_security::{current_user_sid_string, inspect_object_security};
        use std::collections::BTreeSet;

        let root = WinRoot::new("private-dacl");
        let tmp = root.join("tmp");
        let cache = root.join("cache");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache).unwrap();
        let tmp_before = inspect_object_security(&tmp).expect("inspect tmp parent before");
        let cache_before = inspect_object_security(&cache).expect("inspect cache parent before");
        set_volume(&root.0, Some(test_volume(4096, 2048)));

        let user_sid = current_user_sid_string().expect("current user SID");
        let mut expected_sids = BTreeSet::new();
        expected_sids.insert("S-1-5-18".to_string());
        expected_sids.insert("S-1-5-32-544".to_string());
        expected_sids.insert(user_sid.clone());

        // 1. Temporary tier directory has protected private DACL + Owner == TokenUser,
        //    and leaves existing `temp_root`'s ACL untouched.
        let temp_opts = DiskTierOptions {
            temp_root: Some(tmp.clone()),
            ..DiskTierOptions::default()
        };
        let temp_tier = open_disk_tier(&temp_opts, || None, 160).expect("temp tier");
        let temp_summary = inspect_object_security(&temp_tier.dir()).expect("inspect temp dir");
        assert_eq!(temp_summary.owner_sid, user_sid);
        assert!(
            temp_summary.dacl_protected,
            "temp tier dir must have SE_DACL_PROTECTED"
        );
        let temp_aces: BTreeSet<String> = temp_summary.ace_sids.into_iter().collect();
        assert_eq!(temp_aces, expected_sids);
        assert_eq!(
            inspect_object_security(&tmp).expect("inspect tmp parent after"),
            tmp_before,
            "temp_root's existing ACL must not be modified"
        );
        assert!(temp_tier.close(Instant::now() + Duration::from_secs(5)));
        drop(temp_tier);

        // 2. Persistent namespace directory has protected private DACL + Owner == TokenUser,
        //    and leaves existing `--cache-dir` parent's ACL untouched.
        let persist_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(1 << 20),
            persistent: true,
            cache_dir: Some(cache.clone()),
            temp_root: Some(tmp),
        };
        let persist_tier =
            open_disk_tier(&persist_opts, || identity(NS), 160).expect("persistent tier");
        assert!(persist_tier.persistent);
        let ns_dir = persist_tier.dir();
        let ns_summary = inspect_object_security(&ns_dir).expect("inspect namespace dir");
        assert_eq!(ns_summary.owner_sid, user_sid);
        assert!(
            ns_summary.dacl_protected,
            "persistent namespace dir must have SE_DACL_PROTECTED"
        );
        let ns_aces: BTreeSet<String> = ns_summary.ace_sids.into_iter().collect();
        assert_eq!(ns_aces, expected_sids);
        assert_eq!(
            inspect_object_security(&cache).expect("inspect cache parent after"),
            cache_before,
            "existing --cache-dir parent's ACL must not be modified"
        );
        release(persist_tier);
    }

    #[test]
    fn windows_remove_idle_acquires_lock_and_protects_paused_or_active_opener() {
        let root = WinRoot::new("evict-race");
        let cache = root.join("cache");
        fs::create_dir_all(&cache).unwrap();

        // Unlocked removal must always fail closed.
        let guard_dir = cache.join(NS);
        fs::create_dir(&guard_dir).unwrap();
        assert!(
            !remove_locked_dir(&guard_dir, None),
            "remove_locked_dir without a held lock must fail closed"
        );
        assert!(guard_dir.is_dir());

        // Case A: opener pauses after `create_dir(&dir)` with no `lock` yet;
        // `idle_caches` snapshots the lock-less directory, then opener resumes,
        // acquires its lock, and writes a payload before `remove_idle` runs.
        // `remove_idle` must acquire an exclusive lock first and refuse to touch
        // the now-active namespace until the opener releases it.
        let snapshot = idle_caches(&cache);
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].path, guard_dir);

        let opener_lock = open_or_create_lock(&guard_dir).unwrap();
        assert!(try_lock(&opener_lock));
        assert!(named(&guard_dir, &opener_lock));
        let payload = guard_dir.join("object.safetensors");
        fs::write(&payload, b"active-payload").unwrap();

        assert!(
            !remove_idle(&snapshot[0]),
            "remove_idle must not evict a namespace whose opener acquired the lock"
        );
        assert!(named(&guard_dir, &opener_lock));
        assert_eq!(fs::read(&payload).unwrap(), b"active-payload");

        drop(opener_lock);
        assert!(
            remove_idle(&snapshot[0]),
            "remove_idle must evict once the opener releases its lock"
        );
        assert!(!guard_dir.exists());

        // Case B: opener pauses after `create_dir(&dir)` with no `lock` yet, and
        // `remove_idle` beats it to the directory. `remove_idle` acquires its own
        // exclusive lock via `take_or_create_lock` and removes the empty directory;
        // the paused opener fails `open_or_create_lock` with NotFound and then
        // `open_persistent_dir_with_wait` cleanly republishes a locked namespace
        // with no leftover `.mlx-node-ns-new-*` staging directory.
        fs::create_dir(&guard_dir).unwrap();
        let idle = Idle {
            path: guard_dir.clone(),
            bytes: 0,
            last_use: SystemTime::UNIX_EPOCH,
        };
        assert!(remove_idle(&idle));
        assert!(!guard_dir.exists());
        assert_eq!(
            open_or_create_lock(&guard_dir).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );

        let PersistentOpen::Open { dir, lock } =
            open_persistent_dir_with_wait(&cache, NS, Duration::from_secs(2))
        else {
            panic!("open_persistent_dir_with_wait must publish a fresh namespace");
        };
        assert_eq!(dir, guard_dir);
        assert!(dir.join(LOCK_FILE).is_file());
        assert!(named(&dir, &lock));
        let entries: Vec<String> = fs::read_dir(&cache)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec![NS.to_string()],
            "no staging directory may remain after publish"
        );
        assert!(
            !remove_idle(&idle),
            "published namespace must be protected while its lock is held"
        );
        drop(lock);
        assert!(remove_idle(&idle));
        assert!(!dir.exists());

        // Case C: an abandoned lock-less namespace with payload stays eligible
        // for `idle_caches` and is safely evicted under lock by `remove_idle`.
        let lockless = cache.join(NS_A);
        fs::create_dir(&lockless).unwrap();
        fs::write(lockless.join("object.safetensors"), b"stale").unwrap();
        let listed = idle_caches(&cache);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].path, lockless);
        assert!(remove_idle(&listed[0]));
        assert!(!lockless.exists());
    }

    #[test]
    fn windows_concurrent_open_persistent_dir_vs_remove_idle_preserves_active_payload() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let root = WinRoot::new("concurrent-evict");
        let cache = root.join("cache");
        fs::create_dir_all(&cache).unwrap();
        let ns_dir = cache.join(NS);

        let stop = Arc::new(AtomicBool::new(false));
        let evict_attempts = Arc::new(AtomicUsize::new(0));
        let evict_successes = Arc::new(AtomicUsize::new(0));

        let evictor = {
            let cache = cache.clone();
            let ns_dir = ns_dir.clone();
            let stop = Arc::clone(&stop);
            let evict_attempts = Arc::clone(&evict_attempts);
            let evict_successes = Arc::clone(&evict_successes);
            std::thread::spawn(move || {
                let target = Idle {
                    path: ns_dir,
                    bytes: 0,
                    last_use: SystemTime::UNIX_EPOCH,
                };
                while !stop.load(Ordering::Relaxed) {
                    let _ = idle_caches(&cache);
                    evict_attempts.fetch_add(1, Ordering::Relaxed);
                    if remove_idle(&target) {
                        evict_successes.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::yield_now();
                }
            })
        };

        for iter in 0..40usize {
            let (dir, lock) =
                match open_persistent_dir_with_wait(&cache, NS, Duration::from_secs(5)) {
                    PersistentOpen::Open { dir, lock } => (dir, lock),
                    PersistentOpen::Held(dir) => {
                        panic!(
                            "iter {iter}: unexpected Held waiting for evictor on {}",
                            dir.display()
                        )
                    }
                    PersistentOpen::Failed(error) => {
                        panic!("iter {iter}: open_persistent_dir_with_wait failed: {error}")
                    }
                };
            assert!(named(&dir, &lock), "iter {iter}: lock must name directory");

            let payload_path = dir.join("object.safetensors");
            let payload = format!("active-iteration-{iter}");
            fs::write(&payload_path, &payload).unwrap();

            // Give the evictor thread time to hammer `remove_idle` while our lock is held.
            std::thread::sleep(Duration::from_millis(2));
            assert!(
                named(&dir, &lock),
                "iter {iter}: evictor must not unlink an active namespace's lock"
            );
            assert_eq!(
                fs::read_to_string(&payload_path).unwrap(),
                payload,
                "iter {iter}: evictor must not delete or corrupt an active payload"
            );

            drop(lock);
            // Pause briefly on alternating iterations so the evictor actively
            // removes the unlocked namespace and forces republish + retry races.
            if iter & 1 == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while evict_successes.load(Ordering::Relaxed) == 0 && Instant::now() < wait_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }

        stop.store(true, Ordering::Relaxed);
        evictor.join().unwrap();
        assert!(
            evict_attempts.load(Ordering::Relaxed) > 0,
            "evictor thread must have executed concurrent eviction attempts"
        );
        assert!(
            evict_successes.load(Ordering::Relaxed) > 0,
            "evictor thread must have evicted the unlocked namespace between opens"
        );
    }

    #[test]
    fn windows_remove_locked_dir_preserves_lock_when_entry_removal_fails() {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

        // Transient open/rename error classification covers PermissionDenied and
        // ERROR_SHARING_VIOLATION (32) without matching unrelated errors.
        assert!(is_win_transient_open_or_rename_error(
            &std::io::Error::from(std::io::ErrorKind::PermissionDenied)
        ));
        assert!(is_win_transient_open_or_rename_error(
            &std::io::Error::from_raw_os_error(ERROR_SHARING_VIOLATION as i32)
        ));
        assert!(!is_win_transient_open_or_rename_error(
            &std::io::Error::from(std::io::ErrorKind::NotFound)
        ));

        let root = WinRoot::new("preserve-lock");
        let dir = root.join(NS);
        fs::create_dir_all(&dir).unwrap();
        let lock = open_or_create_lock(&dir).unwrap();
        assert!(try_lock(&lock));
        assert!(named(&dir, &lock));

        // Hold an entry open without `FILE_SHARE_DELETE` so `fs::remove_file`
        // deterministically fails with `ERROR_SHARING_VIOLATION`.
        let busy_path = dir.join("busy.safetensors");
        let busy_handle = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&busy_path)
            .unwrap();
        let other_path = dir.join("other.bin");
        fs::write(&other_path, b"removable").unwrap();

        assert!(
            !remove_locked_dir(&dir, Some(lock)),
            "remove_locked_dir must return false when a non-lock entry cannot be removed"
        );
        assert!(dir.is_dir(), "directory must remain when non-empty");
        assert!(
            dir.join(LOCK_FILE).is_file(),
            "lock file must stay intact when non-lock entry removal fails"
        );
        assert!(busy_path.is_file(), "busy entry must remain on disk");
        assert!(
            !other_path.exists(),
            "other removable entries may be cleaned before failing"
        );
        // The namespace remains visible and lockable for subsequent retries.
        assert!(matches!(take_lock(&dir), Taken::Lock(_)));

        // Once the blocking handle closes, a subsequent retry removes the directory cleanly.
        drop(busy_handle);
        let retry_lock = take_or_create_lock(&dir).expect("retry lock must succeed");
        assert!(
            remove_locked_dir(&dir, Some(retry_lock)),
            "retry after blocking handle closes must remove the directory"
        );
        assert!(!dir.exists());
    }
}
