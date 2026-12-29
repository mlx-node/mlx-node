//! Shared Windows directory ownership, symlink/reparse-point safety, and
//! private protected DACL helpers for managed cache and temporary directories.

use std::fs;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

/// Outcome of verifying a Windows directory's owner SID via a no-follow handle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OwnerCheck {
    /// Directory is a plain non-reparse directory owned by the current process
    /// user SID (or its elevated default owner SID).
    Mine,
    /// Directory is owned by another account, is a reparse point / non-dir,
    /// or its security descriptor could not be verified.
    Other,
    /// Path disappeared (`ERROR_FILE_NOT_FOUND` / `ERROR_PATH_NOT_FOUND`).
    NotFound,
    /// `CreateFileW(READ_CONTROL)` returned `ERROR_ACCESS_DENIED` (either a
    /// foreign ACL or transient `STATUS_DELETE_PENDING`).
    AccessDenied,
}

/// Summary of an existing directory or file's Windows owner and DACL.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObjectSecuritySummary {
    pub owner_sid: String,
    pub dacl_protected: bool,
    pub ace_sids: Vec<String>,
}

struct WinHandle(windows_sys::Win32::Foundation::HANDLE);

impl Drop for WinHandle {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` is an owned valid Windows handle from
            // `CreateFileW` or `OpenProcessToken`.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

struct LocalFreeGuard(*mut core::ffi::c_void);

impl Drop for LocalFreeGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::LocalFree;
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated via `LocalAlloc` by Windows
            // security APIs and must be released with `LocalFree`.
            unsafe {
                LocalFree(self.0);
            }
        }
    }
}

struct OwnedSid {
    /// 4-byte-aligned backing words holding a valid Windows `SID`.
    words: Vec<u32>,
    #[cfg(test)]
    len: usize,
}

impl OwnedSid {
    fn from_raw(sid: windows_sys::Win32::Security::PSID) -> Option<Self> {
        use windows_sys::Win32::Security::{CopySid, GetLengthSid, IsValidSid};

        if sid.is_null() {
            return None;
        }
        // SAFETY: `sid` is a non-null pointer provided by Windows security APIs.
        if unsafe { IsValidSid(sid) } == 0 {
            return None;
        }
        // SAFETY: `IsValidSid(sid)` succeeded.
        let len_u32 = unsafe { GetLengthSid(sid) };
        let len = usize::try_from(len_u32).ok()?;
        if len < 8 {
            return None;
        }
        let mut words = vec![0u32; len.div_ceil(size_of::<u32>())];
        let dst_bytes = u32::try_from(words.len().checked_mul(size_of::<u32>())?).ok()?;
        // SAFETY: `words` is 4-byte-aligned writable storage of `dst_bytes >= len_u32`
        // bytes and `sid` is a valid Windows SID.
        if unsafe { CopySid(dst_bytes, words.as_mut_ptr().cast(), sid) } == 0 {
            return None;
        }
        Some(Self {
            words,
            #[cfg(test)]
            len,
        })
    }

    #[cfg(test)]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use windows_sys::Win32::Security::{GetLengthSid, IsValidSid};

        // A Windows SID begins with Revision (1 byte), SubAuthorityCount (1 byte),
        // IdentifierAuthority (6 bytes), followed by `SubAuthorityCount` 32-bit
        // sub-authorities. Validate the exact slice length before passing to Win32
        // APIs because `IsValidSid` does not take a buffer length.
        if bytes.len() < 8 {
            return None;
        }
        let expected_len = 8usize.checked_add(usize::from(bytes[1]).checked_mul(4)?)?;
        if bytes.len() != expected_len {
            return None;
        }
        let mut words = vec![0u32; bytes.len().div_ceil(size_of::<u32>())];
        // SAFETY: `words` holds at least `bytes.len()` writable bytes and does
        // not overlap `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                words.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        let psid = words.as_mut_ptr().cast();
        // SAFETY: `psid` is 4-byte-aligned and contains `expected_len` bytes
        // matching its header's `SubAuthorityCount`.
        if unsafe { IsValidSid(psid) } == 0
            || usize::try_from(unsafe { GetLengthSid(psid) }).ok()? != bytes.len()
        {
            return None;
        }
        Some(Self {
            words,
            len: bytes.len(),
        })
    }

    fn as_psid(&self) -> windows_sys::Win32::Security::PSID {
        self.words.as_ptr().cast_mut().cast()
    }

    #[cfg(test)]
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `words` holds at least `self.len` initialized bytes and `u8`
        // has alignment 1.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len) }
    }
}

/// Owner SIDs and private SDDL cached for the current Windows process token.
///
/// Newly created managed directories explicitly stamp `O:<TokenUser>` (which
/// Windows SRM permits even under an elevated Administrator token without
/// `SeRestorePrivilege`), preventing `BUILTIN\Administrators`-owned directories
/// at the source. On an elevated token `default_owner` also retains `TokenOwner`
/// so elevated processes still recognize pre-existing directories they own,
/// while non-elevated runs keep pre-existing `BA`-owned directories fail-closed.
struct ProcessOwnerSids {
    user: OwnedSid,
    user_sid_string: String,
    private_sddl_wide: Vec<u16>,
    default_owner: Option<OwnedSid>,
}

fn sid_to_string(sid: windows_sys::Win32::Security::PSID) -> Option<String> {
    use windows_sys::Win32::Security::Authorization::ConvertSidToStringSidW;
    use windows_sys::Win32::Security::IsValidSid;

    if sid.is_null() {
        return None;
    }
    // SAFETY: `sid` is a non-null pointer provided by Windows security APIs.
    if unsafe { IsValidSid(sid) } == 0 {
        return None;
    }
    let mut raw: *mut u16 = std::ptr::null_mut();
    // SAFETY: `sid` is a valid Windows SID; `ConvertSidToStringSidW` allocates
    // a NUL-terminated UTF-16 string via `LocalAlloc` into `raw`.
    if unsafe { ConvertSidToStringSidW(sid, &mut raw) } == 0 || raw.is_null() {
        return None;
    }
    let _guard = LocalFreeGuard(raw.cast());
    let mut len = 0usize;
    // SAFETY: `raw` is a NUL-terminated UTF-16 string allocated by Windows.
    while unsafe { *raw.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `raw` points to `len` initialized `u16` elements alive until `_guard` drops.
    let slice = unsafe { std::slice::from_raw_parts(raw, len) };
    String::from_utf16(slice).ok()
}

fn build_private_dir_sddl(user_sid: &str) -> String {
    if user_sid.eq_ignore_ascii_case("S-1-5-18") || user_sid.eq_ignore_ascii_case("S-1-5-32-544") {
        format!("O:{user_sid}D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    } else {
        format!("O:{user_sid}D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{user_sid})")
    }
}

fn query_token_info_words(
    token: windows_sys::Win32::Foundation::HANDLE,
    class: windows_sys::Win32::Security::TOKEN_INFORMATION_CLASS,
) -> Option<(Vec<usize>, usize)> {
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
    use windows_sys::Win32::Security::GetTokenInformation;

    let mut needed = 0u32;
    // SAFETY: Querying the required buffer size with a null pointer and length 0.
    let first_ok =
        unsafe { GetTokenInformation(token, class, std::ptr::null_mut(), 0, &mut needed) };
    // SAFETY: `GetLastError` reads thread-local Win32 error state.
    if first_ok != 0 || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
        return None;
    }
    let needed_usize = usize::try_from(needed).ok()?;
    if needed_usize == 0 {
        return None;
    }
    let word_count = needed_usize.div_ceil(size_of::<usize>());
    let mut buf = vec![0usize; word_count];
    let buf_bytes = u32::try_from(word_count.checked_mul(size_of::<usize>())?).ok()?;
    let mut returned = 0u32;
    // SAFETY: `token` is a valid `TOKEN_QUERY` handle and `buf` provides
    // `buf_bytes` writable bytes aligned to `align_of::<usize>()`.
    let second_ok = unsafe {
        GetTokenInformation(
            token,
            class,
            buf.as_mut_ptr().cast(),
            buf_bytes,
            &mut returned,
        )
    };
    if second_ok == 0 || returned > buf_bytes {
        return None;
    }
    let returned_usize = usize::try_from(returned).ok()?;
    Some((buf, returned_usize))
}

fn query_current_user_sids() -> Option<ProcessOwnerSids> {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Security::{
        EqualSid, TOKEN_OWNER, TOKEN_QUERY, TOKEN_USER, TokenOwner, TokenUser,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    let mut raw_token: HANDLE = std::ptr::null_mut();
    // SAFETY: `GetCurrentProcess()` returns the current process pseudo-handle;
    // `OpenProcessToken` writes an owned token handle into `raw_token` on success.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw_token) } == 0
        || raw_token.is_null()
    {
        return None;
    }
    let token = WinHandle(raw_token);

    let (user_buf, user_len) = query_token_info_words(token.0, TokenUser)?;
    if user_len < size_of::<TOKEN_USER>() {
        return None;
    }
    // SAFETY: `user_buf` is `usize`-aligned (`>= align_of::<TOKEN_USER>()`) and
    // `GetTokenInformation(TokenUser)` initialized `TOKEN_USER` at its start.
    let user_psid = unsafe { (*user_buf.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    let user = OwnedSid::from_raw(user_psid)?;
    let user_sid_string = sid_to_string(user.as_psid())?;
    let sddl = build_private_dir_sddl(&user_sid_string);
    let mut private_sddl_wide: Vec<u16> = sddl.encode_utf16().collect();
    private_sddl_wide.push(0);

    let (owner_buf, owner_len) = query_token_info_words(token.0, TokenOwner)?;
    if owner_len < size_of::<TOKEN_OWNER>() {
        return None;
    }
    // SAFETY: `owner_buf` is `usize`-aligned (`>= align_of::<TOKEN_OWNER>()`) and
    // `GetTokenInformation(TokenOwner)` initialized `TOKEN_OWNER` at its start.
    let owner_psid = unsafe { (*owner_buf.as_ptr().cast::<TOKEN_OWNER>()).Owner };
    let owner = OwnedSid::from_raw(owner_psid)?;

    // SAFETY: Both `owner` and `user` hold valid 4-byte-aligned Windows SIDs.
    let default_owner = if unsafe { EqualSid(owner.as_psid(), user.as_psid()) } != 0 {
        None
    } else {
        Some(owner)
    };

    Some(ProcessOwnerSids {
        user,
        user_sid_string,
        private_sddl_wide,
        default_owner,
    })
}

fn current_user_sids() -> Option<&'static ProcessOwnerSids> {
    static CURRENT_USER_SIDS: OnceLock<Option<ProcessOwnerSids>> = OnceLock::new();
    CURRENT_USER_SIDS
        .get_or_init(query_current_user_sids)
        .as_ref()
}

/// Returns the current process token user SID string (e.g. `S-1-5-21-...`).
pub fn current_user_sid_string() -> Option<String> {
    current_user_sids().map(|sids| sids.user_sid_string.clone())
}

fn psid_matches_current_user(sid: windows_sys::Win32::Security::PSID) -> bool {
    use windows_sys::Win32::Security::{EqualSid, IsValidSid};

    if sid.is_null() {
        return false;
    }
    let Some(me) = current_user_sids() else {
        return false;
    };
    // SAFETY: `sid` is a non-null pointer from a valid security descriptor or
    // aligned `OwnedSid`.
    if unsafe { IsValidSid(sid) } == 0 {
        return false;
    }
    // SAFETY: Both `sid` and `me.user.as_psid()` are valid Windows SIDs.
    if unsafe { EqualSid(sid, me.user.as_psid()) } != 0 {
        return true;
    }
    me.default_owner.as_ref().is_some_and(|owner| {
        // SAFETY: Both `sid` and `owner.as_psid()` are valid Windows SIDs.
        unsafe { EqualSid(sid, owner.as_psid()) != 0 }
    })
}

fn build_private_sd() -> io::Result<LocalFreeGuard> {
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::PSECURITY_DESCRIPTOR;

    let me = current_user_sids().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "could not query current Windows process user SID",
        )
    })?;
    let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: `me.private_sddl_wide` is NUL-terminated UTF-16 SDDL; on success
    // Windows allocates a security descriptor via `LocalAlloc` into `sd`.
    let ok = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            me.private_sddl_wide.as_ptr(),
            SDDL_REVISION_1,
            &mut sd,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 || sd.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(LocalFreeGuard(sd))
}

/// Returns `true` when `meta` describes a real directory that is neither a
/// symlink nor any other Windows reparse point (e.g., an NTFS junction).
pub fn is_plain_dir(meta: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
    meta.is_dir()
        && !meta.file_type().is_symlink()
        && meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
}

/// Converts `path` into an extended-length verbatim UTF-16 path (without a
/// trailing NUL) suitable for Win32 APIs such as `CreateDirectoryW`,
/// `CreateFileW`, `FILE_RENAME_INFO`, `MoveFileExW`, and `GetDiskFreeSpaceExW`,
/// avoiding the legacy 260-char `MAX_PATH` limit.
pub(crate) fn to_verbatim_windows_path(path: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;

    const VERBATIM_PREFIX: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
    const DEVICE_PREFIX: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'.' as u16, b'\\' as u16];
    const VERBATIM_UNC_PREFIX: [u16; 8] = [
        b'\\' as u16,
        b'\\' as u16,
        b'?' as u16,
        b'\\' as u16,
        b'U' as u16,
        b'N' as u16,
        b'C' as u16,
        b'\\' as u16,
    ];

    let raw: Vec<u16> = path.as_os_str().encode_wide().collect();
    if raw.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "path is empty"));
    }
    if raw.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains an interior NUL",
        ));
    }
    if raw.starts_with(&VERBATIM_PREFIX) || raw.starts_with(&DEVICE_PREFIX) {
        return Ok(raw);
    }

    let abs = std::path::absolute(path)?;
    let mut wide: Vec<u16> = abs.as_os_str().encode_wide().collect();
    if wide.is_empty() || wide.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains an interior NUL",
        ));
    }
    if wide.starts_with(&VERBATIM_PREFIX) || wide.starts_with(&DEVICE_PREFIX) {
        return Ok(wide);
    }
    for unit in &mut wide {
        if *unit == b'/' as u16 {
            *unit = b'\\' as u16;
        }
    }
    if wide.len() >= 2 && wide[0] == b'\\' as u16 && wide[1] == b'\\' as u16 {
        let mut out = Vec::with_capacity(VERBATIM_UNC_PREFIX.len() + wide.len() - 2);
        out.extend_from_slice(&VERBATIM_UNC_PREFIX);
        out.extend_from_slice(&wide[2..]);
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(VERBATIM_PREFIX.len() + wide.len());
        out.extend_from_slice(&VERBATIM_PREFIX);
        out.extend_from_slice(&wide);
        Ok(out)
    }
}

/// Checks whether `path` is a plain non-reparse directory owned by the current
/// Windows user (or elevated default owner) by opening a no-follow handle.
pub fn check_dir_owner(path: &Path, meta: &fs::Metadata) -> OwnerCheck {
    use windows_sys::Win32::Foundation::{
        ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND, ERROR_SUCCESS,
        GetLastError, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
    use windows_sys::Win32::Security::{OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID};
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle,
        OPEN_EXISTING, READ_CONTROL,
    };

    if !is_plain_dir(meta) {
        return OwnerCheck::Other;
    }

    let Ok(mut wide) = to_verbatim_windows_path(path) else {
        return OwnerCheck::Other;
    };
    wide.push(0);

    // SAFETY: `wide` is NUL-terminated verbatim UTF-16; `FILE_FLAG_BACKUP_SEMANTICS`
    // opens a directory handle and `FILE_FLAG_OPEN_REPARSE_POINT` refuses to
    // traverse symlinks or junctions.
    let raw_handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            READ_CONTROL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            std::ptr::null_mut(),
        )
    };
    if raw_handle == INVALID_HANDLE_VALUE || raw_handle.is_null() {
        // SAFETY: `GetLastError` reads thread-local Win32 error state for the
        // immediately preceding `CreateFileW` failure.
        return match unsafe { GetLastError() } {
            ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND => OwnerCheck::NotFound,
            ERROR_ACCESS_DENIED => OwnerCheck::AccessDenied,
            _ => OwnerCheck::Other,
        };
    }
    let handle = WinHandle(raw_handle);

    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
    // SAFETY: `handle.0` is an open valid handle and `info` is writable storage.
    if unsafe { GetFileInformationByHandle(handle.0, info.as_mut_ptr()) } == 0 {
        return OwnerCheck::Other;
    }
    // SAFETY: `GetFileInformationByHandle` succeeded and initialized `info`.
    let info = unsafe { info.assume_init() };
    if info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY == 0
        || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
    {
        return OwnerCheck::Other;
    }

    let mut owner_sid: PSID = std::ptr::null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: `handle.0` was opened with `READ_CONTROL`; `GetSecurityInfo`
    // allocates a security descriptor into `sd` (freed by `_sd_guard`) and
    // sets `owner_sid` to point within `sd`.
    let status = unsafe {
        GetSecurityInfo(
            handle.0,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION,
            &mut owner_sid,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut sd,
        )
    };
    let _sd_guard = LocalFreeGuard(sd);
    if status != ERROR_SUCCESS || owner_sid.is_null() {
        return OwnerCheck::Other;
    }
    if psid_matches_current_user(owner_sid) {
        OwnerCheck::Mine
    } else {
        OwnerCheck::Other
    }
}

/// Creates a single directory `path` atomically owned by `TokenUser` with a
/// protected private DACL granting full access only to `SY`, `BA`, and
/// `TokenUser` (inheriting to children).
pub fn create_private_dir(path: &Path) -> io::Result<()> {
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::CreateDirectoryW;

    let mut wide = to_verbatim_windows_path(path)?;
    wide.push(0);
    let sd = build_private_sd()?;
    let sa = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: 0,
    };
    // SAFETY: `wide` is NUL-terminated verbatim UTF-16 and `sa` references a
    // valid `SECURITY_DESCRIPTOR` alive for the `CreateDirectoryW` call.
    let ok = unsafe { CreateDirectoryW(wide.as_ptr(), &sa) };
    if ok != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Creates only missing components of `path` using [`create_private_dir`],
/// never modifying the ACL of any already-existing ancestor or directory.
pub fn create_private_dir_all(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "path is empty"));
    }
    match fs::symlink_metadata(path) {
        Ok(meta) if is_plain_dir(&meta) => return Ok(()),
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} exists but is not a plain directory", path.display()),
            ));
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    let abs = std::path::absolute(path)?;
    let mut missing = vec![abs.clone()];
    let mut cur = abs.as_path();
    loop {
        match cur.parent() {
            Some(parent) if parent != cur => cur = parent,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("{} has no existing ancestor", path.display()),
                ));
            }
        }
        // Existing strict ancestors may be caller-trusted mount points or
        // junctions (matching Unix's anchor open), while non-directory files
        // are rejected.
        match fs::metadata(cur) {
            Ok(meta) if meta.is_dir() => break,
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("{} exists but is not a directory", cur.display()),
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                missing.push(cur.to_path_buf());
            }
            Err(err) => return Err(err),
        }
    }

    for dir in missing.into_iter().rev() {
        match create_private_dir(&dir) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                let meta = fs::symlink_metadata(&dir)?;
                if !is_plain_dir(&meta) {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!("{} exists but is not a plain directory", dir.display()),
                    ));
                }
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Verifies `path` is a plain non-reparse directory owned by the current
/// Windows user (or elevated default owner) and tightens its DACL to our
/// protected private DACL directly on the open handle (exact counterpart of
/// Unix `fchmod(fd, 0o700)`).
pub fn verify_and_tighten_managed_dir(path: &Path) -> io::Result<()> {
    use windows_sys::Win32::Foundation::{ERROR_SUCCESS, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Security::Authorization::{
        GetSecurityInfo, SE_FILE_OBJECT, SetSecurityInfo,
    };
    use windows_sys::Win32::Security::{
        ACL, DACL_SECURITY_INFORMATION, GetSecurityDescriptorDacl, OWNER_SECURITY_INFORMATION,
        PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle,
        OPEN_EXISTING, READ_CONTROL, WRITE_DAC,
    };

    let mut wide = to_verbatim_windows_path(path)?;
    wide.push(0);

    // SAFETY: `wide` is NUL-terminated verbatim UTF-16; `FILE_FLAG_BACKUP_SEMANTICS`
    // opens a directory handle and `FILE_FLAG_OPEN_REPARSE_POINT` refuses to
    // traverse symlinks or junctions.
    let raw_handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            READ_CONTROL | WRITE_DAC,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            std::ptr::null_mut(),
        )
    };
    if raw_handle == INVALID_HANDLE_VALUE || raw_handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    let handle = WinHandle(raw_handle);

    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
    // SAFETY: `handle.0` is an open valid handle and `info` is writable storage.
    if unsafe { GetFileInformationByHandle(handle.0, info.as_mut_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `GetFileInformationByHandle` succeeded and initialized `info`.
    let info = unsafe { info.assume_init() };
    if info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY == 0
        || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "managed directory is not a plain directory",
        ));
    }

    let mut owner_sid: PSID = std::ptr::null_mut();
    let mut existing_sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: `handle.0` was opened with `READ_CONTROL`; `GetSecurityInfo`
    // allocates `existing_sd` (freed by `_existing_sd_guard`) and sets
    // `owner_sid` to point within it.
    let status = unsafe {
        GetSecurityInfo(
            handle.0,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION,
            &mut owner_sid,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut existing_sd,
        )
    };
    let _existing_sd_guard = LocalFreeGuard(existing_sd);
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    if owner_sid.is_null() || !psid_matches_current_user(owner_sid) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "directory is not owned by the current user",
        ));
    }

    let private_sd = build_private_sd()?;
    let mut dacl_present = 0i32;
    let mut dacl: *mut ACL = std::ptr::null_mut();
    let mut dacl_defaulted = 0i32;
    // SAFETY: `private_sd.0` is a valid self-relative security descriptor alive
    // through the `SetSecurityInfo` call below.
    if unsafe {
        GetSecurityDescriptorDacl(
            private_sd.0,
            &mut dacl_present,
            &mut dacl,
            &mut dacl_defaulted,
        )
    } == 0
        || dacl_present == 0
        || dacl.is_null()
    {
        return Err(io::Error::other("private security descriptor has no DACL"));
    }

    // SAFETY: `handle.0` was opened with `WRITE_DAC` and `dacl` points into
    // `private_sd.0` which remains alive for the duration of the call.
    let set_status = unsafe {
        SetSecurityInfo(
            handle.0,
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            dacl,
            std::ptr::null(),
        )
    };
    if set_status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(set_status as i32));
    }
    Ok(())
}

/// Creates a new Windows temporary file atomically with:
/// - a protected private DACL (`D:P(...)`, blocking inherited parent ACLs and
///   granting access only to `SY`, `BA`, and current process `TokenUser`),
/// - `CREATE_NEW` + `FILE_FLAG_OPEN_REPARSE_POINT`,
/// - `FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE` (OS deletes on crash),
/// - minimal share mode (`FILE_SHARE_READ | FILE_SHARE_DELETE` when `allow_shared_read`,
///   or `FILE_SHARE_DELETE` alone otherwise — never `FILE_SHARE_WRITE`),
/// - optional `FSCTL_SET_SPARSE` via `DeviceIoControl` when `require_sparse` is `true`
///   (fails with an explicit `io::Error` if the filesystem does not support sparse files,
///   closing/deleting the file via `FILE_FLAG_DELETE_ON_CLOSE`).
pub fn create_private_delete_on_close_file(
    path: &Path,
    allow_shared_read: bool,
    require_sparse: bool,
) -> io::Result<fs::File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use windows_sys::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::{
        CREATE_NEW, CreateFileW, FILE_ATTRIBUTE_TEMPORARY, FILE_FLAG_DELETE_ON_CLOSE,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;

    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;

    let mut wide = to_verbatim_windows_path(path)?;
    wide.push(0);
    let sd = build_private_sd()?;
    let sa = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: 0,
    };
    let share_mode = if allow_shared_read {
        FILE_SHARE_READ | FILE_SHARE_DELETE
    } else {
        FILE_SHARE_DELETE
    };
    let flags_and_attrs =
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OPEN_REPARSE_POINT;

    // SAFETY: `wide` is NUL-terminated verbatim UTF-16 and `sa` references a
    // valid `SECURITY_DESCRIPTOR` alive for the `CreateFileW` call.
    let raw_handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            share_mode,
            &sa,
            CREATE_NEW,
            flags_and_attrs,
            std::ptr::null_mut(),
        )
    };
    if raw_handle == INVALID_HANDLE_VALUE || raw_handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw_handle` is a newly created valid Win32 file handle owned exclusively here.
    let file = unsafe { fs::File::from_raw_handle(raw_handle as _) };

    if require_sparse {
        let mut bytes_returned = 0u32;
        // SAFETY: `file.as_raw_handle()` is a live Win32 file handle opened with
        // `GENERIC_WRITE`; `FSCTL_SET_SPARSE` takes no input/output buffers.
        let ok = unsafe {
            DeviceIoControl(
                file.as_raw_handle() as _,
                FSCTL_SET_SPARSE,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                &mut bytes_returned,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            let os_err = io::Error::last_os_error();
            // Dropping `file` closes the sole handle and immediately removes
            // the file via `FILE_FLAG_DELETE_ON_CLOSE`.
            drop(file);
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "filesystem at {} does not support NTFS sparse files (FSCTL_SET_SPARSE failed: {os_err})",
                    path.display()
                ),
            ));
        }
    }

    Ok(file)
}

/// Returns the actual physical disk bytes allocated for `path` on Windows
/// (via `GetCompressedFileSizeW`), reflecting NTFS sparse-file hole savings.
pub fn file_allocated_bytes(path: &Path) -> io::Result<u64> {
    use windows_sys::Win32::Foundation::{GetLastError, NO_ERROR, SetLastError};
    use windows_sys::Win32::Storage::FileSystem::{GetCompressedFileSizeW, INVALID_FILE_SIZE};

    let mut wide = to_verbatim_windows_path(path)?;
    wide.push(0);
    let mut high = 0u32;
    // SAFETY: Clear thread-local Win32 error before calling `GetCompressedFileSizeW`
    // so an exact `INVALID_FILE_SIZE` low-word size is disambiguated from failure.
    unsafe {
        SetLastError(NO_ERROR);
    }
    // SAFETY: `wide` is NUL-terminated verbatim UTF-16 and `high` is writable.
    let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &mut high) };
    if low == INVALID_FILE_SIZE {
        // SAFETY: Reads thread-local Win32 error state for `GetCompressedFileSizeW`.
        let err = unsafe { GetLastError() };
        if err != NO_ERROR {
            return Err(io::Error::from_raw_os_error(err as i32));
        }
    }
    Ok((u64::from(high) << 32) | u64::from(low))
}

/// Inspects the owner SID, `SE_DACL_PROTECTED` bit, and explicit/inherited
/// allowed-ACE trustee SIDs of an existing file or directory without following
/// reparse points.
pub fn inspect_object_security(path: &Path) -> io::Result<ObjectSecuritySummary> {
    use windows_sys::Win32::Foundation::{ERROR_SUCCESS, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
    use windows_sys::Win32::Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, ACL_SIZE_INFORMATION, AclSizeInformation,
        DACL_SECURITY_INFORMATION, GetAce, GetAclInformation, GetSecurityDescriptorControl,
        OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SE_DACL_PROTECTED,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, READ_CONTROL,
    };

    const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;

    let mut wide = to_verbatim_windows_path(path)?;
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated verbatim UTF-16.
    let raw_handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            READ_CONTROL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            std::ptr::null_mut(),
        )
    };
    if raw_handle == INVALID_HANDLE_VALUE || raw_handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    let handle = WinHandle(raw_handle);

    let mut owner_sid: PSID = std::ptr::null_mut();
    let mut dacl: *mut ACL = std::ptr::null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: `handle.0` was opened with `READ_CONTROL`; `GetSecurityInfo`
    // allocates `sd` (freed by `_sd_guard`) and returns pointers inside `sd`.
    let status = unsafe {
        GetSecurityInfo(
            handle.0,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner_sid,
            std::ptr::null_mut(),
            &mut dacl,
            std::ptr::null_mut(),
            &mut sd,
        )
    };
    let _sd_guard = LocalFreeGuard(sd);
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status as i32));
    }

    let owner_sid = sid_to_string(owner_sid)
        .ok_or_else(|| io::Error::other("could not format object owner SID"))?;

    let mut control = 0u16;
    let mut revision = 0u32;
    // SAFETY: `sd` is a valid security descriptor allocated by `GetSecurityInfo`.
    if unsafe { GetSecurityDescriptorControl(sd, &mut control, &mut revision) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let dacl_protected = (control & SE_DACL_PROTECTED) != 0;

    let mut ace_sids = Vec::new();
    if !dacl.is_null() {
        let mut size_info = ACL_SIZE_INFORMATION::default();
        // SAFETY: `dacl` is a valid ACL inside `sd` and `size_info` is writable.
        if unsafe {
            GetAclInformation(
                dacl,
                (&raw mut size_info).cast(),
                size_of::<ACL_SIZE_INFORMATION>() as u32,
                AclSizeInformation,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        for idx in 0..size_info.AceCount {
            let mut ace_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
            // SAFETY: `idx < size_info.AceCount` and `dacl` is a valid ACL.
            if unsafe { GetAce(dacl, idx, &mut ace_ptr) } == 0 || ace_ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: Every ACE begins with an `ACE_HEADER`.
            let header = unsafe { *(ace_ptr.cast::<ACE_HEADER>()) };
            if header.AceType == ACCESS_ALLOWED_ACE_TYPE
                && usize::from(header.AceSize) >= size_of::<ACCESS_ALLOWED_ACE>()
            {
                let ace = ace_ptr.cast::<ACCESS_ALLOWED_ACE>();
                // SAFETY: `ACCESS_ALLOWED_ACE::SidStart` is the first DWORD of the embedded SID.
                let sid_ptr: PSID = unsafe { (&raw const (*ace).SidStart).cast_mut().cast() };
                if let Some(sid_str) = sid_to_string(sid_ptr) {
                    ace_sids.push(sid_str);
                }
            }
        }
    }

    Ok(ObjectSecuritySummary {
        owner_sid,
        dacl_protected,
        ace_sids,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let unique = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = std::env::temp_dir()
                .join(format!("mlx-win-sec-{tag}-{}-{unique}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sid_matches_current_user(sid_bytes: &[u8]) -> bool {
        let Some(sid) = OwnedSid::from_bytes(sid_bytes) else {
            return false;
        };
        psid_matches_current_user(sid.as_psid())
    }

    fn expected_private_ace_sids(user_sid: &str) -> BTreeSet<String> {
        let mut sids = BTreeSet::new();
        sids.insert("S-1-5-18".to_string());
        sids.insert("S-1-5-32-544".to_string());
        sids.insert(user_sid.to_string());
        sids
    }

    fn create_junction(link: &Path, target: &Path) {
        let status = Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link.to_string_lossy(),
                &target.to_string_lossy(),
            ])
            .status()
            .expect("spawn cmd mklink /J");
        assert!(
            status.success(),
            "mklink /J {} -> {} failed with {status}",
            link.display(),
            target.display()
        );
    }

    #[test]
    fn windows_build_private_dir_sddl_deduplicates_system_and_administrators() {
        assert_eq!(
            build_private_dir_sddl("S-1-5-18"),
            "O:S-1-5-18D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
        );
        assert_eq!(
            build_private_dir_sddl("S-1-5-32-544"),
            "O:S-1-5-32-544D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
        );
        assert_eq!(
            build_private_dir_sddl("S-1-5-21-1-2-3-1001"),
            "O:S-1-5-21-1-2-3-1001D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;S-1-5-21-1-2-3-1001)"
        );
    }

    #[test]
    fn windows_sid_matches_current_user_accepts_self_and_rejects_system_or_invalid() {
        const SYSTEM_SID: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0];
        const LOCAL_SERVICE_SID: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 19, 0, 0, 0];

        let me = current_user_sids().expect("current process token must yield a user SID");
        assert!(
            sid_matches_current_user(me.user.as_bytes()),
            "current process user SID must match"
        );
        if let Some(owner) = &me.default_owner {
            assert!(
                sid_matches_current_user(owner.as_bytes()),
                "current process default owner SID must match"
            );
        }

        let other_sid = if me.user.as_bytes() == SYSTEM_SID {
            &LOCAL_SERVICE_SID
        } else {
            &SYSTEM_SID
        };
        assert!(
            !sid_matches_current_user(other_sid),
            "foreign well-known account SID must not match current user"
        );

        assert!(!sid_matches_current_user(&[]));
        assert!(!sid_matches_current_user(&[1, 1, 0, 0]));
        assert!(!sid_matches_current_user(&[1, 15, 0, 0, 0, 0, 0, 5]));
        assert!(!sid_matches_current_user(&[
            2, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0
        ]));
    }

    #[test]
    fn windows_create_private_dir_sets_owner_protected_dacl_and_child_inheritance() {
        let base = TestDir::new("create-private");
        let managed = base.0.join("managed");
        create_private_dir(&managed).expect("create_private_dir");

        // Creating the same directory again must report AlreadyExists.
        assert_eq!(
            create_private_dir(&managed).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );

        let user_sid = current_user_sid_string().expect("current user SID");
        let expected_sids = expected_private_ace_sids(&user_sid);

        let summary = inspect_object_security(&managed).expect("inspect managed dir");
        assert_eq!(summary.owner_sid, user_sid, "Owner must be TokenUser");
        assert!(summary.dacl_protected, "DACL must have SE_DACL_PROTECTED");
        let actual_sids: BTreeSet<String> = summary.ace_sids.into_iter().collect();
        assert_eq!(
            actual_sids, expected_sids,
            "DACL ACEs must grant access only to SY, BA, and TokenUser"
        );

        // Child files created inside inherit ONLY the protected private DACL.
        let child = managed.join("entry.safetensors");
        fs::write(&child, b"payload").unwrap();
        let child_summary = inspect_object_security(&child).expect("inspect child file");
        let child_sids: BTreeSet<String> = child_summary.ace_sids.into_iter().collect();
        assert_eq!(
            child_sids, expected_sids,
            "child file must inherit only SY, BA, and TokenUser ACEs"
        );
    }

    #[test]
    fn windows_create_private_dir_all_preserves_existing_parent_dacl() {
        let base = TestDir::new("create-all");
        let parent = base.0.join("existing-parent");
        fs::create_dir(&parent).unwrap();
        let parent_before = inspect_object_security(&parent).expect("inspect parent before");

        let leaf = parent.join("nested").join("mlx-paged-v1");
        create_private_dir_all(&leaf).expect("create_private_dir_all");

        let parent_after = inspect_object_security(&parent).expect("inspect parent after");
        assert_eq!(
            parent_after, parent_before,
            "create_private_dir_all must never modify an already-existing parent's ACL"
        );

        let user_sid = current_user_sid_string().expect("current user SID");
        let expected_sids = expected_private_ace_sids(&user_sid);
        for created in [parent.join("nested"), leaf] {
            let summary = inspect_object_security(&created).expect("inspect created dir");
            assert_eq!(summary.owner_sid, user_sid);
            assert!(summary.dacl_protected);
            let actual: BTreeSet<String> = summary.ace_sids.into_iter().collect();
            assert_eq!(actual, expected_sids);
        }
    }

    #[test]
    fn windows_verify_and_tighten_managed_dir_tightens_existing_and_rejects_junction() {
        let base = TestDir::new("tighten");
        let existing = base.0.join("preexisting");
        fs::create_dir(&existing).unwrap();
        verify_and_tighten_managed_dir(&existing).expect("tighten existing user-owned dir");

        let user_sid = current_user_sid_string().expect("current user SID");
        let expected_sids = expected_private_ace_sids(&user_sid);
        let summary = inspect_object_security(&existing).expect("inspect tightened dir");
        assert!(summary.dacl_protected);
        let actual: BTreeSet<String> = summary.ace_sids.into_iter().collect();
        assert_eq!(actual, expected_sids);

        // Junction to a victim directory must be rejected without altering victim's ACL.
        let victim = base.0.join("victim");
        fs::create_dir(&victim).unwrap();
        let victim_before = inspect_object_security(&victim).expect("inspect victim before");
        let link = base.0.join("junction");
        create_junction(&link, &victim);

        let err = verify_and_tighten_managed_dir(&link).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidInput,
            "junction must be rejected as non-plain directory: {err}"
        );
        let link_meta = fs::symlink_metadata(&link).unwrap();
        assert!(!is_plain_dir(&link_meta));
        assert_eq!(check_dir_owner(&link, &link_meta), OwnerCheck::Other);

        let victim_after = inspect_object_security(&victim).expect("inspect victim after");
        assert_eq!(
            victim_after, victim_before,
            "rejecting a junction must never alter the target directory's ACL"
        );
        fs::remove_dir(&link).unwrap();

        // Foreign-owned directory (`C:\Windows`) must fail closed.
        let win_dir = Path::new(r"C:\Windows");
        if win_dir.exists() {
            assert!(
                verify_and_tighten_managed_dir(win_dir).is_err(),
                "C:\\Windows must be refused by verify_and_tighten_managed_dir"
            );
        }
    }

    #[test]
    fn windows_create_private_delete_on_close_file_enforces_dacl_sharing_and_sparse() {
        use std::os::windows::fs::{FileExt, OpenOptionsExt};

        let base = TestDir::new("private-file");
        let user_sid = current_user_sid_string().expect("current user SID");
        let expected_sids = expected_private_ace_sids(&user_sid);

        // 1. Shared-read sparse file (SwapFile mode): protected private DACL,
        //    secondary reader succeeds, secondary writer is refused, sparse write
        //    at 128 MiB allocates << 16 MiB on NTFS, and drop deletes the file.
        let swap_path = base.0.join("swap.bin");
        let swap_file =
            create_private_delete_on_close_file(&swap_path, true, true).expect("create swap");
        let swap_sec = inspect_object_security(&swap_path).expect("inspect swap");
        assert_eq!(swap_sec.owner_sid, user_sid);
        assert!(swap_sec.dacl_protected);
        let swap_sids: BTreeSet<String> = swap_sec.ace_sids.into_iter().collect();
        assert_eq!(swap_sids, expected_sids);

        // Secondary write open must fail because primary omitted FILE_SHARE_WRITE.
        let write_err = fs::OpenOptions::new()
            .write(true)
            .share_mode(0x1 | 0x2 | 0x4)
            .open(&swap_path)
            .unwrap_err();
        assert_eq!(write_err.raw_os_error(), Some(32));

        // Secondary read open succeeds and reads data written at a 128 MiB sparse offset.
        const SPARSE_OFFSET: u64 = 128 * 1024 * 1024;
        let payload = [0xABu8; 4096];
        swap_file.seek_write(&payload, SPARSE_OFFSET).unwrap();
        let reader = fs::OpenOptions::new()
            .read(true)
            .share_mode(0x1 | 0x2 | 0x4)
            .custom_flags(0x0020_0000)
            .open(&swap_path)
            .expect("secondary read handle");
        let mut readback = [0u8; 4096];
        reader.seek_read(&mut readback, SPARSE_OFFSET).unwrap();
        assert_eq!(readback, payload);

        let logical_len = fs::metadata(&swap_path).unwrap().len();
        assert!(logical_len >= SPARSE_OFFSET + payload.len() as u64);
        let allocated = file_allocated_bytes(&swap_path).expect("file_allocated_bytes");
        assert!(
            allocated < 16 * 1024 * 1024,
            "sparse file allocated {allocated} bytes for logical length {logical_len}"
        );

        drop(reader);
        drop(swap_file);
        assert!(
            !swap_path.exists(),
            "FILE_FLAG_DELETE_ON_CLOSE must delete swap file when handles close"
        );

        // 2. Exclusive file (LayerBoundaryFile mode): protected private DACL,
        //    secondary data read is also refused, and drop deletes the file.
        let boundary_path = base.0.join("boundary.bin");
        let boundary_file = create_private_delete_on_close_file(&boundary_path, false, false)
            .expect("create boundary");
        let boundary_sec = inspect_object_security(&boundary_path).expect("inspect boundary");
        assert_eq!(boundary_sec.owner_sid, user_sid);
        assert!(boundary_sec.dacl_protected);
        let boundary_sids: BTreeSet<String> = boundary_sec.ace_sids.into_iter().collect();
        assert_eq!(boundary_sids, expected_sids);

        let read_err = fs::OpenOptions::new()
            .read(true)
            .share_mode(0x1 | 0x2 | 0x4)
            .open(&boundary_path)
            .unwrap_err();
        assert_eq!(read_err.raw_os_error(), Some(32));

        drop(boundary_file);
        assert!(
            !boundary_path.exists(),
            "FILE_FLAG_DELETE_ON_CLOSE must delete boundary file on drop"
        );
    }
}
