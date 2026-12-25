use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use napi::{Error, Result};
use sha2::{Digest, Sha256};

use crate::cold_tier::ShardIdentity;
use crate::utils::gguf::{
    GgufFile, GgufMetaValue, resolve_gguf_shards, source_file_identity_digest,
};

pub const GGUF_IMPORT_CONTRACT: &str = "gguf-import:v8";

pub struct GgufFileHandle {
    pub path: PathBuf,
    pub file: fs::File,
    pub header: Arc<GgufFile>,
    pub len: u64,
    pub stat: ShardIdentity,
    pub identity: GgufFileIdentity,
}

pub struct GgufSourceSet {
    /// Every part of the main GGUF, in part order.
    pub main: Vec<GgufFileHandle>,
    pub companion: Option<GgufFileHandle>,
}

/// One GGUF file a set opens: path, its own header, the identity it was
/// prepared under.
pub type GgufPartRef<'a> = (&'a Path, Arc<GgufFile>, &'a GgufFileIdentity);

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GgufFileIdentity {
    pub path: PathBuf,
    pub source_identity: String,
    pub header_digest: [u8; 32],
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GgufIdentity {
    pub files: Vec<GgufFileIdentity>,
    pub contract: &'static str,
}

impl GgufIdentity {
    pub fn new(main: &[GgufFileIdentity], companion: Option<&GgufFileIdentity>) -> Self {
        Self {
            files: main.iter().chain(companion).cloned().collect(),
            contract: GGUF_IMPORT_CONTRACT,
        }
    }
}

fn changed_since_prepare(path: &Path) -> Error {
    Error::from_reason(format!(
        "GGUF '{}' changed since prepare; retry the load",
        path.display()
    ))
}

impl GgufFileHandle {
    fn open(path: &Path, header: Arc<GgufFile>, expected: &GgufFileIdentity) -> Result<Self> {
        let canonical = fs::canonicalize(path).map_err(|e| {
            Error::from_reason(format!("Failed to open GGUF '{}': {e}", path.display()))
        })?;
        if canonical != expected.path {
            return Err(changed_since_prepare(&canonical));
        }
        let file = crate::utils::gguf_read::open_file(&canonical).map_err(|e| {
            Error::from_reason(format!(
                "Failed to open GGUF '{}': {e}",
                canonical.display()
            ))
        })?;
        let meta = file.metadata().map_err(|e| {
            Error::from_reason(format!(
                "Failed to stat GGUF '{}': {e}",
                canonical.display()
            ))
        })?;
        if source_file_identity_digest(&canonical, &meta) != expected.source_identity {
            return Err(changed_since_prepare(&canonical));
        }
        check_tensor_bounds(&header, meta.len(), &canonical)?;
        Ok(Self {
            path: canonical,
            len: meta.len(),
            stat: ShardIdentity::from_metadata(&meta),
            identity: expected.clone(),
            header,
            file,
        })
    }

    fn recheck(&self) -> Result<()> {
        let meta = self.file.metadata().map_err(|e| {
            Error::from_reason(format!(
                "Failed to stat GGUF '{}': {e}",
                self.path.display()
            ))
        })?;
        if ShardIdentity::from_metadata(&meta) != self.stat
            || source_file_identity_digest(&self.path, &meta) != self.identity.source_identity
        {
            return Err(Error::from_reason(format!(
                "GGUF '{}' changed during the load; retry the load",
                self.path.display()
            )));
        }
        Ok(())
    }
}

impl GgufSourceSet {
    /// The main parts must form one GGUF (Splash `GgufFile` over every part);
    /// the companion is one file.
    pub fn open(main: &[GgufPartRef<'_>], companion: Option<GgufPartRef<'_>>) -> Result<Self> {
        match main {
            [] => return Err(Error::from_reason("a GGUF needs at least one file")),
            [(path, header, _)] => reject_split(header, path)?,
            parts => check_split_parts(
                &parts
                    .iter()
                    .map(|(path, header, _)| (*path, &**header))
                    .collect::<Vec<_>>(),
            )?,
        }
        if let Some((path, header, _)) = &companion {
            reject_split(header, path)?;
        }
        let main = main
            .iter()
            .map(|(path, header, identity)| GgufFileHandle::open(path, header.clone(), identity))
            .collect::<Result<Vec<_>>>()?;
        let companion = companion
            .map(|(path, header, identity)| GgufFileHandle::open(path, header, identity))
            .transpose()?;
        Ok(Self { main, companion })
    }

    pub fn recheck(&self) -> Result<()> {
        for part in &self.main {
            part.recheck()?;
        }
        if let Some(companion) = &self.companion {
            companion.recheck()?;
        }
        Ok(())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub fn identity(&self) -> GgufIdentity {
        GgufIdentity::new(
            &self
                .main
                .iter()
                .map(|h| h.identity.clone())
                .collect::<Vec<_>>(),
            self.companion.as_ref().map(|h| &h.identity),
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub fn data_bytes(&self) -> u64 {
        self.main
            .iter()
            .chain(self.companion.as_ref())
            .map(|h| h.len.saturating_sub(h.header.data_offset))
            .sum()
    }
}

/// The parts of the GGUF `path` names, in part order and canonical: `path`
/// alone, or the first part of `NAME-0000K-of-0000N.gguf` and its siblings
/// found by name beside it (before any link is resolved).
pub fn resolve_main_parts(path: &Path) -> Result<Vec<PathBuf>> {
    let canonical = |p: &Path| {
        fs::canonicalize(p).map_err(|e| {
            Error::from_reason(format!("Failed to resolve GGUF '{}': {e}", p.display()))
        })
    };
    let header = super::gguf::parse_gguf(path)?;
    let count = split_key(&header, "split.count").unwrap_or(1);
    if count <= 1 {
        return Ok(vec![canonical(path)?]);
    }
    let Some((first, _)) = split_names(path, count) else {
        return Err(lone_split_part(&header, path, count));
    };
    let part = split_key(&header, "split.no").unwrap_or(0);
    if part != 0 {
        return Err(Error::from_reason(format!(
            "GGUF '{}' is part {} of a split GGUF of {count} parts; pass its first part '{}'",
            path.display(),
            part.saturating_add(1),
            first.display()
        )));
    }
    let count = u32::try_from(count).map_err(|_| {
        Error::from_reason(format!("GGUF '{}': invalid split.count", path.display()))
    })?;
    resolve_gguf_shards(path, count)
        .map_err(|e| {
            Error::from_reason(format!(
                "GGUF '{}' is part 1 of a split GGUF of {count} parts and the set is \
                 incomplete: {}",
                path.display(),
                e.reason
            ))
        })?
        .iter()
        .map(|p| canonical(p))
        .collect()
}

/// Splash `GgufFile` constructor over several parts: part 1's `split.count`
/// is the number of parts, a later part's `split.no` (U16 or U32 when
/// present) is its place, `split.tensors.count` is the tensors of all parts,
/// and no tensor name repeats.
pub fn check_split_parts(parts: &[(&Path, &GgufFile)]) -> Result<()> {
    let [(first_path, first), rest @ ..] = parts else {
        return Err(Error::from_reason("a GGUF needs at least one file"));
    };
    let count = split_key(first, "split.count").unwrap_or(1);
    if count != parts.len() as u64 {
        return Err(Error::from_reason(format!(
            "GGUF '{}': the GGUF's split.count does not match its {} files",
            first_path.display(),
            parts.len()
        )));
    }
    for (place, (path, header)) in rest.iter().enumerate() {
        let place = place as u64 + 1;
        let number = match header.metadata.get("split.no") {
            None => continue,
            Some(GgufMetaValue::Uint16(v)) => u64::from(*v),
            Some(GgufMetaValue::Uint32(v)) => u64::from(*v),
            Some(_) => {
                return Err(Error::from_reason(format!(
                    "GGUF '{}': invalid split.no",
                    path.display()
                )));
            }
        };
        if number != place {
            return Err(Error::from_reason(format!(
                "GGUF split file '{}' is out of order",
                path.display()
            )));
        }
    }
    let total: u64 = parts.iter().map(|(_, h)| h.tensors.len() as u64).sum();
    if split_key(first, "split.tensors.count").unwrap_or(total) != total {
        return Err(Error::from_reason(format!(
            "GGUF '{}': the GGUF's split files hold another number of tensors than \
             split.tensors.count",
            first_path.display()
        )));
    }
    let mut seen = std::collections::HashSet::new();
    for (_, header) in parts {
        for tensor in &header.tensors {
            if !seen.insert(tensor.name.as_str()) {
                return Err(Error::from_reason(format!(
                    "duplicate GGUF tensor: {}",
                    tensor.name
                )));
            }
        }
    }
    Ok(())
}

/// The one header the plan reads for a GGUF of `parts`: part 1's metadata
/// without the `split.*` keys and the tensors of every part in part order.
/// No byte is read through it; each part's reads use that part's header.
pub fn merge_split_headers(parts: &[(&Path, &GgufFile)]) -> Result<GgufFile> {
    match parts {
        [(path, header)] => reject_split(header, path)?,
        parts => check_split_parts(parts)?,
    }
    let (_, first) = parts[0];
    let mut metadata = first.metadata.clone();
    if parts.len() > 1 {
        metadata.retain(|key, _| !key.starts_with("split."));
    }
    let tensors: Vec<_> = parts
        .iter()
        .flat_map(|(_, h)| h.tensors.iter().cloned())
        .collect();
    Ok(GgufFile {
        version: first.version,
        tensor_count: tensors.len() as u64,
        metadata,
        tensors,
        alignment: first.alignment,
        data_offset: first.data_offset,
    })
}

pub fn check_tensor_bounds(h: &GgufFile, file_len: u64, path: &Path) -> Result<()> {
    if h.data_offset > file_len {
        return Err(Error::from_reason(format!(
            "GGUF '{}' is truncated: tensor data starts at {} but the file holds {file_len} bytes",
            path.display(),
            h.data_offset
        )));
    }
    for t in &h.tensors {
        let size = t.data_size()?;
        let end = h
            .data_offset
            .checked_add(t.offset)
            .and_then(|start| start.checked_add(size))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF '{}' tensor '{}' offset {} + {size} bytes overflows u64",
                    path.display(),
                    t.name,
                    t.offset
                ))
            })?;
        if end > file_len {
            return Err(Error::from_reason(format!(
                "GGUF '{}' is truncated: tensor '{}' ends at byte {end} but the file holds {file_len} bytes",
                path.display(),
                t.name
            )));
        }
    }
    Ok(())
}

pub fn reject_split(h: &GgufFile, path: &Path) -> Result<()> {
    let count = split_key(h, "split.count").unwrap_or(1);
    if count > 1 {
        return Err(lone_split_part(h, path, count));
    }
    // split.count 0 is what llama-gguf-split --merge writes into its one-file output.
    if let Some(total) = split_key(h, "split.tensors.count")
        && total != h.tensors.len() as u64
    {
        return Err(Error::from_reason(format!(
            "GGUF '{}' holds {} tensors but its split.tensors.count is {total}; the file is incomplete",
            path.display(),
            h.tensors.len()
        )));
    }
    Ok(())
}

/// A metadata integer as Splash's `GgufFile` keeps it in `unsigneds`: signed
/// values cast, a bool as 0 or 1, any other type absent.
fn split_key(h: &GgufFile, key: &str) -> Option<u64> {
    Some(match h.metadata.get(key)? {
        GgufMetaValue::Uint8(v) => u64::from(*v),
        GgufMetaValue::Uint16(v) => u64::from(*v),
        GgufMetaValue::Uint32(v) => u64::from(*v),
        GgufMetaValue::Uint64(v) => *v,
        GgufMetaValue::Int8(v) => *v as u64,
        GgufMetaValue::Int16(v) => *v as u64,
        GgufMetaValue::Int32(v) => *v as u64,
        GgufMetaValue::Int64(v) => *v as u64,
        GgufMetaValue::Bool(v) => u64::from(*v),
        _ => return None,
    })
}

fn lone_split_part(h: &GgufFile, path: &Path, count: u64) -> Error {
    let part = split_key(h, "split.no").unwrap_or(0).saturating_add(1);
    let mut text = format!(
        "GGUF '{}' is part {part} of a split GGUF of {count} parts. This path reads one GGUF \
         file, so this part alone would miss the other parts' tensors.",
        path.display()
    );
    match split_names(path, count) {
        Some((first, merged)) => {
            match resolve_gguf_shards(&first, u32::try_from(count).unwrap_or(u32::MAX)) {
                Ok(parts) if first.is_file() => {
                    let names: Vec<String> = parts
                        .iter()
                        .map(|p| {
                            p.file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned()
                        })
                        .collect();
                    text += &format!(" The parts: {}.", names.join(", "));
                }
                Ok(_) => text += &format!(" Its first part '{}' is missing.", first.display()),
                Err(e) => text += &format!(" The set is incomplete: {}.", e.reason),
            }
            text += &format!(
                " Merge the parts into one file and pass that file: \
                 llama-gguf-split --merge '{}' '{}'",
                first.display(),
                merged.display()
            );
        }
        None => {
            text += " Its file name is not NAME-0000K-of-0000N.gguf, so its other parts cannot \
                     be found by name. Merge the parts with llama-gguf-split --merge and pass \
                     the merged file."
        }
    }
    Error::from_reason(text)
}

/// The first part and a merged-file name for a part named `NAME-0000K-of-0000N.gguf`.
fn split_names(path: &Path, count: u64) -> Option<(PathBuf, PathBuf)> {
    let name = path.file_name()?.to_str()?;
    let (stem, extension) = name.rsplit_once('.')?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (prefix, number) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !extension.eq_ignore_ascii_case("gguf") || !digits(number) || total != format!("{count:05}")
    {
        return None;
    }
    Some((
        path.with_file_name(format!("{prefix}-00001-of-{total}.{extension}")),
        path.with_file_name(format!("{prefix}.{extension}")),
    ))
}

/// `NAME-0000K-of-0000N.gguf` (any `.gguf` case) as `(NAME, K, N)`.
pub fn split_part(name: &str) -> Option<(&str, u64, u64)> {
    let (stem, extension) = name.rsplit_once('.')?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (prefix, number) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !extension.eq_ignore_ascii_case("gguf") || !digits(number) || !digits(total) {
        return None;
    }
    Some((prefix, number.parse().ok()?, total.parse().ok()?))
}

/// Splash `findTargetGgufs`: the GGUF of a target directory, one file or the
/// parts `NAME-0000K-of-0000N.gguf` of one NAME, K = 1..N, in part order.
pub fn find_target_ggufs(dir: &Path) -> Result<Vec<PathBuf>> {
    let listing = fs::read_dir(dir).map_err(|e| {
        Error::from_reason(format!(
            "cannot list target directory {}: {e}",
            dir.display()
        ))
    })?;
    let mut found = Vec::new();
    for entry in listing {
        let path = entry
            .map_err(|e| {
                Error::from_reason(format!(
                    "cannot list target directory {}: {e}",
                    dir.display()
                ))
            })?
            .path();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            found.push(path);
        }
    }
    if found.is_empty() {
        return Err(Error::from_reason(format!(
            "target directory holds no GGUF: {}",
            dir.display()
        )));
    }
    if found.len() == 1 {
        return Ok(found);
    }
    found.sort();
    let not_split = || {
        Error::from_reason(format!(
            "target directory holds more than one GGUF, and not the parts of one split GGUF: {}",
            dir.display()
        ))
    };
    let mut parts = Vec::with_capacity(found.len());
    for path in &found {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(not_split)?;
        parts.push(split_part(name).ok_or_else(not_split)?);
    }
    let names: std::collections::BTreeSet<&str> = parts.iter().map(|(name, _, _)| *name).collect();
    if names.len() > 1 {
        return Err(Error::from_reason(format!(
            "target directory mixes the parts of several split GGUFs ({}); a split GGUF is the \
             parts of one name, NAME-0000K-of-0000N.gguf: {}",
            names.into_iter().collect::<Vec<_>>().join(", "),
            dir.display()
        )));
    }
    for (index, (_, number, count)) in parts.iter().enumerate() {
        if *number != index as u64 + 1 || *count != parts.len() as u64 {
            return Err(not_split());
        }
    }
    Ok(found)
}

/// Like [`find_target_ggufs`], but also accepts a sequential split prefix
/// `NAME-00001-of-0000N.gguf .. NAME-0000(N-1)-of-0000N.gguf` (`N >= 2`)
/// missing only its final part `N`.
///
/// Returns `(parts, missing_last)` where `missing_last` is `true` iff `parts`
/// is a `1..=(N-1)` prefix of an `N`-part split (`N >= 2`) missing only part
/// `N` (including the single-file `1`-of-`2` case).
pub fn find_target_ggufs_allowing_missing_last(dir: &Path) -> Result<(Vec<PathBuf>, bool)> {
    match find_target_ggufs(dir) {
        Ok(parts) => {
            let missing_last = parts.len() == 1
                && parts[0]
                    .file_name()
                    .and_then(|n| n.to_str())
                    .and_then(split_part)
                    .is_some_and(|(_, number, count)| number == 1 && count == 2);
            Ok((parts, missing_last))
        }
        Err(orig_err) => {
            let Ok(listing) = fs::read_dir(dir) else {
                return Err(orig_err);
            };
            let mut found = Vec::new();
            for entry in listing {
                let Ok(entry) = entry else {
                    return Err(orig_err);
                };
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                {
                    found.push(path);
                }
            }
            if found.len() < 2 {
                return Err(orig_err);
            }
            found.sort();
            let mut parsed = Vec::with_capacity(found.len());
            for path in &found {
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    return Err(orig_err);
                };
                let Some(part) = split_part(name) else {
                    return Err(orig_err);
                };
                parsed.push(part);
            }
            let first_stem = parsed[0].0;
            let expected_count = found.len() as u64 + 1;
            let valid_prefix = parsed
                .iter()
                .enumerate()
                .all(|(index, (stem, number, count))| {
                    *stem == first_stem && *number == index as u64 + 1 && *count == expected_count
                });
            if valid_prefix {
                Ok((found, true))
            } else {
                Err(orig_err)
            }
        }
    }
}

pub fn file_identity(
    path: &Path,
    header: &GgufFile,
    meta: &fs::Metadata,
) -> Result<GgufFileIdentity> {
    let canonical = fs::canonicalize(path).map_err(|e| {
        Error::from_reason(format!("Failed to resolve GGUF '{}': {e}", path.display()))
    })?;
    let header_len = usize::try_from(header.data_offset).map_err(|_| {
        Error::from_reason(format!(
            "GGUF '{}' header size {} does not fit in memory",
            canonical.display(),
            header.data_offset
        ))
    })?;
    if header.data_offset > meta.len() {
        return Err(Error::from_reason(format!(
            "GGUF '{}' is truncated: header ends at {} but the file holds {} bytes",
            canonical.display(),
            header.data_offset,
            meta.len()
        )));
    }
    let mut bytes = vec![0u8; header_len];
    fs::File::open(&canonical)
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| {
            Error::from_reason(format!(
                "Failed to read GGUF header '{}': {e}",
                canonical.display()
            ))
        })?;
    Ok(GgufFileIdentity {
        source_identity: source_file_identity_digest(&canonical, meta),
        header_digest: Sha256::digest(&bytes).into(),
        path: canonical,
    })
}
