/**
 * Attachment path resolution, classification, HEIC/audio transcoding, outbound validation,
 * staging into `~/Pictures/Portato/Outbox`, and TTL cleanup for macOS iMessage.
 *
 * Zero regular expressions; all macOS binaries (`sips`, `afconvert`) accept an injectable `ExecFileFn`.
 */

import { createHash, randomUUID } from 'node:crypto';
import {
  chmodSync,
  closeSync,
  constants,
  existsSync,
  fchmodSync,
  fstatSync,
  futimesSync,
  lstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from 'node:fs';
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path';

import { defaultExecFile, type ExecFileFn } from './permissions.js';

export const OUTBOX_MAX_BYTES = 100 * 1024 * 1024;
export const OUTBOX_TTL_MS = 24 * 60 * 60 * 1000;
export const OUTBOX_FILE_PREFIX = 'portato-imsg-outbox-';
const OUTBOX_SEGMENTS = ['Pictures', 'Portato', 'Outbox'] as const;
const READ_CHUNK_BYTES = 64 * 1024;
const OPEN_SOURCE_FLAGS = constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0);
const OPEN_STAGED_FLAGS = constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0);

export interface OutboxManifestEntry {
  name: string;
  stagedAt: number;
}

export type AttachmentKind = 'image' | 'audio' | 'video' | 'document' | 'other';

export interface AttachmentClassification {
  kind: AttachmentKind;
  needsHeicTranscode: boolean;
  needsAudioTranscode: boolean;
}

export type AttachmentValidationResult =
  | { ok: true; path: string; size: number; name: string; sha256: string }
  | { ok: false; reason: string };

export interface StagedOutboundAttachment {
  stagedPath: string;
  name: string;
  size: number;
  sha256: string;
  cleanup: () => void;
}

const IMAGE_EXTS = new Set([
  '.jpg',
  '.jpeg',
  '.png',
  '.gif',
  '.webp',
  '.heic',
  '.heif',
  '.bmp',
  '.tiff',
  '.tif',
  '.avif',
]);

const AUDIO_EXTS = new Set(['.caf', '.m4a', '.mp3', '.wav', '.aac', '.ogg', '.opus', '.flac', '.aiff', '.aif', '.amr']);

const VIDEO_EXTS = new Set(['.mov', '.mp4', '.m4v', '.avi', '.mkv', '.webm', '.3gp']);

const DOCUMENT_EXTS = new Set([
  '.pdf',
  '.txt',
  '.md',
  '.csv',
  '.json',
  '.doc',
  '.docx',
  '.xls',
  '.xlsx',
  '.ppt',
  '.pptx',
  '.pages',
  '.numbers',
  '.key',
  '.rtf',
]);

function hasParentSegment(raw: string): boolean {
  const normalizedSlashes = raw.split('\\').join('/');
  for (const part of normalizedSlashes.split('/')) {
    if (part === '..') return true;
  }
  return false;
}

/**
 * Resolves a `chat.db` attachment filename into an absolute path.
 * Expands a leading `~/` against `homeDir` and rejects relative paths, NUL bytes, or `..` segments.
 */
export function resolveAttachmentPath(rawFilename: string | null, homeDir: string): string | null {
  if (rawFilename === null || rawFilename === '' || rawFilename.includes('\0')) return null;
  if (hasParentSegment(rawFilename)) return null;

  let expanded: string;
  if (rawFilename.startsWith('~/')) {
    if (homeDir === '' || !isAbsolute(homeDir) || hasParentSegment(homeDir)) return null;
    expanded = join(homeDir, rawFilename.slice(2));
  } else {
    if (!isAbsolute(rawFilename)) return null;
    expanded = rawFilename;
  }

  if (hasParentSegment(expanded)) return null;
  return resolve(expanded);
}

/** Classifies an iMessage attachment by MIME type, UTI, and filename extension without regular expressions. */
export function classifyAttachment(
  mimeType: string | null | undefined,
  uti: string | null | undefined,
  filename: string | null | undefined,
): AttachmentClassification {
  const mime = (mimeType ?? '').trim().toLowerCase();
  const u = (uti ?? '').trim().toLowerCase();
  const ext = filename ? extname(filename.trim()).toLowerCase() : '';

  const isHeic =
    mime === 'image/heic' ||
    mime === 'image/heif' ||
    u === 'public.heic' ||
    u === 'public.heif' ||
    ext === '.heic' ||
    ext === '.heif';

  if (
    isHeic ||
    mime.startsWith('image/') ||
    u.includes('image') ||
    u === 'public.jpeg' ||
    u === 'public.png' ||
    u === 'com.compuserve.gif' ||
    u === 'org.webmproject.webp' ||
    IMAGE_EXTS.has(ext)
  ) {
    return { kind: 'image', needsHeicTranscode: isHeic, needsAudioTranscode: false };
  }

  if (
    mime.startsWith('audio/') ||
    u.includes('audio') ||
    u === 'com.apple.coreaudio-format' ||
    u === 'public.mpeg-4-audio' ||
    AUDIO_EXTS.has(ext)
  ) {
    const alreadyWav =
      mime === 'audio/wav' ||
      mime === 'audio/x-wav' ||
      mime === 'audio/wave' ||
      u === 'com.microsoft.waveform-audio' ||
      ext === '.wav';
    return { kind: 'audio', needsHeicTranscode: false, needsAudioTranscode: !alreadyWav };
  }

  if (
    mime.startsWith('video/') ||
    u.includes('movie') ||
    u.includes('video') ||
    u === 'public.mpeg-4' ||
    u === 'com.apple.quicktime-movie' ||
    VIDEO_EXTS.has(ext)
  ) {
    return { kind: 'video', needsHeicTranscode: false, needsAudioTranscode: false };
  }

  if (
    mime === 'application/pdf' ||
    mime.startsWith('text/') ||
    mime.includes('document') ||
    mime.includes('spreadsheet') ||
    mime.includes('presentation') ||
    mime === 'application/msword' ||
    mime === 'application/rtf' ||
    mime === 'application/json' ||
    u === 'com.adobe.pdf' ||
    u.includes('text') ||
    u.includes('document') ||
    DOCUMENT_EXTS.has(ext)
  ) {
    return { kind: 'document', needsHeicTranscode: false, needsAudioTranscode: false };
  }

  return { kind: 'other', needsHeicTranscode: false, needsAudioTranscode: false };
}

function cacheKeyForFile(srcPath: string): string {
  const st = statSync(srcPath);
  return createHash('sha256').update(`${srcPath}\0${st.mtimeMs}\0${st.size}`).digest('hex');
}

function hasCachedOutput(destPath: string): boolean {
  if (!existsSync(destPath)) return false;
  try {
    const st = statSync(destPath);
    return st.isFile() && st.size > 0;
  } catch {
    return false;
  }
}

/**
 * Transcodes a HEIC/HEIF image into JPEG (max dimension 2000px) using macOS `/usr/bin/sips`,
 * caching by `sha256(path + mtimeMs + size)`.
 */
export async function transcodeHeicToJpeg(
  srcPath: string,
  cacheDir: string,
  execFileFn: ExecFileFn = defaultExecFile,
): Promise<string> {
  const key = cacheKeyForFile(srcPath);
  mkdirSync(cacheDir, { recursive: true, mode: 0o700 });
  const dest = join(cacheDir, `${key}.jpg`);
  if (hasCachedOutput(dest)) return dest;

  await execFileFn(
    '/usr/bin/sips',
    ['-s', 'format', 'jpeg', '--resampleHeightWidthMax', '2000', srcPath, '--out', dest],
    { timeout: 30_000 },
  );
  return dest;
}

/**
 * Transcodes an audio attachment (e.g. `.caf` voice note) into 16kHz mono 16-bit PCM WAV using `/usr/bin/afconvert`,
 * caching by `sha256(path + mtimeMs + size)`.
 */
export async function transcodeAudioToWav16k(
  srcPath: string,
  cacheDir: string,
  execFileFn: ExecFileFn = defaultExecFile,
): Promise<string> {
  const key = cacheKeyForFile(srcPath);
  mkdirSync(cacheDir, { recursive: true, mode: 0o700 });
  const dest = join(cacheDir, `${key}.wav`);
  if (hasCachedOutput(dest)) return dest;

  await execFileFn('/usr/bin/afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', srcPath, dest], {
    timeout: 60_000,
  });
  return dest;
}

function writeAllSync(fd: number, chunk: Buffer): void {
  let offset = 0;
  while (offset < chunk.length) {
    const written = writeSync(fd, chunk, offset, chunk.length - offset);
    if (written <= 0) {
      throw new Error('Failed to write staged attachment.');
    }
    offset += written;
  }
}

/**
 * Validates that an outbound attachment path is absolute, not a symlink, readable, a regular file, and within
 * `1..OUTBOX_MAX_BYTES`. Opens the file once with `O_NOFOLLOW`, checks `fstatSync(fd)`, and computes the SHA-256
 * digest directly from that opened file descriptor.
 */
export function validateAttachmentForSend(filePath: string): AttachmentValidationResult {
  if (filePath === '' || filePath.includes('\0') || !isAbsolute(filePath) || hasParentSegment(filePath)) {
    return { ok: false, reason: 'Attachment path must be an absolute path without parent traversal.' };
  }
  let lst;
  try {
    lst = lstatSync(filePath);
  } catch {
    return { ok: false, reason: 'Attachment file does not exist or cannot be inspected.' };
  }
  if (lst.isSymbolicLink()) {
    return { ok: false, reason: 'Attachment cannot be a symbolic link.' };
  }
  if (!lst.isFile()) {
    return { ok: false, reason: 'Attachment must be a regular file.' };
  }
  let fd: number;
  try {
    fd = openSync(filePath, OPEN_SOURCE_FLAGS);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ELOOP') {
      return { ok: false, reason: 'Attachment cannot be a symbolic link.' };
    }
    if (code === 'EACCES' || code === 'EPERM') {
      return { ok: false, reason: 'Attachment file is not readable.' };
    }
    return { ok: false, reason: 'Attachment file does not exist or cannot be inspected.' };
  }
  try {
    const st = fstatSync(fd);
    if (!st.isFile()) {
      return { ok: false, reason: 'Attachment must be a regular file.' };
    }
    if (st.size < 1 || st.size > OUTBOX_MAX_BYTES) {
      return { ok: false, reason: 'Attachment size must be between 1 byte and 100 MB.' };
    }
    const hash = createHash('sha256');
    const buf = Buffer.allocUnsafe(READ_CHUNK_BYTES);
    let total = 0;
    for (;;) {
      const n = readSync(fd, buf, 0, buf.length, null);
      if (n === 0) break;
      total += n;
      if (total > OUTBOX_MAX_BYTES) {
        return { ok: false, reason: 'Attachment size must be between 1 byte and 100 MB.' };
      }
      hash.update(buf.subarray(0, n));
    }
    if (total < 1) {
      return { ok: false, reason: 'Attachment size must be between 1 byte and 100 MB.' };
    }
    return { ok: true, path: filePath, size: total, name: basename(filePath), sha256: hash.digest('hex') };
  } catch {
    return { ok: false, reason: 'Attachment file is not readable.' };
  } finally {
    closeSync(fd);
  }
}

function isSafeFilenameChar(code: number): boolean {
  return (
    (code >= 48 && code <= 57) || // 0-9
    (code >= 65 && code <= 90) || // A-Z
    (code >= 97 && code <= 122) || // a-z
    code === 46 || // .
    code === 45 || // -
    code === 95 // _
  );
}

function sanitizeOutboxName(rawName: string): string {
  let clean = '';
  for (let i = 0; i < rawName.length; i++) {
    const code = rawName.charCodeAt(i);
    clean += isSafeFilenameChar(code) ? rawName[i]! : '_';
  }
  while (clean.startsWith('.')) clean = clean.slice(1);
  if (clean === '') return 'attachment';
  if (clean.length <= 120) return clean;
  const ext = extname(clean);
  if (ext !== '' && ext.length <= 16) {
    return `${clean.slice(0, 120 - ext.length)}${ext}`;
  }
  return clean.slice(0, 120);
}

/** Returns `~/Pictures/Portato/Outbox`, the sandbox-readable folder Messages.app can read staged attachments from. */
export function outboxDir(homeDir: string): string {
  return join(homeDir, 'Pictures', 'Portato', 'Outbox');
}

function isSafeOutboxFilename(name: string): boolean {
  if (!name.startsWith(OUTBOX_FILE_PREFIX) || name.length <= OUTBOX_FILE_PREFIX.length) return false;
  if (name === '.' || name === '..') return false;
  if (name.includes('/') || name.includes('\\') || name.includes('\0')) return false;
  return basename(name) === name;
}

/**
 * Walks each path segment below `baseDir` via `lstatSync` and refuses immediately if any existing component is a
 * symlink or not a real directory. Returns `{ dir, exists }` where `exists` is true only when all segments exist
 * and are real directories.
 */
export function assertRealDirectoryChain(
  baseDir: string,
  segments: readonly string[],
): { dir: string; exists: boolean } {
  let current = baseDir;
  let allExist = true;
  for (const segment of segments) {
    current = join(current, segment);
    if (!allExist) continue;
    let st;
    try {
      st = lstatSync(current);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
        allExist = false;
        continue;
      }
      throw error;
    }
    if (st.isSymbolicLink() || !st.isDirectory()) {
      throw new Error(`Refusing non-directory or symlink path segment: ${segment}`);
    }
  }
  return { dir: current, exists: allExist };
}

function ensureRealOutboxDirectory(homeDir: string): string {
  // Verify all existing segments before creating anything so a symlink anywhere in the chain aborts immediately.
  const initial = assertRealDirectoryChain(homeDir, OUTBOX_SEGMENTS);
  let current = homeDir;
  for (let i = 0; i < OUTBOX_SEGMENTS.length; i++) {
    const seg = OUTBOX_SEGMENTS[i]!;
    current = join(current, seg);
    let st;
    try {
      st = lstatSync(current);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      try {
        mkdirSync(current, { mode: i === 0 ? 0o755 : 0o700 });
      } catch (mkdirErr) {
        if ((mkdirErr as NodeJS.ErrnoException).code !== 'EEXIST') throw mkdirErr;
      }
      st = lstatSync(current);
    }
    if (st.isSymbolicLink() || !st.isDirectory()) {
      throw new Error(`Refusing non-directory or symlink path segment: ${seg}`);
    }
  }
  chmodSync(initial.dir, 0o700);
  return initial.dir;
}

function readOutboxManifest(manifestPath: string): OutboxManifestEntry[] {
  if (!existsSync(manifestPath)) return [];
  try {
    const st = lstatSync(manifestPath);
    if (st.isSymbolicLink() || !st.isFile()) return [];
    const parsed: unknown = JSON.parse(readFileSync(manifestPath, 'utf8'));
    if (typeof parsed !== 'object' || parsed === null || !Array.isArray((parsed as { entries?: unknown }).entries)) {
      return [];
    }
    const rawEntries = (parsed as { entries: unknown[] }).entries;
    const entries: OutboxManifestEntry[] = [];
    for (const item of rawEntries) {
      if (typeof item !== 'object' || item === null) continue;
      const rec = item as { name?: unknown; stagedAt?: unknown };
      if (
        typeof rec.name === 'string' &&
        isSafeOutboxFilename(rec.name) &&
        typeof rec.stagedAt === 'number' &&
        Number.isFinite(rec.stagedAt)
      ) {
        entries.push({ name: rec.name, stagedAt: rec.stagedAt });
      }
    }
    return entries;
  } catch {
    return [];
  }
}

function writeOutboxManifest(manifestPath: string, entries: readonly OutboxManifestEntry[]): void {
  const dir = dirname(manifestPath);
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  chmodSync(dir, 0o700);
  const tmp = `${manifestPath}.${randomUUID()}.tmp`;
  const body = JSON.stringify({ version: 1, entries });
  try {
    writeFileSync(tmp, body, { mode: 0o600, flag: 'wx' });
    chmodSync(tmp, 0o600);
    renameSync(tmp, manifestPath);
  } finally {
    try {
      unlinkSync(tmp);
    } catch {
      // Already renamed or never created.
    }
  }
}

function recordManifestEntry(manifestPath: string, entry: OutboxManifestEntry): void {
  const existing = readOutboxManifest(manifestPath).filter((item) => item.name !== entry.name);
  existing.push(entry);
  writeOutboxManifest(manifestPath, existing);
}

function removeManifestEntry(manifestPath: string, name: string): void {
  if (!existsSync(manifestPath)) return;
  const existing = readOutboxManifest(manifestPath);
  const next = existing.filter((item) => item.name !== name);
  if (next.length !== existing.length) {
    writeOutboxManifest(manifestPath, next);
  }
}

/**
 * Opens an outbound attachment once with `O_NOFOLLOW`, validates `fstatSync(fd)` and byte count against
 * `1..OUTBOX_MAX_BYTES`, verifies `expectedSha256` (when provided) BEFORE touching Outbox, verifies the existing
 * Outbox directory chain via `lstatSync`, records `{ name, stagedAt }` in Portato's private 0600 manifest FIRST (when
 * `manifestPath` is provided) so crashes or manifest write failures never leave orphan files in Outbox, and then
 * writes those exact verified bytes to `~/Pictures/Portato/Outbox/portato-imsg-outbox-<uuid>-<safeName>` with
 * `O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW` (mode 0600). Rolls back both partial staged files and the manifest entry
 * on any write/close error.
 */
export function stageOutboundAttachment(
  filePath: string,
  homeDir: string,
  now?: number,
  manifestPath?: string,
  expectedSha256?: string,
): StagedOutboundAttachment {
  if (filePath === '' || filePath.includes('\0') || !isAbsolute(filePath) || hasParentSegment(filePath)) {
    throw new Error('Attachment path must be an absolute path without parent traversal.');
  }
  const lst = lstatSync(filePath);
  if (lst.isSymbolicLink()) {
    throw new Error('Attachment cannot be a symbolic link.');
  }
  if (!lst.isFile()) {
    throw new Error('Attachment must be a regular file.');
  }

  const chunks: Buffer[] = [];
  let total = 0;
  let sha256: string;
  const srcFd = openSync(filePath, OPEN_SOURCE_FLAGS);
  try {
    const st = fstatSync(srcFd);
    if (!st.isFile()) {
      throw new Error('Attachment must be a regular file.');
    }
    if (st.size < 1 || st.size > OUTBOX_MAX_BYTES) {
      throw new Error('Attachment size must be between 1 byte and 100 MB.');
    }
    const hash = createHash('sha256');
    const buf = Buffer.allocUnsafe(READ_CHUNK_BYTES);
    for (;;) {
      const n = readSync(srcFd, buf, 0, buf.length, null);
      if (n === 0) break;
      total += n;
      if (total > OUTBOX_MAX_BYTES) {
        throw new Error('Attachment size must be between 1 byte and 100 MB.');
      }
      const slice = Buffer.from(buf.subarray(0, n));
      hash.update(slice);
      chunks.push(slice);
    }
    if (total < 1) {
      throw new Error('Attachment size must be between 1 byte and 100 MB.');
    }
    sha256 = hash.digest('hex');
  } finally {
    closeSync(srcFd);
  }

  if (expectedSha256 !== undefined && sha256 !== expectedSha256) {
    throw new Error('Attachment changed after draft approval.');
  }

  const name = basename(filePath);
  const chain = assertRealDirectoryChain(homeDir, OUTBOX_SEGMENTS);
  const safeName = sanitizeOutboxName(name);
  const stagedName = `${OUTBOX_FILE_PREFIX}${randomUUID()}-${safeName}`;
  const stagedPath = join(chain.dir, stagedName);
  const stagedAt = now ?? Date.now();

  if (manifestPath !== undefined) {
    recordManifestEntry(manifestPath, { name: stagedName, stagedAt });
  }

  let destFd: number | null = null;
  let stagedCreated = false;
  try {
    ensureRealOutboxDirectory(homeDir);
    destFd = openSync(stagedPath, OPEN_STAGED_FLAGS, 0o600);
    stagedCreated = true;
    for (const chunk of chunks) {
      writeAllSync(destFd, chunk);
    }
    fchmodSync(destFd, 0o600);
    if (now !== undefined) {
      const sec = now / 1000;
      futimesSync(destFd, sec, sec);
    }
    const fdToClose = destFd;
    destFd = null;
    closeSync(fdToClose);
  } catch (error) {
    if (destFd !== null) {
      try {
        closeSync(destFd);
      } catch {
        // Ignore close failure while unwinding.
      }
      destFd = null;
    }
    if (stagedCreated) {
      try {
        unlinkSync(stagedPath);
      } catch {
        // Best-effort cleanup of partially written staged file.
      }
    }
    if (manifestPath !== undefined) {
      try {
        removeManifestEntry(manifestPath, stagedName);
      } catch {
        // Best-effort rollback of manifest entry on staging failure.
      }
    }
    throw error;
  }

  return {
    stagedPath,
    name,
    size: total,
    sha256,
    cleanup() {
      let cleaned = false;
      try {
        const chain = assertRealDirectoryChain(homeDir, OUTBOX_SEGMENTS);
        if (chain.exists) {
          const st = lstatSync(stagedPath);
          if (st.isFile() && !st.isSymbolicLink()) {
            unlinkSync(stagedPath);
          }
        }
        cleaned = true;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
          cleaned = true;
        } else {
          throw error;
        }
      } finally {
        if (cleaned && manifestPath !== undefined) {
          try {
            removeManifestEntry(manifestPath, stagedName);
          } catch {
            // Best-effort manifest removal on cleanup.
          }
        }
      }
    },
  };
}

/**
 * Removes expired staged files from `~/Pictures/Portato/Outbox` and returns the count removed.
 * Refuses symlinked path segments via `lstatSync`, never touches unrelated user files, and when `manifestPath`
 * is provided only considers files tracked in the private manifest with `OUTBOX_FILE_PREFIX`.
 */
export function sweepOutbox(homeDir: string, now = Date.now(), ttlMs = OUTBOX_TTL_MS, manifestPath?: string): number {
  if (manifestPath !== undefined) {
    if (!existsSync(manifestPath)) return 0;
    const entries = readOutboxManifest(manifestPath);
    if (entries.length === 0) return 0;

    let chain: { dir: string; exists: boolean };
    try {
      chain = assertRealDirectoryChain(homeDir, OUTBOX_SEGMENTS);
    } catch {
      return 0;
    }
    if (!chain.exists) return 0;

    let removed = 0;
    const kept: OutboxManifestEntry[] = [];
    let manifestChanged = false;

    for (const entry of entries) {
      if (!isSafeOutboxFilename(entry.name)) {
        manifestChanged = true;
        continue;
      }
      const full = join(chain.dir, entry.name);
      try {
        const st = lstatSync(full);
        if (st.isSymbolicLink() || !st.isFile()) {
          kept.push(entry);
          continue;
        }
        if (now - entry.stagedAt >= ttlMs) {
          unlinkSync(full);
          removed += 1;
          manifestChanged = true;
        } else {
          kept.push(entry);
        }
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
          manifestChanged = true;
        } else {
          kept.push(entry);
        }
      }
    }

    if (manifestChanged) {
      try {
        writeOutboxManifest(manifestPath, kept);
      } catch {
        // Best-effort manifest update.
      }
    }
    return removed;
  }

  let chain: { dir: string; exists: boolean };
  try {
    chain = assertRealDirectoryChain(homeDir, OUTBOX_SEGMENTS);
  } catch {
    return 0;
  }
  if (!chain.exists) return 0;

  let names: string[];
  try {
    names = readdirSync(chain.dir);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return 0;
    throw error;
  }

  let removed = 0;
  for (const name of names) {
    if (!isSafeOutboxFilename(name)) continue;
    const full = join(chain.dir, name);
    try {
      const st = lstatSync(full);
      if (st.isSymbolicLink() || !st.isFile()) continue;
      if (now - st.mtimeMs >= ttlMs) {
        unlinkSync(full);
        removed += 1;
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        // Ignore individual file errors during best-effort sweep.
      }
    }
  }
  return removed;
}
