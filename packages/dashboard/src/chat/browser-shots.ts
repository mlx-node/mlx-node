/**
 * Sidecar JPEG store for `use_tool` browser screenshot calls (`~/.mlx-node/chat/browser-shots/<conv>/<sha256(callId)>.jpg`).
 *
 * When a model invokes `mlx_browser__browser_screenshot` through `use_tool`, the agent writes a stand-in line
 * (`[image content will be provided separately]`) into `updates.jsonl` instead of the JPEG data URI. Storing the
 * JPEG bytes here lets the live transcript, reloaded sessions, `/api/sessions/:id/pictures/:call/0`, and Export for
 * debug serve the screenshot while keeping the session transcript free of raw base64.
 */

import { createHash, randomUUID } from 'node:crypto';
import {
  chmodSync,
  closeSync,
  constants,
  fstatSync,
  linkSync,
  lstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  rmdirSync,
  rmSync,
  type Stats,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { chmod, lstat, mkdir, open, readdir, rename, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { renameSyncWithWinRetry } from './agent/address-ledger.js';

/** Same 4 MiB cap enforced by `AgentSessionsReader` (`MAX_PICTURE_BYTES`). */
export const MAX_BROWSER_SHOT_BYTES = 4 * 1024 * 1024;

export type BrowserShotRead = { ok: true; bytes: Buffer } | { ok: false; error: 'not-found' | 'too-large' };
export type DeletingShotState = 'live' | 'deleted' | 'unknown';

const ALLOWED_MIME_TYPES: ReadonlySet<string> = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/gif']);
const DELETING_PREFIX = '.deleting-';
const FORK_SNAP_PREFIX = '.fork-snap-';
const WIN_RENAME_RETRY_DELAYS_MS = [10, 25, 50, 100];

/** Single safe path component matching `assertSessionIdShape` (non-empty, not dot-prefixed, no `/`, `\`, or NUL). */
function isSafeConvId(conv: string): boolean {
  if (conv === '' || conv.startsWith('.')) return false;
  for (let i = 0; i < conv.length; i++) {
    const code = conv.charCodeAt(i);
    if (code === 0x2f || code === 0x5c || code === 0x00) return false;
  }
  return true;
}

function isForkSnapshotName(name: string): boolean {
  if (!name.startsWith(FORK_SNAP_PREFIX) || name.length <= FORK_SNAP_PREFIX.length) return false;
  for (let i = 0; i < name.length; i++) {
    const code = name.charCodeAt(i);
    if (code === 0x2f || code === 0x5c || code === 0x00) return false;
  }
  return true;
}

function isAsciiWhitespace(code: number): boolean {
  return code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d;
}

function isBase64DataChar(code: number): boolean {
  return (
    (code >= 0x41 && code <= 0x5a) || // A-Z
    (code >= 0x61 && code <= 0x7a) || // a-z
    (code >= 0x30 && code <= 0x39) || // 0-9
    code === 0x2b || // +
    code === 0x2f // /
  );
}

/** Validates standard base64 (ignoring ASCII whitespace) and decodes up to {@link MAX_BROWSER_SHOT_BYTES}. */
function decodeBase64Bounded(data: string): Buffer | null {
  let dataLen = 0;
  let padCount = 0;
  for (let i = 0; i < data.length; i++) {
    const code = data.charCodeAt(i);
    if (isAsciiWhitespace(code)) continue;
    if (code === 0x3d) {
      padCount += 1;
      if (padCount > 2) return null;
      continue;
    }
    if (padCount > 0 || !isBase64DataChar(code)) return null;
    dataLen += 1;
  }
  if (dataLen === 0) return null;
  if (padCount > 0 ? (dataLen + padCount) % 4 !== 0 : dataLen % 4 === 1) return null;
  const approxBytes = Math.floor((dataLen * 3) / 4);
  if (approxBytes <= 0 || approxBytes > MAX_BROWSER_SHOT_BYTES) return null;
  const buf = Buffer.from(data, 'base64');
  return buf.length > 0 && buf.length <= MAX_BROWSER_SHOT_BYTES ? buf : null;
}

/** Verifies decoded bytes start with the magic header of a raster image matching `mimeType`. */
function hasRasterMagic(bytes: Buffer, mimeType: string): boolean {
  if (mimeType === 'image/jpeg') {
    return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  }
  if (mimeType === 'image/png') {
    return (
      bytes.length >= 8 &&
      bytes[0] === 0x89 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x4e &&
      bytes[3] === 0x47 &&
      bytes[4] === 0x0d &&
      bytes[5] === 0x0a &&
      bytes[6] === 0x1a &&
      bytes[7] === 0x0a
    );
  }
  if (mimeType === 'image/webp') {
    return (
      bytes.length >= 12 &&
      bytes[0] === 0x52 &&
      bytes[1] === 0x49 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x46 &&
      bytes[8] === 0x57 &&
      bytes[9] === 0x45 &&
      bytes[10] === 0x42 &&
      bytes[11] === 0x50
    );
  }
  if (mimeType === 'image/gif') {
    return (
      bytes.length >= 6 &&
      bytes[0] === 0x47 &&
      bytes[1] === 0x49 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x38 &&
      (bytes[4] === 0x37 || bytes[4] === 0x39) &&
      bytes[5] === 0x61
    );
  }
  return false;
}

type LstatCheck = { state: 'missing' } | { state: 'error' } | { state: 'ok'; stat: Stats };

function lstatChecked(path: string): LstatCheck {
  try {
    return { state: 'ok', stat: lstatSync(path) };
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    return code === 'ENOENT' || code === 'ENOTDIR' ? { state: 'missing' } : { state: 'error' };
  }
}

function lstatOrNull(path: string): Stats | null {
  const checked = lstatChecked(path);
  return checked.state === 'ok' ? checked.stat : null;
}

function isRealDir(path: string): boolean {
  const st = lstatOrNull(path);
  return st !== null && st.isDirectory() && !st.isSymbolicLink();
}

function ensurePrivateDir(path: string): boolean {
  const existing = lstatOrNull(path);
  if (existing !== null) {
    if (!existing.isDirectory() || existing.isSymbolicLink()) return false;
    try {
      chmodSync(path, 0o700);
    } catch {
      // Best effort on platforms that do not apply POSIX modes.
    }
    return true;
  }
  try {
    mkdirSync(path, { recursive: true, mode: 0o700 });
    chmodSync(path, 0o700);
  } catch {
    return false;
  }
  return isRealDir(path);
}

function writeBufferAtomic(convDir: string, fileName: string, bytes: Buffer): boolean {
  const target = join(convDir, fileName);
  const tmp = join(convDir, `.${fileName}.${randomUUID()}.tmp`);
  try {
    writeFileSync(tmp, bytes, { mode: 0o600, flag: 'wx' });
    try {
      chmodSync(tmp, 0o600);
    } catch {
      // Best effort on platforms that do not apply POSIX modes.
    }
    renameSyncWithWinRetry(tmp, target);
    return true;
  } catch {
    try {
      unlinkSync(tmp);
    } catch {
      // Already gone or never created.
    }
    return false;
  }
}

function readRegularBounded(filePath: string): BrowserShotRead {
  const st = lstatOrNull(filePath);
  if (st === null || !st.isFile() || st.isSymbolicLink() || st.size <= 0) {
    return { ok: false, error: 'not-found' };
  }
  if (st.size > MAX_BROWSER_SHOT_BYTES) return { ok: false, error: 'too-large' };
  let fd: number;
  try {
    fd = openSync(filePath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  } catch {
    return { ok: false, error: 'not-found' };
  }
  try {
    const fst = fstatSync(fd);
    if (!fst.isFile() || fst.size <= 0) return { ok: false, error: 'not-found' };
    if (fst.size > MAX_BROWSER_SHOT_BYTES) return { ok: false, error: 'too-large' };
    const bytes = readFileSync(fd);
    if (bytes.length <= 0) return { ok: false, error: 'not-found' };
    if (bytes.length > MAX_BROWSER_SHOT_BYTES) return { ok: false, error: 'too-large' };
    return { ok: true, bytes };
  } catch {
    return { ok: false, error: 'not-found' };
  } finally {
    try {
      closeSync(fd);
    } catch {
      // Ignore close failure.
    }
  }
}

/** SHA-256 hex digest of `toolCallId`, used as the sidecar filename stem. */
export function browserShotHash(toolCallId: string): string {
  return createHash('sha256').update(toolCallId, 'utf8').digest('hex');
}

/**
 * Decodes and validates a browser screenshot, writes it atomically to `<dir>/<conv>/<sha256(toolCallId)>.jpg`
 * (dir `0700`, file `0600`), and returns its decoded byte length, or `null` if invalid or failed.
 */
export function writeBrowserShot(
  dir: string,
  conv: string,
  toolCallId: string,
  image: { mimeType: string; data: string },
): number | null {
  if (!isSafeConvId(conv) || toolCallId === '') return null;
  const mime = image.mimeType.toLowerCase();
  if (!ALLOWED_MIME_TYPES.has(mime)) return null;
  const bytes = decodeBase64Bounded(image.data);
  if (bytes === null || !hasRasterMagic(bytes, mime)) return null;
  if (!ensurePrivateDir(dir)) return null;
  const convDir = join(dir, conv);
  if (!ensurePrivateDir(convDir)) return null;
  const fileName = `${browserShotHash(toolCallId)}.jpg`;
  return writeBufferAtomic(convDir, fileName, bytes) ? bytes.length : null;
}

/** Regular non-symlink sidecar screenshot size in bytes (`> 0 && <= MAX_BROWSER_SHOT_BYTES`), or `null`. */
export function statBrowserShot(dir: string, conv: string, toolCallId: string): number | null {
  if (!isSafeConvId(conv) || toolCallId === '') return null;
  if (!isRealDir(dir)) return null;
  const convDir = join(dir, conv);
  if (!isRealDir(convDir)) return null;
  const st = lstatOrNull(join(convDir, `${browserShotHash(toolCallId)}.jpg`));
  if (st === null || !st.isFile() || st.isSymbolicLink()) return null;
  return st.size > 0 && st.size <= MAX_BROWSER_SHOT_BYTES ? st.size : null;
}

/** Reads a sidecar screenshot with `too-large` vs `not-found` distinction for the HTTP picture route. */
export function readBrowserShotChecked(dir: string, conv: string, toolCallId: string): BrowserShotRead {
  if (!isSafeConvId(conv) || toolCallId === '') return { ok: false, error: 'not-found' };
  if (!isRealDir(dir)) return { ok: false, error: 'not-found' };
  const convDir = join(dir, conv);
  if (!isRealDir(convDir)) return { ok: false, error: 'not-found' };
  return readRegularBounded(join(convDir, `${browserShotHash(toolCallId)}.jpg`));
}

/** Reads a regular non-symlink sidecar screenshot (`<= MAX_BROWSER_SHOT_BYTES`), or `null`. */
export function readBrowserShot(dir: string, conv: string, toolCallId: string): Buffer | null {
  const result = readBrowserShotChecked(dir, conv, toolCallId);
  return result.ok ? result.bytes : null;
}

/**
 * Removes all sidecar screenshots for `conv` (best effort; never follows a symlink directory).
 * Returns true ONLY when `<dir>/<conv>` is confirmed absent (`ENOENT`), false on any permission or I/O error.
 */
export function removeBrowserShots(dir: string, conv: string): boolean {
  if (!isSafeConvId(conv)) return true;
  const dirCheck = lstatChecked(dir);
  if (dirCheck.state === 'missing') return true;
  if (dirCheck.state === 'error') return false;
  if (!dirCheck.stat.isDirectory() || dirCheck.stat.isSymbolicLink()) return true;
  const convDir = join(dir, conv);
  const convCheck = lstatChecked(convDir);
  if (convCheck.state === 'missing') return true;
  if (convCheck.state === 'error') return false;
  try {
    if (convCheck.stat.isSymbolicLink()) unlinkSync(convDir);
    else rmSync(convDir, { recursive: true, force: true });
    return lstatChecked(convDir).state === 'missing';
  } catch {
    return false;
  }
}

function deletingMarkerPath(dir: string, conv: string): string {
  return join(dir, `${DELETING_PREFIX}${conv}`);
}

/**
 * Records a durable `.deleting-<conv>` marker before deleting a conversation so a crash or failed folder removal
 * cannot silently orphan `<dir>/<conv>` screenshots. Returns true when a marker was created or already present.
 */
export function markBrowserShotsDeleting(dir: string, conv: string): boolean {
  if (!isSafeConvId(conv) || !isRealDir(dir)) return false;
  if (lstatOrNull(join(dir, conv)) === null) return false;
  const marker = deletingMarkerPath(dir, conv);
  const existing = lstatOrNull(marker);
  if (existing !== null) return existing.isFile() && !existing.isSymbolicLink();
  try {
    writeFileSync(marker, '', { mode: 0o600, flag: 'wx' });
    try {
      chmodSync(marker, 0o600);
    } catch {
      // Best effort on platforms that do not apply POSIX modes.
    }
    return true;
  } catch {
    const raced = lstatOrNull(marker);
    return raced !== null && raced.isFile() && !raced.isSymbolicLink();
  }
}

/** Clears `.deleting-<conv>` when deletion failed while the conversation still exists on disk. */
export function unmarkBrowserShotsDeleting(dir: string, conv: string): void {
  if (!isSafeConvId(conv) || !isRealDir(dir)) return;
  const marker = deletingMarkerPath(dir, conv);
  const st = lstatOrNull(marker);
  if (st === null || !st.isFile() || st.isSymbolicLink()) return;
  try {
    unlinkSync(marker);
  } catch {
    // Best effort cleanup.
  }
}

/**
 * Removes `<dir>/<conv>` and clears `.deleting-<conv>` only once `<dir>/<conv>` is confirmed gone.
 * Leaves the marker behind on removal failure so a subsequent startup sweep retries cleanup.
 */
export function finishBrowserShotsDelete(dir: string, conv: string): boolean {
  if (!isSafeConvId(conv)) return true;
  if (!removeBrowserShots(dir, conv)) return false;
  unmarkBrowserShotsDeleting(dir, conv);
  return true;
}

/**
 * Finishes any `.deleting-<conv>` screenshot removals left behind by an interrupted or failed delete.
 * `classify` distinguishes `'live'` (session still on disk — clear stale marker, keep shots), `'deleted'` (confirmed
 * absent — delete shots and clear marker), and `'unknown'` (incomplete/unreadable scan — keep both for retry).
 */
export function sweepDeletingBrowserShots(dir: string, classify?: (conv: string) => DeletingShotState): void {
  if (!isRealDir(dir)) return;
  let entries;
  try {
    entries = readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const entry of entries) {
    if (entry.name.startsWith(FORK_SNAP_PREFIX) && isForkSnapshotName(entry.name)) {
      removeBrowserShotSnapshot(dir, entry.name);
      continue;
    }
    if (!entry.name.startsWith(DELETING_PREFIX)) continue;
    if (entry.isSymbolicLink() || !entry.isFile()) continue;
    const conv = entry.name.slice(DELETING_PREFIX.length);
    if (!isSafeConvId(conv)) continue;
    const state = classify?.(conv) ?? 'deleted';
    if (state === 'live') unmarkBrowserShotsDeleting(dir, conv);
    else if (state === 'deleted') finishBrowserShotsDelete(dir, conv);
  }
}

/**
 * Synchronously snapshots regular non-symlink `.jpg` sidecars of `sourceConv` into a private `.fork-snap-<uuid>`
 * folder (using same-directory hard links with atomic-copy fallback) so a timed-out fork (`agent-slow`) keeps access
 * to its source screenshots even if the user rewinds or deletes `sourceConv` before the late reply lands.
 */
export function snapshotBrowserShots(dir: string, sourceConv: string): string | null {
  if (!isSafeConvId(sourceConv) || !isRealDir(dir)) return null;
  const srcDir = join(dir, sourceConv);
  if (!isRealDir(srcDir)) return null;
  let entries;
  try {
    entries = readdirSync(srcDir, { withFileTypes: true });
  } catch {
    return null;
  }
  const snapName = `${FORK_SNAP_PREFIX}${randomUUID()}`;
  const snapDir = join(dir, snapName);
  let snapReady = false;
  let count = 0;
  for (const entry of entries) {
    if (!entry.name.endsWith('.jpg')) continue;
    const srcPath = join(srcDir, entry.name);
    const st = lstatOrNull(srcPath);
    if (st === null || !st.isFile() || st.isSymbolicLink() || st.size <= 0 || st.size > MAX_BROWSER_SHOT_BYTES) {
      continue;
    }
    if (!snapReady) {
      if (!ensurePrivateDir(snapDir)) return null;
      snapReady = true;
    }
    const dstPath = join(snapDir, entry.name);
    try {
      linkSync(srcPath, dstPath);
      count += 1;
    } catch {
      const read = readRegularBounded(srcPath);
      if (read.ok && writeBufferAtomic(snapDir, entry.name, read.bytes)) count += 1;
    }
  }
  if (count === 0) {
    if (snapReady) removeBrowserShotSnapshot(dir, snapName);
    return null;
  }
  return snapName;
}

/** Removes a `.fork-snap-<uuid>` directory created by {@link snapshotBrowserShots}. */
export function removeBrowserShotSnapshot(dir: string, snapName: string): void {
  if (!isForkSnapshotName(snapName) || !isRealDir(dir)) return;
  const snapDir = join(dir, snapName);
  const st = lstatOrNull(snapDir);
  if (st === null) return;
  try {
    if (st.isSymbolicLink()) unlinkSync(snapDir);
    else rmSync(snapDir, { recursive: true, force: true });
  } catch {
    // Best effort cleanup; next startup sweeps leftover `.fork-snap-*` folders.
  }
}

/** Lists the `.jpg` sidecar filenames currently in `<dir>/<conv>` (empty set when missing or unsafe). */
export function listBrowserShotFiles(dir: string, conv: string): Set<string> {
  const files = new Set<string>();
  if (!isSafeConvId(conv) || !isRealDir(dir)) return files;
  const convDir = join(dir, conv);
  if (!isRealDir(convDir)) return files;
  let entries;
  try {
    entries = readdirSync(convDir, { withFileTypes: true });
  } catch {
    return files;
  }
  for (const entry of entries) {
    if (entry.name.endsWith('.jpg')) files.add(entry.name);
  }
  return files;
}

/**
 * Removes `<hash>.jpg` files in `<dir>/<conv>` whose call id is not in `keepCallIds`, optionally restricted to
 * `onlyFiles` (e.g. a pre-rewind snapshot so concurrent next-turn screenshots are never deleted).
 */
export function pruneBrowserShots(
  dir: string,
  conv: string,
  keepCallIds: ReadonlySet<string>,
  onlyFiles?: ReadonlySet<string>,
): void {
  if (!isSafeConvId(conv) || !isRealDir(dir)) return;
  const convDir = join(dir, conv);
  if (!isRealDir(convDir)) return;
  const keepFiles = new Set<string>();
  for (const callId of keepCallIds) {
    if (callId !== '') keepFiles.add(`${browserShotHash(callId)}.jpg`);
  }
  let entries;
  try {
    entries = readdirSync(convDir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const entry of entries) {
    if (!entry.name.endsWith('.jpg') || keepFiles.has(entry.name)) continue;
    if (onlyFiles !== undefined && !onlyFiles.has(entry.name)) continue;
    try {
      unlinkSync(join(convDir, entry.name));
    } catch {
      // Best effort cleanup.
    }
  }
  try {
    if (readdirSync(convDir).length === 0) rmdirSync(convDir);
  } catch {
    // Best effort cleanup.
  }
}

async function lstatOrNullAsync(path: string): Promise<Stats | null> {
  try {
    return await lstat(path);
  } catch {
    return null;
  }
}

async function isRealDirAsync(path: string): Promise<boolean> {
  const st = await lstatOrNullAsync(path);
  return st !== null && st.isDirectory() && !st.isSymbolicLink();
}

async function ensurePrivateDirAsync(path: string): Promise<boolean> {
  const existing = await lstatOrNullAsync(path);
  if (existing !== null) {
    if (!existing.isDirectory() || existing.isSymbolicLink()) return false;
    await chmod(path, 0o700).catch(() => {});
    return true;
  }
  try {
    await mkdir(path, { recursive: true, mode: 0o700 });
    await chmod(path, 0o700).catch(() => {});
  } catch {
    return false;
  }
  return isRealDirAsync(path);
}

async function renameWithWinRetryAsync(from: string, to: string): Promise<void> {
  if (process.platform !== 'win32') {
    await rename(from, to);
    return;
  }
  for (let attempt = 0; ; attempt += 1) {
    try {
      await rename(from, to);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      const delayMs = WIN_RENAME_RETRY_DELAYS_MS[attempt];
      if (delayMs === undefined || (code !== 'EPERM' && code !== 'EACCES' && code !== 'EBUSY')) throw error;
      await new Promise<void>((resolve) => setTimeout(resolve, delayMs));
    }
  }
}

async function writeBufferAtomicAsync(convDir: string, fileName: string, bytes: Buffer): Promise<boolean> {
  const target = join(convDir, fileName);
  const tmp = join(convDir, `.${fileName}.${randomUUID()}.tmp`);
  try {
    await writeFile(tmp, bytes, { mode: 0o600, flag: 'wx' });
    await chmod(tmp, 0o600).catch(() => {});
    await renameWithWinRetryAsync(tmp, target);
    return true;
  } catch {
    await unlink(tmp).catch(() => {});
    return false;
  }
}

async function readRegularBoundedAsync(filePath: string): Promise<BrowserShotRead> {
  const st = await lstatOrNullAsync(filePath);
  if (st === null || !st.isFile() || st.isSymbolicLink() || st.size <= 0) {
    return { ok: false, error: 'not-found' };
  }
  if (st.size > MAX_BROWSER_SHOT_BYTES) return { ok: false, error: 'too-large' };
  let fh;
  try {
    fh = await open(filePath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  } catch {
    return { ok: false, error: 'not-found' };
  }
  try {
    const fst = await fh.stat();
    if (!fst.isFile() || fst.size <= 0) return { ok: false, error: 'not-found' };
    if (fst.size > MAX_BROWSER_SHOT_BYTES) return { ok: false, error: 'too-large' };
    const bytes = await fh.readFile();
    if (bytes.length <= 0) return { ok: false, error: 'not-found' };
    if (bytes.length > MAX_BROWSER_SHOT_BYTES) return { ok: false, error: 'too-large' };
    return { ok: true, bytes };
  } catch {
    return { ok: false, error: 'not-found' };
  } finally {
    await fh.close().catch(() => {});
  }
}

/** Copies regular non-symlink `.jpg` sidecars from `fromConv` to `toConv` one file at a time (filtered by `keepCallIds`). */
export function copyBrowserShots(
  dir: string,
  fromConv: string,
  toConv: string,
  keepCallIds?: ReadonlySet<string>,
): void {
  if (!isSafeConvId(fromConv) || !isSafeConvId(toConv) || fromConv === toConv) return;
  if (!isRealDir(dir)) return;
  const srcDir = join(dir, fromConv);
  if (!isRealDir(srcDir)) return;
  let keepFiles: Set<string> | null = null;
  if (keepCallIds !== undefined) {
    keepFiles = new Set<string>();
    for (const callId of keepCallIds) {
      if (callId !== '') keepFiles.add(`${browserShotHash(callId)}.jpg`);
    }
    if (keepFiles.size === 0) return;
  }
  let entries;
  try {
    entries = readdirSync(srcDir, { withFileTypes: true });
  } catch {
    return;
  }
  const dstDir = join(dir, toConv);
  let dstReady = false;
  for (const entry of entries) {
    if (!entry.name.endsWith('.jpg')) continue;
    if (keepFiles !== null && !keepFiles.has(entry.name)) continue;
    const read = readRegularBounded(join(srcDir, entry.name));
    if (!read.ok) continue;
    if (!dstReady) {
      if (!ensurePrivateDir(dstDir)) return;
      dstReady = true;
    }
    writeBufferAtomic(dstDir, entry.name, read.bytes);
  }
}

/**
 * Asynchronously copies regular non-symlink `.jpg` sidecars one file at a time without blocking the event loop.
 * When `shouldContinue` is provided, checks it before creating/writing each file and once after the final write; if
 * it returns false (e.g. the target session was deleted concurrently), removes any written sidecars (leaving a
 * `.deleting-<toConv>` marker if cleanup fails) and returns false.
 */
export async function copyBrowserShotsAsync(
  dir: string,
  fromConv: string,
  toConv: string,
  keepCallIds?: ReadonlySet<string>,
  shouldContinue?: () => boolean | Promise<boolean>,
): Promise<boolean> {
  if ((!isSafeConvId(fromConv) && !isForkSnapshotName(fromConv)) || !isSafeConvId(toConv) || fromConv === toConv) {
    return true;
  }
  if (!(await isRealDirAsync(dir))) return true;
  const srcDir = join(dir, fromConv);
  if (!(await isRealDirAsync(srcDir))) return true;
  let keepFiles: Set<string> | null = null;
  if (keepCallIds !== undefined) {
    keepFiles = new Set<string>();
    for (const callId of keepCallIds) {
      if (callId !== '') keepFiles.add(`${browserShotHash(callId)}.jpg`);
    }
    if (keepFiles.size === 0) return true;
  }
  let entries;
  try {
    entries = await readdir(srcDir, { withFileTypes: true });
  } catch {
    return true;
  }
  const dstDir = join(dir, toConv);
  let dstReady = false;
  const abortCleanup = (): false => {
    if (dstReady || lstatOrNull(dstDir) !== null) {
      markBrowserShotsDeleting(dir, toConv);
      finishBrowserShotsDelete(dir, toConv);
    }
    return false;
  };
  for (const entry of entries) {
    if (!entry.name.endsWith('.jpg')) continue;
    if (keepFiles !== null && !keepFiles.has(entry.name)) continue;
    const read = await readRegularBoundedAsync(join(srcDir, entry.name));
    if (!read.ok) continue;
    if (shouldContinue !== undefined && !(await shouldContinue())) return abortCleanup();
    if (!dstReady) {
      if (!(await ensurePrivateDirAsync(dstDir))) return true;
      dstReady = true;
    }
    await writeBufferAtomicAsync(dstDir, entry.name, read.bytes);
  }
  if (dstReady && shouldContinue !== undefined && !(await shouldContinue())) return abortCleanup();
  return true;
}
