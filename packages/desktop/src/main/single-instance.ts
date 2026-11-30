/**
 * Single-instance version handoff and legacy-owner detection.
 *
 * Pure Node builtins only (no `electron`, no `@mlx-node/*` workspace imports) so
 * every rule is unit-tested in plain Node and MAIN's addon-free import graph
 * stays pinned.
 */

import {
  closeSync,
  fstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  realpathSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { open, realpath, stat, type FileHandle } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';

export const SINGLE_INSTANCE_PROTOCOL = 1;
export const INSTANCE_OWNER_PREFIX = 'instance-';
export const INSTANCE_OWNER_SUFFIX = '.json';
export const MAX_MANIFEST_BYTES = 64 * 1024;
export const HANDOFF_VALIDATE_TIMEOUT_MS = 1_500;

const DESKTOP_PACKAGE_NAME = '@mlx-node/desktop';
const SEMVER_PATTERN =
  /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$/;
const DIGITS_ONLY = /^\d+$/;
const INSTANCE_OWNER_FILENAME_PATTERN = /^instance-(\d+)-(\d+)\.json$/;
const LEDGER_FILENAME_PATTERN = /^main-(\d+)-(\d+)\.1\.jsonl$/;
const WINDOWS_APPS_SEGMENT = /[\\/]windowsapps[\\/]/i;

export interface SingleInstancePayload {
  protocol: typeof SINGLE_INSTANCE_PROTOCOL;
  version: string;
  execPath: string;
  pid: number;
  windowsStore: boolean;
  smoke?: boolean;
}

export interface InstanceOwnerRecord {
  protocol: typeof SINGLE_INSTANCE_PROTOCOL;
  version: string;
  execPath: string;
  pid: number;
  windowsStore: boolean;
  startedAt: number;
}

export interface ParsedSemver {
  major: number;
  minor: number;
  patch: number;
  prerelease: readonly string[];
  build: readonly string[];
}

export interface HandoffTarget {
  execPath: string;
  version: string;
  size: number;
  mtimeMs: number;
}

export type SecondInstanceDecision = { action: 'activate' } | ({ action: 'handoff' } & HandoffTarget);

export type LockLossDecision =
  | { action: 'exit-silent' }
  | { action: 'warn-older-running'; runningVersion: string | null };

export function parseSemver(version: string): ParsedSemver | null {
  const match = SEMVER_PATTERN.exec(version);
  if (match === null) return null;

  const major = Number(match[1]);
  const minor = Number(match[2]);
  const patch = Number(match[3]);
  if (!Number.isSafeInteger(major) || !Number.isSafeInteger(minor) || !Number.isSafeInteger(patch)) {
    return null;
  }

  const prerelease = match[4] === undefined ? [] : match[4].split('.');
  for (const ident of prerelease) {
    // SemVer 2.0.0 §9: numeric prerelease identifiers must not include leading zeros.
    if (DIGITS_ONLY.test(ident) && ident.length > 1 && ident.startsWith('0')) {
      return null;
    }
  }

  const build = match[5] === undefined ? [] : match[5].split('.');
  return { major, minor, patch, prerelease, build };
}

/**
 * Compare two SemVer 2.0.0 strings.
 * Returns `-1`, `0`, or `1`, or `null` if either version cannot be parsed (fail closed).
 */
export function compareVersions(a: string, b: string): number | null {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (pa === null || pb === null) return null;

  if (pa.major !== pb.major) return pa.major < pb.major ? -1 : 1;
  if (pa.minor !== pb.minor) return pa.minor < pb.minor ? -1 : 1;
  if (pa.patch !== pb.patch) return pa.patch < pb.patch ? -1 : 1;

  const aPre = pa.prerelease;
  const bPre = pb.prerelease;
  if (aPre.length === 0 && bPre.length === 0) return 0;
  // Release has higher precedence than prerelease.
  if (aPre.length === 0) return 1;
  if (bPre.length === 0) return -1;

  const len = Math.min(aPre.length, bPre.length);
  for (let i = 0; i < len; i += 1) {
    const ai = aPre[i]!;
    const bi = bPre[i]!;
    if (ai === bi) continue;

    const aNum = DIGITS_ONLY.test(ai);
    const bNum = DIGITS_ONLY.test(bi);
    if (aNum && bNum) {
      const diff = Number(ai) - Number(bi);
      if (diff !== 0) return diff < 0 ? -1 : 1;
    } else if (aNum !== bNum) {
      // SemVer 2.0.0 §11.4.3: numeric identifiers always have lower precedence than non-numeric.
      return aNum ? -1 : 1;
    } else {
      return ai < bi ? -1 : 1;
    }
  }

  if (aPre.length !== bPre.length) return aPre.length < bPre.length ? -1 : 1;
  return 0;
}

export function parseSingleInstancePayload(data: unknown): SingleInstancePayload | null {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) return null;
  const raw = data as Record<string, unknown>;
  if (raw.protocol !== SINGLE_INSTANCE_PROTOCOL) return null;
  if (typeof raw.version !== 'string' || raw.version.length === 0) return null;
  if (typeof raw.execPath !== 'string' || raw.execPath.length === 0) return null;
  if (typeof raw.pid !== 'number' || !Number.isSafeInteger(raw.pid) || raw.pid <= 0) return null;
  if (typeof raw.windowsStore !== 'boolean') return null;
  if (raw.smoke !== undefined && typeof raw.smoke !== 'boolean') return null;

  return {
    protocol: SINGLE_INSTANCE_PROTOCOL,
    version: raw.version,
    execPath: raw.execPath,
    pid: raw.pid,
    windowsStore: raw.windowsStore,
    ...(raw.smoke !== undefined ? { smoke: raw.smoke } : {}),
  };
}

export function instanceOwnerPath(userDataDir: string, pid: number, startedAt: number): string {
  return join(userDataDir, `${INSTANCE_OWNER_PREFIX}${pid}-${startedAt}${INSTANCE_OWNER_SUFFIX}`);
}

function readInstanceOwnerFile(filePath: string): InstanceOwnerRecord | null {
  let rawText: string;
  try {
    rawText = readFileSync(filePath, 'utf8');
  } catch {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const raw = parsed as Record<string, unknown>;
  if (raw.protocol !== SINGLE_INSTANCE_PROTOCOL) return null;
  if (typeof raw.version !== 'string' || raw.version.length === 0) return null;
  if (typeof raw.execPath !== 'string' || raw.execPath.length === 0) return null;
  if (typeof raw.pid !== 'number' || !Number.isSafeInteger(raw.pid) || raw.pid <= 0) return null;
  if (typeof raw.windowsStore !== 'boolean') return null;
  if (typeof raw.startedAt !== 'number' || !Number.isFinite(raw.startedAt) || raw.startedAt < 0) return null;

  return {
    protocol: SINGLE_INSTANCE_PROTOCOL,
    version: raw.version,
    execPath: raw.execPath,
    pid: raw.pid,
    windowsStore: raw.windowsStore,
    startedAt: raw.startedAt,
  };
}

/**
 * Persist the single-instance lock owner metadata synchronously into a uniquely
 * named per-owner file (`instance-<pid>-<startedAt>.json`), then sweep any stale
 * `instance-*.json` files whose PIDs are no longer alive.
 */
export function writeInstanceOwner(
  userDataDir: string,
  record: InstanceOwnerRecord,
  deps?: { isPidAlive?: (pid: number) => boolean },
): string {
  mkdirSync(userDataDir, { recursive: true });
  const target = instanceOwnerPath(userDataDir, record.pid, record.startedAt);
  const body = JSON.stringify(record);
  const tmp = `${target}.${String(process.pid)}.tmp`;
  try {
    writeFileSync(tmp, body, 'utf8');
    renameSync(tmp, target);
  } catch (error) {
    try {
      unlinkSync(tmp);
    } catch {
      // Best-effort cleanup of temp file.
    }
    const code = (error as NodeJS.ErrnoException | null)?.code;
    if (code === 'EPERM' || code === 'EACCES' || code === 'EBUSY') {
      writeFileSync(target, body, 'utf8');
    } else {
      throw error;
    }
  }

  const targetName = basename(target);
  const alive = deps?.isPidAlive ?? isPidAlive;
  try {
    for (const name of readdirSync(userDataDir)) {
      if (name === targetName) continue;
      const match = INSTANCE_OWNER_FILENAME_PATTERN.exec(name);
      if (match === null) continue;
      const filePath = join(userDataDir, name);
      const other = readInstanceOwnerFile(filePath);
      const otherPid = other?.pid ?? Number(match[1]);
      if (!Number.isSafeInteger(otherPid) || otherPid <= 0 || !alive(otherPid)) {
        try {
          unlinkSync(filePath);
        } catch {
          // Best-effort cleanup of stale crash files.
        }
      }
    }
  } catch {
    // Best-effort sweep must never fail owner registration.
  }

  return target;
}

/** Unlink only this owner's uniquely named record file (never touches any successor's file). */
export function removeInstanceOwnerFile(filePath: string): void {
  try {
    unlinkSync(filePath);
  } catch {
    // Already removed or inaccessible during teardown.
  }
}

/**
 * Scan `userDataDir` for per-owner `instance-<pid>-<startedAt>.json` files, returning
 * the newest live record whose PID is not `excludePid` (or `null` if none are live).
 */
export function readLiveInstanceOwner(
  userDataDir: string,
  excludePid: number,
  deps?: { isPidAlive?: (pid: number) => boolean },
): InstanceOwnerRecord | null {
  let names: string[];
  try {
    names = readdirSync(userDataDir);
  } catch {
    return null;
  }

  const alive = deps?.isPidAlive ?? isPidAlive;
  let newest: InstanceOwnerRecord | null = null;
  for (const name of names) {
    if (!INSTANCE_OWNER_FILENAME_PATTERN.test(name)) continue;
    const record = readInstanceOwnerFile(join(userDataDir, name));
    if (record === null) continue;
    if (record.pid === excludePid || !alive(record.pid)) continue;
    if (
      newest === null ||
      record.startedAt > newest.startedAt ||
      (record.startedAt === newest.startedAt && record.pid > newest.pid)
    ) {
      newest = record;
    }
  }

  return newest;
}

export function isPidAlive(pid: number): boolean {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException | null)?.code === 'EPERM';
  }
}

function hasExpectedExecutableName(execPath: string, platform: NodeJS.Platform): boolean {
  const base = basename(execPath);
  if (platform === 'win32') return base.toLowerCase() === 'portato.exe';
  if (platform === 'darwin') return base === 'Portato';
  if (platform === 'linux') return base === 'portato' || base === 'Portato';
  return false;
}

function manifestPathForExecutable(canonicalExecPath: string, platform: NodeJS.Platform): string {
  return platform === 'darwin'
    ? resolve(dirname(canonicalExecPath), '..', 'Resources', 'app', 'package.json')
    : join(dirname(canonicalExecPath), 'resources', 'app', 'package.json');
}

function parseDesktopManifestVersion(rawText: string): string | null {
  let manifest: unknown;
  try {
    manifest = JSON.parse(rawText);
  } catch {
    return null;
  }
  if (typeof manifest !== 'object' || manifest === null || Array.isArray(manifest)) return null;
  const record = manifest as { name?: unknown; version?: unknown };
  if (
    record.name !== DESKTOP_PACKAGE_NAME ||
    typeof record.version !== 'string' ||
    parseSemver(record.version) === null
  ) {
    return null;
  }
  return record.version;
}

function readBoundedUtf8Sync(filePath: string, maxBytes: number): string | null {
  let fd: number | undefined;
  try {
    fd = openSync(filePath, 'r');
    const fileStat = fstatSync(fd);
    if (!fileStat.isFile() || fileStat.size > maxBytes) return null;
    const buf = Buffer.allocUnsafe(fileStat.size + 1);
    let offset = 0;
    while (offset < buf.length) {
      const bytesRead = readSync(fd, buf, offset, buf.length - offset, null);
      if (bytesRead === 0) break;
      offset += bytesRead;
    }
    if (offset > maxBytes || offset > fileStat.size) return null;
    return buf.subarray(0, offset).toString('utf8');
  } catch {
    return null;
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd);
      } catch {
        // Ignore close errors.
      }
    }
  }
}

async function readBoundedUtf8Async(filePath: string, maxBytes: number): Promise<string | null> {
  let handle: FileHandle | undefined;
  try {
    handle = await open(filePath, 'r');
    const fileStat = await handle.stat();
    if (!fileStat.isFile() || fileStat.size > maxBytes) return null;
    const buf = Buffer.allocUnsafe(fileStat.size + 1);
    let offset = 0;
    while (offset < buf.length) {
      const { bytesRead } = await handle.read(buf, offset, buf.length - offset, null);
      if (bytesRead === 0) break;
      offset += bytesRead;
    }
    if (offset > maxBytes || offset > fileStat.size) return null;
    return buf.subarray(0, offset).toString('utf8');
  } catch {
    return null;
  } finally {
    if (handle !== undefined) {
      try {
        await handle.close();
      } catch {
        // Ignore close errors.
      }
    }
  }
}

/**
 * Canonicalize and validate that `execPath` points to a real, packaged Portato desktop
 * executable, deriving its verified version directly from its sibling `package.json`
 * (bounded to `MAX_MANIFEST_BYTES`) and capturing its file identity (`size`, `mtimeMs`).
 */
export function resolveHandoffTarget(
  execPath: string,
  options: { platform: NodeJS.Platform; currentWindowsStore: boolean },
): HandoffTarget | null {
  if (options.currentWindowsStore) return null;
  if (execPath.length === 0 || execPath.includes('\0') || !isAbsolute(execPath)) return null;

  let canonicalExecPath: string;
  let exeStat: { isFile(): boolean; size: number; mtimeMs: number };
  try {
    canonicalExecPath = realpathSync(execPath);
    exeStat = statSync(canonicalExecPath);
    if (!exeStat.isFile()) return null;
  } catch {
    return null;
  }

  if (options.platform === 'win32' && WINDOWS_APPS_SEGMENT.test(canonicalExecPath)) return null;
  if (!hasExpectedExecutableName(canonicalExecPath, options.platform)) return null;

  const rawManifest = readBoundedUtf8Sync(
    manifestPathForExecutable(canonicalExecPath, options.platform),
    MAX_MANIFEST_BYTES,
  );
  if (rawManifest === null) return null;
  const version = parseDesktopManifestVersion(rawManifest);
  if (version === null) return null;

  return {
    execPath: canonicalExecPath,
    version,
    size: exeStat.size,
    mtimeMs: exeStat.mtimeMs,
  };
}

/**
 * Asynchronous counterpart to `resolveHandoffTarget` so live `second-instance`
 * handling never stalls MAIN's event loop on slow or unreachable filesystems.
 */
export async function resolveHandoffTargetAsync(
  execPath: string,
  options: { platform: NodeJS.Platform; currentWindowsStore: boolean },
): Promise<HandoffTarget | null> {
  if (options.currentWindowsStore) return null;
  if (execPath.length === 0 || execPath.includes('\0') || !isAbsolute(execPath)) return null;

  let canonicalExecPath: string;
  let exeStat: { isFile(): boolean; size: number; mtimeMs: number };
  try {
    canonicalExecPath = await realpath(execPath);
    exeStat = await stat(canonicalExecPath);
    if (!exeStat.isFile()) return null;
  } catch {
    return null;
  }

  if (options.platform === 'win32' && WINDOWS_APPS_SEGMENT.test(canonicalExecPath)) return null;
  if (!hasExpectedExecutableName(canonicalExecPath, options.platform)) return null;

  const rawManifest = await readBoundedUtf8Async(
    manifestPathForExecutable(canonicalExecPath, options.platform),
    MAX_MANIFEST_BYTES,
  );
  if (rawManifest === null) return null;
  const version = parseDesktopManifestVersion(rawManifest);
  if (version === null) return null;

  return {
    execPath: canonicalExecPath,
    version,
    size: exeStat.size,
    mtimeMs: exeStat.mtimeMs,
  };
}

export function isSameHandoffTarget(a: HandoffTarget, b: HandoffTarget): boolean {
  return a.execPath === b.execPath && a.version === b.version && a.size === b.size && a.mtimeMs === b.mtimeMs;
}

/**
 * Bound an async handoff check with an unref'd deadline timer so a hung network
 * or FUSE mount collapses to `fallback` instead of stalling handoff forever.
 */
export async function withHandoffTimeout<T>(promise: Promise<T>, timeoutMs: number, fallback: T): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const timeout = new Promise<T>((resolveTimeout) => {
    timer = setTimeout(() => resolveTimeout(fallback), timeoutMs);
    timer.unref();
  });
  const safePromise = promise.catch(() => fallback);
  try {
    return await Promise.race([safePromise, timeout]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

/**
 * Pure zero-I/O pre-filter for `second-instance` events. Normal double-clicks
 * of the already-running executable return `null` immediately without touching disk.
 */
export function shouldInspectSecondInstance(
  current: { execPath: string; packaged: boolean; windowsStore: boolean },
  additionalData: unknown,
): { execPath: string } | null {
  const incoming = parseSingleInstancePayload(additionalData);
  if (incoming === null) return null;
  if (incoming.smoke === true) return null;
  if (!current.packaged || current.windowsStore || incoming.windowsStore) return null;
  if (incoming.execPath === current.execPath) return null;
  return { execPath: incoming.execPath };
}

export function classifyResolvedHandoffTarget(
  currentVersion: string,
  target: HandoffTarget | null,
): HandoffTarget | null {
  if (target === null) return null;
  const cmp = compareVersions(target.version, currentVersion);
  if (cmp === null || cmp <= 0) return null;
  return target;
}

export function classifySecondInstance(
  current: {
    version: string;
    execPath: string;
    packaged: boolean;
    windowsStore: boolean;
    platform: NodeJS.Platform;
  },
  additionalData: unknown,
  deps?: { resolveTarget?: (execPath: string) => HandoffTarget | null },
): SecondInstanceDecision {
  const candidate = shouldInspectSecondInstance(current, additionalData);
  if (candidate === null) return { action: 'activate' };

  const resolveTarget =
    deps?.resolveTarget ??
    ((execPath: string) =>
      resolveHandoffTarget(execPath, {
        platform: current.platform,
        currentWindowsStore: current.windowsStore,
      }));
  const target = classifyResolvedHandoffTarget(current.version, resolveTarget(candidate.execPath));
  if (target === null) return { action: 'activate' };

  return { action: 'handoff', ...target };
}

export type InstanceActivity = 'busy' | 'unknown' | 'idle';

/**
 * Classify whether the running instance has observable active work, is known
 * idle, or has a missing/failed health sample while the supervisor is not
 * stopped/idle. Missing health samples NEVER collapse to `'idle'`.
 */
export function classifyInstanceActivity(state: {
  supervisorState?: string | null;
  health: { status: string; [key: string]: unknown } | null | undefined;
  openTurns: number;
}): InstanceActivity {
  if (state.openTurns > 0) return 'busy';

  const health = state.health;
  if (health !== null && health !== undefined) {
    if (health.status === 'loading' || health.status === 'degraded') return 'busy';

    const work = health.work;
    if (typeof work === 'object' && work !== null) {
      const record = work as Record<string, unknown>;
      if (typeof record.inFlight === 'number' && record.inFlight > 0) return 'busy';
      if (record.writerActive === true) return 'busy';
      if (typeof record.waitingWriters === 'number' && record.waitingWriters > 0) return 'busy';
    }

    const queue = health.queue;
    if (typeof queue === 'object' && queue !== null) {
      const record = queue as Record<string, unknown>;
      if (typeof record.depth === 'number' && record.depth > 0) return 'busy';
    }

    return 'idle';
  }

  if (state.supervisorState === 'stopped' || state.supervisorState === 'idle') {
    return 'idle';
  }

  return 'unknown';
}

export interface VersionHandoffPrompt {
  title: string;
  message: string;
  detail: string;
  buttons: [string, string];
  defaultId: 0;
  cancelId: 0;
}

export function formatVersionHandoffPrompt(options: {
  appName: string;
  currentVersion: string;
  incomingVersion: string;
  execPath: string;
  activity: InstanceActivity;
}): VersionHandoffPrompt {
  const { appName, currentVersion, incomingVersion, execPath, activity } = options;
  const title = `Switch to ${appName} ${incomingVersion}?`;
  const buttons: [string, string] = ['Keep current', `Switch to ${incomingVersion}`];

  if (activity === 'busy') {
    return {
      title,
      message: `${appName} ${incomingVersion} was launched while ${appName} ${currentVersion} is busy.`,
      detail: `Switching now will interrupt the active request and restart into ${appName} ${incomingVersion}.\n\nLocation: ${execPath}`,
      buttons,
      defaultId: 0,
      cancelId: 0,
    };
  }

  return {
    title,
    message: `${appName} ${incomingVersion} was launched while ${appName} ${currentVersion} is already running.`,
    detail: `Switch to ${appName} ${incomingVersion}? Any active request or download in ${appName} ${currentVersion} will be stopped before restarting.\n\nLocation: ${execPath}`,
    buttons,
    defaultId: 0,
    cancelId: 0,
  };
}

export interface StagedUpdateNotice {
  title: string;
  message: string;
  detail: string;
  buttons: ['OK'];
}

export function formatStagedUpdateNotice(options: {
  appName: string;
  incomingVersion: string;
  platform: NodeJS.Platform;
}): StagedUpdateNotice {
  const { appName, incomingVersion, platform } = options;
  const trayArea = platform === 'darwin' ? 'menu bar' : 'system tray';
  return {
    title: 'An update is ready to install',
    message: `${appName} already has an update staged to install on restart.`,
    detail: `Restart ${appName} from the ${trayArea} to finish installing the staged update before switching to ${appName} ${incomingVersion}.`,
    buttons: ['OK'],
  };
}

export interface LockLossWarning {
  title: string;
  message: string;
  detail: string;
}

export function formatLockLossWarning(options: {
  appName: string;
  currentVersion: string;
  runningVersion: string | null;
  platform: NodeJS.Platform;
}): LockLossWarning {
  const { appName, currentVersion, runningVersion, platform } = options;
  const title = `${appName} ${currentVersion} could not start`;
  const trayArea = platform === 'darwin' ? 'menu bar' : 'system tray';

  if (runningVersion !== null) {
    return {
      title,
      message: `${appName} ${currentVersion} could not start because an older version (${runningVersion}) is already running.`,
      detail: `Quit the running ${appName} from the ${trayArea}, then open ${appName} ${currentVersion} again.`,
    };
  }

  return {
    title,
    message: `${appName} ${currentVersion} could not start because another instance is already running.`,
    detail: `If it is shutting down, wait a moment and try again. Otherwise, quit the running ${appName} from the ${trayArea} and open ${appName} ${currentVersion} again.`,
  };
}

/**
 * Best-effort lookup of a running pre-fix (`<= 0.0.26`) desktop version from `<mlxNodeHome>/ledger`
 * when no live per-owner record exists in `<userData>`. Only reports a version strictly older than `current.version`.
 */
export function detectLegacyRunningVersion(
  mlxNodeHome: string,
  current: { version: string; pid: number },
  deps?: { isPidAlive?: (pid: number) => boolean },
): string | null {
  const ledgerDir = join(mlxNodeHome, 'ledger');
  let names: string[];
  try {
    names = readdirSync(ledgerDir);
  } catch {
    return null;
  }

  const candidates: { name: string; startMs: number; pid: number }[] = [];
  for (const name of names) {
    const match = LEDGER_FILENAME_PATTERN.exec(name);
    if (match === null) continue;
    const startMs = Number(match[1]);
    const pid = Number(match[2]);
    if (!Number.isSafeInteger(startMs) || !Number.isSafeInteger(pid) || pid <= 0 || pid === current.pid) continue;
    candidates.push({ name, startMs, pid });
  }

  candidates.sort((a, b) => b.startMs - a.startMs || b.pid - a.pid);

  const alive = deps?.isPidAlive ?? isPidAlive;
  for (const candidate of candidates) {
    if (!alive(candidate.pid)) continue;
    let content: string;
    try {
      content = readFileSync(join(ledgerDir, candidate.name), 'utf8');
    } catch {
      continue;
    }
    if (content.includes('"user.app_quit"')) continue;

    const newline = content.indexOf('\n');
    const firstLine = newline === -1 ? content : content.slice(0, newline);
    let parsed: unknown;
    try {
      parsed = JSON.parse(firstLine);
    } catch {
      continue;
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) continue;
    const raw = parsed as Record<string, unknown>;
    if (raw.k !== 'proc' || raw.role !== 'main' || typeof raw.ver !== 'string') continue;
    if (raw.pid !== undefined && raw.pid !== candidate.pid) continue;

    const cmp = compareVersions(raw.ver, current.version);
    if (cmp !== null && cmp < 0) return raw.ver;
  }

  return null;
}

export function classifyLockLoss(
  owner: InstanceOwnerRecord | null,
  current: { version: string; execPath: string; pid: number; smoke: boolean },
  deps?: { isPidAlive?: (pid: number) => boolean; legacyVersion?: () => string | null },
): LockLossDecision {
  if (current.smoke) return { action: 'exit-silent' };
  const alive = deps?.isPidAlive ?? isPidAlive;
  if (owner !== null && owner.pid !== current.pid && alive(owner.pid)) {
    return { action: 'exit-silent' };
  }
  const runningVersion = deps?.legacyVersion?.() ?? null;
  return { action: 'warn-older-running', runningVersion };
}
