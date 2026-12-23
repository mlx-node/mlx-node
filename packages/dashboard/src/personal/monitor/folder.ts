/**
 * A look at a folder: names, sizes and times of its files and of the files one level down. It reads no file, follows
 * no link, and leaves alone what changed in the last seconds, so a file that is still being written is told once, whole.
 */

import type { Dirent } from 'node:fs';
import { lstat, readdir } from 'node:fs/promises';
import { basename, join } from 'node:path';

import type { CwdProblem } from '../../chat/types.js';
import { checkWorkFolder, type WorkFolderRules } from '../../chat/work-folder.js';
import type { MonitorLook, MonitorNews } from '../ports.js';
import { failed, type Failed, stopped } from './failure.js';
import { changeData, firstData, line, namesOf, quoted, readSeen, shortHash } from './text.js';

const SEEN_VERSION = 1;
export const MAX_ENTRIES = 2_000;
const MAX_PATH_CHARS = 200_000;
/** Files looked at to find the newest ones. A folder with more is not one to watch. */
const MAX_SCANNED = 20_000;
export const SETTLE_MS = 10_000;

const PROBLEMS: Readonly<Record<CwdProblem, string>> = {
  'not-absolute': 'Choose the folder by its full path.',
  missing: 'That folder does not exist.',
  'not-directory': 'That is not a folder.',
  unreadable: 'Portato cannot read that folder.',
  root: 'Portato does not watch the top of the disk. Choose a folder on it.',
  home: 'Portato does not watch the whole home folder. Choose a folder inside it.',
  'app-data': 'That folder holds data of Portato or of its agent. Choose another one.',
};
const NO_ACCESS = 'This computer does not let Portato read that folder. Allow it in the system settings.';

/** `size` −1: a folder. */
interface Entry {
  path: string;
  size: number;
  modified: number;
  /** The later of its last write and its last change of any kind. Copying a file keeps the first one old. */
  touched: number;
}

interface Scan {
  entries: Entry[];
  /** {@link Entry.touched} of the folder itself: a file came or went. */
  touched: number;
  /** The part of the paths that could not be read now: their files are not gone. */
  unread: string[];
}

export async function folderProblem(path: string, rules: WorkFolderRules, mayRead: boolean): Promise<string | null> {
  const check = await checkWorkFolder(fullPath(path, rules), rules);
  if (!check.ok) return PROBLEMS[check.problem];
  if (!mayRead) return null;
  try {
    await readdir(check.path);
    return null;
  } catch {
    return NO_ACCESS;
  }
}

function fullPath(path: string, rules: WorkFolderRules): string {
  const text = path.trim();
  return text.startsWith('~/') ? join(rules.home, text.slice(2)) : text;
}

export async function lookAtFolder(
  target: { path: string },
  seen: string | null,
  options: { rules: WorkFolderRules; now: () => number; signal: AbortSignal },
): Promise<MonitorLook> {
  const check = await checkWorkFolder(fullPath(target.path, options.rules), options.rules);
  if (!check.ok) return failed(`folder-${check.problem}`, PROBLEMS[check.problem]);
  const now = options.now();
  const scan = await scanFolder(check.path, options.signal);
  if ('type' in scan) return scan;
  const of = shortHash(check.path);
  const name = basename(check.path);
  const known = readFolder(readSeen(seen, SEEN_VERSION, of));
  if (known === null) {
    const settled = scan.entries.filter((entry) => !isMoving(entry, now));
    return { type: 'first', seen: seenText(of, settled), title: name, now: firstNews(name, settled) };
  }
  const result = compare(known, scan, now);
  const next = seenText(of, result.entries);
  if (result.fresh.length + result.changed.length + result.gone.length === 0) {
    return { type: 'same', seen: next, ...(result.isUnsettled ? { unsettled: true } : {}) };
  }
  return { type: 'news', seen: next, news: changeNews(name, result) };
}

// ---- Scan --------------------------------------------------------------------------------------------------------

async function scanFolder(folder: string, signal: AbortSignal): Promise<Scan | Failed> {
  const top = await list(folder);
  if (top === null) return failed('no-access', NO_ACCESS);
  const paths: Array<{ path: string; isFolder: boolean }> = [];
  const unread: string[] = [];
  for (const entry of top) {
    if (signal.aborted) return stopped();
    paths.push({ path: entry.name, isFolder: entry.isDirectory() });
    if (entry.isDirectory()) {
      const inner = await list(join(folder, entry.name));
      if (inner === null) unread.push(`${entry.name}/`);
      else for (const file of inner) paths.push({ path: `${entry.name}/${file.name}`, isFolder: file.isDirectory() });
    }
    if (paths.length > MAX_SCANNED) {
      return failed('too-many-files', 'The folder has too many files to watch. Choose a smaller one.');
    }
  }
  const entries: Entry[] = [];
  for (let i = 0; i < paths.length; i += 64) {
    if (signal.aborted) return stopped();
    const batch = await Promise.all(paths.slice(i, i + 64).map((item) => entryAt(folder, item)));
    entries.push(...batch.filter((entry) => entry !== null));
  }
  const self = await entryAt(folder, { path: '', isFolder: true });
  // The system lists names in no order one can count on.
  entries.sort((a, b) => (a.path < b.path ? -1 : 1));
  return { entries, touched: self?.touched ?? 0, unread };
}

async function list(folder: string): Promise<Dirent[] | null> {
  try {
    return (await readdir(folder, { withFileTypes: true })).filter((entry) => !isTemporary(entry.name));
  } catch {
    return null;
  }
}

/** Hidden files, and files a program makes for itself while it writes or has a document open. */
const PASSING_ENDS = ['.tmp', '.temp', '.part', '.partial', '.crdownload', '.download', '.swp'];

function isTemporary(name: string): boolean {
  const lower = name.toLowerCase();
  if (name.startsWith('.') || name.startsWith('~$')) return true;
  if (lower === 'thumbs.db' || lower === 'desktop.ini' || lower === 'icon\r') return true;
  return PASSING_ENDS.some((end) => lower.endsWith(end));
}

async function entryAt(folder: string, item: { path: string; isFolder: boolean }): Promise<Entry | null> {
  try {
    const info = await lstat(join(folder, item.path));
    const touched = Math.trunc(Math.max(info.mtimeMs, info.ctimeMs));
    // The time of a folder moves with each file in it, and the files are listed themselves.
    return item.isFolder
      ? { path: `${item.path}/`, size: -1, modified: 0, touched }
      : { path: item.path, size: info.size, modified: Math.trunc(info.mtimeMs), touched };
  } catch {
    // Gone between the list and this.
    return null;
  }
}

/** Changed a moment ago. A time in the future is a wrong clock, not a file that is being written. */
function isMoving(entry: Pick<Entry, 'touched'>, now: number): boolean {
  return Math.abs(now - entry.touched) < SETTLE_MS;
}

// ---- Compare -----------------------------------------------------------------------------------------------------

type Known = Pick<Entry, 'path' | 'size' | 'modified' | 'touched'>;

interface FolderChange {
  /** What the next look compares with. */
  entries: Known[];
  fresh: Entry[];
  changed: Array<{ old: Known; now: Entry }>;
  gone: Known[];
  /** A file came, went or was written a moment ago, and that is not told yet. */
  isUnsettled: boolean;
  /** How many files there were. */
  count: number;
}

interface FolderSeen {
  entries: Known[];
  /** With more files than fit: the time of the oldest one kept. An older file that comes in sight is not new. */
  floor: number | null;
}

function compare(seen: FolderSeen, scan: Scan, now: number): FolderChange {
  const old = new Map(seen.entries.map((entry) => [entry.path, entry]));
  const count = files(seen.entries).length;
  const result: FolderChange = { entries: [], fresh: [], changed: [], gone: [], isUnsettled: false, count };
  const present = new Set(scan.entries.map((entry) => entry.path));
  /** Folders in which something came or went a moment ago, `` for the folder itself. */
  const busy = new Set(scan.entries.filter((e) => e.size < 0 && isMoving(e, now)).map((e) => e.path));
  if (isMoving(scan, now)) busy.add('');
  for (const entry of scan.entries) {
    const before = old.get(entry.path);
    const parent = parentOf(entry.path);
    // The files of a folder that has just come are told together with it.
    const waits = isMoving(entry, now) || (busy.has(parent) && parent !== '' && !old.has(parent));
    if (before !== undefined && before.size === entry.size && before.modified === entry.modified) {
      result.entries.push(entry);
    } else if (waits) {
      // Not told yet: the next look sees it as this one did.
      result.isUnsettled = true;
      if (before !== undefined) result.entries.push(before);
    } else {
      result.entries.push(entry);
      if (before !== undefined) result.changed.push({ old: before, now: entry });
      else if (seen.floor === null || entry.touched > seen.floor) result.fresh.push(entry);
    }
  }
  for (const entry of seen.entries) {
    if (present.has(entry.path)) continue;
    const parent = parentOf(entry.path);
    // A program that saves a document takes the old file away first.
    const waits = busy.has(present.has(parent) ? parent : '');
    if (waits) result.isUnsettled = true;
    if (waits || scan.unread.includes(parent)) result.entries.push(entry);
    else result.gone.push(entry);
  }
  return result;
}

/** `a/b.txt` is in `a/`; a file of the folder itself in ``. */
function parentOf(path: string): string {
  const at = path.lastIndexOf('/', path.length - 2);
  return at === -1 ? '' : path.slice(0, at + 1);
}

function files<T extends Pick<Entry, 'size'>>(entries: readonly T[]): T[] {
  return entries.filter((entry) => entry.size >= 0);
}

/** The newest entries that fit. */
function seenText(of: string, entries: readonly Known[]): string {
  const newest = [...entries].sort((a, b) => b.touched - a.touched || (a.path < b.path ? -1 : 1));
  const kept: Array<[string, number, number, number]> = [];
  let chars = 0;
  let floor: number | null = null;
  for (const entry of newest) {
    chars += entry.path.length;
    if (kept.length === MAX_ENTRIES || chars > MAX_PATH_CHARS) {
      floor = kept.at(-1)?.[3] ?? entry.touched;
      break;
    }
    kept.push([entry.path, entry.size, entry.modified, entry.touched]);
  }
  return JSON.stringify({ v: SEEN_VERSION, of, floor, files: kept });
}

function readFolder(record: Record<string, unknown> | null): FolderSeen | null {
  if (record === null || !Array.isArray(record.files)) return null;
  const entries: Known[] = [];
  for (const row of record.files as unknown[]) {
    if (!Array.isArray(row)) return null;
    const [path, size, modified, touched] = row as unknown[];
    if (typeof path !== 'string' || typeof size !== 'number') return null;
    if (typeof modified !== 'number' || typeof touched !== 'number') return null;
    entries.push({ path, size, modified, touched });
  }
  return { entries, floor: typeof record.floor === 'number' ? record.floor : null };
}

// ---- Words -------------------------------------------------------------------------------------------------------

function sizeOf(bytes: number): string {
  if (bytes < 1_000) return `${bytes} bytes`;
  if (bytes < 1_000_000) return `${Math.round(bytes / 1_000)} KB`;
  return bytes < 1_000_000_000 ? `${(bytes / 1_000_000).toFixed(1)} MB` : `${(bytes / 1_000_000_000).toFixed(1)} GB`;
}

function row(entry: Known): string {
  const name = quoted(entry.path, 300);
  return entry.size < 0 ? `${name}, a folder` : `${name}, ${sizeOf(entry.size)}`;
}

/** Where a folder came or went as a whole, it stands for its files. */
function withoutInner<T extends Pick<Entry, 'path' | 'size'>>(entries: readonly T[]): T[] {
  const folders = new Set(entries.filter((entry) => entry.size < 0).map((entry) => entry.path));
  return entries.filter((entry) => !folders.has(parentOf(entry.path)));
}

function firstNews(name: string, entries: readonly Known[]): MonitorNews {
  const newest = [...entries].sort((a, b) => b.touched - a.touched);
  const count = files(entries).length;
  const rows = newest.length === 0 ? ['- The folder is empty.'] : newest.map((entry) => `- ${row(entry)}`);
  return {
    slot: shortHash(rows.join('\n')),
    summary: `First look at ${quoted(name, 100)}: ${count === 1 ? 'one file' : `${count} files`}.`,
    data: firstData({ head: `Folder: ${quoted(name, 160)}`, rows }),
    sources: [{ title: line(name, 160), url: null }],
  };
}

function changeNews(name: string, change: FolderChange): MonitorNews {
  const fresh = withoutInner(change.fresh);
  const gone = withoutInner(change.gone);
  const names = (entries: readonly Pick<Entry, 'path'>[]): string =>
    namesOf(
      entries.map((entry) => entry.path),
      3,
      60,
    );
  const parts: string[] = [];
  if (fresh.length > 0) parts.push(`New in ${quoted(name, 60)}: ${names(fresh)}.`);
  if (change.changed.length > 0) {
    const head = parts.length === 0 ? `Changed in ${quoted(name, 60)}` : 'Changed';
    parts.push(`${head}: ${names(change.changed.map((item) => item.now))}.`);
  }
  if (gone.length > 0) parts.push(`${parts.length === 0 ? `Gone from ${quoted(name, 60)}` : 'Gone'}: ${names(gone)}.`);
  const changed = [
    ...fresh.map((entry) => `- New: ${row(entry)}`),
    ...change.changed.map((item) => `- Changed: ${row(item.now)}`),
    ...gone.map((entry) => `- Gone: ${row(entry)}`),
  ];
  const before = [
    `- ${change.count === 1 ? 'One file' : `${change.count} files`} at the last look.`,
    ...change.changed.map((item) => `- ${row(item.old)}`),
  ];
  return {
    slot: shortHash(changed.join('\n')),
    summary: parts.join(' '),
    data: changeData({ head: `Folder: ${quoted(name, 160)}`, changed, before }),
    sources: [{ title: line(name, 160), url: null }],
  };
}
