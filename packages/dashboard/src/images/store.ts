/**
 * The saved pictures. A person who opens the folder sees only pictures, in one folder per day; what the app knows
 * about them is in the hidden {@link HIDDEN_DIR}: `<id>.json`, and `<id>.thumb.jpg` when the engine made one.
 *
 * Every file is written whole under another name in the hidden folder, then renamed, the record last. A picture is
 * listed only while its own file is in the folder, so one deleted in Finder disappears, and one put back is back.
 */

import { randomUUID } from 'node:crypto';
import { chmod, mkdir, readdir, readFile, rename, rm, rmdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';

import { PICTURE_EXTENSIONS } from './picture-file.js';
import type { ImageRecord } from './types.js';

export const HIDDEN_DIR = '.portato';
const TEMP_SUFFIX = '.tmp';
/** A temporary file this old belongs to no write of any running app. */
const STALE_TEMP_MS = 60 * 60 * 1000;
const READ_AT_ONCE = 16;
const MAX_NAME_WORDS = 6;
const MAX_NAME_CHARS = 40;

export interface StoredImage extends ImageRecord {
  /** `<YYYY-MM-DD>/<name>` in the folder. */
  file: string;
  /** A given picture whose run has not made a picture yet. With no run left to use it, it goes. */
  pending: boolean;
}

export type NewImage = Omit<ImageRecord, 'id' | 'createdAt' | 'bytes' | 'familyId'> & {
  /** The run that drew it. A picture has the id of its run. */
  id?: string;
  /** Absent: the picture starts a family. */
  familyId?: string;
  /** The words of the file name. */
  title: string;
  pending?: boolean;
};

export interface ImageStoreOptions {
  dir: string;
  moveToTrash: (path: string) => Promise<void>;
  now: () => number;
}

const isGone = (error: unknown): boolean => {
  const { code } = error as NodeJS.ErrnoException;
  return code === 'ENOENT' || code === 'ENOTDIR';
};

const two = (value: number): string => String(value).padStart(2, '0');

function dayOf(date: Date): string {
  return `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())}`;
}

const isDigits = (text: string): boolean => {
  for (const ch of text) if (ch < '0' || ch > '9') return false;
  return text.length > 0;
};

/** `YYYY-MM-DD`, the only folders that hold pictures. */
export function isDayFolder(name: string): boolean {
  return (
    name.length === 10 &&
    name[4] === '-' &&
    name[7] === '-' &&
    isDigits(name.slice(0, 4)) &&
    isDigits(name.slice(5, 7)) &&
    isDigits(name.slice(8))
  );
}

/** Letters and digits of any script; spaces, punctuation, symbols and emoji end a word. */
function isWordChar(ch: string): boolean {
  if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) return true;
  const code = ch.codePointAt(0)!;
  if (code < 0xc0 || code === 0xd7 || code === 0xf7 || code > 0xffff) return false;
  if (code >= 0x2000 && code <= 0x2bff) return false;
  if (code >= 0x3000 && code <= 0x303f) return false;
  return !(code >= 0xd800 && code <= 0xf8ff) && !(code >= 0xfe00 && code <= 0xfe6f) && code < 0xff00;
}

/** The first words of `text` as a part of a file name. */
export function fileWords(text: string): string {
  const words: string[] = [];
  let word = '';
  let length = 0;
  for (const ch of text) {
    if (isWordChar(ch) && length < MAX_NAME_CHARS) {
      word += ch.toLowerCase();
      length += 1;
      continue;
    }
    if (word !== '') words.push(word);
    word = '';
    if (words.length === MAX_NAME_WORDS || length >= MAX_NAME_CHARS) break;
  }
  if (word !== '' && words.length < MAX_NAME_WORDS) words.push(word);
  return words.length === 0 ? 'picture' : words.join('-');
}

const isId = (value: unknown): value is string => {
  if (typeof value !== 'string' || value.length !== 36) return false;
  for (const ch of value) if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || ch === '-')) return false;
  return true;
};

const isCount = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;

const isTime = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0;

function isPictureFile(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const slash = value.indexOf('/');
  const name = value.slice(slash + 1);
  return (
    slash !== -1 &&
    isDayFolder(value.slice(0, slash)) &&
    name !== '' &&
    !name.startsWith('.') &&
    !name.includes('/') &&
    !name.includes('\\') &&
    !name.includes('\0')
  );
}

/** The record in `text`, or null when any part of it is not what this app writes. */
export function readImageRecord(text: string, id: string): StoredImage | null {
  let value: Partial<Record<keyof StoredImage, unknown>>;
  try {
    const parsed = JSON.parse(text) as unknown;
    if (parsed === null || typeof parsed !== 'object') return null;
    value = parsed;
  } catch {
    return null;
  }
  const { familyId, parentId, kind, prompt, rewrittenPrompt, leaveOut, width, height, seed, steps, speed, model } =
    value;
  const { sourceIds, createdAt, elapsedMs, bytes, mimeType, file, pending } = value;
  if (value.id !== id || !isId(id) || !isId(familyId) || !(parentId === null || isId(parentId))) return null;
  if (kind !== 'create' && kind !== 'edit' && kind !== 'variation' && kind !== 'import') return null;
  if (typeof prompt !== 'string' || typeof leaveOut !== 'string') return null;
  if (rewrittenPrompt !== undefined && rewrittenPrompt !== null && typeof rewrittenPrompt !== 'string') return null;
  if (!isCount(width) || width === 0 || !isCount(height) || height === 0) return null;
  if (!(seed === null || isCount(seed)) || !(steps === null || isCount(steps))) return null;
  if (speed !== null && speed !== 'fast' && speed !== 'fine') return null;
  if (!(model === null || typeof model === 'string')) return null;
  if (!Array.isArray(sourceIds) || !sourceIds.every(isId)) return null;
  if (!isTime(createdAt) || !(elapsedMs === null || isTime(elapsedMs)) || !isCount(bytes)) return null;
  if (mimeType !== 'image/png' && mimeType !== 'image/jpeg' && mimeType !== 'image/webp') return null;
  if (!isPictureFile(file) || typeof pending !== 'boolean') return null;
  return {
    id,
    familyId,
    parentId,
    kind,
    prompt,
    ...(rewrittenPrompt !== undefined ? { rewrittenPrompt } : {}),
    leaveOut,
    width,
    height,
    seed,
    steps,
    speed,
    model,
    sourceIds,
    createdAt,
    elapsedMs,
    bytes,
    mimeType,
    file,
    pending,
  };
}

const publicRecord = ({ file: _file, pending: _pending, ...record }: StoredImage): ImageRecord => record;

export class ImageStore {
  readonly dir: string;
  /** What the app keeps beside the pictures. */
  readonly hidden: string;
  private readonly moveToTrash: (path: string) => Promise<void>;
  private readonly now: () => number;
  private readonly records = new Map<string, StoredImage>();
  /** Records whose picture is not in the folder now. */
  private gone = new Set<string>();
  private loading: Promise<void> | null = null;

  constructor(options: ImageStoreOptions) {
    this.dir = options.dir;
    this.hidden = join(options.dir, HIDDEN_DIR);
    this.moveToTrash = options.moveToTrash;
    this.now = options.now;
  }

  /** Reads the folder once; every later call answers the same read. */
  load(): Promise<void> {
    return (this.loading ??= this.readAll());
  }

  /** Newest first. */
  list(): ImageRecord[] {
    return [...this.records.values()]
      .reverse()
      .filter((record) => !this.gone.has(record.id))
      .sort((a, b) => b.createdAt - a.createdAt)
      .map(publicRecord);
  }

  get(id: string): StoredImage | undefined {
    return this.gone.has(id) ? undefined : this.records.get(id);
  }

  path(record: StoredImage): string {
    return join(this.dir, record.file);
  }

  /** Looks at the folder again. Whether the list changed. */
  async refresh(): Promise<boolean> {
    const gone = new Set<string>();
    const days = [...new Set([...this.records.values()].map((record) => dirname(record.file)))];
    const names = new Map<string, ReadonlySet<string> | null>(
      await Promise.all(
        days.map(async (day): Promise<[string, ReadonlySet<string> | null]> => [
          day,
          await readdir(join(this.dir, day)).then(
            (entries) => new Set(entries),
            (error: unknown) => (isGone(error) ? new Set<string>() : null),
          ),
        ]),
      ),
    );
    const toVerify: StoredImage[] = [];
    for (const record of this.records.values()) {
      const day = dirname(record.file);
      const here = names.get(day) ?? null;
      // A folder that cannot be read says nothing about its pictures.
      if (here === null ? this.gone.has(record.id) : !here.has(record.file.slice(day.length + 1))) {
        toVerify.push(record);
      }
    }
    if (toVerify.length > 0) {
      await Promise.all(
        toVerify.map(async (record) => {
          // Looked at again by itself: the picture may be newer than the listing.
          if (await stat(this.path(record)).then(() => false, isGone)) gone.add(record.id);
        }),
      );
    }
    const changed = gone.size !== this.gone.size || [...gone].some((id) => !this.gone.has(id));
    this.gone = gone;
    return changed;
  }

  async add(draft: NewImage, bytes: Buffer, thumbnail: Buffer | null = null): Promise<ImageRecord> {
    const { id = randomUUID(), title, familyId, pending, ...fields } = draft;
    const createdAt = this.now();
    const date = new Date(createdAt);
    const day = dayOf(date);
    const time = `${two(date.getHours())}${two(date.getMinutes())}${two(date.getSeconds())}`;
    const name = `${time}-${fileWords(title)}-${id.slice(0, 8)}.${PICTURE_EXTENSIONS[fields.mimeType]}`;
    const record: StoredImage = {
      ...fields,
      id,
      familyId: familyId ?? id,
      createdAt,
      bytes: bytes.length,
      file: `${day}/${name}`,
      pending: pending ?? false,
    };
    await this.makeFolders(day);
    const files: [path: string, data: Buffer | string][] = [[this.path(record), bytes]];
    if (thumbnail !== null) files.push([this.thumbPath(id), thumbnail]);
    files.push([this.recordPath(id), JSON.stringify(record)]);
    await this.writeWhole(files);
    this.records.set(id, record);
    return publicRecord(record);
  }

  /** The pictures `ids` were used for a picture, so they stay. */
  async keep(ids: readonly string[]): Promise<void> {
    for (const id of ids) {
      const record = this.records.get(id);
      if (record?.pending !== true) continue;
      const kept = { ...record, pending: false };
      await this.writeWhole([[this.recordPath(id), JSON.stringify(kept)]]);
      this.records.set(id, kept);
    }
  }

  /** Removes the app's own copies for good. Never throws. */
  async discard(ids: readonly string[]): Promise<void> {
    for (const id of ids) {
      const record = this.records.get(id);
      if (record === undefined) continue;
      this.records.delete(id);
      await rm(this.path(record), { force: true }).catch(() => {});
      await this.forget(record);
    }
  }

  /** Moves the picture to the Trash, and forgets it only once it is there. */
  async trash(id: string): Promise<void> {
    const record = this.records.get(id);
    if (record === undefined) return;
    const path = this.path(record);
    let reason: unknown;
    try {
      await this.moveToTrash(path);
    } catch (error) {
      reason = error;
    }
    if (!(await stat(path).then(() => false, isGone))) {
      throw reason instanceof Error ? reason : new Error('The Trash did not take the picture.');
    }
    this.records.delete(id);
    await this.forget(record);
  }

  /** The bytes of a picture; null when its file is gone. A given picture has no thumbnail, so it answers itself. */
  async read(id: string, variant: 'full' | 'thumb'): Promise<{ mimeType: string; bytes: Buffer } | null> {
    const record = this.records.get(id);
    if (record === undefined) return null;
    if (variant === 'thumb') {
      const bytes = await readFile(this.thumbPath(id)).catch(() => null);
      if (bytes !== null) return { mimeType: 'image/jpeg', bytes };
    }
    try {
      return { mimeType: record.mimeType, bytes: await readFile(this.path(record)) };
    } catch (error) {
      if (isGone(error)) return null;
      throw error;
    }
  }

  /** Makes the folder, for Finder to open. */
  async makeFolders(day?: string): Promise<void> {
    const folders = [this.dir, this.hidden, ...(day === undefined ? [] : [join(this.dir, day)])];
    for (const folder of folders) {
      await mkdir(folder, { recursive: true, mode: 0o700 });
      await chmod(folder, 0o700).catch(() => {});
    }
  }

  private recordPath(id: string): string {
    return join(this.hidden, `${id}.json`);
  }

  private thumbPath(id: string): string {
    return join(this.hidden, `${id}.thumb.jpg`);
  }

  /** Writes every file whole in parallel, then gives each its name in order. When one fails, none of them stays. */
  async writeWhole(files: readonly [path: string, data: Buffer | string][]): Promise<void> {
    const temps = files.map(() => join(this.hidden, `${randomUUID()}${TEMP_SUFFIX}`));
    const named: string[] = [];
    try {
      // Wait for all parallel temp writes to settle before entering catch so cleanup never races an in-flight write.
      const writeResults = await Promise.allSettled(
        files.map(([, data], index) => writeFile(temps[index]!, data, { mode: 0o600, flag: 'wx' })),
      );
      const writeFailure = writeResults.find((result): result is PromiseRejectedResult => result.status === 'rejected');
      if (writeFailure !== undefined) throw writeFailure.reason;
      for (const [index, [path]] of files.entries()) {
        await rename(temps[index]!, path);
        named.push(path);
      }
    } catch (error) {
      await Promise.all([...temps, ...named].map((path) => rm(path, { force: true }).catch(() => {})));
      throw error;
    }
  }

  private async forget(record: StoredImage): Promise<void> {
    await Promise.all([
      rm(this.recordPath(record.id), { force: true }).catch(() => {}),
      rm(this.thumbPath(record.id), { force: true }).catch(() => {}),
    ]);
    await rmdir(join(this.dir, dirname(record.file))).catch(() => {});
  }

  private async readAll(): Promise<void> {
    const names = await readdir(this.hidden).catch(() => []);
    const ids: string[] = [];
    const staleTemps: string[] = [];
    for (const name of names) {
      if (name.endsWith('.json') && isId(name.slice(0, -5))) ids.push(name.slice(0, -5));
      else if (name.endsWith(TEMP_SUFFIX)) staleTemps.push(join(this.hidden, name));
    }
    if (staleTemps.length > 0) {
      await Promise.all(staleTemps.map((path) => this.dropStaleTemp(path)));
    }
    const next = async (): Promise<void> => {
      for (let id = ids.pop(); id !== undefined; id = ids.pop()) {
        const text = await readFile(this.recordPath(id), 'utf8').catch(() => null);
        const record = text === null ? null : readImageRecord(text, id);
        if (record !== null && !this.records.has(id)) this.records.set(id, record);
      }
    };
    await Promise.all(Array.from({ length: READ_AT_ONCE }, next));
    await this.refresh();
    const used = new Set<string>();
    for (const record of this.records.values()) for (const id of record.sourceIds) used.add(id);
    const pending = [...this.records.values()].filter((record) => record.pending).map((record) => record.id);
    await this.discard(pending.filter((id) => !used.has(id)));
    await this.keep(pending.filter((id) => used.has(id))).catch(() => {});
  }

  private async dropStaleTemp(path: string): Promise<void> {
    try {
      if (this.now() - (await stat(path)).mtimeMs > STALE_TEMP_MS) await rm(path, { force: true });
    } catch {
      // Another app took it, or it cannot go: it is never read.
    }
  }
}
