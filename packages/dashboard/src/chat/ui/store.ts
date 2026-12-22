/**
 * `ui-state/<conversation id>.json` (0600): the view state of a conversation's fences, by fence key: the values of
 * its State names, the Buttons and Options that sent, and a marker's UI pass result. The tree itself is never
 * stored: it is a pure function of the answer text and these records.
 *
 * Only a missing file reads as no records. A file that does not read whole (not a file, past {@link UI_STATE_READ_MAX},
 * bad JSON, one record that does not read) turns stored state off for the conversation for this app run: fences use
 * their State values and nothing writes over the file. A file holds at most {@link UI_STATE_FENCES_MAX} records and
 * {@link UI_STATE_TEXT_MAX} bytes; past it the records with the oldest `at` go (view state is no record of something
 * sent, so dropping old state is safe). Every read, write and remove of one conversation runs in the order asked.
 */

import { lstat, mkdir, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import { writeFileAtomic } from '../paths.js';
import { safeId } from '../permission-log.js';
import type { UiStoredFence, UiStoredPass, UiValue } from './types.js';

export const UI_STATE_READ_MAX = 4 * 1024 * 1024;
export const UI_STATE_FENCES_MAX = 1_000;
export const UI_STATE_TEXT_MAX = 2 * 1024 * 1024;
const KEY_MAX = 64;
const SENT_MAX = 1_000;
/** The longest node id of the engine: 25 segments of up to 129 bytes and 24 slashes (docs/intelligent-ui.md 6.2). */
export const UI_NODE_ID_MAX = 3_249;
const PASS_TEXT_MAX = 512 * 1024;
const MODEL_MAX = 512;
const ROUNDS_MAX = 16;

/** Records by fence key; no prototype, so a key such as `__proto__` is only a key. */
export type UiRecords = Record<string, UiStoredFence>;

export function noUiRecords(): UiRecords {
  return Object.create(null) as UiRecords;
}

/** The file is there but does not read whole: nothing writes over it. */
export class UiStateUnreadableError extends Error {
  constructor() {
    super('ui state unreadable');
    this.name = 'UiStateUnreadableError';
  }
}

function isDigits(text: string): boolean {
  if (text === '' || text.length > 9) return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x30 || c > 0x39) return false;
  }
  return text.length === 1 || text.charCodeAt(0) !== 0x30;
}

function isHex16(text: string): boolean {
  if (text.length !== 16) return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (!((c >= 0x30 && c <= 0x39) || (c >= 0x61 && c <= 0x66))) return false;
  }
  return true;
}

/** The entry index and ordinal of a fence key `<entry>:<ordinal>:<hash>`, or null for text that is not one. */
export function uiKeyRef(key: string): { entry: number; ordinal: number; key: string } | null {
  if (key.length > KEY_MAX) return null;
  const first = key.indexOf(':');
  const second = first === -1 ? -1 : key.indexOf(':', first + 1);
  if (second === -1) return null;
  const entry = key.slice(0, first);
  const ordinal = key.slice(first + 1, second);
  if (!isDigits(entry) || !isDigits(ordinal) || !isHex16(key.slice(second + 1))) return null;
  return { entry: Number(entry), ordinal: Number(ordinal), key };
}

/** The entry index of a fence key `<entry>:<ordinal>:<hash>`, or null for text that is not one. */
export function uiKeyEntry(key: string): number | null {
  return uiKeyRef(key)?.entry ?? null;
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readPass(value: unknown): UiStoredPass | null {
  if (!isPlainObject(value)) return null;
  const { text, status, rounds, model, at } = value;
  if (typeof text !== 'string' || text.length > PASS_TEXT_MAX) return null;
  if (status !== 'settled' && status !== 'failed') return null;
  if (typeof rounds !== 'number' || !Number.isInteger(rounds) || rounds < 0 || rounds > ROUNDS_MAX) return null;
  if (typeof model !== 'string' || model.length > MODEL_MAX || !isTime(at)) return null;
  return { text, status, rounds, model, at };
}

function readRecord(key: string, value: unknown): UiStoredFence | null {
  if (!isPlainObject(value) || value.key !== key || uiKeyEntry(key) === null || !isTime(value.at)) return null;
  const record: UiStoredFence = { key, at: value.at };
  if (value.values !== undefined) {
    if (!isPlainObject(value.values)) return null;
    record.values = value.values as { [name: string]: UiValue };
  }
  if (value.sent !== undefined) {
    const sent = value.sent;
    if (!Array.isArray(sent) || sent.length > SENT_MAX) return null;
    if (!sent.every((id) => typeof id === 'string' && id.length > 0 && id.length <= UI_NODE_ID_MAX)) return null;
    record.sent = [...(sent as string[])];
  }
  if (value.pass !== undefined) {
    const pass = readPass(value.pass);
    if (pass === null) return null;
    record.pass = pass;
  }
  return record;
}

/** The records a file's text holds; text that is not a whole ui-state file is {@link UiStateUnreadableError}. */
export function parseUiStateFile(text: string): UiRecords {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new UiStateUnreadableError();
  }
  if (!isPlainObject(parsed) || parsed.v !== 1 || !isPlainObject(parsed.fences)) throw new UiStateUnreadableError();
  const out = noUiRecords();
  for (const [key, value] of Object.entries(parsed.fences)) {
    const record = readRecord(key, value);
    if (record === null) throw new UiStateUnreadableError();
    out[key] = record;
  }
  return out;
}

/** The file's text for these records: past the count or the byte budget, the records with the oldest `at` go. */
export function uiStateFileText(
  records: Readonly<UiRecords>,
  budget = UI_STATE_TEXT_MAX,
  max = UI_STATE_FENCES_MAX,
): string {
  const rows = Object.values(records).map((record) => ({
    record,
    bytes: Buffer.byteLength(JSON.stringify(record.key)) + Buffer.byteLength(JSON.stringify(record)) + 2,
  }));
  rows.sort((a, b) => a.record.at - b.record.at || (a.record.key < b.record.key ? -1 : 1));
  const shell = Buffer.byteLength('{"v":1,"fences":{}}\n');
  let bytes = shell;
  for (const row of rows) bytes += row.bytes;
  let from = 0;
  while (from < rows.length && (rows.length - from > max || bytes > budget)) {
    bytes -= rows[from]!.bytes;
    from += 1;
  }
  const fences = noUiRecords();
  for (const row of rows.slice(from)) fences[row.record.key] = row.record;
  return `${JSON.stringify({ v: 1, fences })}\n`;
}

/** An engine record or a pass result into the held one, field by field: an absent field keeps the held one. */
export function mergeUiRecord(into: UiRecords, record: UiStoredFence): void {
  const held = into[record.key];
  const values = record.values ?? held?.values;
  const sent = record.sent ?? held?.sent;
  const pass = record.pass ?? held?.pass;
  into[record.key] = {
    key: record.key,
    ...(values === undefined ? {} : { values }),
    ...(sent === undefined ? {} : { sent }),
    ...(pass === undefined ? {} : { pass }),
    at: Math.max(record.at, held?.at ?? 0),
  };
}

/** The records of fences of entries before `before`. */
export function uiRecordsBefore(records: Readonly<UiRecords>, before: number): UiRecords {
  const out = noUiRecords();
  for (const [key, record] of Object.entries(records)) {
    const entry = uiKeyEntry(key);
    if (entry !== null && entry < before) out[key] = record;
  }
  return out;
}

export interface UiStateRead {
  records: UiRecords;
  /** False when the file is there and does not read whole: the conversation's state is not written. */
  writable: boolean;
}

function missing(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException).code;
  return code === 'ENOENT' || code === 'ENOTDIR';
}

export class UiStateStore {
  readonly dir: string;
  private readonly log: (message: string) => void;
  private readonly chains = new Map<string, Promise<void>>();
  /** Ids whose file did not read: logged once, never written in this run. */
  private readonly unreadable = new Set<string>();
  /** Ids whose file was removed in this run: no later write makes one again. */
  private readonly removed = new Set<string>();

  constructor(dir: string, log: (message: string) => void = () => {}) {
    this.dir = dir;
    this.log = log;
  }

  private path(id: string): string {
    if (!safeId(id)) throw new Error('bad conversation id');
    return join(this.dir, `${id}.json`);
  }

  private run<T>(id: string, step: () => Promise<T>): Promise<T> {
    const before = this.chains.get(id) ?? Promise.resolve();
    const result = before.then(step);
    const tail = result.then(
      () => {},
      () => {},
    );
    this.chains.set(id, tail);
    void tail.then(() => {
      if (this.chains.get(id) === tail) this.chains.delete(id);
    });
    return result;
  }

  private async readNow(id: string): Promise<UiStateRead> {
    const path = this.path(id);
    try {
      const st = await lstat(path);
      if (!st.isFile() || st.size > UI_STATE_READ_MAX) throw new UiStateUnreadableError();
      const text = await readFile(path, 'utf8');
      if (Buffer.byteLength(text) > UI_STATE_READ_MAX) throw new UiStateUnreadableError();
      return { records: parseUiStateFile(text), writable: !this.unreadable.has(id) };
    } catch (error) {
      if (missing(error)) return { records: noUiRecords(), writable: !this.unreadable.has(id) };
      if (!this.unreadable.has(id)) {
        this.unreadable.add(id);
        this.log(`ui state of conversation ${id} does not read; its views keep their first values`);
      }
      return { records: noUiRecords(), writable: false };
    }
  }

  private async writeNow(id: string, records: Readonly<UiRecords>): Promise<void> {
    if (this.unreadable.has(id) || this.removed.has(id)) return;
    const path = this.path(id);
    if (Object.keys(records).length === 0) {
      await unlink(path).catch((error: unknown) => {
        if (!missing(error)) throw error;
      });
      return;
    }
    await mkdir(this.dir, { recursive: true, mode: 0o700 });
    await writeFileAtomic(path, uiStateFileText(records));
  }

  /** Every queued read and write is done (a feed that closed earlier may still be writing). */
  async settled(): Promise<void> {
    while (this.chains.size > 0) await Promise.all(this.chains.values());
  }

  read(id: string): Promise<UiStateRead> {
    return this.run(id, () => this.readNow(id));
  }

  write(id: string, records: Readonly<UiRecords>): Promise<void> {
    const copy = { ...records };
    return this.run(id, () => this.writeNow(id, copy));
  }

  /** A rewind: the records of entries at or after `from` go. */
  cut(id: string, from: number): Promise<void> {
    return this.run(id, async () => {
      const read = await this.readNow(id);
      if (!read.writable) return;
      const kept = uiRecordsBefore(read.records, from);
      if (Object.keys(kept).length === Object.keys(read.records).length) return;
      await this.writeNow(id, kept);
    });
  }

  /** A fork: the records of `from`'s entries before `before` (its copy gets them); none when its file does not read. */
  async kept(from: string, before: number): Promise<UiRecords> {
    const read = await this.read(from);
    return read.writable ? uiRecordsBefore(read.records, before) : noUiRecords();
  }

  /** The conversation is deleted: its file goes, and no later write makes it again. */
  remove(id: string): Promise<void> {
    this.removed.add(id);
    return this.run(id, async () => {
      await unlink(this.path(id)).catch((error: unknown) => {
        if (!missing(error)) throw error;
      });
    });
  }
}
