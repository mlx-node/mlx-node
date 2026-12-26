/**
 * `imessage-drafts/<conversation id>.json` (0600): what became of each confirmation-gated `send_message` draft call,
 * by tool call id: `sent` (target, resolved chatGuid/handle/displayName, text, attachmentPath, time), `unknown` (Send
 * was pressed and Messages.app may have delivered it; written before AppleScript runs), or `discarded`.
 *
 * Mirrors `gmail-account/drafts.ts`: a conversation and all its forks share one file named after the root conversation
 * of the fork line, even after that root is deleted. `<deletedForkId>.fork.json` preserves the parent link for a
 * deleted intermediate fork while descendant forks remain. A file is deleted when the last conversation leading to it
 * is deleted.
 *
 * A file holds at most {@link FILE_TEXT_BUDGET} bytes: past it, the oldest `sent` and `unknown` records give up their
 * `text` (and if still over budget, optional `displayName`/`attachmentPath`), never their state or target/recipient
 * identity. Only a missing file reads as no records: an unreadable file rejects with
 * {@link IMessageDraftsUnreadableError} and is never overwritten. Past {@link DRAFTS_MAX} records, a new call is
 * refused with {@link IMessageDraftsFullError}.
 */

import { chmod, lstat, mkdir, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import { isCallId, type ForkLines } from '../gmail-account/drafts.js';
import { writeFileAtomic } from '../paths.js';
import { safeId } from '../permission-log.js';
import type { IMessageDraftRecord } from './types.js';

export { isCallId, type ForkLines };

export const FILE_TEXT_BUDGET = 8 * 1024 * 1024;
export const FILE_READ_MAX = 16 * 1024 * 1024;
export const DRAFTS_MAX = 500;
export const FIELD_MAX = 2_000;
export const TEXT_MAX = 20_000;

/** The file holds {@link DRAFTS_MAX} records: a record for one more call is not written. */
export class IMessageDraftsFullError extends Error {
  constructor() {
    super('too many iMessage draft records');
    this.name = 'IMessageDraftsFullError';
  }
}

/** The records file is there but does not read whole: what it holds is not known, so nothing is sent or written. */
export class IMessageDraftsUnreadableError extends Error {
  constructor() {
    super('iMessage draft records unreadable');
    this.name = 'IMessageDraftsUnreadableError';
  }
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function nullableField(value: unknown): string | null | undefined {
  if (value === null) return null;
  if (typeof value === 'string' && value.length <= FIELD_MAX) return value;
  return undefined;
}

function readRecord(value: unknown): IMessageDraftRecord | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const r = value as Record<string, unknown>;
  if (r.state === 'discarded') return isTime(r.at) ? { state: 'discarded', at: r.at } : null;
  if ((r.state !== 'sent' && r.state !== 'unknown') || !isTime(r.at)) return null;
  if (typeof r.target !== 'string' || r.target.length > FIELD_MAX) return null;
  if (typeof r.text !== 'string' || r.text.length > TEXT_MAX) return null;
  const chatGuid = nullableField(r.chatGuid);
  const handle = nullableField(r.handle);
  const displayName = nullableField(r.displayName);
  const attachmentPath = nullableField(r.attachmentPath);
  if (chatGuid === undefined || handle === undefined || displayName === undefined || attachmentPath === undefined) {
    return null;
  }
  return {
    state: r.state,
    target: r.target,
    chatGuid,
    handle,
    displayName,
    text: r.text,
    attachmentPath,
    at: r.at,
  };
}

/** The file's text for these records, oldest sent/unknown records stripped of their text until it fits the budget. */
export function imessageDraftsFileText(drafts: Record<string, IMessageDraftRecord>, budget = FILE_TEXT_BUDGET): string {
  const kept = Object.entries(drafts).map(([call, record]): [string, IMessageDraftRecord] => [call, { ...record }]);
  const text = (): string => `${JSON.stringify({ v: 1, drafts: Object.fromEntries(kept) })}\n`;
  let out = text();
  if (Buffer.byteLength(out) <= budget) return out;

  for (const [, record] of kept) {
    if (Buffer.byteLength(out) <= budget) break;
    if ((record.state !== 'sent' && record.state !== 'unknown') || record.text === '') continue;
    record.text = '';
    out = text();
  }
  if (Buffer.byteLength(out) <= budget) return out;

  for (const [, record] of kept) {
    if (Buffer.byteLength(out) <= budget) break;
    if (record.state !== 'sent' && record.state !== 'unknown') continue;
    if (record.displayName === null && record.attachmentPath === null) continue;
    record.displayName = null;
    record.attachmentPath = null;
    out = text();
  }
  return out;
}

function noRecords(): Record<string, IMessageDraftRecord> {
  return Object.create(null) as Record<string, IMessageDraftRecord>;
}

/**
 * The records a file's text holds. Text that is not a records file, or any entry that does not read, throws
 * {@link IMessageDraftsUnreadableError}: a dropped entry could be the sent record that prevents duplicate sends.
 */
export function parseIMessageDraftsFile(text: string): Record<string, IMessageDraftRecord> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new IMessageDraftsUnreadableError();
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new IMessageDraftsUnreadableError();
  }
  const p = parsed as Record<string, unknown>;
  if (p.v !== 1 || typeof p.drafts !== 'object' || p.drafts === null || Array.isArray(p.drafts)) {
    throw new IMessageDraftsUnreadableError();
  }
  const out = noRecords();
  for (const [call, value] of Object.entries(p.drafts as Record<string, unknown>)) {
    const record = isCallId(call) ? readRecord(value) : null;
    if (record === null) throw new IMessageDraftsUnreadableError();
    out[call] = record;
  }
  return out;
}

function missing(error: unknown): boolean {
  return (error as NodeJS.ErrnoException).code === 'ENOENT';
}

interface Chain {
  ids: string[];
  /** False when a kept fork link did not read: the rest of the line is not known. */
  whole: boolean;
}

const STATE_RANK: Readonly<Record<IMessageDraftRecord['state'], number>> = {
  discarded: 0,
  sending: 1,
  unknown: 1,
  sent: 2,
};

/** Of two records of one call, the one that says more of a delivery stays; of two equal ones, that of `into`. */
function merge(into: Record<string, IMessageDraftRecord>, from: Readonly<Record<string, IMessageDraftRecord>>): void {
  for (const [call, record] of Object.entries(from)) {
    const held = into[call];
    if (held === undefined || STATE_RANK[record.state] > STATE_RANK[held.state]) into[call] = record;
  }
}

function parseLink(text: string): string {
  try {
    const link = JSON.parse(text) as { v?: unknown; forkOf?: unknown } | null;
    if (link !== null && link.v === 1 && typeof link.forkOf === 'string' && safeId(link.forkOf)) return link.forkOf;
  } catch {
    // Refused below.
  }
  throw new IMessageDraftsUnreadableError();
}

/** One file per fork line; every read, write and remove runs in the order it was asked for. */
export class IMessageDraftStore {
  readonly dir: string;
  private readonly forks: () => ForkLines;
  private chain: Promise<void> = Promise.resolve();
  /** The chains of conversations deleted in this run: a Send may still settle after its delete. */
  private readonly left = new Map<string, Chain>();
  /** The ids whose files were removed in this run: no later write creates one again. */
  private readonly removed = new Set<string>();

  constructor(dir: string, forks: () => ForkLines = () => ({ parents: new Map(), forking: [] })) {
    this.dir = dir;
    this.forks = forks;
  }

  private path(id: string, kind: '.json' | '.fork.json' = '.json'): string {
    if (!safeId(id)) throw new Error('bad conversation id');
    return join(this.dir, `${id}${kind}`);
  }

  private serial<T>(run: () => Promise<T>): Promise<T> {
    const next = this.chain.then(run);
    this.chain = next.then(
      () => {},
      () => {},
    );
    return next;
  }

  settled(): Promise<void> {
    return this.chain;
  }

  private lines(): ForkLines {
    try {
      return this.forks();
    } catch {
      throw new IMessageDraftsUnreadableError();
    }
  }

  /** The text of a file; null when there is none. Rejects with {@link IMessageDraftsUnreadableError}. */
  private async textOf(path: string): Promise<string | null> {
    try {
      const info = await lstat(path);
      if (!info.isFile() || info.size > FILE_READ_MAX) throw new IMessageDraftsUnreadableError();
      return await readFile(path, 'utf8');
    } catch (error) {
      if (missing(error)) return null;
      throw error instanceof IMessageDraftsUnreadableError ? error : new IMessageDraftsUnreadableError();
    }
  }

  private async recordsOf(id: string): Promise<Record<string, IMessageDraftRecord>> {
    const text = await this.textOf(this.path(id));
    return text === null ? noRecords() : parseIMessageDraftsFile(text);
  }

  private async write(path: string, text: string): Promise<void> {
    await mkdir(this.dir, { recursive: true, mode: 0o700 });
    await chmod(this.dir, 0o700);
    await writeFileAtomic(path, text);
  }

  private async chainOf(id: string, parents: ForkLines['parents']): Promise<Chain> {
    const ids: string[] = [];
    let whole = true;
    for (let at: string | null = id; at !== null && safeId(at) && !ids.includes(at);) {
      const left = this.left.get(at);
      if (left !== undefined) return { ids: [...ids, ...left.ids], whole: left.whole };
      ids.push(at);
      let parent = parents.get(at);
      if (parent === undefined) {
        try {
          const text = await this.textOf(this.path(at, '.fork.json'));
          parent = text === null ? null : parseLink(text);
        } catch {
          whole = false;
          parent = null;
        }
      }
      at = parent;
    }
    return { ids, whole };
  }

  /** Every id a stored conversation (but `except`) or a fork still being written leads to. */
  private async reached(lines: ForkLines, except: string | null = null): Promise<Set<string>> {
    const ids = new Set<string>();
    const add = async (tip: string): Promise<void> => {
      if (!ids.has(tip)) for (const id of (await this.chainOf(tip, lines.parents)).ids) ids.add(id);
    };
    for (const tip of lines.parents.keys()) if (tip !== except) await add(tip);
    for (const tip of lines.forking) await add(tip);
    return ids;
  }

  /** The root id of a conversation's fork line, and every id of the line, nearest first. */
  private async lineOf(id: string): Promise<{ root: string; line: Set<string> }> {
    const { parents } = this.lines();
    const own = await this.chainOf(id, parents);
    if (!own.whole) throw new IMessageDraftsUnreadableError();
    const root = own.ids.at(-1);
    if (root === undefined) throw new Error('bad conversation id');
    const line = new Set(own.ids);
    for (const [tip, parent] of parents) {
      if (parent === null || line.has(tip)) continue;
      const chain = await this.chainOf(tip, parents);
      if (chain.whole && chain.ids.at(-1) === root) for (const member of chain.ids) line.add(member);
    }
    return { root, line };
  }

  /** The records of a conversation's fork line and the ids of the line. Rejects with {@link IMessageDraftsUnreadableError}. */
  read(id: string): Promise<{ drafts: Record<string, IMessageDraftRecord>; line: ReadonlySet<string> }> {
    return this.serial(async () => {
      const { line } = await this.lineOf(id);
      const drafts = noRecords();
      for (const member of line) merge(drafts, await this.recordsOf(member));
      return { drafts, line };
    });
  }

  /** Finds the record of a call strictly within `id`'s fork line (never scanning unrelated conversations). */
  find(id: string, callId: string): Promise<IMessageDraftRecord | null> {
    return this.serial(async () => {
      const { line } = await this.lineOf(id);
      const found = noRecords();
      for (const member of line) merge(found, await this.recordsOf(member));
      return found[callId] ?? null;
    });
  }

  /**
   * Writes the record of one call; rejects when the line was removed, its file holds {@link DRAFTS_MAX} records and
   * this call has none ({@link IMessageDraftsFullError}), a file did not read ({@link IMessageDraftsUnreadableError}),
   * or the file could not be written.
   */
  put(id: string, callId: string, record: IMessageDraftRecord): Promise<void> {
    return this.serial(async () => {
      if (!isCallId(callId)) throw new Error('bad call id');
      const { root } = await this.lineOf(id);
      if (this.removed.has(root)) throw new Error('conversation deleted');
      const drafts = await this.recordsOf(root);
      if (!(callId in drafts) && Object.keys(drafts).length >= DRAFTS_MAX) throw new IMessageDraftsFullError();
      drafts[callId] = record;
      await this.write(this.path(root), imessageDraftsFileText(drafts));
    });
  }

  /**
   * Deletes the record of one call strictly from `id`'s fork line (re-opening the draft); rejects when any file in
   * the line did not read or could not be written.
   */
  delete(id: string, callId: string): Promise<void> {
    return this.serial(async () => {
      const { line } = await this.lineOf(id);
      const entries: Array<{ member: string; drafts: Record<string, IMessageDraftRecord> }> = [];
      for (const member of line) {
        entries.push({ member, drafts: await this.recordsOf(member) });
      }
      for (const { member, drafts } of entries) {
        if (!(callId in drafts)) continue;
        delete drafts[callId];
        await this.write(this.path(member), imessageDraftsFileText(drafts));
      }
    });
  }

  /** Copies records from one file into another, unless either does not read. */
  private async fold(from: string, into: string): Promise<void> {
    let drafts: Record<string, IMessageDraftRecord>;
    try {
      const records = await this.recordsOf(from);
      if (Object.keys(records).length === 0) return;
      drafts = await this.recordsOf(into);
      merge(drafts, records);
    } catch {
      return;
    }
    await this.write(this.path(into), imessageDraftsFileText(drafts));
  }

  /**
   * Before a conversation is deleted: writes `<id>.fork.json` when a descendant fork still leads through it, and folds
   * any legacy per-fork records into the root file.
   */
  leave(id: string): Promise<void> {
    return this.serial(async () => {
      const lines = this.lines();
      const chain = await this.chainOf(id, lines.parents);
      const root = chain.ids.at(-1);
      if (chain.whole && root !== undefined && root !== id) await this.fold(id, root);
      const parent = lines.parents.get(id) ?? null;
      if (parent !== null && (await this.reached(lines, id)).has(id)) {
        await this.write(this.path(id, '.fork.json'), `${JSON.stringify({ v: 1, forkOf: parent })}\n`);
      }
      this.left.set(id, chain);
    });
  }

  /**
   * After a conversation is deleted: removes every file it led to that no remaining conversation leads to. A removed
   * file is never recreated for the rest of the run.
   */
  remove(id: string): Promise<void> {
    return this.serial(async () => {
      const lines = this.lines();
      const reached = await this.reached(lines);
      let failed: unknown;
      for (const gone of (await this.chainOf(id, lines.parents)).ids) {
        if (reached.has(gone)) continue;
        this.removed.add(gone);
        for (const path of [this.path(gone), this.path(gone, '.fork.json')]) {
          await unlink(path).catch((error: unknown) => {
            if (!missing(error)) failed = error;
          });
        }
      }
      if (failed !== undefined) throw failed;
    });
  }
}
