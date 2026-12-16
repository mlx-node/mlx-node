/**
 * `gmail-drafts/<conversation id>.json` (0600): what became of each `gmail_draft` call, by tool call id: sent (the
 * account, Gmail's message and thread ids, the time, and To, Cc, Subject and body as they were sent), unknown (Send
 * was pressed and the request may have reached Gmail; written before the request goes) or discarded. The model's
 * draft stays in the agent's session file.
 *
 * A fork holds the same calls under the same ids, so a conversation and all its forks share one file: that of the
 * first conversation of the line, also once that one is deleted. The line is read from the agent's sessions (each
 * copy names its original). `<conversation id>.fork.json` keeps that name for a deleted fork that has forks of its own.
 * A file goes with the last conversation that leads to it.
 *
 * A file holds at most {@link FILE_TEXT_BUDGET} bytes: past it, the oldest sent and unknown records give up their Cc,
 * Subject and body (never their state and ids, which keep a draft from being sent again). Only a missing file reads
 * as no records: a file that does not read whole (not a file, past {@link FILE_READ_MAX}, bad JSON, one entry that
 * does not read) is {@link DraftsUnreadableError}, and nothing writes over it. No record is ever dropped to make room:
 * a file holds at most {@link DRAFTS_MAX} records, and past that a new one is refused ({@link DraftsFullError}), so its
 * draft is not sent.
 */

import { chmod, lstat, mkdir, readdir, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import { isGmailId } from '../gmail/result-text.js';
import { writeFileAtomic } from '../paths.js';
import { safeId } from '../permission-log.js';
import { accountId } from './settings.js';
import type { GmailDraftRecord } from './types.js';

export const FILE_TEXT_BUDGET = 8 * 1024 * 1024;
const FILE_READ_MAX = 16 * 1024 * 1024;
/** 500 records with To at its longest still fit {@link FILE_TEXT_BUDGET} once their text is gone. */
export const DRAFTS_MAX = 500;
const FIELD_MAX = 2000;
const BODY_MAX = 100_000;

/** The file holds {@link DRAFTS_MAX} records: a record for one more call is not written. */
export class DraftsFullError extends Error {
  constructor() {
    super('too many draft records');
    this.name = 'DraftsFullError';
  }
}

/** The records file is there but does not read whole: what it holds is not known, so nothing is sent or written. */
export class DraftsUnreadableError extends Error {
  constructor() {
    super('draft records unreadable');
    this.name = 'DraftsUnreadableError';
  }
}

/** A tool call id as a draft record is keyed: printable ASCII without spaces, at most 128 characters. */
export function isCallId(value: string): boolean {
  if (value === '' || value.length > 128) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return false;
  }
  return true;
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function readRecord(value: unknown): GmailDraftRecord | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const r = value as Record<string, unknown>;
  if (r.state === 'discarded') return isTime(r.at) ? { state: 'discarded', at: r.at } : null;
  if ((r.state !== 'sent' && r.state !== 'unknown') || !isTime(r.at)) return null;
  if (typeof r.to !== 'string' || r.to.length > FIELD_MAX) return null;
  const account = accountId(r.account);
  if (account === null || account !== r.account) return null;
  let record: Extract<GmailDraftRecord, { to: string }>;
  if (r.state === 'unknown') record = { state: 'unknown', account, to: r.to, at: r.at };
  else {
    if (typeof r.messageId !== 'string' || !isGmailId(r.messageId)) return null;
    if (typeof r.threadId !== 'string' || !isGmailId(r.threadId)) return null;
    record = { state: 'sent', account, messageId: r.messageId, threadId: r.threadId, to: r.to, at: r.at };
  }
  if (
    typeof r.cc === 'string' &&
    r.cc.length <= FIELD_MAX &&
    typeof r.subject === 'string' &&
    r.subject.length <= FIELD_MAX &&
    typeof r.body === 'string' &&
    r.body.length <= BODY_MAX
  ) {
    record.cc = r.cc;
    record.subject = r.subject;
    record.body = r.body;
  }
  return record;
}

/** The file's text for these records, oldest sent records stripped of their text until it fits the budget. */
export function draftsFileText(drafts: Record<string, GmailDraftRecord>, budget = FILE_TEXT_BUDGET): string {
  const kept = Object.entries(drafts).map(([call, record]): [string, GmailDraftRecord] => [call, { ...record }]);
  const text = (): string => `${JSON.stringify({ v: 1, drafts: Object.fromEntries(kept) })}\n`;
  let out = text();
  for (const [, record] of kept) {
    if (Buffer.byteLength(out) <= budget) break;
    if ((record.state !== 'sent' && record.state !== 'unknown') || record.body === undefined) continue;
    delete record.cc;
    delete record.subject;
    delete record.body;
    out = text();
  }
  return out;
}

function noRecords(): Record<string, GmailDraftRecord> {
  return Object.create(null) as Record<string, GmailDraftRecord>;
}

/**
 * The records a file's text holds. Text that is not a records file, or any entry that does not read, is
 * {@link DraftsUnreadableError}: a dropped entry could be the sent record that keeps a draft from going again.
 */
export function parseDraftsFile(text: string): Record<string, GmailDraftRecord> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new DraftsUnreadableError();
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) throw new DraftsUnreadableError();
  const p = parsed as Record<string, unknown>;
  if (p.v !== 1 || typeof p.drafts !== 'object' || p.drafts === null || Array.isArray(p.drafts))
    throw new DraftsUnreadableError();
  const out = noRecords();
  for (const [call, value] of Object.entries(p.drafts as Record<string, unknown>)) {
    const record = isCallId(call) ? readRecord(value) : null;
    if (record === null) throw new DraftsUnreadableError();
    out[call] = record;
  }
  return out;
}

function missing(error: unknown): boolean {
  return (error as NodeJS.ErrnoException).code === 'ENOENT';
}

/** The fork lines of the stored conversations, as their sessions say them now. */
export interface ForkLines {
  /** Every stored conversation: the one it was forked from, or null. */
  parents: ReadonlyMap<string, string | null>;
  /** Conversations with a fork that is still being written. */
  forking: Iterable<string>;
}

/** A conversation, the one it was forked from, and so on to the first of the line. */
interface Chain {
  ids: string[];
  /** False when a kept fork link did not read: the rest of the line is not known. */
  whole: boolean;
}

const STATE_RANK: Readonly<Record<GmailDraftRecord['state'], number>> = {
  discarded: 0,
  sending: 1,
  unknown: 1,
  sent: 2,
};

/** Of two records of one call, the one that says more of a delivery stays; of two equal ones, that of `into`. */
function merge(into: Record<string, GmailDraftRecord>, from: Readonly<Record<string, GmailDraftRecord>>): void {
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
  throw new DraftsUnreadableError();
}

/** One file per fork line; every read, write and remove runs in the order it was asked for. */
export class GmailDraftStore {
  readonly dir: string;
  private readonly forks: () => ForkLines;
  private chain: Promise<void> = Promise.resolve();
  /** The chains of the conversations that were deleted in this run: a Send may still end after its delete. */
  private readonly left = new Map<string, Chain>();
  /** The ids whose files were removed in this run: no later write makes one again. */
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
      throw new DraftsUnreadableError();
    }
  }

  /** The text of a file; null when there is none. Rejects with {@link DraftsUnreadableError}. */
  private async textOf(path: string): Promise<string | null> {
    try {
      const info = await lstat(path);
      if (!info.isFile() || info.size > FILE_READ_MAX) throw new DraftsUnreadableError();
      return await readFile(path, 'utf8');
    } catch (error) {
      if (missing(error)) return null;
      throw error instanceof DraftsUnreadableError ? error : new DraftsUnreadableError();
    }
  }

  private async recordsOf(id: string): Promise<Record<string, GmailDraftRecord>> {
    const text = await this.textOf(this.path(id));
    return text === null ? noRecords() : parseDraftsFile(text);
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

  /** The id the file of a conversation's fork line is named after, and every id of the line, the nearest first. */
  private async lineOf(id: string): Promise<{ root: string; line: Set<string> }> {
    const { parents } = this.lines();
    const own = await this.chainOf(id, parents);
    if (!own.whole) throw new DraftsUnreadableError();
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

  /**
   * The records of a conversation's fork line, and the ids of the line; no records when it has no file. An earlier
   * version gave each fork a file of its own: those count too. Rejects with {@link DraftsUnreadableError}.
   */
  read(id: string): Promise<{ drafts: Record<string, GmailDraftRecord>; line: ReadonlySet<string> }> {
    return this.serial(async () => {
      const { line } = await this.lineOf(id);
      const drafts = noRecords();
      for (const member of line) merge(drafts, await this.recordsOf(member));
      return { drafts, line };
    });
  }

  /** Every records file that names a call, with its records. */
  private async naming(call: string): Promise<Map<string, Record<string, GmailDraftRecord>>> {
    const names = await readdir(this.dir).catch((error: unknown) => {
      if (missing(error)) return [];
      throw new DraftsUnreadableError();
    });
    const files = new Map<string, Record<string, GmailDraftRecord>>();
    for (const name of names) {
      if (!name.endsWith('.json') || name.endsWith('.fork.json')) continue;
      const path = join(this.dir, name);
      const text = await this.textOf(path).catch(() => null);
      if (text?.includes(call) === true) files.set(path, parseDraftsFile(text));
    }
    return files;
  }

  /**
   * The record of a call in any file. A call id is a UUID, so it is the record of this draft also where the line is
   * not known any more: an earlier version deleted a fork and did not keep the name of its original.
   */
  find(call: string): Promise<GmailDraftRecord | null> {
    return this.serial(async () => {
      const found = noRecords();
      for (const drafts of (await this.naming(call)).values()) merge(found, drafts);
      return found[call] ?? null;
    });
  }

  /**
   * Writes the record of one call; rejects when the line was removed, its file holds {@link DRAFTS_MAX} records and
   * this call has none ({@link DraftsFullError}), a file did not read ({@link DraftsUnreadableError}: it stays as it
   * is), or the file could not be written.
   */
  put(id: string, call: string, record: GmailDraftRecord): Promise<void> {
    return this.serial(async () => {
      if (!isCallId(call)) throw new Error('bad call id');
      const { root } = await this.lineOf(id);
      if (this.removed.has(root)) throw new Error('conversation deleted');
      const drafts = await this.recordsOf(root);
      if (!(call in drafts) && Object.keys(drafts).length >= DRAFTS_MAX) throw new DraftsFullError();
      drafts[call] = record;
      await this.write(this.path(root), draftsFileText(drafts));
    });
  }

  /**
   * Deletes the record of one call from every file that holds it, as {@link find} looks for it (the draft is open
   * again); rejects when a file did not read or was not written.
   */
  delete(id: string, call: string): Promise<void> {
    return this.serial(async () => {
      for (const member of (await this.lineOf(id)).line) await this.recordsOf(member);
      for (const [path, drafts] of await this.naming(call)) {
        if (!(call in drafts)) continue;
        delete drafts[call];
        await this.write(path, draftsFileText(drafts));
      }
    });
  }

  /** Copies the records of one file into another, unless one of them does not read: that one is never written over. */
  private async fold(from: string, into: string): Promise<void> {
    let drafts: Record<string, GmailDraftRecord>;
    try {
      const records = await this.recordsOf(from);
      if (Object.keys(records).length === 0) return;
      drafts = await this.recordsOf(into);
      merge(drafts, records);
    } catch {
      return;
    }
    await this.write(this.path(into), draftsFileText(drafts));
  }

  /**
   * Before the session of a conversation is deleted, which takes the name of its original with it: the name is kept
   * when a fork of it stays, and records in its own file (an earlier version) go to the file of the line. Rejects when
   * one of them could not be written, and the conversation must not be deleted then.
   */
  leave(id: string): Promise<void> {
    return this.serial(async () => {
      const lines = this.lines();
      const chain = await this.chainOf(id, lines.parents);
      const root = chain.ids.at(-1);
      if (chain.whole && root !== undefined && root !== id) await this.fold(id, root);
      const parent = lines.parents.get(id) ?? null;
      if (parent !== null && (await this.reached(lines, id)).has(id))
        await this.write(this.path(id, '.fork.json'), `${JSON.stringify({ v: 1, forkOf: parent })}\n`);
      this.left.set(id, chain);
    });
  }

  /**
   * After a conversation is deleted: removes every file it led to, whatever it holds, that no other conversation leads
   * to. A removed file is not written again for the rest of the run.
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
