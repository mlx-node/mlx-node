/**
 * `gmail-drafts/<conversation id>.json` (0600): what became of each `gmail_draft` call of a conversation, by tool call
 * id: sent (the account, Gmail's message and thread ids, the time, and To, Cc, Subject and body as they were sent), unknown (Send
 * was pressed and the request may have reached Gmail; written before the request goes) or discarded. The model's
 * draft stays in the agent's session file. Removed with the conversation.
 *
 * A file holds at most {@link FILE_TEXT_BUDGET} bytes: past it, the oldest sent and unknown records give up their Cc,
 * Subject and body (never their state and ids, which keep a draft from being sent again). Only a missing file reads
 * as no records: a file that does not read whole (not a file, past {@link FILE_READ_MAX}, bad JSON, one entry that
 * does not read) is {@link DraftsUnreadableError}, and nothing writes over it. No record is ever dropped to make room: a conversation holds at most
 * {@link DRAFTS_MAX} records, and past that a new one is refused ({@link DraftsFullError}), so its draft is not sent.
 */

import { chmod, lstat, mkdir, readFile, unlink } from 'node:fs/promises';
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

/** A conversation holds {@link DRAFTS_MAX} records: a record for one more call is not written. */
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

/** One file per conversation; reads, writes and removes of one conversation run in the order they were asked for. */
export class GmailDraftStore {
  readonly dir: string;
  private readonly chains = new Map<string, Promise<void>>();
  private readonly removed = new Set<string>();

  constructor(dir: string) {
    this.dir = dir;
  }

  private path(id: string): string {
    if (!safeId(id)) throw new Error('bad conversation id');
    return join(this.dir, `${id}.json`);
  }

  private serial<T>(id: string, run: () => Promise<T>): Promise<T> {
    const next = (this.chains.get(id) ?? Promise.resolve()).then(run, run);
    const tail = next.then(
      () => {},
      () => {},
    );
    this.chains.set(id, tail);
    void tail.then(() => {
      if (this.chains.get(id) === tail) this.chains.delete(id);
    });
    return next;
  }

  async settled(): Promise<void> {
    await Promise.all(this.chains.values());
  }

  /** The records of a conversation; none when it has no file. Rejects with {@link DraftsUnreadableError}. */
  read(id: string): Promise<Record<string, GmailDraftRecord>> {
    return this.serial(id, () => this.readNow(id));
  }

  private async readNow(id: string): Promise<Record<string, GmailDraftRecord>> {
    const path = this.path(id);
    let text: string;
    try {
      const info = await lstat(path);
      if (!info.isFile() || info.size > FILE_READ_MAX) throw new DraftsUnreadableError();
      text = await readFile(path, 'utf8');
    } catch (error) {
      if (missing(error)) return noRecords();
      throw error instanceof DraftsUnreadableError ? error : new DraftsUnreadableError();
    }
    return parseDraftsFile(text);
  }

  /**
   * Writes the record of one call; rejects when the conversation was removed, it holds {@link DRAFTS_MAX} records and
   * this call has none ({@link DraftsFullError}), the file did not read ({@link DraftsUnreadableError}: it stays as it
   * is), or the file could not be written.
   */
  put(id: string, call: string, record: GmailDraftRecord): Promise<void> {
    return this.serial(id, async () => {
      if (this.removed.has(id)) throw new Error('conversation deleted');
      if (!isCallId(call)) throw new Error('bad call id');
      const drafts = await this.readNow(id);
      if (!(call in drafts) && Object.keys(drafts).length >= DRAFTS_MAX) throw new DraftsFullError();
      drafts[call] = record;
      await mkdir(this.dir, { recursive: true, mode: 0o700 });
      await chmod(this.dir, 0o700);
      await writeFileAtomic(this.path(id), draftsFileText(drafts));
    });
  }

  /** Deletes the record of one call (the draft is open again); rejects when the file did not read or was not written. */
  delete(id: string, call: string): Promise<void> {
    return this.serial(id, async () => {
      if (this.removed.has(id)) return;
      const drafts = await this.readNow(id);
      if (!(call in drafts)) return;
      delete drafts[call];
      await writeFileAtomic(this.path(id), draftsFileText(drafts));
    });
  }

  /** Deletes the file whatever it holds; every later write of this conversation is refused for the rest of the run. */
  remove(id: string): Promise<void> {
    return this.serial(id, async () => {
      this.removed.add(id);
      try {
        await unlink(this.path(id));
      } catch (error) {
        if (!missing(error)) throw error;
      }
    });
  }
}
