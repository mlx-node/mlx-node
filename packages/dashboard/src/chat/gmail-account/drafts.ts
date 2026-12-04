/**
 * `gmail-drafts/<conversation id>.json` (0600): what became of each `gmail_draft` call of a conversation, by tool call
 * id: sent (Gmail's message and thread ids, the To line, the time) or discarded. The draft text itself stays in the
 * agent's session file. Removed with the conversation.
 */

import { chmod, lstat, mkdir, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import { isGmailId } from '../gmail/result-text.js';
import { writeFileAtomic } from '../paths.js';
import { safeId } from '../permission-log.js';
import type { GmailDraftRecord } from './types.js';

const FILE_READ_MAX = 256 * 1024;
const DRAFTS_MAX = 500;
const TO_MAX = 2000;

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
  if (r.state !== 'sent' || !isTime(r.at)) return null;
  if (typeof r.messageId !== 'string' || !isGmailId(r.messageId)) return null;
  if (typeof r.threadId !== 'string' || !isGmailId(r.threadId)) return null;
  if (typeof r.to !== 'string' || r.to.length > TO_MAX) return null;
  return { state: 'sent', messageId: r.messageId, threadId: r.threadId, to: r.to, at: r.at };
}

/** The records a file's text holds; entries that do not read are dropped. */
export function parseDraftsFile(text: string): Record<string, GmailDraftRecord> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return {};
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return {};
  const p = parsed as Record<string, unknown>;
  if (p.v !== 1 || typeof p.drafts !== 'object' || p.drafts === null || Array.isArray(p.drafts)) return {};
  const out: Record<string, GmailDraftRecord> = Object.create(null) as Record<string, GmailDraftRecord>;
  for (const [call, value] of Object.entries(p.drafts as Record<string, unknown>)) {
    if (!isCallId(call)) continue;
    const record = readRecord(value);
    if (record !== null) out[call] = record;
  }
  return out;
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

  read(id: string): Promise<Record<string, GmailDraftRecord>> {
    return this.serial(id, () => this.readNow(id));
  }

  private async readNow(id: string): Promise<Record<string, GmailDraftRecord>> {
    try {
      const path = this.path(id);
      const info = await lstat(path);
      if (!info.isFile() || info.size > FILE_READ_MAX) return {};
      return parseDraftsFile(await readFile(path, 'utf8'));
    } catch {
      return {};
    }
  }

  /** Writes the record of one call; rejects when the conversation was removed or the file could not be written. */
  put(id: string, call: string, record: GmailDraftRecord): Promise<void> {
    return this.serial(id, async () => {
      if (this.removed.has(id)) throw new Error('conversation deleted');
      if (!isCallId(call)) throw new Error('bad call id');
      const drafts = await this.readNow(id);
      drafts[call] = record;
      const kept = Object.entries(drafts).slice(-DRAFTS_MAX);
      await mkdir(this.dir, { recursive: true, mode: 0o700 });
      await chmod(this.dir, 0o700);
      await writeFileAtomic(this.path(id), `${JSON.stringify({ v: 1, drafts: Object.fromEntries(kept) })}\n`);
    });
  }

  /** Deletes the file; every later write of this conversation is refused for the rest of the run. */
  remove(id: string): Promise<void> {
    return this.serial(id, async () => {
      this.removed.add(id);
      try {
        await unlink(this.path(id));
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      }
    });
  }
}
