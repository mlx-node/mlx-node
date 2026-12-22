/**
 * `composer/<id>.json`: what one conversation's composer keeps across an app restart, its queued messages and its
 * thinking level. It holds text the user typed (and their files), so it is mode 0600, written whole through a temp
 * file, and removed with the conversation. A file that does not read back as rows is no rows.
 */

import { chmod, lstat, mkdir, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import { writeFileAtomic } from './paths.js';
import { safeId } from './permission-log.js';
import { QUEUE_UI_NOTE_MAX, type QueueRow, type ThreadExtras } from './queue.js';
import { checkAttachments, checkText } from './route-input.js';
import { isThinkingLevel } from './thinking-levels.js';
import { QUEUE_MAX, type ThinkingLevel } from './types.js';

/** Five rows of the largest message the prompt route takes, with room for JSON. */
const STORE_READ_MAX = 48 * 1024 * 1024;

export interface ComposerRecord {
  queue: QueueRow[];
  /** Absent: the model's default level. */
  thinking?: ThinkingLevel;
  /** Opt-in detailed per-turn perf metrics for `/export-for-debug`; absent means off. */
  perfMetrics?: boolean;
}

function threadOf(value: unknown): ThreadExtras | null {
  if (typeof value !== 'object' || value === null) return null;
  const { pasted, about, modelId } = value as Record<string, unknown>;
  if (!Array.isArray(pasted) || !pasted.every((part): part is string => typeof part === 'string')) return null;
  if (about !== null && typeof about !== 'string') return null;
  if (modelId !== null && typeof modelId !== 'string') return null;
  return { pasted, about, modelId };
}

function rowOf(value: unknown): QueueRow | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const r = value as Record<string, unknown>;
  if (typeof r.id !== 'string' || !safeId(r.id) || typeof r.text !== 'string') return null;
  if (typeof r.queuedAt !== 'number' || !Number.isFinite(r.queuedAt)) return null;
  if (!Array.isArray(r.attachments)) return null;
  if (r.plan !== undefined && typeof r.plan !== 'boolean') return null;
  if (r.unlinkedOnly !== undefined && r.unlinkedOnly !== true) return null;
  const thread = r.thread === undefined ? undefined : threadOf(r.thread);
  if (thread === null) return null;
  if (r.uiNote !== undefined && (typeof r.uiNote !== 'string' || r.uiNote.length > QUEUE_UI_NOTE_MAX)) return null;
  const uiEntry = typeof r.uiEntry === 'number' && Number.isSafeInteger(r.uiEntry) && r.uiEntry >= 0 ? r.uiEntry : null;
  try {
    const text = checkText(r.text);
    const attachments = checkAttachments(r.attachments, text) ?? [];
    return {
      id: r.id,
      text,
      attachments,
      ...(r.plan === undefined ? {} : { plan: r.plan }),
      queuedAt: r.queuedAt,
      ...(r.unlinkedOnly === true ? { unlinkedOnly: true as const } : {}),
      ...(thread === undefined ? {} : { thread }),
      ...(typeof r.uiNote === 'string' && uiEntry !== null ? { uiNote: r.uiNote, uiEntry } : {}),
    };
  } catch {
    return null;
  }
}

/**
 * The record a file's text holds: rows that do not read are dropped, and at most {@link QUEUE_MAX} are kept; a level
 * that is not one is no level.
 */
export function readComposerRecord(text: string): ComposerRecord {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return { queue: [] };
  }
  if (typeof parsed !== 'object' || parsed === null || !Array.isArray((parsed as { queue?: unknown }).queue)) {
    return { queue: [] };
  }
  const queue: QueueRow[] = [];
  const seen = new Set<string>();
  for (const item of (parsed as { queue: unknown[] }).queue) {
    const row = rowOf(item);
    if (row === null || seen.has(row.id)) continue;
    seen.add(row.id);
    queue.push(row);
    if (queue.length === QUEUE_MAX) break;
  }
  const thinking = (parsed as { thinking?: unknown }).thinking;
  const perfMetrics = (parsed as { perfMetrics?: unknown }).perfMetrics === true;
  return {
    queue,
    ...(isThinkingLevel(thinking) ? { thinking } : {}),
    ...(perfMetrics ? { perfMetrics: true } : {}),
  };
}

export class ComposerStore {
  readonly dir: string;
  private chain: Promise<void> = Promise.resolve();
  /** Conversations whose file was removed: a write queued after the delete must not make it again. */
  private readonly removed = new Set<string>();

  constructor(dir: string) {
    this.dir = dir;
  }

  private path(id: string): string {
    if (!safeId(id)) throw new Error('bad conversation id');
    return join(this.dir, `${id}.json`);
  }

  private serial<T>(run: () => Promise<T>): Promise<T> {
    const next = this.chain.then(run, run);
    this.chain = next.then(
      () => {},
      () => {},
    );
    return next;
  }

  /** Resolves once every read, write and remove asked for so far has ended. */
  settled(): Promise<void> {
    return this.chain;
  }

  /** The record of a conversation; empty when the file is missing, a link, too large or unreadable. */
  read(id: string): Promise<ComposerRecord> {
    return this.serial(() => this.readNow(id));
  }

  private async readNow(id: string): Promise<ComposerRecord> {
    try {
      const path = this.path(id);
      const info = await lstat(path);
      if (!info.isFile() || info.size > STORE_READ_MAX) return { queue: [] };
      return readComposerRecord(await readFile(path, 'utf8'));
    } catch {
      return { queue: [] };
    }
  }

  /** Writes the rows; the stored level and perf-metrics switch stay. Rejects when it was not written. */
  write(id: string, record: Pick<ComposerRecord, 'queue'>): Promise<void> {
    return this.serial(async () => {
      const { thinking, perfMetrics } = await this.readNow(id);
      await this.writeNow(id, {
        queue: record.queue,
        ...(thinking === undefined ? {} : { thinking }),
        ...(perfMetrics === true ? { perfMetrics: true } : {}),
      });
    });
  }

  /** Writes the level (null: the model's default); the stored rows and perf-metrics switch stay. Rejects when it was not written. */
  setThinking(id: string, level: ThinkingLevel | null): Promise<void> {
    return this.serial(async () => {
      const { queue, perfMetrics } = await this.readNow(id);
      await this.writeNow(id, {
        queue,
        ...(level === null ? {} : { thinking: level }),
        ...(perfMetrics === true ? { perfMetrics: true } : {}),
      });
    });
  }

  /** Writes the opt-in perf-metrics switch (false clears it); the stored rows and thinking level stay. Rejects when it was not written. */
  setPerfMetrics(id: string, enabled: boolean): Promise<void> {
    return this.serial(async () => {
      const { queue, thinking } = await this.readNow(id);
      await this.writeNow(id, {
        queue,
        ...(thinking === undefined ? {} : { thinking }),
        ...(enabled ? { perfMetrics: true } : {}),
      });
    });
  }

  /** A record with no rows, no level and perf-metrics off removes the file. */
  private async writeNow(id: string, record: ComposerRecord): Promise<void> {
    const path = this.path(id);
    if (this.removed.has(id)) throw new Error('conversation deleted');
    if (record.queue.length === 0 && record.thinking === undefined && record.perfMetrics !== true) {
      await unlinkQuiet(path);
      return;
    }
    await mkdir(this.dir, { recursive: true, mode: 0o700 });
    await chmod(this.dir, 0o700);
    await writeFileAtomic(path, `${JSON.stringify(record)}\n`);
  }

  /** Deletes the file; every later write of this conversation is refused for the rest of the run. */
  remove(id: string): Promise<void> {
    return this.serial(async () => {
      this.removed.add(id);
      await unlinkQuiet(this.path(id));
    });
  }
}

async function unlinkQuiet(path: string): Promise<void> {
  try {
    await unlink(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
}
