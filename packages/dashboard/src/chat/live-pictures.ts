/**
 * The pictures of the messages the host sent in this app run, by the `live:<uuid>` ref their entry carries, so the
 * page can show them before the agent's file is read, and after a page reload. Memory only: nothing outlives the host.
 */

import { randomUUID } from 'node:crypto';

import { type AttachmentInput, LIVE_PICTURES_PREFIX } from './attachment-rule.js';

/** Base64 kept across every conversation; past it the oldest pictures of ended turns are read from disk instead. */
export const LIVE_PICTURES_MAX_BASE64 = 64 * 1024 * 1024;

/** One picture's bytes, the disk ref its message moved to, or null when nothing is held for it. */
export type LiveAnswer = { mediaType: string; data: string } | { disk: string } | null;

interface LiveSet {
  conversation: string;
  turnId: string;
  /** Each picture's base64 by its block: the k-th picture of the message is block k, as `sentViews` numbers it. */
  blocks: ReadonlyMap<number, { mediaType: string; data: string }>;
  chars: number;
  ended: boolean;
  /** Its move to disk started: it no longer counts against the limit. */
  moving: boolean;
  /** The disk ref (`p<promptIndex>`) it moved to. */
  disk: string | null;
}

export class LivePictures {
  /** In the order sent: the first ended one is the oldest. */
  private readonly sets = new Map<string, LiveSet>();
  private chars = 0;

  /**
   * `diskRef`: the disk ref of a conversation's message, once its prompt is stored; null when none is found, and the
   * pictures then cannot be shown.
   */
  constructor(
    private readonly diskRef: (conversation: string, ref: string) => Promise<string | null>,
    private readonly maxChars: number = LIVE_PICTURES_MAX_BASE64,
  ) {}

  /** Keeps the pictures of a message whose turn `turnId` just started; its ref, or null when it has none. */
  add(conversation: string, turnId: string, attachments: readonly AttachmentInput[]): string | null {
    const blocks = new Map<number, { mediaType: string; data: string }>();
    let chars = 0;
    for (const item of attachments) {
      if (item.kind !== 'image') continue;
      blocks.set(blocks.size, { mediaType: item.mediaType, data: item.data });
      chars += item.data.length;
    }
    if (blocks.size === 0) return null;
    const ref = `${LIVE_PICTURES_PREFIX}${randomUUID()}`;
    this.sets.set(ref, { conversation, turnId, blocks, chars, ended: false, moving: false, disk: null });
    this.chars += chars;
    this.shrink();
    return ref;
  }

  /** The turn ended: its pictures may move to disk. */
  ended(conversation: string, turnId: string): void {
    for (const set of this.sets.values()) {
      if (set.conversation === conversation && set.turnId === turnId) set.ended = true;
    }
    this.shrink();
  }

  get(conversation: string, ref: string, block: number): LiveAnswer {
    const set = this.sets.get(ref);
    if (set === undefined || set.conversation !== conversation) return null;
    if (set.disk !== null) return { disk: set.disk };
    return set.blocks.get(block) ?? null;
  }

  /** Drops the conversation's pictures whose refs `refs` lacks: a rewind, a reseed from disk, a close. */
  keep(conversation: string, refs: ReadonlySet<string> = new Set()): void {
    for (const [ref, set] of this.sets) {
      if (set.conversation === conversation && !refs.has(ref)) this.drop(ref, set);
    }
  }

  clear(): void {
    this.sets.clear();
    this.chars = 0;
  }

  /** The base64 counted against the limit now. */
  held(): number {
    return this.chars;
  }

  private drop(ref: string, set: LiveSet): void {
    this.sets.delete(ref);
    if (!set.moving) this.chars -= set.chars;
  }

  /** Past the limit, ended turns move to disk oldest first; the bytes stay until the disk ref is known. */
  private shrink(): void {
    for (const [ref, set] of this.sets) {
      if (this.chars <= this.maxChars) return;
      if (!set.ended || set.moving) continue;
      set.moving = true;
      this.chars -= set.chars;
      void this.diskRef(set.conversation, ref)
        .catch(() => null)
        .then((disk) => {
          if (this.sets.get(ref) !== set) return;
          if (disk === null) {
            this.sets.delete(ref);
            return;
          }
          set.disk = disk;
          set.blocks = new Map();
        });
    }
  }
}
