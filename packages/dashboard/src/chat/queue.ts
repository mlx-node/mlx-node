/**
 * The queue of one conversation: messages typed while an answer runs, sent one at a time when the conversation is
 * free. The host owns it (the agent's own queue starts its next turn with no host step between). A hold stops it until
 * the user's Send next; an empty queue is never held.
 */

import { randomUUID } from 'node:crypto';

import { attachmentView, type AttachmentInput } from './attachment-rule.js';
import { QUEUE_MAX, type QueueHold, type QueueState } from './types.js';

export const QUEUE_FULL_MESSAGE = '5 messages wait. Remove one to queue more.';

/** What a message to Personal carries beside its text and files. */
export interface ThreadExtras {
  /** Parts of the text that were pasted. */
  pasted: string[];
  /** `message:<id>` or `job:<id>`. */
  about: string | null;
  /** The model to answer with; null: the one the session has. */
  modelId: string | null;
}

/** A queued message as the host keeps it (and `composer/<id>.json` stores it). */
export interface QueueRow {
  id: string;
  text: string;
  attachments: AttachmentInput[];
  /** Work: what the chip said when the row was queued. */
  plan?: boolean;
  queuedAt: number;
  /**
   * Typed while a history op or a recap ran, where a free conversation would have sent it at once: it goes when the op
   * ends though older rows are held. A hold made after it holds it too. Memory only.
   */
  unheld?: true;
  /**
   * A paired peer typed it, gave it its words, or let it go with Send next: its turn is the peer's (`unlinkedOnly` in
   * `LoadInput`), so it asks 1Password for nothing. Stored with the row.
   */
  unlinkedOnly?: true;
  /** Personal. */
  thread?: ThreadExtras;
  /** The hidden note of the view event that sent it (`UiDocs.sent`). Stored with the row; never in the page's view. */
  uiNote?: string;
  /** The view entry of the fence whose event made {@link uiNote}: a rewind that cuts it drops the note. */
  uiEntry?: number;
}

/** A piece of a pasted part that proves the part still stands in a text, changed by hand. */
const PASTED_PIECE = 24;
/** A text this long without a list of its pasted parts counts as pasted. */
const TYPED_MAX = 1_000;
const PASTED_MIN = 80;

/**
 * The pasted parts of an edited message; the edit names none itself. Only typed words can allow something, so when a
 * part was changed, or a long text got longer by what may be a paste, all of the text counts as pasted.
 */
function pastedAfterEdit(thread: ThreadExtras, before: string, text: string): string[] {
  const whole = thread.pasted.filter((part) => text.includes(part));
  const isChanged = (part: string): boolean => {
    for (let at = 0; at + PASTED_PIECE <= part.length; at += PASTED_PIECE) {
      if (text.includes(part.slice(at, at + PASTED_PIECE))) return true;
    }
    return false;
  };
  const grew = text.length > TYPED_MAX && text.length > before.length + PASTED_MIN;
  return grew || thread.pasted.some((part) => !whole.includes(part) && isChanged(part)) ? [text] : whole;
}

/** Characters of a queued row's ui note at most. */
export const QUEUE_UI_NOTE_MAX = 256 * 1024;

function dropUiNote(row: QueueRow): void {
  delete row.uiNote;
  delete row.uiEntry;
}

export class ConversationQueue {
  private rows: QueueRow[];
  private readonly editing = new Set<string>();
  /** The rows of {@link editing} a paired peer opened for edit: no one's press that ends them lets the rows go as the peer's. */
  private readonly peerEdits = new Set<string>();
  /** Rows whose Send now waits for the agent's reply: sent by the list too, the agent would have them twice. */
  private readonly steering = new Set<string>();
  /**
   * The row whose turn starts: out of the view and of the routes, but kept (and stored) until its prompt went to the
   * agent, so a Stop or a failure before that gives it back with its files.
   */
  private starting: { id: string; turnId: string } | null = null;
  private hold: QueueHold | null;

  constructor(rows: readonly QueueRow[] = [], held: QueueHold | null = null) {
    this.rows = rows.slice(0, QUEUE_MAX).map((row) => ({ ...row }));
    this.hold = this.rows.length === 0 ? null : held;
  }

  get size(): number {
    return this.rows.length;
  }

  get held(): QueueHold | null {
    return this.hold;
  }

  /** {@link QUEUE_MAX} rows wait: no row can be added. */
  get full(): boolean {
    return this.rows.length >= QUEUE_MAX;
  }

  /** The new row, or null when the queue is {@link full}. */
  add(input: Omit<QueueRow, 'id'>): QueueRow | null {
    if (this.full) return null;
    const row: QueueRow = { id: randomUUID(), ...input, attachments: [...input.attachments] };
    this.rows.push(row);
    return row;
  }

  /** A row the user can act on: the one whose turn starts is not one. */
  row(id: string): QueueRow | undefined {
    if (id === this.starting?.id) return undefined;
    return this.rows.find((r) => r.id === id);
  }

  /** The row id currently starting (for `turnId` if provided), or null. */
  startingRowId(turnId?: string): string | null {
    if (this.starting === null) return null;
    if (turnId !== undefined && this.starting.turnId !== turnId) return null;
    return this.starting.id;
  }

  /** The row's turn was started: it waits out of the list for {@link sent} or {@link notSent} of that turn. */
  sending(id: string, turnId: string): void {
    if (this.row(id) !== undefined) this.starting = { id, turnId };
  }

  /** The turn's prompt went to the agent: its row leaves. False when no row waits for this turn. */
  sent(turnId: string): boolean {
    const starting = this.starting;
    if (starting === null || starting.turnId !== turnId) return false;
    this.starting = null;
    return this.remove(starting.id);
  }

  /** The turn ended before its prompt went to the agent: its row is back in its place. */
  notSent(turnId: string): boolean {
    if (this.starting === null || this.starting.turnId !== turnId) return false;
    this.starting = null;
    return true;
  }

  /** New text for a row (new words drop its ui note); its edit ends. `peer`: a paired peer's words, so the row is the peer's. False when no row has this id. */
  edit(id: string, text: string, peer = false): boolean {
    const row = this.row(id);
    if (row === undefined) return false;
    if (row.thread !== undefined) row.thread = { ...row.thread, pasted: pastedAfterEdit(row.thread, row.text, text) };
    if (text !== row.text) dropUiNote(row);
    row.text = text;
    if (peer) row.unlinkedOnly = true;
    this.endEdit(id);
    return true;
  }

  /** A rewind cut the view from `entry` on: rows sent from views it removed keep their words, not their notes. */
  cutUiNotes(entry: number): boolean {
    let cut = false;
    for (const row of this.rows) {
      if (row.uiNote === undefined || (row.uiEntry ?? entry) < entry) continue;
      dropUiNote(row);
      cut = true;
    }
    return cut;
  }

  /** A page opened or closed the row for edit; `peer`: a paired peer's page opened it. False when no row has this id. */
  setEditing(id: string, on: boolean, peer = false): boolean {
    if (this.row(id) === undefined) return false;
    if (!on) {
      this.endEdit(id);
      return true;
    }
    this.editing.add(id);
    if (peer) this.peerEdits.add(id);
    return true;
  }

  private endEdit(id: string): void {
    this.editing.delete(id);
    this.peerEdits.delete(id);
  }

  /** A row a paired peer opened for edit is still open. */
  get peerEditing(): boolean {
    return this.peerEdits.size > 0;
  }

  /** A Send now of the row went out (`on`) or settled. False when no row has this id. */
  setSteering(id: string, on: boolean): boolean {
    if (this.row(id) === undefined) return false;
    if (on) this.steering.add(id);
    else this.steering.delete(id);
    return true;
  }

  isSteering(id: string): boolean {
    return this.steering.has(id);
  }

  /** Every edit ends (no page is left to finish it); true when one was open. */
  endEdits(): boolean {
    const any = this.editing.size > 0;
    this.editing.clear();
    this.peerEdits.clear();
    return any;
  }

  remove(id: string): boolean {
    if (id === this.starting?.id) return false;
    const before = this.rows.length;
    this.rows = this.rows.filter((r) => r.id !== id);
    this.endEdit(id);
    this.steering.delete(id);
    if (this.rows.length === 0) this.hold = null;
    return this.rows.length !== before;
  }

  /** Every row the user can act on leaves. */
  clear(): void {
    this.rows = this.rows.filter((r) => r.id === this.starting?.id);
    this.editing.clear();
    this.peerEdits.clear();
    this.steering.clear();
    this.hold = null;
  }

  /**
   * The first hold stays: it is why the user's last say stopped the list. An empty queue takes none. Every row, the
   * unheld ones too, waits under it from now.
   */
  holdFor(hold: QueueHold): boolean {
    for (const row of this.rows) delete row.unheld;
    if (this.rows.length === 0 || this.hold !== null) return false;
    this.hold = hold;
    return true;
  }

  release(): boolean {
    const was = this.hold !== null;
    this.hold = null;
    return was;
  }

  /** A row is open for edit or its Send now waits: {@link next} sends no row. */
  get waiting(): boolean {
    return this.editing.size > 0 || this.steering.size > 0;
  }

  /**
   * A paired peer's Send next lets the rows go, as does its change that ends the last edit or Send now the rows waited
   * for: every row queued now is the peer's. True when a row changed.
   */
  peerReleased(): boolean {
    let changed = false;
    for (const row of this.rows) {
      if (row.unlinkedOnly === true) continue;
      row.unlinkedOnly = true;
      changed = true;
    }
    return changed;
  }

  /**
   * The row the queue sends next: the first one, or while it is held the first unheld one; none while it is empty, a
   * row is open for edit, a Send now is in flight or a row's turn starts.
   */
  next(): QueueRow | null {
    if (this.editing.size > 0 || this.steering.size > 0 || this.starting !== null) return null;
    if (this.hold !== null) return this.rows.find((row) => row.unheld === true) ?? null;
    return this.rows[0] ?? null;
  }

  /** The rows as the store keeps them. */
  stored(): QueueRow[] {
    return this.rows.map(({ unheld: _unheld, ...row }) => ({
      ...row,
      attachments: [...row.attachments],
    }));
  }

  /**
   * The page's view, not yet redacted: text, files as names and sizes. The row whose turn starts is in the thread, and
   * still in `count`, as in {@link full}.
   */
  view(): QueueState {
    return {
      items: this.rows
        .filter((row) => row.id !== this.starting?.id)
        .map((row) => ({
          id: row.id,
          text: row.text,
          files: row.attachments.map(attachmentView),
          ...(row.plan === undefined ? {} : { plan: row.plan }),
          queuedAt: row.queuedAt,
          editing: this.editing.has(row.id),
          ...(row.uiNote === undefined ? {} : { view: true as const }),
        })),
      held: this.hold === null ? null : { ...this.hold },
      count: this.rows.length,
    };
  }
}
