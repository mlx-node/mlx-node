/**
 * The generated UI of one conversation while a client that draws it watches, or a pass or an input needs it: the
 * engine (`UiDocs`), the entries it holds and which of them it holds as streaming, and the conversation's ui-state
 * records with their debounced writer. Every call is synchronous, on the thread that runs `Conversation`.
 *
 * The feed sends the engine only assistant entries (never thinking). An entry it has not seen gets its whole text;
 * after that it gets what was added at the end, read from the shown entry itself. An entry that existed before the
 * feed and holds no fence (no "```" and no "~~~") is not sent until it holds one.
 */

import type { TranscriptEntry } from '../../agent-sessions/types.js';
import type { TranscriptOp } from '../types.js';
import { mergeUiRecord, uiKeyEntry, uiKeyRef, type UiRecords } from './store.js';
import type {
  UiDocs,
  UiEntry,
  UiError,
  UiEvent,
  UiFenceMeta,
  UiInput,
  UiOp,
  UiPassAsk,
  UiResult,
  UiStoredPass,
  UiTextChange,
} from './types.js';

export interface UiFeed {
  snapshot(): UiEntry[];
  /** `open` holds the indices of the entries still streaming (`Conversation.open`). */
  changes(ops: readonly TranscriptOp[], open: { has(index: number): boolean }): UiOp[] | undefined;
  cut(from: number): UiOp[];
  input(input: UiInput): { ops: UiOp[] } | { refused: 'ui-stale' | 'ui-not-ready' | 'bad-input' };
  sent(event: UiEvent): { ops: UiOp[]; note: string | null };
  pass(ref: UiFenceRef, text: string, done: boolean): UiOp[];
  rekey(redact: (text: string) => string): UiOp[];
  close(): Promise<void>;
}

export interface UiFenceRef {
  entry: number;
  ordinal: number;
  key: string;
}

/** A `sync` carries the trees of this many newest assistant entries; older answers show their code panels. */
export const UI_SYNC_ENTRIES = 50;
/** The ui-state file is written this long after the last change, and at once when the feed closes. */
export const UI_STORE_DELAY_MS = 500;

export interface ConversationUiFeedOptions {
  docs: UiDocs;
  /** The conversation's entries as its clients were sent them (`Conversation.shownEntries`). */
  view: () => readonly TranscriptEntry[];
  /** The conversation's ui-state records, as the file held them. */
  records: UiRecords;
  /** False: the file did not read, so stored state is off and nothing is written. */
  writable: boolean;
  save: (records: UiRecords) => Promise<void>;
  /** Marker fences that settled with no stored pass result; called after the call that settled them returned. */
  onAsks?: (asks: UiPassAsk[]) => void;
  log?: (message: string) => void;
  storeDelayMs?: number;
  /** Called once, at the first {@link ConversationUiFeed.close}. */
  onClosed?: () => void;
}

function hasFence(text: string): boolean {
  return text.includes('```') || text.includes('~~~');
}

type Touch = 'push' | 'set' | 'text' | 'end';

export class ConversationUiFeed implements UiFeed {
  private readonly docs: UiDocs;
  private readonly view: () => readonly TranscriptEntry[];
  private readonly records: UiRecords;
  private readonly writable: boolean;
  private readonly save: (records: UiRecords) => Promise<void>;
  private readonly onAsks: ((asks: UiPassAsk[]) => void) | undefined;
  private readonly log: (message: string) => void;
  private readonly storeDelayMs: number;
  private readonly onClosed: (() => void) | undefined;
  /** The text length the engine holds of each entry it was sent. */
  private readonly known = new Map<number, number>();
  /** The entries the engine holds as streaming (last sent with `done: false`). */
  private readonly streaming = new Set<number>();
  private timer: ReturnType<typeof setTimeout> | null = null;
  private dirty = false;
  /** The last write started: close waits for it, as its failure makes the feed dirty again. */
  private saving: Promise<void> = Promise.resolve();
  private closing: Promise<void> | null = null;

  constructor(options: ConversationUiFeedOptions) {
    this.docs = options.docs;
    this.view = options.view;
    this.records = options.records;
    this.writable = options.writable;
    this.save = options.save;
    this.onAsks = options.onAsks;
    this.log = options.log ?? (() => {});
    this.storeDelayMs = options.storeDelayMs ?? UI_STORE_DELAY_MS;
    this.onClosed = options.onClosed;
  }

  get closed(): boolean {
    return this.closing !== null;
  }

  snapshot(): UiEntry[] {
    if (this.closed) return [];
    const view = this.view();
    const shown = new Set<number>();
    for (let i = view.length - 1; i >= 0 && shown.size < UI_SYNC_ENTRIES; i--) {
      if (view[i]!.kind === 'assistant') shown.add(i);
    }
    return this.docs.snapshot().filter((entry) => shown.has(entry.e));
  }

  changes(ops: readonly TranscriptOp[], open: { has(index: number): boolean }): UiOp[] | undefined {
    if (this.closed) return undefined;
    const view = this.view();
    const out: UiOp[] = [];
    let last = -1;
    for (const index of this.known.keys()) last = Math.max(last, index);
    if (last >= view.length) out.push(...this.cutEngine(view.length));
    let pushes = 0;
    for (const op of ops) if (op.op === 'push') pushes += 1;
    let push = view.length - pushes;
    const touched = new Map<number, Touch>();
    for (const op of ops) {
      if (op.op === 'push') touched.set(push++, 'push');
      else if (op.op === 'set') touched.set(op.index, touched.get(op.index) === 'push' ? 'push' : 'set');
      else if (op.op === 'text' && !touched.has(op.index)) touched.set(op.index, 'text');
    }
    for (const index of this.streaming) if (!open.has(index) && !touched.has(index)) touched.set(index, 'end');
    const changes: UiTextChange[] = [];
    for (const index of [...touched.keys()].sort((a, b) => a - b)) {
      if (index < 0 || index >= view.length) continue;
      const change = this.change(index, touched.get(index)!, view[index]!, open.has(index));
      if (change !== null) changes.push(change);
    }
    if (changes.length > 0) out.push(...this.update(changes));
    return out.length === 0 ? undefined : out;
  }

  cut(from: number): UiOp[] {
    if (this.closed) return [];
    const ops = this.cutEngine(from);
    let dropped = false;
    for (const key of Object.keys(this.records)) {
      const entry = uiKeyEntry(key);
      if (entry !== null && entry >= from) {
        delete this.records[key];
        dropped = true;
      }
    }
    if (dropped) this.touch();
    return ops;
  }

  input(input: UiInput): { ops: UiOp[] } | { refused: 'ui-stale' | 'ui-not-ready' | 'bad-input' } {
    if (this.closed) return { refused: 'ui-stale' };
    const result = this.docs.input(input);
    if (result.refused !== undefined) return { refused: result.refused };
    return { ops: this.absorb(result) };
  }

  sent(event: UiEvent): { ops: UiOp[]; note: string | null } {
    if (this.closed) return { ops: [], note: null };
    let out: ReturnType<UiDocs['sent']>;
    try {
      out = this.docs.sent(event);
    } catch {
      return { ops: [], note: null };
    }
    const ops = this.absorb(out.result);
    return { ops, note: out.stale ? null : out.note };
  }

  /** `last`: no repair round follows this text, so the parts of it that draw are kept. */
  pass(ref: UiFenceRef, text: string, done: boolean, last = false): UiOp[] {
    if (this.closed) return [];
    const result = this.docs.pass(ref.entry, ref.ordinal, ref.key, text, done, last);
    return result.refused === undefined ? this.absorb(result) : [];
  }

  /** The pass of a marker failed after its rounds (or was never run): it draws "failed" with Try again. */
  passFailed(ref: UiFenceRef, reason: string): UiOp[] {
    if (this.closed) return [];
    const result = this.docs.passFailed(ref.entry, ref.ordinal, ref.key, reason);
    return result.refused === undefined ? this.absorb(result) : [];
  }

  /** The pass ask of a settled marker, for Try again; null for a stale key or a fence that is not one. */
  ask(ref: UiFenceRef): UiPassAsk | null {
    return this.closed ? null : this.docs.ask(ref.entry, ref.ordinal, ref.key);
  }

  /** The parse and resolve errors of a settled fence; null for a stale key or a fence that is not settled. */
  errors(ref: UiFenceRef): UiError[] | null {
    return this.closed ? null : this.docs.errors(ref.entry, ref.ordinal, ref.key);
  }

  /** The fence's meta as a `sync` would carry it, or null when the engine holds no such fence. */
  meta(ref: UiFenceRef): UiFenceMeta | null {
    if (this.closed) return null;
    const entry = this.docs.snapshot().find((e) => e.e === ref.entry);
    return entry?.fences.find((f) => f.f === ref.ordinal)?.meta ?? null;
  }

  /** The stored pass result of a marker, as the file and this run's passes hold it. */
  storedPass(key: string): UiStoredPass | null {
    return this.records[key]?.pass ?? null;
  }

  /** A pass result for the marker `key`, written with the conversation's ui state. */
  storePass(key: string, pass: UiStoredPass): void {
    mergeUiRecord(this.records, { key, pass, at: pass.at });
    if (this.closed) {
      if (this.writable) void this.save({ ...this.records }).catch(() => this.log('ui state write failed'));
      return;
    }
    this.touch();
  }

  /**
   * A redaction key learned after a pass stored its text: the engine draws each stored result again from its redacted
   * text, and the file gets that text.
   */
  rekey(redact: (text: string) => string): UiOp[] {
    if (this.closed) return [];
    const ops: UiOp[] = [];
    for (const [key, record] of Object.entries(this.records)) {
      const stored = record.pass;
      if (stored === undefined) continue;
      const text = redact(stored.text);
      if (text === stored.text) continue;
      this.storePass(key, { ...stored, text });
      const ref = uiKeyRef(key);
      if (ref === null) continue;
      ops.push(...this.pass(ref, text, true, true));
      if (stored.status === 'failed') ops.push(...this.passFailed(ref, 'stored'));
    }
    return ops;
  }

  /** Writes what changed now (a fork copies the file next). A failed write leaves it to the next flush or the close. */
  flush(): Promise<void> {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    if (!this.dirty || !this.writable) return Promise.resolve();
    this.dirty = false;
    this.saving = this.save({ ...this.records }).catch(() => {
      this.dirty = true;
      this.log('ui state write failed');
    });
    return this.saving;
  }

  close(): Promise<void> {
    if (this.closing !== null) return this.closing;
    this.closing = this.closeWrites();
    this.onClosed?.();
    return this.closing;
  }

  private async closeWrites(): Promise<void> {
    await this.flush();
    await this.saving;
    if (this.dirty) await this.flush();
  }

  private change(index: number, touch: Touch, entry: TranscriptEntry, open: boolean): UiTextChange | null {
    const assistant = entry.kind === 'assistant';
    const text = assistant ? entry.text : '';
    const streaming = assistant && open;
    const held = this.known.get(index);
    let change: UiTextChange;
    if (held === undefined) {
      if (!assistant || (touch !== 'push' && !hasFence(text))) return null;
      change = { entry: index, text, done: !streaming };
    } else if (touch === 'push' || touch === 'set' || text.length < held) {
      change = { entry: index, text, done: !streaming };
    } else {
      const append = text.slice(held);
      if (append === '' && streaming === this.streaming.has(index)) return null;
      change = append === '' ? { entry: index, done: !streaming } : { entry: index, append, done: !streaming };
    }
    this.known.set(index, text.length);
    if (streaming) this.streaming.add(index);
    else this.streaming.delete(index);
    return change;
  }

  private update(changes: UiTextChange[]): UiOp[] {
    let result: UiResult;
    try {
      result = this.docs.update(changes);
    } catch {
      // A refused call shape: the engine kept what it had, so the next change of each entry is sent whole.
      this.log('ui engine refused a text change');
      for (const change of changes) this.known.delete(change.entry);
      return [];
    }
    return this.absorb(result);
  }

  private cutEngine(from: number): UiOp[] {
    for (const index of this.known.keys()) {
      if (index >= from) {
        this.known.delete(index);
        this.streaming.delete(index);
      }
    }
    return this.absorb(this.docs.cut(from));
  }

  private absorb(result: UiResult): UiOp[] {
    if (result.store !== undefined && result.store.length > 0) {
      for (const record of result.store) mergeUiRecord(this.records, record);
      this.touch();
    }
    const asks = result.asks;
    if (asks !== undefined && asks.length > 0 && this.onAsks !== undefined) {
      const onAsks = this.onAsks;
      queueMicrotask(() => onAsks(asks));
    }
    return result.ops;
  }

  private touch(): void {
    if (!this.writable) return;
    this.dirty = true;
    if (this.timer !== null) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      void this.flush();
    }, this.storeDelayMs);
  }
}
