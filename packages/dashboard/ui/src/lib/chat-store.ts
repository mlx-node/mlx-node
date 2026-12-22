/**
 * Chat streams for the page, on the pattern of `live.ts`: a stream is open only while someone reads it, a reconnect
 * (new connection generation) re-opens it on the new port, and a conversation stream closes while the window is
 * hidden (the host stream stays open: the nav badge needs it). `applyConversationEvent` is the pure reducer of one
 * conversation; a gap in `seq` asks for a fresh `sync`.
 */

import { subscribeChatHost, subscribeConversation, type Subscription } from './api';
import type {
  PermissionMark,
  ChatFailure,
  ChatHostEvent,
  ChatHostState,
  CommandView,
  CompactionState,
  CompactOutcome,
  ConversationEvent,
  ConversationInfo,
  ConversationNotice,
  HookRunState,
  Interaction,
  LiveActivity,
  LoginEnd,
  ModelSwitch,
  QueueState,
  RecapEnd,
  RecapState,
  RetryLive,
  RewindEndMark,
  RunView,
  TranscriptOp,
  TurnEnd,
  TurnOutcome,
  TurnState,
} from './chat-types';
import { getConnectionGeneration, getTransportUp, subscribeConnection } from './connection';
import type { PersonalState } from './personal/types';
import type { TranscriptEntry, TurnMetric } from './types';
import { applyUiOps, type UiEntries, uiFromSnapshot } from './ui-store';

export interface ConversationState {
  seq: number;
  conversation: ConversationInfo;
  entries: TranscriptEntry[];
  turns: TurnMetric[];
  turn: TurnState | null;
  interactions: Interaction[];
  /**
   * Requests the agent stopped waiting on (`interaction-closed` as `expired`), questions and MCP cards aside, counted while the page
   * holds the stream.
   */
  withdrawn: number;
  /** Question cards that closed with no answer (Stop, the agent's time limit, no window), counted the same way. */
  unanswered: number;
  /** MCP cards that closed with no answer (Stop, the server stopped waiting, no window), counted the same way. */
  mcpUnanswered: number;
  notices: ConversationNotice[];
  transcriptError: string | null;
  /** How the last turn ended, live or from the `sync`; null while none ended. */
  lastEnd: {
    turnId?: string;
    outcome?: TurnOutcome;
    failure?: ChatFailure;
    unsent?: true;
    model?: ModelSwitch;
    blocked?: string;
  } | null;
  gone: 'deleted' | 'unknown' | null;
  /** Every permission mark of the conversation, oldest first: `sync` replaces them, `permission-mark` appends one. */
  permissionMarks: PermissionMark[];
  /** Sign-in fills 1Password refused with its SDK switch off, oldest first: `sync` replaces them, `login-end` appends one. */
  loginEnds: LoginEnd[];
  /** The conversation's current context in tokens; null while unknown. */
  contextUsed: number | null;
  /** The agent compacts the conversation now; null when it does not. */
  compaction: CompactionState | null;
  /** How the last manual compaction this stream saw ended; a new object per end. Null after a `sync`. */
  compactionEnd: { outcome: CompactOutcome } | null;
  /** The agent waits on a batch of hooks now; null when it does not. */
  hookRun: HookRunState | null;
  /** A recap the user asked for is being written; null while none is. */
  recap: RecapState | null;
  /** How the last recap this stream saw ended; a new object per end. Null after a `sync`. */
  recapEnd: { outcome: RecapEnd } | null;
  /**
   * How the last rewind of this app run ended, numbered: the event and `sync` carry it, and the same end again keeps
   * its object. Null before the first.
   */
  rewindEnd: RewindEndMark | null;
  /** The running answer's last retry episode (its row may not be placed yet); null while it has none. */
  retry: RetryLive | null;
  /** Work: the host's workflow runs, live and newest ended; `sync` and `runs` replace the list. */
  runs: RunView[];
  /** Work: the live facts of the background work (helper progress); `sync` and `activity` replace them. */
  live: LiveActivity;
  /** The queued messages the host holds; `sync` and `queue` replace them. */
  queue: QueueState;
  /** Work: the agent's commands the loaded session may send; null while it holds no list (`sync`, `commands`). */
  commands: CommandView[] | null;
  /** The generated UI's trees by entry; empty from a host that sends none. */
  ui: UiEntries;
}

/** A conversation with nothing queued and nothing held. */
export const NO_QUEUE: QueueState = { items: [], held: null, count: 0 };

function applyOp(entries: TranscriptEntry[], turns: TurnMetric[], op: TranscriptOp): void {
  switch (op.op) {
    case 'push':
      entries.push(op.entry);
      return;
    case 'text': {
      const entry = entries[op.index];
      if (entry !== undefined && (entry.kind === 'assistant' || entry.kind === 'thinking')) {
        entries[op.index] = {
          ...entry,
          text: entry.text + op.append,
          ...(op.endTs === undefined ? {} : { endTs: op.endTs }),
        };
      }
      return;
    }
    case 'set':
      if (op.index >= 0 && op.index < entries.length) entries[op.index] = op.entry;
      return;
    case 'metric':
      turns.push(op.metric);
      return;
    case 'context':
      return;
  }
}

/** `entries` after `ops`, a new list; turn metrics and context ops are left out. */
export function applyEntryOps(entries: readonly TranscriptEntry[], ops: readonly TranscriptOp[]): TranscriptEntry[] {
  const out = [...entries];
  for (const op of ops) applyOp(out, [], op);
  return out;
}

/**
 * What an entry list holds besides the text of its answers and thoughts: `shape`, the newest list the reducer made by
 * any op but a text append (it differs from this one only in that text and those entries' ends), and the indexes
 * whose entry is not `shape`'s.
 */
export interface EntryShape {
  shape: readonly TranscriptEntry[];
  changed: readonly number[];
}

const NO_CHANGE: readonly number[] = [];
const shapes = new WeakMap<readonly TranscriptEntry[], EntryShape>();

/**
 * The shape of `entries` ({@link EntryShape}). A list the reducer did not make by text appends alone is its own shape,
 * so a reader keyed on `shape` sees every change but new answer and thought text.
 */
export function entryShape(entries: readonly TranscriptEntry[]): EntryShape {
  return shapes.get(entries) ?? { shape: entries, changed: NO_CHANGE };
}

/**
 * Applies a batch of ops to `next`, whose entry and turn lists are still the previous state's. The turn list keeps
 * its object when no metric lands; a batch of text appends alone keeps the shape of the list before it.
 */
function applyOps(next: ConversationState, ops: readonly TranscriptOp[]): void {
  const before = next.entries;
  const entries = [...before];
  let turns = next.turns;
  let textOnly = true;
  const appended: number[] = [];
  for (const op of ops) {
    if (op.op === 'context') next.contextUsed = op.used;
    else if (op.op === 'metric') {
      if (turns === next.turns) turns = [...turns];
      turns.push(op.metric);
    } else {
      if (op.op === 'text') appended.push(op.index);
      else textOnly = false;
      applyOp(entries, turns, op);
    }
  }
  next.entries = entries;
  next.turns = turns;
  if (!textOnly) return;
  const base = entryShape(before);
  const changed = [...base.changed];
  for (const index of appended)
    if (entries[index] !== base.shape[index] && !changed.includes(index)) changed.push(index);
  shapes.set(entries, { shape: base.shape, changed });
}

function endOf(end: Partial<TurnEnd>): NonNullable<ConversationState['lastEnd']> {
  const out: NonNullable<ConversationState['lastEnd']> = {};
  if (end.turnId !== undefined) out.turnId = end.turnId;
  if (end.outcome !== undefined) out.outcome = end.outcome;
  if (end.failure !== undefined) out.failure = end.failure;
  if (end.unsent === true) out.unsent = true;
  if (end.model !== undefined) out.model = end.model;
  if (end.blocked !== undefined) out.blocked = end.blocked;
  return out;
}

function plainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/** Deep equality of plain JSON data; anything else counts as different. */
function sameJson(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    for (let index = 0; index < a.length; index += 1) if (!sameJson(a[index], b[index])) return false;
    return true;
  }
  if (!plainObject(a) || !plainObject(b)) return false;
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  for (const key of keys) if (!Object.hasOwn(b, key) || !sameJson(a[key], b[key])) return false;
  return true;
}

/**
 * `next`, with each entry deep-equal to the one at its index in `prev` replaced by `prev`'s (`prev` itself when all
 * are): a sync re-sends every entry as a new object, and a row redraws when its entry is not the same object.
 */
function keptEntries(prev: readonly TranscriptEntry[], next: readonly TranscriptEntry[]): TranscriptEntry[] {
  let same = prev.length === next.length;
  const out = next.map((entry, index) => {
    const old = prev[index];
    if (old !== undefined && sameJson(old, entry)) return old;
    same = false;
    return entry;
  });
  return same ? (prev as TranscriptEntry[]) : out;
}

/** The next state, or `'resync'` when the event cannot be applied (no `sync` yet, or a `seq` gap). */
export function applyConversationEvent(
  state: ConversationState | null,
  event: ConversationEvent,
): ConversationState | 'resync' {
  if (event.type === 'sync') {
    return {
      seq: event.seq,
      conversation: event.conversation,
      entries:
        state !== null && state.conversation.id === event.conversation.id
          ? keptEntries(state.entries, event.entries)
          : [...event.entries],
      turns: [...event.turns],
      turn: event.turn,
      interactions: [...event.interactions],
      withdrawn: state?.withdrawn ?? 0,
      unanswered: state?.unanswered ?? 0,
      mcpUnanswered: state?.mcpUnanswered ?? 0,
      notices: [...event.notices],
      transcriptError: event.transcriptError,
      // The same end again keeps its object: the page tells a new end from a repeated one by identity.
      lastEnd:
        event.lastEnd === undefined
          ? null
          : state !== null && state.lastEnd !== null && state.lastEnd.turnId === event.lastEnd.turnId
            ? state.lastEnd
            : endOf(event.lastEnd),
      gone: null,
      permissionMarks: [...event.permissionMarks],
      loginEnds: [...(event.loginEnds ?? [])],
      contextUsed: event.contextUsed ?? null,
      compaction: event.compaction ?? null,
      compactionEnd: null,
      hookRun: event.hookRun ?? null,
      recap: event.recap ?? null,
      recapEnd: null,
      rewindEnd:
        event.rewindEnd === undefined
          ? null
          : state?.rewindEnd?.n === event.rewindEnd.n
            ? state.rewindEnd
            : { n: event.rewindEnd.n, end: event.rewindEnd.end },
      retry: event.retry ?? null,
      runs: [...event.runs],
      live: event.live,
      queue: event.queue ?? NO_QUEUE,
      commands: event.commands ?? null,
      ui: uiFromSnapshot(event.ui),
    };
  }
  if (state === null || event.seq !== state.seq + 1) return 'resync';
  const next: ConversationState = { ...state, seq: event.seq };
  switch (event.type) {
    case 'ops':
      applyOps(next, event.ops);
      next.ui = applyUiOps(state.ui, event.ui);
      return next;
    case 'notice':
      next.notices = [...state.notices, event.notice];
      return next;
    case 'notice-cleared':
      next.notices = state.notices.filter((notice) => notice.code !== event.code);
      return next;
    case 'turn':
      next.turn = event.turn;
      if (event.turn === null) next.lastEnd = endOf(event);
      return next;
    case 'interaction':
      next.interactions = [...state.interactions.filter((i) => i.id !== event.interaction.id), event.interaction];
      return next;
    case 'interaction-closed': {
      next.interactions = state.interactions.filter((i) => i.id !== event.id);
      const closed = state.interactions.find((i) => i.id === event.id);
      if (closed?.kind === 'question') {
        if (event.reason !== 'answered') next.unanswered = state.unanswered + 1;
      } else if (closed?.kind === 'mcp-input') {
        if (event.reason !== 'answered') next.mcpUnanswered = state.mcpUnanswered + 1;
      } else if (event.reason === 'expired' && closed !== undefined) {
        next.withdrawn = state.withdrawn + 1;
      }
      return next;
    }
    case 'conversation':
      next.conversation = event.conversation;
      return next;
    case 'gone':
      next.gone = event.reason;
      return next;
    case 'permission-mark':
      next.permissionMarks = [...state.permissionMarks, event.mark];
      return next;
    case 'login-end':
      next.loginEnds = [...state.loginEnds, event.end];
      return next;
    case 'rule-gone':
      next.permissionMarks = state.permissionMarks.map((mark) =>
        mark.kind === 'denied' && mark.ruleId === event.ruleId ? { ...mark, words: null } : mark,
      );
      return next;
    case 'compaction':
      next.compaction = event.compaction;
      if (event.end !== undefined) next.compactionEnd = { outcome: event.end };
      return next;
    case 'hook-run':
      next.hookRun = event.hookRun;
      return next;
    case 'recap':
      next.recap = event.recap;
      if (event.end !== undefined) next.recapEnd = { outcome: event.end };
      return next;
    case 'rewind':
      next.rewindEnd = { n: event.n, end: event.end };
      return next;
    case 'retry':
      next.retry = event.retry;
      return next;
    case 'runs':
      if (event.ops !== undefined) applyOps(next, event.ops);
      next.ui = applyUiOps(state.ui, event.ui);
      next.runs = [...event.runs];
      return next;
    case 'activity':
      next.live = event.live;
      return next;
    case 'agent-entries':
      return next;
    case 'queue':
      next.queue = event.queue;
      return next;
    case 'commands':
      next.commands = event.commands === null ? null : [...event.commands];
      return next;
  }
}

function visible(): boolean {
  return typeof document === 'undefined' || document.visibilityState === 'visible';
}

/** What a conversation store reads: the state, or `gone` before any `sync` when the id names nothing. */
export interface ConversationSnapshot {
  state: ConversationState | null;
  gone: 'deleted' | 'unknown' | null;
}

export interface ChatStore<T> {
  subscribe(listener: () => void): () => void;
  getSnapshot(): T;
}

/** A conversation's store; `listen` hears each event it applied, in order, and keeps no stream open by itself. */
export interface ConversationStore extends ChatStore<ConversationSnapshot> {
  listen(listener: (event: ConversationEvent) => void): () => void;
}

/**
 * One conversation's stream behind `useSyncExternalStore`. Open while it has readers, the window is visible and the
 * transport is up; re-opened after a reconnect and after a `seq` gap. `views` false: it asks for no generated UI.
 */
export function createConversationStore(conversationId: string, options?: { views?: boolean }): ConversationStore {
  let snapshot: ConversationSnapshot = { state: null, gone: null };
  const listeners = new Set<() => void>();
  const hearers = new Set<(event: ConversationEvent) => void>();
  let subscription: Subscription | null = null;
  let boundGeneration = getConnectionGeneration();
  let detach: (() => void) | null = null;

  const notify = (): void => {
    for (const listener of listeners) listener();
  };

  const close = (): void => {
    subscription?.close();
    subscription = null;
  };

  const onEvent = (event: ConversationEvent): void => {
    if (event.type === 'gone' && snapshot.state === null) {
      snapshot = { state: null, gone: event.reason };
      close();
      notify();
      return;
    }
    const next = applyConversationEvent(snapshot.state, event);
    if (next === 'resync') {
      close();
      queueMicrotask(sync);
      return;
    }
    snapshot = { state: next, gone: next.gone };
    if (next.gone !== null) close();
    notify();
    for (const hear of Array.from(hearers)) hear(event);
  };

  const sync = (): void => {
    const generation = getConnectionGeneration();
    const wanted = listeners.size > 0 && visible() && getTransportUp() && snapshot.gone === null;
    if (subscription !== null && (generation !== boundGeneration || !wanted)) close();
    boundGeneration = generation;
    if (subscription === null && wanted) {
      try {
        subscription = subscribeConversation(conversationId, onEvent, options);
      } catch {
        subscription = null;
      }
    }
  };

  return {
    subscribe(listener: () => void): () => void {
      listeners.add(listener);
      if (detach === null) {
        const stopConnection = subscribeConnection(() => queueMicrotask(sync));
        const onVisibility = (): void => sync();
        if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibility);
        detach = () => {
          stopConnection();
          if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibility);
          detach = null;
        };
      }
      sync();
      return () => {
        listeners.delete(listener);
        sync();
        if (listeners.size === 0) detach?.();
      };
    },
    getSnapshot: () => snapshot,
    listen(listener: (event: ConversationEvent) => void): () => void {
      hearers.add(listener);
      return () => {
        hearers.delete(listener);
      };
    },
  };
}

export interface ChatHostSnapshot {
  state: ChatHostState | null;
  /** Bumped by every `conversations-changed`: lists refetch on it. */
  conversationsVersion: number;
}

/**
 * `next`, with every array or object deep-equal to the one at the same place in `prev` replaced by `prev`'s: `prev`
 * itself when nothing differs. Only plain JSON data is compared; anything else counts as changed.
 */
function keepEqual<T>(prev: T, next: T): T {
  if (Object.is(prev, next)) return prev;
  if (Array.isArray(prev) && Array.isArray(next)) {
    let same = prev.length === next.length;
    const out = next.map((item: unknown, index) => {
      const kept = index < prev.length ? keepEqual<unknown>(prev[index], item) : item;
      if (kept !== prev[index]) same = false;
      return kept;
    });
    return (same ? prev : out) as T;
  }
  if (plainObject(prev) && plainObject(next)) {
    const keys = Object.keys(next);
    let same = keys.length === Object.keys(prev).length;
    const out: Record<string, unknown> = {};
    for (const key of keys) {
      const had = Object.hasOwn(prev, key);
      const kept = had ? keepEqual(prev[key], next[key]) : next[key];
      if (!had || kept !== prev[key]) same = false;
      out[key] = kept;
    }
    return (same ? prev : out) as T;
  }
  return next;
}

export interface ChatHostStore extends ChatStore<ChatHostSnapshot> {
  /** When the last `state` came (epoch ms, 0 before one), equal or not. Reading it opens no stream. */
  clock: ChatStore<number>;
  /**
   * The last `personal` event of this connection, null before one. A store of its own, so it re-renders no Chat page.
   * Reading it opens no stream.
   */
  personal: ChatStore<PersonalState | null>;
}

/**
 * The Chat host state stream. It stays open while the window is hidden; a reconnect re-opens it. Each notify re-renders
 * the whole Chat page: a push keeps every part equal to the last state's, and an equal push moves only the clock.
 */
export function createChatHostStore(): ChatHostStore {
  let snapshot: ChatHostSnapshot = { state: null, conversationsVersion: 0 };
  const listeners = new Set<() => void>();
  let subscription: Subscription | null = null;
  let boundGeneration = getConnectionGeneration();
  let detach: (() => void) | null = null;
  let received = 0;
  const ticks = new Set<() => void>();
  const clock: ChatStore<number> = {
    subscribe(listener: () => void): () => void {
      ticks.add(listener);
      return () => {
        ticks.delete(listener);
      };
    },
    getSnapshot: () => received,
  };

  let ownState: PersonalState | null = null;
  const ownListeners = new Set<() => void>();
  const setPersonal = (next: PersonalState | null): void => {
    const kept = keepEqual(ownState, next);
    if (kept === ownState) return;
    ownState = kept;
    for (const listener of ownListeners) listener();
  };
  const personal: ChatStore<PersonalState | null> = {
    subscribe(listener: () => void): () => void {
      ownListeners.add(listener);
      return () => {
        ownListeners.delete(listener);
      };
    },
    getSnapshot: () => ownState,
  };

  const notify = (): void => {
    for (const listener of listeners) listener();
  };

  const onEvent = (event: ChatHostEvent): void => {
    // Personal has its own store, and none of its sessions is in a list here.
    if (event.type === 'personal') {
      setPersonal(event.state);
      return;
    }
    if (event.type === 'state') {
      received = Date.now();
      const state = snapshot.state === null ? event.state : keepEqual(snapshot.state, event.state);
      if (state !== snapshot.state) {
        snapshot = { ...snapshot, state };
        notify();
      }
      for (const tick of ticks) tick();
      return;
    }
    snapshot = { ...snapshot, conversationsVersion: snapshot.conversationsVersion + 1 };
    notify();
  };

  const sync = (): void => {
    const generation = getConnectionGeneration();
    const wanted = listeners.size > 0 && getTransportUp();
    if (subscription !== null && (generation !== boundGeneration || !wanted)) {
      subscription.close();
      subscription = null;
    }
    if (generation !== boundGeneration && snapshot.state !== null) {
      snapshot = { ...snapshot, state: null };
      notify();
    }
    if (generation !== boundGeneration) setPersonal(null);
    boundGeneration = generation;
    if (subscription === null && wanted) {
      try {
        subscription = subscribeChatHost(onEvent);
      } catch {
        subscription = null;
      }
    }
  };

  return {
    subscribe(listener: () => void): () => void {
      listeners.add(listener);
      if (detach === null) {
        const stopConnection = subscribeConnection(() => queueMicrotask(sync));
        detach = () => {
          stopConnection();
          detach = null;
        };
      }
      sync();
      return () => {
        listeners.delete(listener);
        sync();
        if (listeners.size === 0) detach?.();
      };
    },
    getSnapshot: () => snapshot,
    clock,
    personal,
  };
}
