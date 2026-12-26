/**
 * Finds what the person should know while they look elsewhere, and tells MAIN through one callback (docs/notifications.md).
 * The chat service, the Images page and the downloads feed it with plain calls; it asks the {@link NoticeSource} whether
 * a conversation has come to rest. It decides what happened, never which device tells it.
 */

import { randomUUID } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';

import type { ListedMode } from '../chat/types.js';
import { createPersonalNotices, type PersonalNoticeSource } from './personal.js';
import {
  IMAGES_SUBJECT,
  type Notice,
  NOTICE_VIEWERS_MAX,
  type NoticeEvent,
  type NoticeKind,
  type NoticeViewers,
} from './types.js';
import {
  conversationTitle,
  DONE_IN_CHAT,
  DONE_IN_WORK,
  DOWNLOAD_FAILED,
  downloadTitle,
  FAILED,
  GOAL_COMPLETE,
  IMAGES_TITLE,
  IMESSAGE_WAITS,
  MAIL_WAITS,
  MODEL_READY,
  MODELS_READY,
  picturesBody,
  type RequestWords,
  STUCK,
} from './words.js';

/** After an end, the next queued message or wake starts in this time. */
export const SETTLE_MS = 500;

/** What a conversation is now. */
export interface ConversationFacts {
  mode: ListedMode;
  /** Redacted; '' when it has none. */
  title: string;
  /** A paired device leads it. */
  fromPeer: boolean;
  /** Nothing runs in it and nothing follows by itself. */
  settled: boolean;
}

export interface NoticeSource {
  /** Null when there is no such conversation. */
  read(id: string): ConversationFacts | null;
  /** An email draft that the conversation wrote at `since` or later waits for Send. */
  draftWaits(id: string, since: number): Promise<boolean>;
  /** An iMessage draft that the conversation wrote at `since` or later waits for Send. */
  imessageDraftWaits?(id: string, since: number): Promise<boolean>;
}

/** `quiet`: the person stopped it, or it never went to the agent. */
export type WorkEnd = 'completed' | 'failed' | 'quiet';

/**
 * Why a turn ran. `finished`: a command, a subagent or a workflow run that ended woke the agent. `event`: a monitor or
 * a schedule that goes on did. `other`: the agent went on by itself, as in the next round of a goal.
 */
export type WorkCause = 'typed' | 'finished' | 'event' | 'other';

/**
 * A workflow run as it is now. `stuck`: paused, and only the person can go on with it. `stopped`: the person paused or
 * stopped it. `broken`: the app stopped it because the engine changed. `over`: any other end; the agent reports it.
 */
export interface RunFacts {
  id: string;
  state: 'live' | 'stuck' | 'stopped' | 'broken' | 'over';
}

export type WatchOrigin = 'local' | 'peer';

export interface NoticeTrackerDeps {
  emit: (event: NoticeEvent) => void;
  now?: () => number;
  newId?: () => string;
  /** Runs `work` once after `ms`; the returned function takes it back. */
  after?: (ms: number, work: () => void) => () => void;
}

/** Work from its first turn until nothing follows by itself. */
interface Period {
  startedAt: number;
  /** The last change that could be the end. */
  at: number;
  /** The newest typed turn. */
  typed: string | null;
  /** How its last turn ended; null while it has not ended. */
  end: WorkEnd | null;
  /** A typed turn or finished work is in it, so its end is told. */
  tells: boolean;
  /** It was looked at after an end and something still ran. */
  held: boolean;
  goal: 'complete' | 'stuck' | 'person' | null;
  stuckRuns: Set<string>;
}

interface Conversation {
  requests: Array<{ id: string } & RequestWords>;
  /** The open request that has the notice. */
  told: string | null;
  period: Period | null;
  goalStatus: string | null;
  runs: Map<string, RunFacts['state']>;
  stopLook: (() => void) | null;
  stopNext: (() => void) | null;
}

function realAfter(ms: number, work: () => void): () => void {
  const timer = setTimeout(work, ms);
  timer.unref?.();
  return () => clearTimeout(timer);
}

/** The goal pauses that only the person can end; `user_paused` is the person's own. */
const GOAL_STUCK: ReadonlySet<string> = new Set([
  'back_off_paused',
  'no_progress_paused',
  'infra_paused',
  'blocked',
  'budget_limited',
]);

export class NoticeTracker {
  private readonly emitTo: (event: NoticeEvent) => void;
  private readonly now: () => number;
  private readonly newId: () => string;
  private readonly after: (ms: number, work: () => void) => () => void;
  private source: NoticeSource | null = null;
  private readonly conversations = new Map<string, Conversation>();
  /** By subject: the notice no device should show once its cause is gone. `runs`: the paused ones it is about. */
  private readonly live = new Map<string, { id: string; needsPerson: boolean; runs: readonly string[] }>();
  private readonly views: Record<WatchOrigin, Map<string, number>> = { local: new Map(), peer: new Map() };
  /** The last lists MAIN got; it starts with none. */
  private viewers: NoticeViewers = { local: [], peer: [] };
  private closed = false;
  /** The messages and the thread of Personal. */
  readonly personal: PersonalNoticeSource;

  constructor(deps: NoticeTrackerDeps) {
    this.emitTo = deps.emit;
    this.now = deps.now ?? Date.now;
    this.newId = deps.newId ?? randomUUID;
    this.after = deps.after ?? realAfter;
    this.personal = createPersonalNotices({
      show: (notice) => this.show(notice),
      withdraw: (subject) => this.withdraw(subject),
      emit: (event) => this.emit(event),
      now: this.now,
    });
  }

  follow(source: NoticeSource): void {
    this.source = source;
  }

  /** Control Panel's exit: what ends from here on ends because of it. */
  close(): void {
    this.closed = true;
    for (const c of this.conversations.values()) {
      c.stopLook?.();
      c.stopNext?.();
    }
    this.conversations.clear();
  }

  // ── requests ───────────────────────────────────────────────────────────────────────────────────────────────────

  requestOpened(id: string, requestId: string, words: RequestWords): void {
    if (this.closed) return;
    const c = this.conversation(id);
    c.requests.push({ id: requestId, ...words });
    if (c.told === null && c.stopNext === null) this.tellRequest(id, c);
  }

  requestClosed(id: string, requestId: string): void {
    const c = this.conversations.get(id);
    if (c === undefined || this.closed) return;
    c.requests = c.requests.filter((request) => request.id !== requestId);
    if (c.told === requestId) {
      c.told = null;
      // A Stop closes them one by one in one tick: the next one is told only if it stays open.
      if (c.requests.length > 0) {
        c.stopNext = this.after(0, () => {
          c.stopNext = null;
          this.tellRequest(id, c);
        });
      }
    }
    if (c.requests.length > 0) return;
    c.stopNext?.();
    c.stopNext = null;
    this.withdraw(id);
    if (c.period?.end != null) this.lookSoon(id, c, c.period);
  }

  private tellRequest(id: string, c: Conversation): void {
    const request = c.requests[0];
    const facts = this.source?.read(id) ?? null;
    if (request === undefined || facts === null) return;
    c.told = request.id;
    this.tell(id, facts, request.kind, request.body, null);
  }

  // ── the work of a conversation ─────────────────────────────────────────────────────────────────────────────────

  /** A turn runs. `turnId`: a typed one's; null for one that the agent started itself. Safe to call again for it. */
  working(id: string, startedAt: number, turnId: string | null): void {
    if (this.closed) return;
    const c = this.conversation(id);
    c.stopLook?.();
    c.stopLook = null;
    c.period ??= {
      startedAt,
      at: startedAt,
      typed: null,
      end: null,
      tells: false,
      held: false,
      goal: null,
      stuckRuns: new Set(),
    };
    const { period } = c;
    period.end = null;
    period.held = false;
    if (turnId !== null && period.typed !== turnId) {
      period.typed = turnId;
      // The person is here and goes on, whatever waited for them before.
      if (period.goal !== 'complete') period.goal = null;
      period.stuckRuns.clear();
    }
    if (c.requests.length > 0) return;
    // An event can wake the agent before the person saw the end: that one stays until this turn's own end is told.
    if (turnId !== null || this.live.get(id)?.needsPerson === true) this.withdraw(id);
  }

  workEnded(id: string, end: WorkEnd, cause: WorkCause): void {
    const c = this.conversations.get(id);
    if (c?.period == null) return;
    c.period.end = end;
    if (cause === 'typed' || cause === 'finished') c.period.tells = true;
    this.lookSoon(id, c, c.period);
  }

  goalChanged(id: string, status: string): void {
    const c = this.conversations.get(id);
    if (c === undefined) return;
    const was = c.goalStatus;
    c.goalStatus = status;
    const { period } = c;
    if (period === null || was === status) return;
    if (status === 'active') period.goal = null;
    // The agent names an old goal's state again in later turns: only a goal that ran until now ended now.
    else if (was === 'active')
      period.goal = status === 'complete' ? 'complete' : GOAL_STUCK.has(status) ? 'stuck' : 'person';
    this.changed(id);
  }

  /** The workflow runs of the running agent, all of them each time. */
  runsChanged(id: string, runs: readonly RunFacts[]): void {
    if (this.closed || (runs.length === 0 && !this.conversations.has(id))) return;
    const c = this.conversation(id);
    for (const { id: runId, state } of runs) {
      if (c.period === null || c.runs.get(runId) !== 'live') continue;
      if (state === 'stuck') c.period.stuckRuns.add(runId);
      else if (state === 'stopped' && c.period.end !== null) c.period.end = 'quiet';
      else if (state === 'broken' && c.period.end === 'completed') c.period.end = 'failed';
    }
    c.runs = new Map(runs.map((run) => [run.id, run.state]));
    const told = this.live.get(id)?.runs ?? [];
    // The runs of an agent that is gone are not in the list, and still wait.
    if (told.length > 0 && told.every((run) => (c.runs.get(run) ?? 'stuck') !== 'stuck')) this.withdraw(id);
    this.changed(id);
  }

  /** Something that could hold an end back changed. */
  changed(id: string): void {
    const c = this.conversations.get(id);
    if (c?.period?.end != null) this.lookSoon(id, c, c.period);
  }

  /** As {@link changed} for every conversation, for a change that names none. */
  somethingChanged(): void {
    for (const [id, c] of this.conversations) {
      if (c.period?.end != null && c.stopLook === null) this.lookSoon(id, c, c.period);
    }
  }

  /** The agent of these conversations is gone. `crashed`: what it still did there will not come to its end. */
  wentCold(ids: readonly string[], crashed: boolean): void {
    for (const id of ids) {
      const c = this.conversations.get(id);
      if (c === undefined) continue;
      c.goalStatus = null;
      if (crashed && c.period?.held === true && c.period.end === 'completed') c.period.end = 'failed';
      this.changed(id);
    }
  }

  deleted(id: string): void {
    const c = this.conversations.get(id);
    c?.stopLook?.();
    c?.stopNext?.();
    this.conversations.delete(id);
    this.withdraw(id);
  }

  private lookSoon(id: string, c: Conversation, period: Period): void {
    if (this.closed) return;
    c.stopLook?.();
    period.at = this.now();
    c.stopLook = this.after(SETTLE_MS, () => {
      c.stopLook = null;
      void this.look(id, c, period);
    });
  }

  private async look(id: string, c: Conversation, period: Period): Promise<void> {
    const facts = this.source?.read(id) ?? null;
    if (facts === null) {
      this.conversations.delete(id);
      return;
    }
    if (!facts.settled || c.requests.length > 0) {
      period.held = true;
      return;
    }
    let kind: 'stuck' | 'failed' | 'goal' | 'mail' | 'imessage' | 'done' | null = this.endOf(c, period);
    if (kind === 'done' && (await this.draftWaits(id, period.startedAt))) kind = 'mail';
    else if (kind === 'done' && (await this.imessageDraftWaits(id, period.startedAt))) kind = 'imessage';
    // Deleted, or at work again, while the drafts were read.
    if (this.closed || this.conversations.get(id) !== c || c.period !== period || period.end === null) return;
    // A newer end has its own look.
    if (c.stopLook !== null) return;
    c.period = null;
    if (kind === null) return;
    const body: Record<typeof kind, string> = {
      stuck: STUCK,
      failed: FAILED,
      goal: GOAL_COMPLETE,
      mail: MAIL_WAITS,
      imessage: IMESSAGE_WAITS,
      done: facts.mode === 'chat' ? DONE_IN_CHAT : DONE_IN_WORK,
    };
    const runs = kind === 'stuck' && period.goal !== 'stuck' ? this.stuckRuns(c, period) : [];
    this.tell(id, facts, kind, body[kind], kind === 'stuck' ? null : Math.max(0, period.at - period.startedAt), runs);
  }

  private endOf(c: Conversation, period: Period): 'stuck' | 'failed' | 'goal' | 'mail' | 'done' | null {
    if (period.goal === 'stuck') return 'stuck';
    if (this.stuckRuns(c, period).length > 0) return 'stuck';
    if (period.goal === 'person' || period.end === 'quiet') return null;
    if (period.goal === 'complete' && period.end === 'completed') return 'goal';
    if (!period.tells) return null;
    return period.end === 'failed' ? 'failed' : 'done';
  }

  private stuckRuns(c: Conversation, period: Period): string[] {
    return [...period.stuckRuns].filter((run) => c.runs.get(run) === 'stuck');
  }

  private async draftWaits(id: string, since: number): Promise<boolean> {
    try {
      return (await this.source?.draftWaits(id, since)) === true;
    } catch {
      return false;
    }
  }

  private async imessageDraftWaits(id: string, since: number): Promise<boolean> {
    try {
      return (await this.source?.imessageDraftWaits?.(id, since)) === true;
    } catch {
      return false;
    }
  }

  // ── pictures and downloads ─────────────────────────────────────────────────────────────────────────────────────

  /** A new run is in the line. */
  picturesBegan(): void {
    this.withdraw(IMAGES_SUBJECT);
  }

  /** The line is empty. The counts are of the whole line, and at least one is not 0. */
  picturesEnded(line: { saved: number; failed: number; startedAt: number; fromPeer: boolean }): void {
    this.show({
      subject: IMAGES_SUBJECT,
      kind: line.failed > 0 ? 'failed' : 'picture',
      needsPerson: false,
      mode: null,
      title: IMAGES_TITLE,
      body: picturesBody(line.saved, line.failed),
      tookMs: Math.max(0, this.now() - line.startedAt),
      fromPeer: line.fromPeer,
    });
  }

  /** The jobs of one model ended; `id` is the last one's. */
  downloadEnded(end: {
    id: string;
    models: readonly string[];
    failed: boolean;
    startedAt: number;
    fromPeer: boolean;
  }): void {
    this.show({
      subject: `download:${end.id}`,
      kind: 'download',
      needsPerson: false,
      mode: null,
      title: downloadTitle(end.models),
      body: end.failed ? DOWNLOAD_FAILED : end.models.length > 1 ? MODELS_READY : MODEL_READY,
      tookMs: Math.max(0, this.now() - end.startedAt),
      fromPeer: end.fromPeer,
    });
  }

  // ── who looks ──────────────────────────────────────────────────────────────────────────────────────────────────

  /** A screen shows the subject until the returned function is called. */
  watched(subject: string, origin: WatchOrigin): () => void {
    const views = this.views[origin];
    const count = (views.get(subject) ?? 0) + 1;
    views.set(subject, count);
    if (count === 1) this.tellViewers();
    // Only MAIN knows whether this computer's window is in front; a paired device shows what it opens.
    if (origin === 'peer' && (this.conversations.get(subject)?.requests.length ?? 0) === 0) this.withdraw(subject);
    let open = true;
    return () => {
      if (!open) return;
      open = false;
      const left = (views.get(subject) ?? 1) - 1;
      if (left > 0) views.set(subject, left);
      else {
        views.delete(subject);
        this.tellViewers();
      }
    };
  }

  private tellViewers(): void {
    const newest = (origin: WatchOrigin): string[] => [...this.views[origin].keys()].slice(-NOTICE_VIEWERS_MAX);
    const viewers: NoticeViewers = { local: newest('local'), peer: newest('peer') };
    if (isDeepStrictEqual(viewers, this.viewers)) return;
    this.viewers = viewers;
    this.emit({ op: 'viewers', viewers });
  }

  // ── out ────────────────────────────────────────────────────────────────────────────────────────────────────────

  private conversation(id: string): Conversation {
    let c = this.conversations.get(id);
    if (c === undefined) {
      c = {
        requests: [],
        told: null,
        period: null,
        goalStatus: null,
        runs: new Map(),
        stopLook: null,
        stopNext: null,
      };
      this.conversations.set(id, c);
    }
    return c;
  }

  private tell(
    id: string,
    facts: ConversationFacts,
    kind: NoticeKind,
    body: string,
    tookMs: number | null,
    runs: readonly string[] = [],
  ): void {
    const notice = {
      subject: id,
      kind,
      needsPerson: tookMs === null,
      mode: facts.mode,
      title: conversationTitle(facts.title, facts.mode),
      body,
      tookMs,
      fromPeer: facts.fromPeer,
    };
    this.show(notice, runs);
  }

  private show(notice: Omit<Notice, 'id' | 'at'>, runs: readonly string[] = []): void {
    const id = this.newId();
    this.live.set(notice.subject, { id, needsPerson: notice.needsPerson, runs });
    this.emit({ op: 'show', notice: { id, at: this.now(), ...notice } });
  }

  private withdraw(subject: string): boolean {
    const notice = this.live.get(subject);
    if (notice === undefined) return false;
    this.live.delete(subject);
    this.emit({ op: 'withdraw', subject, id: notice.id });
    return true;
  }

  private emit(event: NoticeEvent): void {
    if (this.closed) return;
    try {
      this.emitTo(event);
    } catch {
      // A notice to MAIN never changes the work it is about.
    }
  }
}
