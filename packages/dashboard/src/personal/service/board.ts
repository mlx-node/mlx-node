/** The state of Personal: one number per list, pushed to the pages, the phones and MAIN when something of it changed. */

import { capChars } from '../../chat/web/normalize.js';
import type { PersonalControl, Rev } from '../ports.js';
import type { ComingItem, NeedItem, PersonalState } from '../types.js';
import type { PersonalCore } from './core.js';

/** A burst of changes is one push. */
const PUSH_MS = 100;
const UNREAD_MAX = 50;
const RUNNING_CHARS = 60;

const LISTS = ['thread', 'messages', 'jobs', 'notes', 'activity', 'settings'] as const satisfies readonly Rev[];

/** What the state says beside the store. */
export interface BoardParts {
  thread: { liveId(): string | null; turn(): PersonalState['now']['turn']; readonly notSet: PersonalState['notSet'] };
  today: { needs(): NeedItem[]; next(): ComingItem | null };
}

export class StateBoard {
  private readonly rev: PersonalState['rev'];
  private readonly watchers = new Set<(state: PersonalState) => void>();
  private timer: ReturnType<typeof setTimeout> | null = null;
  /** What was pushed last, as text. */
  private pushed = '';
  private told = '';
  private isAwake = false;
  private isClosed = false;

  constructor(
    private readonly core: PersonalCore,
    private readonly parts: BoardParts,
  ) {
    const now = core.now();
    this.rev = { thread: now, messages: now, jobs: now, notes: now, activity: now, settings: now };
  }

  watch(send: (state: PersonalState) => void): () => void {
    this.watchers.add(send);
    return () => this.watchers.delete(send);
  }

  moved(lists: Iterable<Rev> = []): void {
    for (const list of lists) this.rev[list] += 1;
    if (this.isClosed) return;
    this.timer ??= setTimeout(() => this.push(), PUSH_MS).unref();
  }

  /** Everything was replaced: every client reads every list again. */
  allMoved(): void {
    this.moved(LISTS);
  }

  /** Now, without the wait for more. */
  push(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.core.attempt('state', () => {
      const state = this.state();
      this.core.attempt('main', () => this.tellMain(state));
      const text = JSON.stringify(state);
      if (text === this.pushed) return;
      this.pushed = text;
      this.core.attempt('state', () => this.core.deps.changed(state));
      for (const send of this.watchers) this.core.attempt('state', () => send(state));
    });
  }

  close(): void {
    this.isClosed = true;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.watchers.clear();
    this.core.attempt('main', () => this.keepAwake(false));
  }

  state(): PersonalState {
    const { core } = this;
    const { saved, room, problem } = core;
    const { agentName, notesElsewhere } = saved.settings;
    const works = room !== null && saved.on;
    const isPaused = saved.on && core.isPaused();
    return {
      on: saved.on,
      isSetUp: saved.isSetUp,
      problem,
      agentName,
      zone: core.zone(),
      isPaused,
      pausedUntil: isPaused ? saved.pausedUntil : null,
      conversationId: this.parts.thread.liveId(),
      now: {
        turn: works ? this.parts.thread.turn() : null,
        running: works ? room.runner.running() : null,
        waiting: works ? room.runner.waiting() : null,
        next: this.parts.today.next(),
      },
      needs: this.parts.today.needs().length,
      unread: works ? room.store.unread(UNREAD_MAX) : [],
      notSet: works ? this.parts.thread.notSet : null,
      engineElsewhere: core.deps.engineElsewhere() ? { allowed: notesElsewhere } : null,
      sources: core.sources(),
      rev: { ...this.rev },
    };
  }

  // ---- MAIN ------------------------------------------------------------------------------------------------------

  private tellMain({ on, isPaused, pausedUntil, now, needs }: PersonalState): void {
    const running = now.running === null ? null : capChars(now.running.title, RUNNING_CHARS);
    const control: PersonalControl = { action: 'state', on, paused: isPaused, until: pausedUntil, running, needs };
    const text = JSON.stringify(control);
    if (text !== this.told) this.core.deps.main?.control(control);
    this.told = text;
    this.keepAwake(running !== null);
  }

  /** Only while a run works. */
  private keepAwake(on: boolean): void {
    if (on === this.isAwake) return;
    this.isAwake = on;
    this.core.deps.main?.control({ action: 'awake', on });
  }
}
