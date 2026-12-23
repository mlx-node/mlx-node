/** A Personal store in a folder of its own, with a clock the test sets. */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { onTestFinished } from 'vite-plus/test';

import type { NewJob, NewMessage, NewNote, NewRun, PersonalStore, Rev } from '../../src/personal/ports.js';
import { openPersonalStore, type StoreProblem } from '../../src/personal/store/open.js';
import type { JobInput } from '../../src/personal/types.js';

export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;
/** Tuesday 2026-12-22, 08:14 in Berlin. */
export const START = Date.UTC(2026, 11, 22, 7, 14);

export function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-personal-'));
  onTestFinished(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

export interface TestStore {
  store: PersonalStore;
  dir: string;
  clock: { now: number };
  /** What `onChange` was called with since the last look, one sorted text for each call. */
  moves: () => string[];
  /** Closes it and opens the same folder again. */
  reopen: () => PersonalStore;
}

export function testStore(dir = tempDir()): TestStore {
  const clock = { now: START };
  let calls: string[] = [];
  const open = (): PersonalStore => {
    const opened = openPersonalStore({ dir, now: () => clock.now, dayOf: berlinDay });
    if ('problem' in opened) throw new Error(`the store does not open: ${opened.problem satisfies StoreProblem}`);
    opened.store.onChange = (moved: ReadonlySet<Rev>) => calls.push([...moved].sort().join(' '));
    return opened.store;
  };
  const test: TestStore = {
    store: open(),
    dir,
    clock,
    moves() {
      const seen = calls;
      calls = [];
      return seen;
    },
    reopen() {
      test.store.close();
      test.store = open();
      return test.store;
    },
  };
  onTestFinished(() => test.store.close());
  return test;
}

export function berlinDay(at: number): string {
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'Europe/Berlin' }).format(at);
}

export function session(id: string, more: Partial<Parameters<PersonalStore['openSession']>[0]> = {}) {
  return { sessionId: id, startedAt: START, why: 'day' as const, closedFiles: [], noteIds: [], web: false, ...more };
}

export function newNote(text: string, more: Partial<NewNote> = {}): NewNote {
  return { kind: 'fact', text, quote: null, sessionId: null, expiresAt: null, ...more };
}

export function jobInput(more: Partial<JobInput> = {}): JobInput {
  return {
    kind: 'routine',
    title: 'Papers',
    task: 'The papers of this week.',
    tellWhen: '',
    stopWhen: '',
    reads: 'web',
    delivery: 'message',
    plan: { type: 'week', days: ['fri'], time: '08:00', every: 1, from: '2026-12-21' },
    target: null,
    atNight: false,
    ...more,
  };
}

export function newJob(more: Partial<NewJob> = {}): NewJob {
  return { ...jobInput(), state: 'on', by: 'person', quote: null, sessionId: null, nextAt: START, ...more };
}

export function monitor(more: Partial<NewJob> = {}): NewJob {
  return newJob({
    kind: 'monitor',
    title: 'GPU prices',
    plan: { type: 'every', minutes: 60 },
    target: { type: 'page', url: 'https://shop.example/5090', lookFor: null },
    ...more,
  });
}

export function newRun(jobId: string | null, slot: string, more: Partial<NewRun> = {}): NewRun {
  return { jobId, kind: 'routine', title: 'Papers', cause: 'time', slot, at: START, input: null, sources: [], ...more };
}

export function newMessage(more: Partial<NewMessage> = {}): NewMessage {
  return {
    kind: 'routine',
    title: 'Papers',
    text: 'Three new papers.',
    report: null,
    points: [],
    question: null,
    actBy: null,
    sources: [],
    jobId: null,
    runId: null,
    notifyAt: START,
    counts: true,
    ...more,
  };
}
