/** What the pages of Personal read, as a test plays it. */

import type { PersonalJob, PersonalMessage, PersonalNote, PersonalState } from '../../src/personal/types.js';

/** Tuesday 2026-12-22, 08:14 in Berlin. */
export const NOW = Date.UTC(2026, 11, 22, 7, 14);

/** On, set up, with nothing to do. */
export function personalState(more: Partial<PersonalState> = {}): PersonalState {
  return {
    on: true,
    isSetUp: true,
    problem: null,
    agentName: 'Ada',
    zone: 'Europe/Berlin',
    isPaused: false,
    pausedUntil: null,
    conversationId: null,
    now: { turn: null, running: null, waiting: null, next: null },
    needs: 0,
    unread: [],
    notSet: null,
    engineElsewhere: null,
    sources: { mail: false, messages: false, github: false },
    rev: { thread: 1, messages: 1, jobs: 1, notes: 1, activity: 1, settings: 1 },
    ...more,
  };
}

export function personalJob(more: Partial<PersonalJob> = {}): PersonalJob {
  return {
    id: 'j_1',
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
    state: 'on',
    quote: null,
    when: 'Every Friday at 08:00',
    nextAt: NOW + 3 * 86_400_000,
    pausedUntil: null,
    proposal: null,
    live: null,
    waiting: null,
    problem: null,
    answers: [],
    by: 'person',
    createdAt: NOW,
    updatedAt: NOW,
    checkedAt: null,
    changedAt: null,
    looksToday: 0,
    last: null,
    ticks: [],
    ...more,
  };
}

export function personalMessage(more: Partial<PersonalMessage> = {}): PersonalMessage {
  return {
    id: 'm_1',
    kind: 'monitor',
    title: 'GPU prices',
    text: 'The card is back at its list price.',
    report: null,
    hasReport: false,
    points: [],
    question: null,
    actBy: null,
    sources: [],
    jobId: 'j_1',
    runId: null,
    at: NOW,
    state: 'open',
    laterUntil: null,
    reply: null,
    read: false,
    notifyAt: null,
    silent: false,
    ...more,
  };
}

export function personalNote(more: Partial<PersonalNote> = {}): PersonalNote {
  return {
    id: 'n_1',
    kind: 'fact',
    text: 'The flat has 80 m².',
    quote: null,
    by: 'person',
    sessionId: null,
    createdAt: NOW,
    updatedAt: NOW,
    expiresAt: null,
    pinned: false,
    inPrompt: false,
    ...more,
  };
}
