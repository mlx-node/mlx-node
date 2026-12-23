/** The records of the fake Personal: a week of a thread, jobs, runs, messages and notes. Dev only. */

import type { TranscriptEntry, TurnMetric } from '../../src/agent-sessions/types.js';
import { headLine } from '../../src/chat/personal/result-text.js';
import { ENDED } from '../../src/personal/gate.js';
import type { RunOutput } from '../../src/personal/output.js';
import { firstTime, nextTime } from '../../src/personal/plan.js';
import type { NewJob, NewMessage, NewNote, PersonalStore } from '../../src/personal/ports.js';
import type { JobInput, NoteAuthor, PersonalSource, RunResult } from '../../src/personal/types.js';
import { addDays, dateIn, localOf, momentAt, storedMoment, weekdayOf } from '../../src/personal/zone-time.js';

export const MINUTE = 60_000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;
export const MODEL = 'qwen3.5-9b';

export interface FakeSession {
  entries: TranscriptEntry[];
  turns: TurnMetric[];
  about: Record<string, string>;
}

export interface SeedContext {
  store: PersonalStore;
  /** The store reads its time here, so a record can be made in the past. */
  clock: { now: number };
  zone: string;
  sessions: Map<string, FakeSession>;
}

export const source = (title: string, url: string | null): PersonalSource => ({ title, url });

export const job = (more: Partial<JobInput> & Pick<JobInput, 'kind' | 'title' | 'plan'>): JobInput => ({
  task: '',
  tellWhen: '',
  stopWhen: '',
  reads: 'nothing',
  delivery: 'message',
  target: null,
  atNight: false,
  ...more,
});

export const message = (more: Partial<NewMessage> & Pick<NewMessage, 'kind' | 'title' | 'text'>): NewMessage => ({
  report: null,
  points: [],
  question: null,
  actBy: null,
  sources: [],
  jobId: null,
  runId: null,
  notifyAt: null,
  counts: false,
  ...more,
});

let calls = 0;

/** A call of Personal's own tools as the agent stores it. */
export function toolEntry(ts: number, tool: string, input: object, output: string): TranscriptEntry {
  calls += 1;
  return {
    kind: 'tool',
    ts,
    id: `call-${calls}`,
    name: 'use_tool',
    title: `mlx_personal__${tool}`,
    status: 'completed',
    input: JSON.stringify({ tool_name: `mlx_personal__${tool}`, tool_input: input }),
    output,
    server: 'mlx_personal',
    endTs: ts + 400,
  };
}

export function webEntry(ts: number, tool: 'web_search' | 'web_fetch', input: object, output: string): TranscriptEntry {
  calls += 1;
  return {
    kind: 'tool',
    ts,
    id: `call-${calls}`,
    name: `mlx_web__${tool}`,
    title: `mlx_web__${tool}`,
    status: 'completed',
    input: JSON.stringify(input),
    output,
    endTs: ts + 900,
  };
}

const user = (ts: number, text: string): TranscriptEntry => ({ kind: 'user', ts, text, promptIndex: null });
const said = (ts: number, text: string): TranscriptEntry => ({ kind: 'assistant', ts, text, endTs: ts + 1_500 });
const ended = (ts: number): TranscriptEntry => ({ kind: 'turn-end', ts, elapsedMs: 6_200, stopReason: 'end_turn' });

export function turnMetric(ts: number, inputTokens: number, outputTokens: number): TurnMetric {
  return {
    promptId: `p${ts}`,
    ts,
    inputTokens,
    outputTokens,
    cachedTokens: Math.round(inputTokens * 0.8),
    reasoningTokens: 0,
    elapsedMs: 6_200,
    ttftMs: 640,
    prefillMs: 420,
    prefillTokens: Math.round(inputTokens * 0.2),
    prefillCalls: 2,
    modelCalls: 2,
    decodeTps: 48,
    model: MODEL,
  };
}

const LIST_PAGE = source('Graphics cards, list prices', 'https://shop.example/cards/list');
const CARD_PAGE = source('Aurora 70 graphics card', 'https://shop.example/cards/aurora-70');

const NINE_B = source('A 9B model in 6 GB', 'https://notes.example/9b-in-6gb');
const NINE_B_REPORT = `The post measures one model of 9B on three laptops.

- With 4 bits it needs 5.8 GB, with 8 bits 10.4 GB.
- The answers are a little worse with 4 bits, most of all in long texts.`;

const ROUTER_REPORT = `The three routers differ in range and in how long they get updates.

| Router | Range | Updates until | Price |
| --- | --- | --- | --- |
| Alder 3 | 90 m² | 2029 | 89 € |
| Birch Pro | 160 m² | 2031 | 149 € |
| Cedar Mesh | 220 m² with two parts | 2030 | 219 € |

**For a flat of 80 m²** the Alder 3 is enough. The Birch Pro pays off when you want cables for more than three devices.

- The Cedar Mesh needs an account of its maker.
- Two tests say that the Alder 3 gets warm but stays quiet.`;

/** The words a session of a run shows in "What it did". */
export function runSession(at: number, title: string, answer: string, pages: readonly PersonalSource[]): FakeSession {
  const entries: TranscriptEntry[] = [
    user(at, `Do this job: ${title}`),
    toolEntry(at + 800, 'job_data', {}, `${headLine({ kind: 'job-data', part: 1, parts: 1 })}\n${title}`),
  ];
  pages.forEach((page, i) => {
    const ts = at + 4_000 + i * 3_000;
    if (page.url !== null) entries.push(webEntry(ts, 'web_fetch', { url: page.url }, `# ${page.title}`));
  });
  entries.push(said(at + 15_000, answer), ended(at + 16_500));
  return { entries, turns: [turnMetric(at + 16_000, 6_400, 310)], about: {} };
}

export interface SeededRun {
  jobId: string | null;
  kind: 'routine' | 'monitor' | 'task' | 'reminder' | 'brief' | 'tidy';
  title: string;
  cause?: 'time' | 'late' | 'change' | 'person';
  result: RunResult;
  why: string;
  message?: NewMessage;
  sources?: PersonalSource[];
  tokens?: number;
  /** What the model wrote. The run page shows it when the run told no message. */
  output?: Partial<RunOutput> & Pick<RunOutput, 'message'>;
}

/** What a model answers at the end of a run, as the store keeps it. */
function outputText({ message: text, ...more }: NonNullable<SeededRun['output']>): string {
  const rest = { report: null, question: null, actBy: null, sources: [], stop: false, reason: '' };
  return JSON.stringify({ result: 'tell', message: text, ...rest, ...more } satisfies RunOutput);
}

/** Makes a run that ended at the clock's time. A model ran for it when it has tokens. The answer: its id. */
export function endedRun(context: SeedContext, run: SeededRun): string | null {
  const { store, clock, sessions } = context;
  const at = clock.now;
  const began = at - 20_000;
  const claimed = store.claimRun({
    jobId: run.jobId,
    kind: run.kind,
    title: run.title,
    cause: run.cause ?? 'time',
    slot: `${run.cause ?? 'time'}:${at}`,
    at: began,
    input: null,
    sources: [],
  });
  if (claimed === null) return null;
  const sessionId = run.tokens === undefined ? null : `run-${claimed.id}`;
  if (sessionId !== null) {
    sessions.set(
      sessionId,
      runSession(began, run.title, run.message?.text ?? run.output?.message ?? run.why, run.sources ?? []),
    );
  }
  if (run.result !== 'missed') {
    store.startRun(claimed.id, { at: began, sessionId, model: sessionId === null ? null : MODEL });
  }
  store.finishRun(
    claimed.id,
    {
      at,
      state: run.result === 'failed' ? 'failed' : run.result === 'cancelled' ? 'cancelled' : 'done',
      result: run.result,
      why: run.why,
      sources: run.sources ?? [],
      tokens: run.tokens ?? null,
      output: run.output === undefined ? null : outputText(run.output),
    },
    {
      ...(run.message === undefined ? {} : { message: run.message }),
      ...(run.output?.stop === true ? { job: { state: 'ended', nextAt: null } } : {}),
    },
  );
  return claimed.id;
}

/** What is on today is a few minutes or hours old; what is older has its time of day. */
export function seedPersonal(context: SeedContext): void {
  const { store, clock, zone, sessions } = context;
  const now = clock.now;
  const today = dateIn(now, zone);
  const on = (daysAgo: number, time: string): number => momentAt(addDays(today, -daysAgo), time, zone);
  const due = (at: number): string => `Reminder for ${storedMoment(at, now, zone)}.`;
  const steps: Array<{ at: number; make: () => void }> = [];
  const step = (at: number, make: () => void): void => void steps.push({ at, make });
  const jobs: Record<string, string> = {};
  const runs: Record<string, string | null> = {};
  const notes: Record<string, string> = {};

  const note = (name: string, at: number, by: NoteAuthor, input: Partial<NewNote> & Pick<NewNote, 'kind' | 'text'>) =>
    step(at, () => {
      notes[name] = store.addNote({ quote: null, sessionId: null, expiresAt: null, ...input }, by).note.id;
    });
  const addJob = (name: string, at: number, input: JobInput, more: Partial<NewJob> = {}) =>
    step(at, () => {
      const nextAt = input.kind === 'monitor' ? null : firstTime(input, now, zone);
      const made: NewJob = { ...input, state: 'on', by: 'agent', quote: null, sessionId: null, nextAt, ...more };
      jobs[name] = store.addJob(made).id;
    });
  const run = (at: number, input: () => SeededRun) => step(at, () => endedRun(context, input()));
  const turn = (
    sessionId: string,
    at: number,
    question: string,
    middle: (at: number) => TranscriptEntry[],
    answer: string,
  ) => {
    step(at, () => {
      const session = sessions.get(sessionId)!;
      session.entries.push(user(at, question), ...middle(at + 2_000), said(at + 6_000, answer), ended(at + 7_500));
      session.turns.push(turnMetric(at + 8_000, 3_200 + session.entries.length * 90, 60 + answer.length));
      store.addSaid({ sessionId, who: 'user', at, text: question, about: null });
      store.addSaid({ sessionId, who: 'agent', at: at + 6_000, text: answer, about: null });
      store.touchSession(sessionId, at + 8_000);
    });
  };
  const session = (
    id: string,
    at: number,
    why: 'first' | 'day' | 'full' | 'forgot' | 'web',
    before: string | null,
    closedFiles: string[] = [],
  ) =>
    step(at, () => {
      if (before !== null) store.endSession(before, at);
      const known = store.notes().map((item) => item.id);
      store.openSession({ sessionId: id, startedAt: at, why, closedFiles, noteIds: known, web: true });
      sessions.set(id, { entries: [], turns: [], about: {} });
    });

  // Nine and six days ago: the first words.
  session('dev-personal-1', on(9, '18:02'), 'first', null);
  step(on(9, '18:01'), () =>
    store.addMessage(
      message({
        kind: 'hello',
        title: 'Hello',
        text: 'I am Ada. I remember what you tell me, remind you, watch pages and prepare things. What should I do first?',
      }),
      clock.now,
    ),
  );
  turn(
    'dev-personal-1',
    on(9, '18:03'),
    'What can you do for me?',
    () => [],
    'Four things, and they go on when this window is closed:\n\n- **Remember** what you tell me.\n- **Remind** you at a time.\n- **Watch** a page, a topic or a folder.\n- **Prepare** something regularly, such as a list of new papers.\n\nSay it in your own words. I ask when something is not clear.',
  );
  note('vegetarian', on(9, '18:06'), 'agent', {
    kind: 'fact',
    text: 'Eats no meat and no fish.',
    quote: 'I am vegetarian, so no meat and no fish',
    sessionId: 'dev-personal-1',
  });
  turn(
    'dev-personal-1',
    on(9, '18:06'),
    'I am vegetarian, so no meat and no fish. Keep that in mind.',
    (at) => [
      toolEntry(
        at,
        'memory_save',
        { kind: 'fact', text: 'Eats no meat and no fish.' },
        headLine({ kind: 'saved', id: notes.vegetarian!, change: 1 }),
      ),
    ],
    'I keep that in mind.',
  );
  session('dev-personal-2', on(6, '08:20'), 'day', 'dev-personal-1');
  note('short', on(6, '08:21'), 'agent', {
    kind: 'rule',
    text: 'Always give the answer first, then the reasons.',
    quote: 'always give me the answer first, then the reasons',
    sessionId: 'dev-personal-2',
    pinned: true,
  });
  turn(
    'dev-personal-2',
    on(6, '08:21'),
    'Please always give me the answer first, then the reasons.',
    (at) => [
      toolEntry(
        at,
        'memory_save',
        { kind: 'rule', text: 'Always give the answer first, then the reasons.' },
        headLine({ kind: 'saved', id: notes.short!, change: 2 }),
      ),
    ],
    'From now on, the answer comes first.',
  );
  addJob(
    'bins',
    on(6, '08:24'),
    job({
      kind: 'reminder',
      title: 'Take out the bins',
      plan: { type: 'week', days: ['mon'], time: '19:00', every: 1, from: addDays(today, -6) },
    }),
    { quote: 'every Monday: bins', sessionId: 'dev-personal-2' },
  );
  turn(
    'dev-personal-2',
    on(6, '08:24'),
    'And every Monday evening: bins.',
    (at) => [
      toolEntry(
        at,
        'reminder_set',
        { title: 'Take out the bins', repeat: 'every monday', time: '19:00' },
        headLine({ kind: 'reminder', id: jobs.bins!, at: `${addDays(today, 1)}T19:00` }),
      ),
    ],
    'I tell you every Monday at 19:00.',
  );

  // Notes that came by themselves.
  note('language', on(6, '08:30'), 'writer', {
    kind: 'preference',
    text: 'Likes metric units and 24-hour times.',
    quote: 'please use kilometres and 24 hour times',
    sessionId: 'dev-personal-2',
  });
  note('sister', on(5, '21:10'), 'writer', {
    kind: 'person',
    text: 'The sister lives by the sea and has a small dog.',
    quote: 'my sister lives by the sea, with her small dog',
    sessionId: 'dev-personal-2',
  });
  note('flat', on(5, '21:12'), 'writer', {
    kind: 'fact',
    text: 'The flat has 80 m² on the third floor.',
    quote: 'our flat has 80 square metres, third floor',
    sessionId: 'dev-personal-2',
  });
  note('flatTwice', on(4, '12:00'), 'writer', {
    kind: 'fact',
    text: 'The flat is on the third floor.',
    quote: 'the flat is on the third floor',
    sessionId: 'dev-personal-2',
  });
  note('trip', on(3, '19:40'), 'writer', {
    kind: 'plan',
    text: 'A weekend by the sea in the first half of next month.',
    quote: 'we want to go to the sea for a weekend early next month',
    sessionId: 'dev-personal-2',
    expiresAt: momentAt(addDays(today, 24), '23:59', zone),
  });
  note('talk', on(3, '19:42'), 'writer', {
    kind: 'plan',
    text: 'Gives a talk about small language models next Thursday.',
    quote: 'I give a talk on small language models next Thursday',
    sessionId: 'dev-personal-2',
    expiresAt: momentAt(addDays(today, 8), '23:59', zone),
  });
  note('coffee', on(2, '10:05'), 'person', { kind: 'preference', text: 'Drinks coffee only before noon.' });
  step(on(2, '03:10'), () => {
    store.endNote(notes.flatTwice!, 'tidy', 'night-1', 'merge');
    endedRun(context, {
      jobId: null,
      kind: 'tidy',
      title: 'Tidied the notes',
      result: 'quiet',
      why: 'One note said the same as another one.',
      tokens: 2_100,
    });
  });

  // Jobs with a history.
  addJob(
    'reading',
    on(15, '20:00'),
    job({
      kind: 'routine',
      title: 'Morning reading',
      task: 'Look for new articles about small language models that run on a laptop. Name at most three, each with one sentence on why it matters.',
      tellWhen: 'There is at least one new article.',
      reads: 'web',
      plan: {
        type: 'week',
        days: ['mon', 'tue', 'wed', 'thu', 'fri'],
        time: '07:30',
        every: 1,
        from: addDays(today, -15),
      },
    }),
    { quote: 'every weekday morning, something to read about small models' },
  );
  const reading: Array<[number, RunResult, string]> = [
    [14, 'told', 'Three new articles.'],
    [13, 'told', 'Two new articles.'],
    [12, 'quiet', 'Nothing new since yesterday.'],
    [11, 'told', 'One new article.'],
    [8, 'missed', 'The computer was off.'],
    [7, 'told', 'Two new articles.'],
    [6, 'quiet', 'Nothing new since yesterday.'],
    [5, 'failed', 'The search provider did not answer.'],
    [4, 'told', 'Three new articles.'],
    [3, 'told', 'One new article.'],
    [2, 'quiet', 'Nothing new since yesterday.'],
  ];
  for (const [daysAgo, result, why] of reading) {
    if (weekdayOf(addDays(today, -daysAgo)) > 4) continue;
    run(on(daysAgo, '07:31'), () => ({
      jobId: jobs.reading!,
      kind: 'routine',
      title: 'Morning reading',
      result,
      why,
      ...(result === 'missed' ? {} : { tokens: 5_200 + daysAgo * 130 }),
      ...(result === 'told'
        ? {
            sources: [source('Small models, one year later', 'https://journal.example/small-models')],
            message: message({ kind: 'routine', title: 'Morning reading', text: why, jobId: jobs.reading! }),
          }
        : {}),
    }));
  }
  addJob(
    'review',
    on(10, '16:20'),
    job({
      kind: 'routine',
      title: 'Weekly review',
      task: 'Look at my notes, reminders and messages of this week. Write what is done, what is open and what comes next week.',
      reads: 'private',
      plan: { type: 'week', days: ['fri'], time: '16:00', every: 1, from: addDays(today, -10) },
    }),
    { by: 'person' },
  );
  addJob(
    'prices',
    on(8, '14:00'),
    job({
      kind: 'monitor',
      title: 'GPU prices',
      task: 'Say when the Aurora 70 is back at its list price or below.',
      tellWhen: 'The price is 599 € or less.',
      stopWhen: 'I bought one.',
      plan: { type: 'every', minutes: 60 },
      target: { type: 'page', url: CARD_PAGE.url!, lookFor: 'price' },
    }),
    { quote: 'tell me when the graphics card is back at list price' },
  );
  addJob(
    'papers',
    on(7, '11:00'),
    job({
      kind: 'monitor',
      title: 'Notes on on-device models',
      tellWhen: 'A new post is about models of 10B or smaller.',
      plan: { type: 'every', minutes: 60 },
      target: { type: 'feed', url: 'https://notes.example/feed.xml' },
      delivery: 'brief',
    }),
  );
  step(on(1, '20:12'), () => {
    runs.papers = endedRun(context, {
      jobId: jobs.papers!,
      kind: 'monitor',
      title: 'Notes on on-device models',
      cause: 'change',
      result: 'brief',
      why: 'The post is about a model of 9B.',
      sources: [NINE_B],
      tokens: 2_050,
      output: {
        message: 'A new post says that a 9B model now fits in 6 GB. That fits your talk.',
        report: NINE_B_REPORT,
        sources: [NINE_B],
      },
    });
  });
  addJob(
    'folder',
    on(6, '09:15'),
    job({
      kind: 'monitor',
      title: 'Scans folder',
      tellWhen: 'A new PDF is there.',
      plan: { type: 'every', minutes: 5 },
      target: { type: 'folder', path: '~/Documents/Scans' },
      delivery: 'log',
    }),
    { by: 'person' },
  );
  addJob(
    'tickets',
    on(5, '12:30'),
    job({
      kind: 'monitor',
      title: 'Concert tickets',
      tellWhen: 'Tickets for the evening of the 14th can be bought.',
      stopWhen: 'The evening has passed.',
      plan: { type: 'every', minutes: 30 },
      target: { type: 'page', url: 'https://tickets.example/hall/evening-14', lookFor: null },
      atNight: true,
    }),
    { quote: 'watch the ticket page for the 14th, also at night' },
  );
  for (let daysAgo = 8; daysAgo >= 1; daysAgo--) {
    step(on(daysAgo, '23:00'), () => {
      const looks: Array<[string, number]> = [
        ['prices', 6],
        ['papers', 4],
        ['folder', 9],
      ];
      for (const [name, count] of looks) {
        const id = jobs[name];
        for (let i = 0; id !== undefined && i < count; i++) {
          const day = dateIn(clock.now, zone);
          store.noteLook(id, { at: clock.now - i * HOUR, day, seen: '{}', nextAt: now + 30 * MINUTE });
        }
      }
    });
  }
  run(on(4, '15:02'), () => ({
    jobId: jobs.prices!,
    kind: 'monitor',
    title: 'GPU prices',
    cause: 'change',
    result: 'quiet',
    why: 'The price went from 679 € to 659 €. That is still above the list price.',
    sources: [CARD_PAGE],
    tokens: 1_900,
  }));
  addJob(
    'dentist',
    on(4, '10:00'),
    job({ kind: 'reminder', title: 'Dentist, bring the card', plan: { type: 'once', at: now + 26 * MINUTE } }),
    { quote: 'remind me of the dentist', nextAt: now + 26 * MINUTE },
  );
  addJob(
    'passport',
    on(3, '20:00'),
    job({ kind: 'reminder', title: 'Renew the passport', plan: { type: 'year', month: 3, day: 1, time: '09:00' } }),
    { by: 'person' },
  );
  run(on(1, '19:00'), () => ({
    jobId: jobs.bins!,
    kind: 'reminder',
    title: 'Take out the bins',
    result: 'told',
    why: 'You asked for it.',
    message: message({ kind: 'reminder', title: 'Take out the bins', text: due(on(1, '19:00')), jobId: jobs.bins! }),
  }));

  // Yesterday.
  session('dev-personal-3', on(1, '10:40'), 'day', 'dev-personal-2');
  addJob(
    'train',
    on(24, '09:00'),
    job({ kind: 'reminder', title: 'Book the train to Porto', plan: { type: 'once', at: on(23, '18:00') } }),
  );
  addJob(
    'strike',
    on(24, '09:05'),
    job({
      kind: 'monitor',
      title: 'Strike at the railway',
      task: 'Say on which days the strike is.',
      plan: { type: 'every', minutes: 180 },
      target: { type: 'search', query: 'railway strike Portugal' },
      stopWhen: 'the strike is over',
    }),
  );
  step(on(17, '12:00'), () => {
    store.patchJob(jobs.train!, { state: 'ended', nextAt: null });
    store.patchJob(jobs.strike!, { state: 'ended', nextAt: null });
  });
  addJob(
    'school',
    on(1, '10:41'),
    job({ kind: 'reminder', title: 'Call the school', plan: { type: 'once', at: on(1, '17:00') } }),
    { quote: 'remind me at 5 to call the school', sessionId: 'dev-personal-3', nextAt: on(1, '17:00') },
  );
  turn(
    'dev-personal-3',
    on(1, '10:41'),
    'Remind me at 5 to call the school.',
    (at) => [
      toolEntry(
        at,
        'reminder_set',
        { title: 'Call the school', day: 'today', time: '17:00' },
        headLine({ kind: 'reminder', id: jobs.school!, at: `${addDays(today, -1)}T17:00` }),
      ),
    ],
    'I tell you today at 17:00.',
  );
  addJob(
    'routers',
    on(1, '16:32'),
    job({
      kind: 'task',
      title: 'Compare three routers',
      task: 'Compare the routers Alder 3, Birch Pro and Cedar Mesh for a flat of 80 m². Say which one is enough and why.',
      reads: 'web',
      plan: { type: 'once', at: 0 },
    }),
    { quote: 'compare these three routers and tell me when you are done', sessionId: 'dev-personal-3' },
  );
  turn(
    'dev-personal-3',
    on(1, '16:32'),
    'Compare the routers Alder 3, Birch Pro and Cedar Mesh for our flat, and tell me when you are done.',
    (at) => [
      toolEntry(at, 'memory_search', { query: 'flat' }, headLine({ kind: 'found', notes: 1, talks: 1 })),
      toolEntry(
        at + 1_200,
        'task_start',
        { title: 'Compare three routers', reads: 'web' },
        headLine({ kind: 'task', id: jobs.routers!, at: null }),
      ),
    ],
    'I started. You get a message when it is done; you can close the window.',
  );
  run(on(1, '16:41'), () => ({
    jobId: jobs.routers!,
    kind: 'task',
    title: 'Compare three routers',
    result: 'told',
    why: 'The comparison is done.',
    tokens: 21_400,
    sources: [
      source('Alder 3 in a test', 'https://tests.example/alder-3'),
      source('Birch Pro, what it can do', 'https://tests.example/birch-pro'),
      source('Cedar Mesh', 'https://cedar.example/mesh'),
    ],
    message: message({
      kind: 'task',
      title: 'Compare three routers',
      text: 'The Alder 3 is enough for 80 m² and costs 89 €. The Birch Pro pays off only if you need more than three cables.',
      report: ROUTER_REPORT,
      question: 'How many devices do you want to connect by cable?',
      sources: [
        source('Alder 3 in a test', 'https://tests.example/alder-3'),
        source('Birch Pro, what it can do', 'https://tests.example/birch-pro'),
        source('Cedar Mesh', 'https://cedar.example/mesh'),
      ],
      jobId: jobs.routers!,
    }),
  }));
  step(on(1, '16:42'), () => {
    store.patchJob(jobs.routers!, { state: 'ended', nextAt: null });
  });
  run(on(1, '17:00'), () => ({
    jobId: jobs.school!,
    kind: 'reminder',
    title: 'Call the school',
    result: 'told',
    why: 'You asked for it.',
    message: message({
      kind: 'reminder',
      title: 'Call the school',
      text: due(on(1, '17:00')),
      jobId: jobs.school!,
    }),
  }));
  step(on(1, '17:08'), () => {
    store.patchJob(jobs.school!, { state: 'ended', nextAt: null });
    store.answerMessage(messageOf(store, 'Call the school'), 'done', clock.now);
    store.answerMessage(messageOf(store, 'Take out the bins'), 'done', clock.now);
  });
  run(on(1, '18:30'), () => ({
    jobId: jobs.tickets!,
    kind: 'monitor',
    title: 'Concert tickets',
    cause: 'change',
    result: 'failed',
    why: 'The page did not answer three times in a row.',
  }));
  step(on(1, '18:31'), () => {
    const problem = 'The page did not answer three times in a row, so I stopped looking.';
    store.patchJob(jobs.tickets!, { state: 'paused', fails: 3, problem, nextAt: null });
    store.addMessage(
      message({ kind: 'problem', title: 'Concert tickets', text: problem, jobId: jobs.tickets! }),
      clock.now,
    );
  });

  // A proposal that the user did not want.
  addJob(
    'weather',
    on(1, '17:20'),
    job({
      kind: 'routine',
      title: 'Weather at seven',
      task: 'Say how the weather of the day will be, in two sentences.',
      reads: 'web',
      plan: {
        type: 'week',
        days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'],
        time: '07:00',
        every: 1,
        from: today,
      },
    }),
    { state: 'draft', quote: 'I would like to know the weather in the morning', sessionId: 'dev-personal-3' },
  );
  turn(
    'dev-personal-3',
    on(1, '17:20'),
    'I would like to know the weather in the morning.',
    (at) => [
      toolEntry(
        at,
        'routine_draft',
        { title: 'Weather at seven', repeat: 'daily', time: '07:00' },
        headLine({ kind: 'draft', job: 'routine', id: jobs.weather! }),
      ),
    ],
    'Here it is. Turn it on when it looks right.',
  );
  step(on(1, '17:22'), () => {
    store.patchJob(jobs.weather!, { state: 'ended', nextAt: null });
  });

  // One that ended itself, and one whose job the user deleted after its message.
  addJob(
    'parcel',
    on(3, '09:00'),
    job({
      kind: 'monitor',
      title: 'Parcel with the lamp',
      stopWhen: 'the parcel is at the shop',
      plan: { type: 'every', minutes: 60 },
      target: { type: 'page', url: 'https://parcels.example/track/lamp', lookFor: null },
    }),
    { quote: 'tell me when the parcel is at the shop' },
  );
  run(on(1, '18:02'), () => ({
    jobId: jobs.parcel!,
    kind: 'monitor',
    title: 'Parcel with the lamp',
    cause: 'change',
    result: 'told',
    why: 'The parcel is at the shop.',
    tokens: 1_700,
    output: { message: 'The parcel with the lamp is at the shop.', stop: true },
    message: message({
      kind: 'monitor',
      title: 'Parcel with the lamp',
      text: `The parcel with the lamp is at the shop.\n\n${ENDED}`,
      sources: [source('Track a parcel', 'https://parcels.example/track/lamp')],
      jobId: jobs.parcel!,
    }),
  }));
  addJob(
    'results',
    on(3, '09:10'),
    job({
      kind: 'routine',
      title: 'Football results',
      task: 'Name the results of the evening.',
      reads: 'web',
      plan: { type: 'week', days: ['sat', 'sun', 'mon'], time: '22:30', every: 1, from: addDays(today, -3) },
    }),
    { by: 'person' },
  );
  run(on(1, '22:31'), () => ({
    jobId: jobs.results!,
    kind: 'routine',
    title: 'Football results',
    result: 'told',
    why: 'Three games were played.',
    tokens: 2_600,
    message: message({
      kind: 'routine',
      title: 'Football results',
      text: 'Three games, no surprise: the first two of the table won.',
      jobId: jobs.results!,
    }),
  }));
  step(on(1, '22:40'), () => void store.deleteJob(jobs.results!));

  // Today: hours and minutes ago, so it is always believable.
  run(now - 7 * HOUR, () => ({
    jobId: null,
    kind: 'tidy',
    title: 'Nightly tidy',
    result: 'quiet',
    why: 'Nothing to tidy.',
    tokens: 1_400,
  }));
  // Early in the night three hours ago is yesterday, and that brief is not the one of today.
  run(Math.max(now - 3 * HOUR, on(0, '00:00')), () => ({
    jobId: null,
    kind: 'brief',
    title: 'Morning brief',
    result: 'told',
    why: 'Three points for today.',
    tokens: 3_100,
    message: message({
      kind: 'brief',
      title: 'Morning brief',
      text: 'Three things for today.',
      points: [
        {
          text: `${localOf(now + 26 * MINUTE, zone).time} Dentist, bring the card`,
          actBy: null,
          jobId: jobs.dentist!,
          source: null,
        },
        {
          text: 'A new post says a 9B model now fits in 6 GB. That fits your talk.',
          actBy: null,
          jobId: jobs.papers!,
          source: NINE_B,
          runId: runs.papers ?? null,
        },
        {
          text: 'The ticket page does not answer. I stopped looking.',
          actBy: null,
          jobId: jobs.tickets!,
          source: null,
        },
      ],
    }),
  }));
  // The user put it off, so it comes back.
  addJob(
    'plants',
    now - 170 * MINUTE,
    job({ kind: 'reminder', title: 'Water the plants', plan: { type: 'once', at: now - 160 * MINUTE } }),
    { by: 'person', nextAt: now - 160 * MINUTE },
  );
  run(now - 160 * MINUTE, () => ({
    jobId: jobs.plants!,
    kind: 'reminder',
    title: 'Water the plants',
    result: 'told',
    why: 'It was time.',
    message: message({
      kind: 'reminder',
      title: 'Water the plants',
      text: due(now - 160 * MINUTE),
      jobId: jobs.plants!,
    }),
  }));
  step(now - 158 * MINUTE, () => {
    store.patchJob(jobs.plants!, { state: 'ended', nextAt: null });
    store.answerMessage(messageOf(store, 'Water the plants'), 'later', clock.now, { until: now + 95 * MINUTE });
  });
  session('dev-personal-4', now - 150 * MINUTE, 'day', 'dev-personal-3', ['router-list.pdf']);
  turn(
    'dev-personal-4',
    now - 149 * MINUTE,
    'What did you do last night?',
    (at) => [toolEntry(at, 'activity_read', { days: 1 }, headLine({ kind: 'activity', count: 6 }))],
    'Little. I looked at the graphics card page six times and saw no change. The page with the concert tickets did not answer three times, so I stopped looking there. In the night I looked through your notes, and there was nothing to tidy.',
  );
  run(now - 95 * MINUTE, () => ({
    jobId: jobs.prices!,
    kind: 'monitor',
    title: 'GPU prices',
    cause: 'change',
    result: 'told',
    why: 'The price is back at 599 €.',
    tokens: 2_300,
    sources: [CARD_PAGE, LIST_PAGE],
    message: message({
      kind: 'monitor',
      title: 'GPU prices',
      text: 'The Aurora 70 is back at its list price of **599 €**. The shop says it has four of them.',
      sources: [CARD_PAGE, LIST_PAGE],
      question: 'Do you want me to go on watching the price?',
      jobId: jobs.prices!,
    }),
  }));
  step(now - 94 * MINUTE, () => {
    store.patchJob(jobs.prices!, { changedAt: clock.now - MINUTE, checkedAt: clock.now - MINUTE });
  });
  addJob(
    'talk',
    now - 41 * MINUTE,
    job({
      kind: 'routine',
      title: 'Papers for the talk',
      task: 'Collect new papers and articles about small language models since the last run. For each one: title, one sentence on what is new, and the address.',
      tellWhen: 'There is something new.',
      stopWhen: 'The talk is over.',
      reads: 'web',
      plan: { type: 'week', days: ['fri'], time: '08:00', every: 1, from: today },
    }),
    {
      state: 'draft',
      quote: 'every Friday, new papers on small language models, until my talk',
      sessionId: 'dev-personal-4',
    },
  );
  turn(
    'dev-personal-4',
    now - 41 * MINUTE,
    'Every Friday, collect new papers on small language models, until my talk.',
    (at) => [
      toolEntry(at, 'memory_search', { query: 'talk' }, headLine({ kind: 'found', notes: 1, talks: 2 })),
      toolEntry(
        at + 1_500,
        'routine_draft',
        { title: 'Papers for the talk', repeat: 'every friday', time: '08:00' },
        headLine({ kind: 'draft', job: 'routine', id: jobs.talk! }),
      ),
    ],
    'Here it is. Turn it on when it looks right. It ends after your talk on Thursday.',
  );
  step(now - 40 * MINUTE, () => {
    const input = store.job(jobs.reading!)!;
    store.patchJob(jobs.reading!, {
      answers: [
        { question: 'Shall I leave out papers without code?', reply: 'Yes, leave them out.', at: on(7, '08:12') },
      ],
      proposal: {
        at: clock.now,
        fromPage: true,
        input: {
          ...job({ kind: 'routine', title: input.title, plan: input.plan }),
          task: input.task,
          reads: 'web',
          tellWhen: 'There is a new article about models of 10B or smaller.',
          plan: { type: 'week', days: ['mon', 'wed', 'fri'], time: '07:00', every: 1, from: today },
        },
      },
    });
  });
  addJob(
    'weekend',
    now - 6 * MINUTE,
    job({
      kind: 'task',
      title: 'Plan a weekend by the sea',
      task: 'Find three places by the sea that a train reaches in under four hours, with a place to sleep that takes a small dog.',
      reads: 'web',
      plan: { type: 'once', at: 0 },
    }),
    { quote: 'plan a weekend by the sea, with the dog of my sister', sessionId: 'dev-personal-4' },
  );
  step(now - 5 * MINUTE, () => {
    for (const [name, minutes] of [
      ['prices', 22],
      ['papers', 48],
      ['folder', 1],
    ] as const) {
      const at = now - minutes * MINUTE;
      const { plan } = store.job(jobs[name]!)!;
      const nextAt = nextTime(plan, at, zone)!;
      store.noteLook(jobs[name]!, { at, day: today, seen: '{}', nextAt });
    }
    const read = store
      .messages({ limit: 100 })
      .filter((item) => item.title !== 'GPU prices' && item.title !== 'Concert tickets')
      .map((item) => item.id);
    store.readMessages(read, clock.now);
  });

  for (const { at, make } of steps.sort((a, b) => a.at - b.at)) {
    clock.now = at;
    make();
  }
  clock.now = now;
}

function messageOf(store: PersonalStore, title: string): string {
  return store.messages({ limit: 100 }).find((item) => item.title === title)?.id ?? '';
}

/** `2026-12-25T17:00`, as the first line of a tool's result has it. */
export function localText(at: number, zone: string): string {
  const { date, time } = localOf(at, zone);
  return `${date}T${time}`;
}
