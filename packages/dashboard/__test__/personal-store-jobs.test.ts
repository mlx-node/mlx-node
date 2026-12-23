import { describe, expect, it } from 'vite-plus/test';

import type { JobPatch, PersonalStore, RunEnd } from '../src/personal/ports.js';
import {
  DAY,
  HOUR,
  MINUTE,
  monitor,
  newJob,
  newMessage,
  newRun,
  session,
  START,
  testStore,
} from './helpers/personal-store.js';

const TOLD: RunEnd = { at: START + MINUTE, state: 'done', result: 'told', why: 'New papers.' };

/** A job with one claimed run. */
function claimed(store: PersonalStore, slot = 'a'): { job: string; run: string } {
  const job = store.addJob(newJob()).id;
  return { job, run: store.claimRun(newRun(job, slot), { nextAt: START + DAY })!.id };
}

describe('jobs', () => {
  it('are due by their time, the oldest first, and only while they are on', () => {
    const { store } = testStore();
    const at = (nextAt: number | null, more = {}): string => store.addJob(newJob({ nextAt, ...more })).id;
    const late = at(START - 1);
    const later = at(START - HOUR);
    at(START + 1);
    at(null);
    at(START - 5, { state: 'draft' });
    const gone = at(START - 5);
    store.deleteJob(gone);
    expect(store.dueJobs(START).map((job) => job.id)).toEqual([later, late]);
    store.patchJob(later, { state: 'paused', pausedUntil: START + HOUR });
    expect(store.dueJobs(START).map((job) => job.id)).toEqual([late]);
  });

  it('keep every field, also over a change', () => {
    const { store } = testStore();
    const made = store.addJob(monitor({ quote: 'tell me', addresses: ['https://shop.example/5090'], atNight: true }));
    expect(made).toMatchObject({ ...monitor({ quote: 'tell me', atNight: true }), id: 'j_1', fails: 0, answers: [] });
    const patch: JobPatch = {
      proposal: { input: monitor({ title: 'Other' }), at: START },
      answers: [{ question: 'Which size?', reply: 'L', at: START }],
      problem: 'The site does not answer.',
    };
    expect(store.patchJob(made.id, patch)).toMatchObject(patch);
    expect(store.jobs()).toEqual([store.job(made.id)]);
    expect(store.jobs({ kinds: ['routine'] })).toEqual([]);
    expect(store.jobs({ kinds: ['monitor'], states: ['on', 'draft'] })).toHaveLength(1);
    expect(store.jobs({ states: [] })).toEqual([]);
  });

  it('that get the web forget what their runs asked before, and may repeat nothing from then', () => {
    const { store } = testStore();
    const tell = (id: string, slot: string): string => {
      const run = store.claimRun(newRun(id, slot))!.id;
      return store.finishRun(run, TOLD, { message: newMessage({ jobId: id }) })!.message!.id;
    };
    const { id } = store.addJob(newJob({ reads: 'private' }));
    const answers = [{ question: 'Which doctor?', reply: 'Kern', at: START }];
    const old = tell(id, 'a');
    expect(store.patchJob(id, { answers })!.answers).toEqual(answers);
    expect(store.mayRepeat(old)).toBe(true);
    const atWork = store.claimRun(newRun(id, 'b'))!.id;
    expect(store.patchJob(id, { reads: 'web' })!.answers).toEqual([]);
    const meanwhile = store.finishRun(atWork, TOLD, { message: newMessage({ jobId: id }) })!.message!.id;
    const after = tell(id, 'c');
    const mayRepeat = (): boolean[] => [old, meanwhile, after].map((message) => store.mayRepeat(message));
    expect(mayRepeat()).toEqual([false, false, true]);
    // Without the web it may know all of it again.
    store.patchJob(id, { reads: 'private' });
    expect(mayRepeat()).toEqual([true, true, true]);
    store.patchJob(id, { reads: 'web', title: 'Other' });
    expect(store.mayRepeat(after)).toBe(false);
    expect(store.mayRepeat('m_99')).toBe(false);
    const web = store.addJob(newJob()).id;
    expect(store.patchJob(web, { answers })!.answers).toEqual(answers);
    expect(store.mayRepeat(tell(web, 'a'))).toBe(true);
  });

  it('get a new updatedAt with each change that the user sees, also when the clock went back', () => {
    const { store, clock } = testStore();
    const { id, updatedAt } = store.addJob(newJob());
    clock.now -= DAY;
    const first = store.patchJob(id, { title: 'Other' })!.updatedAt;
    const second = store.patchJob(id, { proposal: { input: newJob(), at: START } })!.updatedAt;
    expect([first > updatedAt, second > first]).toEqual([true, true]);
    expect(store.patchJob(id, { fails: 1, problem: 'x', seen: 's', nextAt: 5 })!.updatedAt).toBe(second);
  });

  it('that wait for a yes get one with a new time too, because it stands on the card', () => {
    const { store, moves } = testStore();
    const { id, updatedAt } = store.addJob(newJob({ state: 'draft', nextAt: START + DAY }));
    moves();
    expect(store.patchJob(id, { nextAt: START + DAY + HOUR })!.updatedAt).toBeGreaterThan(updatedAt);
    expect(moves()).toContain('jobs');
  });

  it('do not change by a patch with the same plan in another order of its keys', () => {
    const { store, moves } = testStore();
    const { id, updatedAt } = store.addJob(newJob());
    moves();
    const plan = { from: '2026-12-21', every: 1, time: '08:00', days: ['fri'], type: 'week' } as const;
    expect(store.patchJob(id, { plan: { ...plan, days: ['fri'] }, title: 'Papers' })!.updatedAt).toBe(updatedAt);
    expect(moves()).toEqual([]);
  });

  it('forget what was seen at the old target', () => {
    const { store } = testStore();
    const { id } = store.addJob(monitor());
    store.patchJob(id, { seen: '{"hash":1}', checkedAt: START, changedAt: START });
    store.patchJob(id, { title: 'Other', target: { lookFor: null, url: 'https://shop.example/5090', type: 'page' } });
    expect(store.job(id)!.seen).toBe('{"hash":1}');
    store.patchJob(id, { target: { type: 'page', url: 'https://shop.example/5080', lookFor: null } });
    expect(store.job(id)).toMatchObject({ seen: null, checkedAt: null, changedAt: null });
  });

  it('that go on have no end of their pause left', () => {
    const { store } = testStore();
    const { id } = store.addJob(newJob());
    store.patchJob(id, { state: 'paused', pausedUntil: START + HOUR });
    expect(store.patchJob(id, { state: 'on' })!.pausedUntil).toBeNull();
  });

  it('that ended come newest first, page by page, also when several ended at once', () => {
    const { store, clock } = testStore();
    const ids = Array.from({ length: 5 }, () => store.addJob(newJob({ kind: 'reminder' })).id);
    store.patchJob(ids[2], { state: 'ended' });
    clock.now += 1;
    for (const i of [0, 1, 3, 4]) store.patchJob(ids[i], { state: 'ended' });
    const first = store.endedJobs(2).map((job) => job.id);
    const second = store.endedJobs(2, first[1]).map((job) => job.id);
    const third = store.endedJobs(2, second[1]).map((job) => job.id);
    expect([first, second, third]).toEqual([[ids[4], ids[3]], [ids[1], ids[0]], [ids[2]]]);
    store.patchJob(ids[4], { state: 'on' });
    expect(store.endedJobs(9)).toHaveLength(4);
  });

  it('of the agent say that they were never on, until the user turns them on', () => {
    const test = testStore();
    const { store } = test;
    const draft = (): string => store.addJob(newJob({ state: 'draft', by: 'agent' })).id;
    const [refused, used, made] = [draft(), draft(), store.addJob(newJob()).id];
    const neverOn = (): Array<boolean | undefined> => [refused, used, made].map((id) => store.job(id)!.neverOn);
    expect(neverOn()).toEqual([false, false, false]);
    store.patchJob(used, { state: 'on' });
    for (const id of [refused, used, made]) store.patchJob(id, { state: 'ended' });
    expect(neverOn()).toEqual([true, false, false]);
    store.patchJob(refused, { state: 'on' });
    store.patchJob(refused, { state: 'ended' });
    expect(neverOn()).toEqual([false, false, false]);
    expect(test.reopen().job(refused)!.neverOn).toBe(false);
  });

  it('move the messages too when they are deleted or come back, because the card of one says it', () => {
    const { store, moves } = testStore();
    const [told, quiet] = [store.addJob(newJob()).id, store.addJob(newJob()).id];
    const { id } = store.addMessage(newMessage({ jobId: told }), START);
    expect(store.message(id)!.jobGone).toBe(false);
    moves();
    store.deleteJob(told);
    expect(store.message(id)!.jobGone).toBe(true);
    store.restoreJob(told);
    expect(store.messages({ limit: 9 })[0]!.jobGone).toBe(false);
    store.deleteJob(quiet);
    expect(moves()).toEqual(['activity jobs messages', 'activity jobs messages', 'activity jobs']);
  });

  it('come back after a delete for a day, and their run does not', () => {
    const { store, clock, moves } = testStore();
    const { job, run } = claimed(store);
    store.startRun(run, { at: START, sessionId: 's-run', model: 'm' });
    moves();
    expect(store.deleteJob(job)).toBe(true);
    expect(moves()).toEqual(['activity jobs']);
    expect([store.job(job), store.patchJob(job, { title: 'x' }), store.deleteJob(job)]).toEqual([null, null, false]);
    expect(store.openRuns()).toEqual([]);
    expect(store.finishRun(run, TOLD, { message: newMessage({ jobId: job }) })).toBeNull();
    expect(store.messages({ limit: 9 })).toEqual([]);
    expect(store.run(run)).toMatchObject({ state: 'cancelled', result: 'cancelled' });
    store.trim((clock.now += DAY - 1), { saidDays: 365 });
    expect(store.restoreJob(job)!.id).toBe(job);
    store.deleteJob(job);
    store.trim((clock.now += DAY), { saidDays: 365 });
    expect(store.restoreJob(job)).toBeNull();
    expect(store.run(run)).toMatchObject({ jobId: null, title: 'Papers' });
  });
});

describe('looks', () => {
  it('are counted by day, end a row of failures and move no list', () => {
    const { store, moves } = testStore();
    const { id } = store.addJob(monitor());
    store.patchJob(id, { fails: 2 });
    moves();
    const look = (at: number, day: string): void => store.noteLook(id, { at, day, seen: `s${at}`, nextAt: at + HOUR });
    look(START, '2026-12-22');
    look(START + HOUR, '2026-12-22');
    look(START + DAY, '2026-12-23');
    expect([store.looksOf(id, '2026-12-22'), store.looksOf(id, '2026-12-23'), store.looksOf(id, '2026-12-24')]).toEqual(
      [2, 1, 0],
    );
    expect(store.job(id)).toMatchObject({
      fails: 0,
      seen: `s${START + DAY}`,
      checkedAt: START + DAY,
      nextAt: START + DAY + HOUR,
    });
    expect(moves()).toEqual([]);
    store.deleteJob(id);
    look(START + 2 * DAY, '2026-12-24');
    expect(store.looksOf(id, '2026-12-24')).toBe(0);
  });
});

describe('the looks of a day', () => {
  it('are also the ones that found a change, that failed and that the user asked for', () => {
    const { store } = testStore();
    const { id } = store.addJob(monitor());
    const run = (slot: string, cause: 'change' | 'time' | 'person', at: number): void => {
      const { id: made } = store.claimRun(newRun(id, slot, { kind: 'monitor', cause, at }))!;
      store.finishRun(made, { ...TOLD, at });
    };
    store.noteLook(id, { at: START, day: '2026-12-22', seen: 's', nextAt: START + HOUR });
    run('change:a', 'change', START + HOUR);
    run('look:b', 'time', START + 2 * HOUR);
    run('by-hand:c', 'person', START + 3 * HOUR);
    run('change:d', 'change', START + DAY);
    expect([store.looksOf(id, '2026-12-22'), store.looksOf(id, '2026-12-23')]).toEqual([4, 1]);
  });
});

describe('a claim', () => {
  it('works once for a slot, also after a restart, and a used slot still moves the job on', () => {
    const test = testStore();
    const { id } = test.store.addJob(newJob({ nextAt: START }));
    expect(test.store.claimRun(newRun(id, '2026-12-22T08:00'), { nextAt: START + DAY })).not.toBeNull();
    const store = test.reopen();
    store.patchJob(id, { nextAt: START });
    expect(store.claimRun(newRun(id, '2026-12-22T08:00'), { nextAt: START + DAY })).toBeNull();
    expect(store.dueJobs(START)).toEqual([]);
    expect(store.runsOf(id, 9)).toHaveLength(1);
    expect(store.claimRun(newRun(id, '2026-12-23T08:00'))).not.toBeNull();
  });

  it('counts the slots of the brief and of the tidy, which have no job', () => {
    const { store } = testStore();
    const brief = newRun(null, '2026-12-22', { kind: 'brief', title: 'Brief' });
    expect(store.claimRun(brief)).toMatchObject({ jobId: null, state: 'waiting', kind: 'brief' });
    expect(store.claimRun(brief)).toBeNull();
    expect(store.claimRun({ ...brief, kind: 'tidy' })).not.toBeNull();
  });

  it('two jobs that are gone keep their runs of the same time', () => {
    const { store, clock } = testStore();
    const ids = [claimed(store, 'same'), claimed(store, 'same')];
    for (const { job } of ids) store.deleteJob(job);
    store.trim((clock.now += DAY), { saidDays: 365 });
    expect(ids.map(({ run }) => store.run(run)!.jobId)).toEqual([null, null]);
  });

  it('of a job that is gone writes nothing', () => {
    const { store } = testStore();
    const { id } = store.addJob(newJob());
    store.deleteJob(id);
    expect(store.claimRun(newRun(id, 'a'))).toBeNull();
    expect(store.claimRun(newRun('j_99', 'a'))).toBeNull();
    expect(store.openRuns()).toEqual([]);
  });

  it('gives a run that waits newer data, and one that runs keeps its own', () => {
    const { store } = testStore();
    const { id } = store.addJob(monitor());
    const run = store.claimRun(newRun(id, 'k1', { kind: 'monitor', input: 'old' }))!.id;
    const sources = [{ title: 'Shop', url: 'https://shop.example/5090' }];
    store.replaceInput(run, 'new', sources, { nextAt: 7 });
    expect(store.runInput(run)).toEqual({ input: 'new', sources, slot: 'k1' });
    store.startRun(run, { at: START, sessionId: null, model: null });
    store.replaceInput(run, 'newest', [], { nextAt: 9 });
    expect(store.runInput(run)!.input).toBe('new');
    expect(store.job(id)!.nextAt).toBe(7);
    expect(store.runInput('r_9')).toBeNull();
  });
});

describe('a run', () => {
  it('goes from its claim to its end, with the session it got on the way', () => {
    const { store } = testStore();
    const { job, run } = claimed(store);
    store.startRun(run, { at: START, sessionId: null, model: 'qwen' });
    store.startRun(run, { at: START + 5, sessionId: 's-run', model: null });
    expect(store.run(run)).toMatchObject({ state: 'running', startedAt: START, sessionId: 's-run', model: 'qwen' });
    const sources = [{ title: 'arXiv', url: 'https://arxiv.org' }];
    const end = store.finishRun(
      run,
      { ...TOLD, sources, tokens: 900, output: '{"result":"tell"}' },
      {
        message: newMessage({ jobId: job, report: '# Papers' }),
        brief: [{ text: 'A line', actBy: null, sources: [], jobId: job }],
      },
    )!;
    expect(end.run).toMatchObject({
      ...sourcesOf(sources),
      state: 'done',
      result: 'told',
      tokens: 900,
      messageId: 'm_1',
    });
    expect(end.message).toMatchObject({ runId: run, jobId: job, at: TOLD.at, report: '# Papers', hasReport: true });
    expect(store.runOutput(run)).toBe('{"result":"tell"}');
    expect(store.briefItems()).toMatchObject([{ at: TOLD.at, text: 'A line', jobId: job, runId: run }]);
    expect(store.finishRun(run, TOLD)).toBeNull();
    store.startRun(run, { at: START, sessionId: 'x', model: 'x' });
    expect(store.run(run)).toEqual(end.run);
  });

  const sourcesOf = (sources: unknown): { sources: unknown } => ({ sources });

  it('keeps no text of a page or a folder once it is over', () => {
    const { store } = testStore();
    const { id } = store.addJob(monitor());
    const given = { input: 'The words of the page', sources: [{ title: 'Shop', url: 'https://shop.example/5090' }] };
    const [done, stopped] = ['k1', 'k2'].map((slot) => store.claimRun(newRun(id, slot, given))!.id);
    store.finishRun(done!, TOLD);
    store.finishRun(stopped!, { at: START, state: 'cancelled', result: 'cancelled', why: 'You stopped it.' });
    expect(store.runInput(done!)).toEqual({ input: null, sources: [], slot: 'k1' });
    expect(store.runInput(stopped!)).toEqual({ input: null, sources: [], slot: 'k2' });
  });

  it('of a job that was changed meanwhile tells, and leaves the job as the user set it', () => {
    const { store } = testStore();
    const { job, run } = claimed(store);
    store.patchJob(job, { plan: { type: 'month', day: 1, time: '09:00' }, nextAt: 77 });
    const end = store.finishRun(run, TOLD, { job: { nextAt: 5, state: 'ended', seen: 'x' }, message: newMessage() });
    expect(end!.message).not.toBeNull();
    expect(store.job(job)).toMatchObject({ state: 'on', nextAt: 77, seen: null });
  });

  it('of a job that only got a new name, a proposal, an answer or Less of this still moves it on', () => {
    const { store } = testStore();
    const { job, run } = claimed(store);
    const old = store.addMessage(newMessage({ jobId: job }), START);
    store.patchJob(job, {
      title: 'Other',
      proposal: { input: newJob(), at: START },
      answers: [{ question: 'q', reply: 'r', at: START }],
    });
    store.answerMessage(old.id, 'quieter', START);
    store.finishRun(run, TOLD, { job: { seen: 'x' } });
    expect(store.job(job)).toMatchObject({ seen: 'x', title: 'Other', delivery: 'brief' });
  });

  it('that was changed back is not as it was claimed: the clock may have gone back too', () => {
    const { store, clock } = testStore();
    const { job, run } = claimed(store);
    store.patchJob(job, { task: 'Other.' });
    clock.now = START;
    store.patchJob(job, { task: 'The papers of this week.' });
    store.finishRun(run, TOLD, { job: { fails: 9 } });
    expect(store.job(job)!.fails).toBe(0);
  });

  it('waits again as often as the user comes first', () => {
    const { store } = testStore();
    const { run } = claimed(store);
    for (let i = 0; i < 5; i++) {
      store.startRun(run, { at: START, sessionId: `s${i}`, model: 'm' });
      expect(store.requeueRun(run, false)).toMatchObject({ state: 'waiting', startedAt: null, sessionId: null });
    }
    // The files of the tries that were cut have to go too.
    expect(store.trim(START, { saidDays: 365 }).sessions.sort()).toEqual(['s0', 's1', 's2', 's3', 's4']);
  });

  it('that the app ended under waits once more, and then has failed', () => {
    const test = testStore();
    const { run } = claimed(test.store);
    const start = (): void => test.store.startRun(run, { at: START, sessionId: null, model: null });
    start();
    expect(test.reopen().requeueRun(run, true)).toMatchObject({ state: 'waiting' });
    // Waiting while the app ended is no cut.
    expect(test.reopen().requeueRun(run, true)).toMatchObject({ state: 'waiting' });
    start();
    expect(test.store.requeueRun(run, false)).toMatchObject({ state: 'waiting' });
    start();
    expect(test.reopen().requeueRun(run, true)).toBeNull();
    expect(test.store.run(run)).toMatchObject({ state: 'failed', result: 'failed', sessionId: null });
    expect(test.store.run(run)!.why).not.toBe('');
    expect(test.store.requeueRun(run, true)).toBeNull();
    expect(test.store.openRuns()).toEqual([]);
  });

  it('counts against a limit from its start, unless the user started it', () => {
    const { store } = testStore();
    const { id } = store.addJob(monitor());
    const run = (slot: string, at: number, more = {}): void => {
      const { id: made } = store.claimRun(newRun(id, slot, { kind: 'monitor', ...more }))!;
      store.startRun(made, { at, sessionId: null, model: null });
    };
    run('a', START - DAY);
    run('b', START);
    run('c', START + 1);
    run('d', START + 1, { cause: 'person' });
    store.claimRun(newRun(id, 'e', { kind: 'monitor' }));
    const count = (more = {}): number => store.countRuns({ since: START, ...more });
    expect([count(), count({ jobId: id }), count({ jobId: 'j_9' })]).toEqual([2, 2, 0]);
    expect([count({ kinds: ['monitor'] }), count({ kinds: ['routine', 'task'] })]).toEqual([2, 0]);
  });
});

describe('ticks', () => {
  it('are the last 14 runs, oldest first', () => {
    const { store } = testStore();
    const { id } = store.addJob(newJob());
    for (let i = 0; i < 16; i++) {
      const run = store.claimRun(newRun(id, `s${i}`, { at: START + i }))!;
      if (i < 15) store.finishRun(run.id, { ...TOLD, result: i % 2 === 0 ? 'told' : 'quiet' });
    }
    const ticks = store.ticks(id);
    expect(ticks).toHaveLength(14);
    expect(ticks[0]).toEqual({ id: 'r_3', at: START + 2, result: 'told' });
    expect(ticks[13]).toEqual({ id: 'r_16', at: START + 15, result: null });
  });

  it('of a monitor are days in the zone of the user, with what weighs most', () => {
    const { store } = testStore();
    const { id } = store.addJob(monitor());
    const look = (at: number, day: string): void => store.noteLook(id, { at, day, seen: '', nextAt: at });
    const run = (slot: string, at: number, result: RunEnd['result'] | null): void => {
      const made = store.claimRun(newRun(id, slot, { kind: 'monitor', at }))!;
      if (result !== null) store.finishRun(made.id, { ...TOLD, at, result });
    };
    look(START - DAY, '2026-12-21');
    look(START, '2026-12-22');
    // 23:30 on the 21st in UTC is the 22nd in Berlin.
    const night = Date.UTC(2026, 11, 21, 23, 30);
    run('a', night, 'told');
    run('b', START, 'failed');
    run('c', START + DAY, null);
    expect(store.ticks(id)).toEqual([
      { id: `${id}:2026-12-21`, at: START - DAY, result: 'quiet' },
      { id: `${id}:2026-12-22`, at: START, result: 'told' },
      { id: `${id}:2026-12-23`, at: START + DAY, result: null },
    ]);
    expect(store.ticks('j_99')).toEqual([]);
  });
});

describe('a session of the thread that is deleted', () => {
  it('is no longer named by the job that was made in it', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    const { id } = store.addJob(newJob({ sessionId: 's1' }));
    store.dropSession('s1');
    expect(store.job(id)!.sessionId).toBeNull();
  });
});
