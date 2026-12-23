/** What goes wrong around a run: the store takes no write, the agent never answers, the computer sleeps. */

import { afterEach, describe, expect, test, vi } from 'vite-plus/test';

import { awakeTimer } from '../src/personal/awake-timer.js';
import type { HostRunEnd, NewJob } from '../src/personal/ports.js';
import { type Parts, personalParts, put, settle, told } from './helpers/personal-fakes.js';
import { HOUR, MINUTE, monitor, newJob, START } from './helpers/personal-store.js';

const task = (more: Partial<NewJob> = {}): NewJob =>
  newJob({ kind: 'task', title: 'Compare', reads: 'nothing', plan: { type: 'once', at: START }, ...more });
const routine = (more: Partial<NewJob> = {}): NewJob =>
  newJob({ reads: 'nothing', plan: { type: 'every', minutes: 60 }, nextAt: START, ...more });
const texts = (parts: Parts): string[] => parts.store.messages({ limit: 99 }).map((message) => message.text);

/** Each write of this kind fails until the answer is called. */
function noRoom(parts: Parts, name: 'finishRun' | 'notified' | 'requeueRun' | 'startRun'): () => void {
  const spy = vi.spyOn(parts.store, name).mockImplementation(() => {
    throw new Error('disk full');
  });
  return () => spy.mockRestore();
}

describe('the disk is full', () => {
  test('at the end of a task: its answer comes when there is room again', async () => {
    const parts = await personalParts({}, (store) => store.addJob(task()));
    const free = noRoom(parts, 'finishRun');
    await parts.host.last.end({ value: told('Take the first one.') });
    await parts.after(20_000);
    expect(texts(parts)).toEqual([]);
    expect(parts.faults).toContain('run-end');
    expect(parts.host.runs).toHaveLength(1);
    free();
    await parts.after(20_000);
    expect(texts(parts)).toEqual(['Take the first one.']);
    expect(parts.store.openRuns()).toEqual([]);
    expect(parts.store.job('j_1')?.state).toBe('ended');
    await parts.after(20_000);
    expect(texts(parts)).toHaveLength(1);
  });

  test('at the end of a routine: Stop still ends it, and it runs again at its next time', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine()));
    const free = noRoom(parts, 'finishRun');
    const { runId } = parts.host.last.input;
    await parts.host.last.end({ value: told('News.') });
    free();
    expect(parts.runner.stopRun(runId)).toMatchObject({ state: 'cancelled', why: 'You stopped it.' });
    await parts.after(20_000);
    expect(texts(parts)).toEqual([]);
    await parts.after(HOUR);
    expect(parts.host.runs).toHaveLength(2);
  });

  test('at a quit in that moment: the answer is written before the store closes', async () => {
    const parts = await personalParts({}, (store) => store.addJob(task()));
    const free = noRoom(parts, 'finishRun');
    await parts.host.last.end({ value: told('Take the first one.') });
    free();
    await parts.restart();
    expect(texts(parts)).toEqual(['Take the first one.']);
    expect(parts.host.runs).toHaveLength(0);
  });

  test('at a reminder: it needs no model, and comes in its own words when there is room', async () => {
    const parts = await personalParts();
    parts.store.addJob(newJob({ kind: 'reminder', title: 'Pills', plan: { type: 'once', at: START } }));
    const free = noRoom(parts, 'startRun');
    await parts.after(20_000);
    await parts.after(20_000);
    expect(parts.faults).toContain('reminder');
    expect(parts.host.runs).toHaveLength(0);
    free();
    await parts.after(20_000);
    expect(texts(parts)).toEqual([expect.stringMatching(/^Reminder for .*08:14\.$/)]);
    expect(parts.host.runs).toHaveLength(0);
  });

  test('at the end of a reminder, over two restarts: it still comes in its own words', async () => {
    const parts = await personalParts();
    parts.store.addJob(newJob({ kind: 'reminder', title: 'Pills', plan: { type: 'once', at: START } }));
    const free = noRoom(parts, 'finishRun');
    await parts.after(20_000);
    for (const _ of [1, 2]) {
      await parts.ticker.stop();
      await parts.runner.close();
      parts.runner.open();
      parts.ticker.start();
      await settle();
    }
    free();
    await parts.after(20_000);
    expect(texts(parts)).toEqual([expect.stringMatching(/^Reminder for .*08:14\.$/)]);
  });

  test('at the mark that a reminder is told: the end of a look throws nothing, and it is told with the next tick', async () => {
    const parts = await personalParts({}, (store) => put(store, monitor(), { seen: 'old' }));
    parts.store.addJob(newJob({ kind: 'reminder', title: 'Pills', plan: { type: 'once', at: START + HOUR } }));
    const job = parts.store.job('j_2')!;
    parts.store.claimRun({
      jobId: job.id,
      kind: 'reminder',
      title: job.title,
      cause: 'time',
      slot: `at:${START}`,
      at: START,
      input: null,
      sources: [],
    });
    const free = noRoom(parts, 'notified');
    const thrown = vi.fn();
    process.on('unhandledRejection', thrown);
    await parts.checker.looks[0]!.answer({ type: 'same', seen: 'old' });
    await settle();
    process.off('unhandledRejection', thrown);
    expect(thrown).not.toHaveBeenCalled();
    expect(parts.faults).toContain('reminder');
    free();
    await parts.after(20_000);
    expect(parts.notices.told).toMatchObject([{ title: 'Pills' }]);
  });

  test.each(['brief', 'routine'] as const)('at the end of a %s that is too late: it is not made', async (kind) => {
    const parts = await personalParts({}, (store) => store.addJob(routine({ nextAt: START + HOUR })));
    const jobId = kind === 'routine' ? 'j_1' : null;
    const slot = `missed:${START - 14 * HOUR}`;
    parts.store.claimRun({ jobId, kind, title: 'Old', cause: 'late', slot, at: START, input: null, sources: [] });
    await parts.after(20_000);
    expect(parts.host.runs).toHaveLength(0);
    expect(texts(parts)).toEqual([]);
    expect(parts.store.openRuns()).toEqual([]);
    expect(parts.store.activity({ limit: 9 })).toMatchObject([{ run: { title: 'Old', result: 'missed' } }]);
  });

  test('from the start of a routine to its end: the agent is asked once, not again and again', async () => {
    let asks = 0;
    const parts = await personalParts({}, undefined, {
      // An end, so that a run without one fails this test and does not hang it.
      mayRun: () => Promise.resolve(++asks > 9 ? { free: false, why: 'busy' } : { free: true, modelId: 'model-1' }),
    });
    const frees = [noRoom(parts, 'startRun'), noRoom(parts, 'finishRun')];
    parts.store.addJob(routine());
    await parts.after(20_000);
    expect(parts.host.runs).toHaveLength(1);
    for (const free of frees) free();
    await parts.after(20_000);
    expect(parts.store.openRuns()).toEqual([]);
  });

  test('at the start: the clock goes on, and the run that the quit cut starts when there is room', async () => {
    const parts = await personalParts({}, (store) => store.addJob(task()));
    await parts.ticker.stop();
    await parts.runner.close();
    const free = noRoom(parts, 'requeueRun');
    parts.runner.open();
    parts.ticker.start();
    await settle();
    expect(parts.faults).toContain('mend');
    parts.store.addJob(newJob({ kind: 'reminder', title: 'Call Lena', plan: { type: 'once', at: START } }));
    await parts.after(20_000);
    expect(texts(parts)).toHaveLength(1);
    expect(parts.host.runs).toHaveLength(1);
    free();
    await parts.after(20_000);
    expect(parts.host.runs).toHaveLength(2);
    // That end of the app counts once, however often the write was tried.
    await parts.host.last.end({ value: told('Take the first one.') });
    expect(texts(parts)).toContain('Take the first one.');
  });

  /** A run that the store lists as at work, and nobody works on it. */
  function leftBehind(parts: Parts, jobId: string): string {
    const run = parts.store.claimRun({
      jobId,
      kind: 'routine',
      title: 'Papers',
      cause: 'time',
      slot: `at:${START}`,
      at: START,
      input: null,
      sources: [],
    })!;
    parts.store.startRun(run.id, { at: START, sessionId: null, model: null });
    return run.id;
  }

  test('a run that is at work only in the store goes again with the next tick', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine({ nextAt: START + HOUR })));
    const runId = leftBehind(parts, 'j_1');
    await parts.after(20_000);
    expect(parts.host.last.input.runId).toBe(runId);
  });

  test('one that cannot be written holds no other one up', async () => {
    const parts = await personalParts({}, (store) => {
      store.addJob(routine({ nextAt: START + HOUR }));
      store.addJob(routine({ nextAt: START + HOUR }));
    });
    const stuck = [leftBehind(parts, 'j_1'), leftBehind(parts, 'j_2')];
    const first = parts.store.openRuns()[0]!.id;
    const requeue = parts.store.requeueRun.bind(parts.store);
    vi.spyOn(parts.store, 'requeueRun').mockImplementation((id, isCut) => {
      if (id === first) throw new Error('disk full');
      return requeue(id, isCut);
    });
    await parts.after(20_000);
    expect(parts.host.last.input.runId).toBe(stuck.find((id) => id !== first));
  });
});

describe('time that the computer slept', () => {
  afterEach(() => void vi.useRealTimers());

  test('does not count: a sleep costs one step at most', () => {
    vi.useFakeTimers({ now: START });
    const over = vi.fn();
    awakeTimer(MINUTE, over);
    vi.advanceTimersByTime(20_000);
    // At the wake the one timer at work is over, whatever was left of it. The rest of the minute is still to come.
    vi.advanceTimersToNextTimer();
    vi.advanceTimersByTime(34_999);
    expect(over).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(over).toHaveBeenCalledTimes(1);
  });

  test('a timer that was stopped is over', () => {
    vi.useFakeTimers({ now: START });
    const over = vi.fn();
    const stop = awakeTimer(MINUTE, over);
    vi.advanceTimersByTime(30_000);
    stop();
    vi.advanceTimersByTime(HOUR);
    expect(over).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('an agent that never answers', () => {
  afterEach(() => void vi.useRealTimers());

  const silent = async (job: NewJob): Promise<{ parts: Parts; signals: AbortSignal[] }> => {
    const parts = await personalParts();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const signals: AbortSignal[] = [];
    vi.spyOn(parts.host, 'run').mockImplementation((input) => {
      signals.push(input.signal);
      input.onSession('run-1');
      return new Promise<HostRunEnd>(() => undefined);
    });
    parts.store.addJob(job);
    await parts.after(20_000);
    return { parts, signals };
  };

  test('some time after its own limit the run has failed, and the next one starts', async () => {
    const { parts, signals } = await silent(task());
    parts.store.addJob(routine());
    await parts.after(20_000);
    vi.advanceTimersByTime(29 * MINUTE);
    await settle();
    expect(parts.runner.running()).toMatchObject({ kind: 'task' });
    expect(signals[0]!.aborted).toBe(false);
    vi.advanceTimersByTime(MINUTE);
    await settle();
    expect(texts(parts)).toEqual(['This did not work. The agent did not answer any more.']);
    expect(signals[0]!.aborted).toBe(true);
    expect(parts.runner.running()).toMatchObject({ kind: 'routine' });
  });

  test('a stop, a quit and Off do not wait for it for ever', async () => {
    const { parts } = await silent(routine());
    const { runId } = parts.runner.running()!;
    parts.runner.stopRun(runId);
    await settle();
    expect(parts.runner.running()).not.toBeNull();
    vi.advanceTimersByTime(MINUTE);
    await settle();
    expect(parts.runner.running()).toBeNull();
    expect(parts.store.run(runId)).toMatchObject({ state: 'cancelled', why: 'You stopped it.' });

    parts.runner.runNow('j_1');
    await settle();
    let isOff = false;
    void parts.runner.off().then(() => (isOff = true));
    await settle();
    expect(isOff).toBe(false);
    vi.advanceTimersByTime(MINUTE);
    await settle();
    expect(isOff).toBe(true);
    expect(parts.store.openRuns()).toEqual([]);
  });

  test('a run that ended leaves no timer behind', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const parts = await personalParts({}, (store) => put(store, monitor(), { seen: 'old' }));
    parts.store.addJob(task());
    await parts.after(20_000);
    expect(vi.getTimerCount()).toBe(1);
    await parts.host.last.end({ value: told('Done.') });
    expect(vi.getTimerCount()).toBe(0);
  });
});
