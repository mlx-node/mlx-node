/** Switches that come at once or in the middle of a stop, a store this app may not touch, and the computer's zone. */

import { readdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { Runner } from '../src/personal/runner.js';
import { computerZone } from '../src/personal/service/computer-zone.js';
import { openPersonalStore } from '../src/personal/store/open.js';
import { settle } from './helpers/personal-fakes.js';
import { FIRST_RUN, testService, type TestService } from './helpers/personal-service.js';
import { HOUR, jobInput, MINUTE, START, tempDir } from './helpers/personal-store.js';

const settingsOf = (test: TestService): { on: boolean; isSetUp: boolean } =>
  JSON.parse(readFileSync(join(test.dir, 'settings.json'), 'utf8')) as { on: boolean; isSetUp: boolean };

/** The agent takes its time to end. The answer lets it end. */
function slowStop(test: TestService): () => void {
  let go = (): void => undefined;
  const wait = new Promise<void>((resolve) => (go = resolve));
  const stop = test.thread.stop.bind(test.thread);
  test.thread.stop = async () => {
    await wait;
    await stop();
  };
  return go;
}

describe('switches in the middle of a stop', () => {
  it('stays off when Off comes while the memory is being deleted', async () => {
    const test = await testService();
    test.service.addNote({ kind: 'fact', text: 'Has two cats.' });
    await test.talk('Hello');
    const go = slowStop(test);
    const reset = test.service.reset('memory');
    await settle();
    const off = test.service.power(false);
    go();
    await Promise.all([reset, off]);
    expect(test.service.state()).toMatchObject({ on: false, isSetUp: true });
    expect(test.service.agent.serves()).toBe(false);
    expect(test.service.notes({}).total).toBe(0);
    expect(settingsOf(test).on).toBe(false);
  });

  it('makes a message wait for the end of the stop instead of losing it', async () => {
    const test = await testService();
    await test.talk('Hello');
    const go = slowStop(test);
    void test.service.power(false);
    void test.service.power(true);
    const sent = test.say('Are you there?');
    await settle();
    expect(test.thread.last.sent).toHaveLength(1);
    go();
    await sent;
    expect(test.thread.last.sent.at(-1)!.prompt.text).toBe('Are you there?');
  });

  it('leaves a new user when two devices delete everything at once', async () => {
    const test = await testService();
    await test.talk('Hello');
    await Promise.all([test.service.reset('all'), test.service.reset('all')]);
    expect(test.service.state()).toMatchObject({ on: false, isSetUp: false, conversationId: null });
    expect(settingsOf(test)).toMatchObject({ on: false, isSetUp: false });
    test.service.start(FIRST_RUN);
    expect(test.service.messages({}).messages).toHaveLength(1);
    await test.say('Hello');
    expect(test.thread.sessions.size).toBe(1);
  });

  it('deletes the rest when one step of it fails, says so, and can be asked again', async () => {
    const test = await testService();
    test.service.addNote({ kind: 'fact', text: 'Has two cats.' });
    await test.talk('Hello');
    const wipe = test.thread.wipe.bind(test.thread);
    test.thread.wipe = () => Promise.reject(new Error('/home/mara/cats: busy'));
    await expect(test.service.reset('all')).rejects.toMatchObject({
      message: 'Some files of Personal could not be deleted. Try again.',
    });
    // The page and the settings show the button only to who has set Personal up.
    expect(test.service.state()).toMatchObject({ on: false, isSetUp: true });
    expect(test.service.notes({}).total).toBe(0);
    test.thread.wipe = wipe;
    await test.service.reset('all');
    expect(test.thread.sessions.size).toBe(0);
    expect(test.service.state()).toMatchObject({ on: false, isSetUp: false });
  });

  it('goes on with the stop when the agent does not end well', async () => {
    const test = await testService();
    const job = await test.service.addJob(jobInput({ reads: 'nothing' }));
    test.service.runJob(job.id);
    await settle();
    test.thread.stop = () => Promise.reject(new Error('no answer'));
    await test.service.power(false);
    expect(test.service.agent.secretNeedles()).toEqual([]);
    expect(test.faults).toEqual(['agent']);
    await test.service.power(true);
    expect(test.service.job(job.id).job.live).toBeNull();
  });

  it('closes in the middle of an Off, and lets go of the store', async () => {
    const test = await testService();
    await test.talk('Hello');
    const go = slowStop(test);
    const off = test.service.power(false);
    const closed = test.service.close();
    go();
    await Promise.all([off, closed]);
    const again = openPersonalStore({ dir: test.dir });
    expect(again).toHaveProperty('store');
    if ('store' in again) again.store.close();
    expect(settingsOf(test).on).toBe(false);
  });

  it('is on after the app quit while it was on', async () => {
    const test = await testService();
    await test.service.close();
    expect(settingsOf(test).on).toBe(true);
    expect(test.main.state).toMatchObject({ on: true });
  });
});

describe('the start of the app', () => {
  /** On, with the settings of the app not read yet. */
  async function early(): Promise<{ test: TestService; ready: () => void }> {
    let ready = (): void => undefined;
    const read = new Promise<void>((resolve) => (ready = resolve));
    return { test: await testService({ deps: { ready: () => read } }), ready };
  }

  it('starts no run before the app knows its web settings, and drops no job that came meanwhile', async () => {
    const { test, ready } = await early();
    const job = await test.service.addJob(jobInput({ kind: 'task', plan: { type: 'once', at: START } }));
    await test.after(MINUTE);
    expect(test.runs.runs).toHaveLength(0);
    ready();
    await settle();
    expect(test.runs.runs).toHaveLength(1);
    expect(test.service.job(job.id).job.live).not.toBeNull();
  });

  it('quits at once while it waits for them', async () => {
    const { test } = await early();
    await test.service.close();
    expect(settingsOf(test).on).toBe(true);
    expect(test.runs.runs).toHaveLength(0);
  });
});

it('has its clock also when the runs do not begin well, as on a full disk', async () => {
  const test = await testService();
  const { runner } = (test.service as unknown as { core: { room: { runner: Runner } } }).core.room;
  await test.service.power(false);
  const open = runner.open.bind(runner);
  vi.spyOn(runner, 'open').mockImplementationOnce(() => {
    open();
    throw new Error('disk full');
  });
  await test.service.power(true);
  expect(test.faults).toEqual(['start']);
  await test.service.addJob(
    jobInput({
      kind: 'reminder',
      title: 'Tea',
      task: '',
      reads: 'nothing',
      plan: { type: 'once', at: START + MINUTE },
    }),
  );
  await test.after(MINUTE);
  expect(test.service.messages({ limit: 1 }).messages).toMatchObject([{ title: 'Tea' }]);
});

describe('the user works in another part of the app', () => {
  /** A run at work, on an engine with this many places for the run's model. */
  async function atWork(lanes: number): Promise<TestService> {
    const test = await testService();
    test.world.engine.answers[0]!.maxConcurrent = lanes;
    await test.service.addJob(jobInput({ kind: 'task', plan: { type: 'once', at: START } }));
    await settle();
    expect(test.service.state().now.running).not.toBeNull();
    return test;
  }
  const isAtWork = async (test: TestService): Promise<boolean> => {
    await settle();
    return !test.runs.last.input.signal.aborted;
  };

  it('keeps a run while their answer has a place beside it', async () => {
    const test = await atWork(4);
    test.service.busyChanged(['model-1']);
    expect(await isAtWork(test)).toBe(true);
    // Another model is not in memory yet: to load it, the engine may need the room of this one.
    test.service.busyChanged(['model-1', 'model-2']);
    expect(await isAtWork(test)).toBe(false);
  });

  it('ends a run for an answer when there is one place, and for a picture always', async () => {
    const one = await atWork(1);
    one.service.busyChanged(['model-1']);
    expect(await isAtWork(one)).toBe(false);
    const picture = await atWork(4);
    picture.service.engineWanted();
    expect(await isAtWork(picture)).toBe(false);
    expect(picture.service.jobs()[0]!.waiting).not.toBeNull();
  });
});

describe('a store of a newer app', () => {
  it('is left as it is, also by a reset', async () => {
    const dir = tempDir();
    const file = Buffer.alloc(4_096);
    file.write('SQLite format 3\0', 'latin1');
    file.writeUInt32BE(999, 60);
    writeFileSync(join(dir, 'personal.sqlite'), file);
    const test = await testService({ dir, start: null });
    expect(test.service.state()).toMatchObject({ on: false, problem: 'newer' });
    for (const what of ['memory', 'all', 'aside'] as const) {
      await expect(test.service.reset(what)).rejects.toMatchObject({ reason: 'personal-store' });
    }
    expect(() => test.service.start(FIRST_RUN)).toThrow(/newer version/);
    await test.after(HOUR);
    expect(readdirSync(dir)).toEqual(['personal.sqlite']);
    expect(readFileSync(join(dir, 'personal.sqlite')).equals(file)).toBe(true);
  });
});

describe('passed reminders', () => {
  it('come in one message when Personal goes on again, and a daily one goes on', async () => {
    const test = await testService();
    const add = (title: string, minutes: number): ReturnType<TestService['service']['addJob']> =>
      test.service.addJob(
        jobInput({
          kind: 'reminder',
          title,
          task: '',
          reads: 'nothing',
          plan: { type: 'once', at: START + minutes * MINUTE },
        }),
      );
    await add('Tea', 10);
    await add('Bins', 20);
    await add('Dentist', 600);
    await test.service.power(false);
    await test.after(HOUR);
    await test.service.power(true);
    await settle();
    const [passed, ...rest] = test.service.messages({}).messages;
    expect(passed).toMatchObject({ title: 'While Personal was off' });
    expect(passed!.text).toContain('Tea');
    expect(passed!.text).toContain('Bins');
    expect(passed!.text).not.toContain('Dentist');
    expect(rest.map((message) => message.kind)).toEqual(['hello']);
    expect(test.service.state().now.next).toMatchObject({ title: 'Dentist' });
  });

  it('names the next thing also when it is a month away, where Today is empty', async () => {
    const test = await testService();
    await test.service.addJob(
      jobInput({
        kind: 'reminder',
        title: 'Passport',
        task: '',
        reads: 'nothing',
        plan: { type: 'once', at: START + 30 * 24 * HOUR },
      }),
    );
    expect(test.service.today().comingUp).toEqual([]);
    expect(test.service.state().now.next).toMatchObject({ title: 'Passport' });
    await test.say('Anything planned?');
    expect(test.thread.note).toContain('Next: "Passport" Thursday 2027-01-21 08:14.');
  });
});

describe('the zone of the computer', () => {
  afterEach(() => void vi.unstubAllEnvs());

  it('is the one the system names now, and the one of the process without that', () => {
    vi.stubEnv('TZ', '');
    const own = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const link = join(tempDir(), 'localtime');
    expect(computerZone(link)).toBe(own);
    symlinkSync('/var/db/timezone/zoneinfo/America/Argentina/Buenos_Aires', link);
    expect(computerZone(link)).toBe('America/Argentina/Buenos_Aires');
    const odd = join(tempDir(), 'localtime');
    symlinkSync('/usr/share/zoneinfo/Mars/Base', odd);
    expect(computerZone(odd)).toBe(own);
    vi.stubEnv('TZ', 'Asia/Tokyo');
    expect(computerZone(link)).not.toBe('America/Argentina/Buenos_Aires');
  });
});
