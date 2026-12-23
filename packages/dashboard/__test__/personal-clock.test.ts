import { describe, expect, test, vi } from 'vite-plus/test';

import type { NewJob } from '../src/personal/ports.js';
import type { Plan } from '../src/personal/types.js';
import { momentAt, momentLabel } from '../src/personal/zone-time.js';
import { FREE, news, personalParts, put, settle, told, type Parts } from './helpers/personal-fakes.js';
import { DAY, HOUR, MINUTE, monitor, newJob, newMessage, START } from './helpers/personal-store.js';

const zone = 'Europe/Berlin';
const at = (text: string): number => momentAt(text.slice(0, 10), text.slice(11), zone);
const daily = (time: string): Plan => ({
  type: 'week',
  days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'],
  time,
  every: 1,
  from: '2026-12-01',
});
const reminder = (title: string, nextAt: number, more: Partial<NewJob> = {}): NewJob =>
  newJob({ kind: 'reminder', title, nextAt, plan: { type: 'once', at: nextAt }, reads: 'nothing', ...more });
const routine = (time: string, more: Partial<NewJob> = {}): NewJob =>
  newJob({ plan: daily(time), nextAt: at(`2026-12-22T${time}`), reads: 'nothing', ...more });
const texts = (parts: Parts): string[] => parts.store.messages({ limit: 99 }).map((message) => message.text);
/** A reminder that is on time says nothing beside its title. */
const ON_TIME = '';
const next = (parts: Parts, id = 'j_1'): string | null => {
  const job = parts.store.job(id);
  return job?.nextAt == null ? null : momentLabel(job.nextAt, zone);
};
const quietEnd = { value: { result: 'silent', reason: 'Nothing' } };

describe('reminders', () => {
  test('comes at its time, once, and is over', async () => {
    const parts = await personalParts({}, (store) => store.addJob(reminder('Call Lena', START + HOUR)));
    await parts.after(HOUR - 1);
    expect(texts(parts)).toEqual([]);
    await parts.after(1);
    await parts.after(20_000);
    expect(texts(parts)).toEqual([ON_TIME]);
    expect(parts.store.job('j_1')?.state).toBe('ended');
    expect(parts.notices.told).toMatchObject([{ kind: 'reminder', title: 'Call Lena', needsPerson: true }]);
    // No model was asked.
    expect(parts.gate.asked).toEqual([]);
  });

  test('two minutes after its time it is still on time, and a moment later it says for when it was', async () => {
    for (const [late, text] of [
      [2 * MINUTE, ON_TIME],
      [2 * MINUTE + 1, 'It was for Tue, Dec 22 at 09:14. It comes late.'],
    ] as const) {
      const parts = await personalParts({}, (store) => store.addJob(reminder('Call Lena', START + HOUR)));
      await parts.after(HOUR + late);
      expect(texts(parts)).toEqual([text]);
    }
  });

  test('after a sleep it says for when it was, and a daily one comes once, not for each day', async () => {
    const parts = await personalParts({}, (store) => {
      store.addJob(reminder('Call Lena', START + HOUR));
      store.addJob(reminder('Pills', at('2026-12-22T09:00'), { plan: daily('09:00') }));
    });
    await parts.at(at('2026-12-25T11:00'));
    expect(texts(parts).sort()).toEqual([
      'It was for Fri, Dec 25 at 09:00. It comes late.',
      'It was for Tue, Dec 22 at 09:14. It comes late.',
    ]);
    expect(next(parts, 'j_2')).toBe('Saturday 2026-12-26 09:00');
  });

  test('drops a change that still waits when it comes for the last time', async () => {
    const parts = await personalParts({}, (store) => {
      for (const [title, plan] of [
        ['Call Lena', { type: 'once', at: START + HOUR }],
        ['Pills', daily('09:14')],
      ] as const) {
        const job = store.addJob(reminder(title, START + HOUR, { plan }));
        store.patchJob(job.id, { proposal: { at: START, input: { ...job, title: 'Later' } } });
      }
    });
    await parts.after(HOUR);
    expect(parts.store.job('j_1')).toMatchObject({ state: 'ended', proposal: null });
    expect(parts.store.job('j_2')).toMatchObject({ state: 'on', proposal: { input: { title: 'Later' } } });
  });

  test('told late and put off to another day, it still names the right day', async () => {
    const parts = await personalParts({}, (store) => store.addJob(reminder('Bins', at('2026-12-22T23:55'))));
    await parts.at(at('2026-12-23T00:05'));
    parts.store.answerMessage('m_1', 'later', parts.clock.now, { until: at('2026-12-24T08:00') });
    await parts.at(at('2026-12-24T08:00'));
    const text = 'It was for Tue, Dec 22 at 23:55. It comes late.';
    expect(parts.notices.told.map((message) => message.text)).toEqual([text, text]);
  });

  test('more than two late ones are one notification, each with its own card', async () => {
    const parts = await personalParts({}, (store) => {
      for (let i = 1; i <= 3; i++) store.addJob(reminder(`R${i}`, START + i * MINUTE));
    });
    await parts.after(HOUR);
    expect(parts.store.messages({ limit: 9 })).toHaveLength(3);
    expect(parts.notices.told).toEqual([]);
    expect(parts.notices.many).toEqual([expect.arrayContaining(['m_1', 'm_2', 'm_3'])]);
  });

  test('comes in the quiet hours, past the limit of the day and while Personal is paused', async () => {
    const parts = await personalParts({ quiet: { on: true, from: '00:00', to: '23:59' }, perDay: 1 }, (store) => {
      store.addJob(reminder('One', START + MINUTE));
      store.addJob(reminder('Two', START + 2 * MINUTE));
    });
    parts.isPaused = true;
    await parts.after(MINUTE);
    await parts.after(MINUTE);
    expect(parts.notices.told.map((message) => message.title)).toEqual(['One', 'Two']);
  });

  test('a reminder claimed just before a crash is told after it, once', async () => {
    const parts = await personalParts();
    parts.store.addJob(reminder('Call Lena', START));
    parts.store.claimRun(
      {
        jobId: 'j_1',
        kind: 'reminder',
        title: 'Call Lena',
        cause: 'time',
        slot: `at:${START}`,
        at: START,
        input: null,
        sources: [],
      },
      { nextAt: null },
    );
    await parts.restart(true);
    expect(texts(parts)).toEqual([ON_TIME]);
    await parts.restart(true);
    expect(texts(parts)).toHaveLength(1);
  });
});

describe('a disk that is full', () => {
  type Write = 'claimRun' | 'finishRun' | 'returnMessages' | 'notified';
  /** While `isFull` the store reads, and `write` throws. */
  const onFullDisk = async (job: NewJob, write: Write = 'claimRun') => {
    const parts = await personalParts({}, (store) => store.addJob(job));
    const disk = { isFull: false };
    const real = parts.store[write] as (...args: unknown[]) => never;
    vi.spyOn(parts.store, write).mockImplementation((...args: unknown[]) => {
      if (disk.isFull) throw new Error('database or disk is full');
      return real(...args);
    });
    return { parts, disk };
  };
  const ticks = async (parts: Parts, count: number): Promise<void> => {
    for (let i = 0; i < count; i++) await parts.after(20_000);
  };
  const FULL = 'Personal cannot save now: the disk may be full.';

  test.each(['claimRun', 'finishRun'] as const)(
    'a due reminder is told all the same, once (%s fails)',
    async (write) => {
      const { parts, disk } = await onFullDisk(reminder('Pills', START + HOUR), write);
      disk.isFull = true;
      await parts.after(HOUR);
      await ticks(parts, 9);
      expect(parts.notices.told).toMatchObject([{ kind: 'reminder', title: 'Pills', text: FULL, needsPerson: true }]);
      expect(texts(parts)).toEqual([]);
      disk.isFull = false;
      await ticks(parts, 2);
      // Its card comes with the first write, and its notification takes the place of the first one.
      expect(texts(parts)).toHaveLength(1);
      expect(parts.notices.told).toHaveLength(2);
      expect(parts.notices.gone).toEqual([parts.notices.told[0]!.id]);
    },
  );

  test.each(['returnMessages', 'notified'] as const)(
    'one that the user put off is told too (%s fails)',
    async (write) => {
      const { parts, disk } = await onFullDisk(reminder('Pills', START), write);
      parts.store.answerMessage('m_1', 'later', START, { until: START + HOUR });
      parts.notices.told = [];
      disk.isFull = true;
      await parts.after(HOUR);
      await ticks(parts, 9);
      expect(parts.notices.told).toMatchObject([{ kind: 'reminder', title: 'Pills', text: FULL }]);
    },
  );

  test('it is told once from memory, also when the disk takes one write and not the next one', async () => {
    const { parts, disk } = await onFullDisk(reminder('Pills', START + HOUR));
    const free = new Map<Write, () => void>();
    for (const write of ['finishRun', 'notified'] as const) {
      const spy = vi.spyOn(parts.store, write).mockImplementation(() => {
        throw new Error('database or disk is full');
      });
      free.set(write, () => spy.mockRestore());
    }
    disk.isFull = true;
    await parts.after(HOUR);
    await ticks(parts, 5);
    disk.isFull = false;
    await ticks(parts, 5);
    free.get('finishRun')!();
    await ticks(parts, 5);
    expect(parts.notices.told.map((message) => message.text)).toEqual([FULL]);
    expect(parts.notices.gone).toEqual([]);
    free.get('notified')!();
    await ticks(parts, 5);
    expect(parts.notices.told).toHaveLength(2);
    expect(parts.notices.gone).toEqual([parts.notices.told[0]!.id]);
  });

  test('one write that fails is no full disk: the reminder comes with the next tick', async () => {
    const { parts, disk } = await onFullDisk(reminder('Pills', START + HOUR));
    disk.isFull = true;
    await parts.after(HOUR);
    disk.isFull = false;
    await ticks(parts, 9);
    expect(parts.notices.told).toMatchObject([{ title: 'Pills', text: ON_TIME }]);
  });

  test('one that comes each day is told each day', async () => {
    const job = reminder('Pills', at('2026-12-22T09:00'), { plan: daily('09:00') });
    const { parts, disk } = await onFullDisk(job);
    disk.isFull = true;
    for (const day of ['22', '23']) {
      await parts.at(at(`2026-12-${day}T09:00`));
      await ticks(parts, 9);
    }
    expect(parts.notices.told.map((message) => message.text)).toEqual([FULL, FULL]);
  });
});

describe('routines', () => {
  test('one missed time is made up for once, when it is less than 12 hours ago', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine('09:00')));
    await parts.at(at('2026-12-24T20:59'));
    expect(parts.host.runs).toHaveLength(1);
    expect(parts.host.last.input.prompt).toContain('Planned for Thursday 2026-12-24 09:00.');
    expect(next(parts)).toBe('Friday 2026-12-25 09:00');
    await parts.host.last.end(quietEnd);
    await parts.at(at('2026-12-25T21:01'));
    expect(parts.host.runs).toHaveLength(1);
    expect(parts.store.runsOf('j_1', 1)[0]).toMatchObject({
      result: 'missed',
      why: 'Its time was Fri, Dec 25 at 09:00, more than 12 hours ago.',
    });
    expect(next(parts)).toBe('Saturday 2026-12-26 09:00');
  });

  test('a run that waited half a day for the engine is not wanted any more', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine('09:00')));
    parts.gate.now = { free: false, why: 'engine-off' };
    await parts.at(at('2026-12-22T09:00'));
    expect(parts.store.openRuns()).toHaveLength(1);
    parts.gate.now = FREE;
    await parts.at(at('2026-12-22T21:30'));
    expect(parts.host.runs).toHaveLength(0);
    expect(parts.store.runsOf('j_1', 1)[0]?.result).toBe('missed');
  });

  test('one that repeats fast has one run that waits, not a queue of them', async () => {
    const parts = await personalParts({}, (store) => store.addJob(newJob({ plan: { type: 'every', minutes: 60 } })));
    for (let i = 0; i < 5; i++) await parts.after(HOUR);
    expect(parts.store.runsOf('j_1', 99)).toHaveLength(1);
    await parts.host.last.end(quietEnd);
    expect(parts.host.runs).toHaveLength(1);
    await parts.after(HOUR);
    expect(parts.host.runs).toHaveLength(2);
  });

  test('a time that ran does not run again when the user sets the plan to it once more', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine('09:00')));
    await parts.at(at('2026-12-22T09:00'));
    await parts.host.last.end(quietEnd);
    parts.store.patchJob('j_1', { nextAt: at('2026-12-22T09:00') });
    await parts.after(20_000);
    await parts.after(20_000);
    expect(parts.host.runs).toHaveLength(1);
    expect(next(parts)).toBe('Wednesday 2026-12-23 09:00');
  });

  test('09:00 stays 09:00 over the change of the clock and in another zone', async () => {
    const parts = await personalParts({}, (store) =>
      store.addJob(routine('09:00', { nextAt: at('2027-03-27T09:00') })),
    );
    await parts.at(at('2027-03-27T09:00'));
    await parts.host.last.end(quietEnd);
    expect(parts.store.job('j_1')!.nextAt! - parts.clock.now).toBe(23 * HOUR);
    parts.store.addJob(reminder('Call Lena', at('2027-03-30T12:00')));
    parts.settings.timeZone = 'Asia/Tokyo';
    await parts.after(MINUTE);
    expect(momentLabel(parts.store.job('j_1')!.nextAt!, 'Asia/Tokyo')).toBe('Sunday 2027-03-28 09:00');
    // A single time is a moment, wherever the user is.
    expect(parts.store.job('j_2')!.nextAt).toBe(at('2027-03-30T12:00'));
  });
});

describe('pause', () => {
  test('until a time: the job goes on by itself, without a catch-up', async () => {
    const parts = await personalParts({}, (store) => {
      put(store, routine('09:00'), { state: 'paused', pausedUntil: START + 2 * DAY });
      put(store, routine('10:00'), { state: 'paused', pausedUntil: null });
      put(store, reminder('Call Lena', START + HOUR), { state: 'paused', pausedUntil: START + 3 * HOUR });
    });
    await parts.after(2 * HOUR);
    expect(texts(parts)).toEqual([]);
    await parts.after(HOUR);
    // Its only time passed in the pause: better late than never.
    expect(texts(parts)).toEqual([expect.stringContaining('It was for Tue, Dec 22 at 09:14.')]);
    await parts.after(2 * DAY);
    expect(parts.host.runs).toHaveLength(0);
    expect(parts.store.job('j_1')).toMatchObject({ state: 'on', pausedUntil: null });
    expect(next(parts)).toBe('Friday 2026-12-25 09:00');
    expect(parts.store.job('j_2')?.state).toBe('paused');
  });

  test('of Personal: what repeats waits and is made up for once', async () => {
    const parts = await personalParts({}, (store) => {
      store.addJob(routine('09:00'));
      put(store, monitor({ nextAt: START + HOUR }), { seen: 'old' });
    });
    parts.isPaused = true;
    await parts.at(at('2026-12-22T12:00'));
    expect(parts.host.runs).toHaveLength(0);
    expect(parts.checker.looks).toHaveLength(0);
    parts.isPaused = false;
    await parts.after(MINUTE);
    expect(parts.host.runs).toHaveLength(1);
    expect(parts.checker.looks).toHaveLength(1);
  });
});

test('on again after off: no catch-up, and the times that passed are in one message', async () => {
  const parts = await personalParts({ brief: { on: true, time: '09:00', days: 'daily', wishes: '' } }, (store) => {
    store.addJob(reminder('Call Lena', START + HOUR));
    store.addJob(routine('09:00'));
    put(store, monitor({ nextAt: START + HOUR }), { seen: 'old' });
    store.addJob(reminder('Later', START + 9 * DAY));
  });
  await parts.ticker.stop();
  await parts.runner.off();
  parts.clock.now = at('2026-12-24T11:00');
  parts.ticker.tick();
  expect(texts(parts)).toEqual([]);
  parts.ticker.turnOn();
  parts.runner.open();
  parts.ticker.start();
  await settle();
  expect(texts(parts)).toEqual(['This did not happen while Personal was off:\n- Call Lena (Tue, Dec 22 at 09:14)']);
  expect(parts.notices.told).toEqual([]);
  expect(parts.host.runs).toHaveLength(0);
  expect(parts.checker.looks).toHaveLength(1);
  expect(next(parts, 'j_2')).toBe('Friday 2026-12-25 09:00');
  expect(parts.store.job('j_4')?.state).toBe('on');
  await parts.at(at('2026-12-25T09:00'));
  expect(parts.store.messages({ limit: 9 })[0]?.kind).toBe('brief');
});

test.each(['addMessage', 'patchJob', 'setMeta'] as const)(
  'on again after off, and %s fails: no reminder is lost',
  async (write) => {
    const parts = await personalParts({}, (store) => store.addJob(reminder('Pills', START + HOUR)));
    await parts.ticker.stop();
    await parts.runner.off();
    parts.clock.now += DAY;
    const spy = vi.spyOn(parts.store, write).mockImplementationOnce(() => {
      throw new Error('database or disk is full');
    });
    expect(() => parts.ticker.turnOn()).toThrow('full');
    spy.mockRestore();
    parts.runner.open();
    parts.ticker.start();
    await settle();
    expect(texts(parts).join('\n')).toMatch(/Pills \(Tue, Dec 22 at 09:14\)|It was for Tue, Dec 22 at 09:14\./);
  },
);

test('on again after off: the tasks that the switch stopped are in the message, once', async () => {
  const task = (title: string): NewJob =>
    newJob({ kind: 'task', title, reads: 'nothing', plan: { type: 'once', at: START }, nextAt: START });
  const parts = await personalParts({}, (store) => {
    store.addJob(task('Compare'));
    store.addJob(task('Look it up'));
  });
  const offAndOn = async (): Promise<void> => {
    await parts.ticker.stop();
    await parts.runner.off();
    parts.clock.now += HOUR;
    parts.ticker.turnOn();
    parts.runner.open();
    parts.ticker.start();
    await settle();
  };
  // One works, the other waits.
  await offAndOn();
  const text = 'This did not happen while Personal was off:\n- Compare (stopped)\n- Look it up (stopped)';
  expect(texts(parts)).toEqual([text]);
  await offAndOn();
  expect(texts(parts)).toEqual([text]);
});

describe('a clock that was wrong', () => {
  const wrong = async (restarts: boolean): Promise<Parts> => {
    const parts = await personalParts({ brief: { on: true, time: '10:00', days: 'daily', wishes: '' } }, (store) => {
      store.addJob(reminder('Pills', at('2026-12-22T17:00'), { plan: daily('17:00') }));
      put(store, monitor(), { seen: 'old' });
      store.addJob(reminder('Later', at('2027-01-05T12:00')));
    });
    await parts.checker.looks[0]!.answer({ type: 'same', seen: 'old' });
    parts.checker.answer = () => ({ type: 'same', seen: 'old' });
    await parts.after(MINUTE);
    const before = parts.clock.now;
    await parts.after(40 * DAY);
    expect(next(parts)).toBe('Sunday 2027-01-31 17:00');
    if (restarts) parts.clock.now = before + MINUTE;
    if (restarts) await parts.restart();
    parts.checker.answer = () => ({ type: 'same', seen: 'old' });
    await parts.at(before + 2 * MINUTE);
    return parts;
  };

  test.each([false, true])(
    'what repeats has its next time from the right one (after a restart: %s)',
    async (restarts) => {
      const parts = await wrong(restarts);
      expect(next(parts)).toBe('Tuesday 2026-12-22 17:00');
      expect(parts.store.job('j_2')!.nextAt! - parts.clock.now).toBeLessThanOrEqual(HOUR);
      expect(parts.store.job('j_2')!.checkedAt!).toBeLessThanOrEqual(parts.clock.now);
      // It was told, late as it seemed then.
      expect(parts.store.job('j_3')?.state).toBe('ended');
      const looks = parts.checker.looks.length;
      const told = texts(parts).length;
      await parts.at(at('2026-12-22T17:00'));
      expect(parts.checker.looks.length).toBeGreaterThan(looks);
      expect(texts(parts)).toHaveLength(told + 1);
    },
  );

  test('what seemed long past, and was not done, is done when its time comes', async () => {
    const parts = await personalParts({ brief: { on: true, time: '10:00', days: 'daily', wishes: '' } }, (store) => {
      const plan: Plan = { type: 'week', days: ['wed'], time: '17:00', every: 1, from: '2026-12-01' };
      store.addJob(routine('17:00', { plan, nextAt: at('2026-12-23T17:00') }));
    });
    await parts.after(MINUTE);
    const right = parts.clock.now + MINUTE;
    await parts.at(at('2027-01-08T08:00'));
    const ended = () => parts.store.activity({ limit: 9 }).map(({ run }) => `${run?.kind} ${run?.result}`);
    expect(ended()).toEqual(['brief missed', 'routine missed']);
    await parts.at(right);
    await parts.at(at('2026-12-22T10:00'));
    expect(ended()).toEqual(['brief missed', 'routine missed', 'brief quiet']);
    // It was the newest time that the wrong clock had passed.
    await parts.at(at('2027-01-06T17:00'));
    expect(parts.host.last.input.prompt).toContain('Planned for Wednesday 2027-01-06 17:00');
  });

  test('a few minutes back change nothing', async () => {
    const parts = await personalParts({}, (store) => put(store, monitor(), { seen: 'old' }));
    await parts.checker.looks[0]!.answer({ type: 'same', seen: 'old' });
    const { nextAt } = parts.store.job('j_1')!;
    await parts.after(-4 * MINUTE);
    expect(parts.store.job('j_1')!.nextAt).toBe(nextAt);
  });
});

describe('notifications', () => {
  test('what came in the quiet hours is one notification at their end; read ones are not in it', async () => {
    const quiet = { on: true, from: '22:00', to: '07:00' };
    const parts = await personalParts({ quiet }, (store) => {
      for (const time of ['01:00', '02:00', '03:00', '04:00']) {
        store.addJob(routine(time, { title: time, nextAt: at(`2026-12-23T${time}`), atNight: time === '04:00' }));
      }
    });
    for (const hour of [1, 2, 3, 4]) {
      await parts.at(at(`2026-12-23T0${hour}:00`));
      await parts.host.last.end({ value: told(`News ${hour}`) });
    }
    expect(texts(parts)).toHaveLength(4);
    expect(parts.notices.told.map((message) => message.title)).toEqual(['04:00']);
    parts.store.readMessages(['m_1'], parts.clock.now);
    await parts.at(at('2026-12-23T06:59'));
    expect(parts.notices.many).toEqual([]);
    await parts.restart();
    await parts.at(at('2026-12-23T07:00'));
    await parts.after(20_000);
    expect(parts.notices.many).toEqual([['m_2', 'm_3']]);
    expect(parts.notices.told).toHaveLength(1);
  });

  test('one notification for a whole night counts as one against the limit of the day', async () => {
    const quiet = { on: true, from: '22:00', to: '07:00' };
    const parts = await personalParts({ quiet, perDay: 2 }, (store) => {
      for (const time of ['01:00', '02:00', '03:00', '08:00', '09:00']) {
        store.addJob(routine(time, { title: time, nextAt: at(`2026-12-23T${time}`) }));
      }
    });
    for (const time of ['01:00', '02:00', '03:00', '07:00', '08:00', '09:00']) {
      await parts.at(at(`2026-12-23T${time}`));
      if (time !== '07:00') await parts.host.last.end({ value: told(`News at ${time}`) });
    }
    expect(parts.notices.many).toEqual([['m_1', 'm_2', 'm_3']]);
    // The second of the day is allowed, the third is not.
    expect(parts.notices.told.map((message) => message.title)).toEqual(['08:00']);
    expect(texts(parts)).toHaveLength(5);
  });

  test('a message for later comes back at its time and is told again, also in the quiet hours', async () => {
    const parts = await personalParts({ quiet: { on: true, from: '00:00', to: '23:59' }, perDay: 1 }, (store) => {
      store.addMessage(newMessage({ question: 'Which one?' }), START);
    });
    parts.notices.told = [];
    parts.store.answerMessage('m_1', 'later', START, { until: START + HOUR });
    await parts.after(HOUR - 1);
    expect(parts.notices.told).toEqual([]);
    await parts.after(1);
    await parts.after(20_000);
    expect(parts.notices.told).toMatchObject([{ id: 'm_1', needsPerson: true, text: 'Three new papers. Which one?' }]);
    expect(parts.store.message('m_1')).toMatchObject({ state: 'open', read: false });
  });

  test('a notice that cannot go out is lost once and does not come with each tick', async () => {
    const parts = await personalParts({}, (store) => store.addJob(reminder('Call Lena', START + HOUR)));
    const tell = vi.spyOn(parts.notices, 'tell').mockImplementation(() => {
      throw new Error('no panel');
    });
    await parts.after(HOUR);
    await parts.after(20_000);
    await parts.after(20_000);
    expect(tell).toHaveBeenCalledTimes(1);
    expect(texts(parts)).toHaveLength(1);
  });
});

describe('chores', () => {
  const chore = (isDue: () => boolean) => {
    const signals: AbortSignal[] = [];
    let end = (): void => undefined;
    return {
      signals,
      end: async () => {
        end();
        await settle();
      },
      due: isDue,
      run: (signal: AbortSignal) => {
        signals.push(signal);
        return new Promise<void>((resolve) => {
          end = resolve;
          signal.addEventListener('abort', () => resolve());
        });
      },
    };
  };

  test('one at a time, in their order, and not beside a run', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine('08:14')));
    const first = chore(() => first.signals.length === 0);
    const second = chore(() => second.signals.length === 0);
    parts.chores.push(first, second);
    await parts.after(20_000);
    expect(first.signals).toHaveLength(0);
    await parts.host.last.end(quietEnd);
    await parts.after(20_000);
    await parts.after(20_000);
    expect([first.signals.length, second.signals.length]).toEqual([1, 0]);
    await first.end();
    await parts.after(20_000);
    expect(second.signals).toHaveLength(1);
    // Off waits for the question at work.
    await parts.ticker.stop();
    expect(second.signals[0]?.aborted).toBe(true);
  });

  test('a run that came due beside one starts at its end, and not at the end that Off makes', async () => {
    const parts = await personalParts({}, (store) => store.addJob(routine('09:00')));
    const work = chore(() => true);
    parts.chores.push(work);
    parts.gate.now = { free: false, why: 'busy' };
    await parts.at(at('2026-12-22T09:00'));
    expect([work.signals.length, parts.host.runs.length]).toEqual([1, 0]);
    parts.gate.now = FREE;
    await work.end();
    expect(parts.host.runs).toHaveLength(1);

    await parts.host.last.end(quietEnd);
    parts.gate.now = { free: false, why: 'busy' };
    await parts.at(at('2026-12-23T09:00'));
    parts.gate.now = FREE;
    await parts.ticker.stop();
    await settle();
    expect(parts.host.runs).toHaveLength(1);
  });

  test('one that fails does not stop the clock', async () => {
    const parts = await personalParts({}, (store) => store.addJob(reminder('Call Lena', START + HOUR)));
    parts.chores.push({ due: () => true, run: () => Promise.reject(new Error('x')) });
    await parts.after(MINUTE);
    await parts.after(HOUR);
    expect(parts.faults).toContain('chore');
    expect(texts(parts)).toHaveLength(1);
  });
});

test('a job that breaks a step does not hold up the others', async () => {
  const parts = await personalParts({}, (store) => {
    store.addJob(reminder('Broken', START + HOUR));
    store.addJob(reminder('Fine', START + HOUR));
  });
  const claim = parts.store.claimRun.bind(parts.store);
  vi.spyOn(parts.store, 'claimRun').mockImplementation((run, job) => {
    if (run.title === 'Broken') throw new Error('disk');
    return claim(run, job);
  });
  await parts.after(HOUR);
  expect(parts.notices.told.map((message) => message.title)).toEqual(['Fine']);
  expect(parts.faults).toEqual(['job']);
});

test('the look of a monitor keeps to its own beat, whatever happens around it', async () => {
  const parts = await personalParts({}, (store) => put(store, monitor(), { seen: 'old' }));
  await parts.checker.looks[0]!.answer({ type: 'same', seen: 'old' });
  await parts.after(HOUR - MINUTE);
  expect(parts.checker.looks).toHaveLength(1);
  // A sleep of a day is one look, not 24.
  await parts.after(DAY);
  await parts.after(20_000);
  expect(parts.checker.looks).toHaveLength(2);
  await parts.checker.looks[1]!.answer({ type: 'news', seen: 'new', news: news('a') });
  expect(parts.store.job('j_1')?.nextAt).toBe(parts.clock.now + HOUR);
});
