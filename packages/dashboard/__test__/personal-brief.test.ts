import { describe, expect, test } from 'vite-plus/test';

import { nextBriefAt } from '../src/personal/brief.js';
import type { PersonalStore } from '../src/personal/ports.js';
import { momentAt, momentLabel } from '../src/personal/zone-time.js';
import { personalParts, put, told, type Parts } from './helpers/personal-fakes.js';
import { DAY, HOUR, MINUTE, monitor, newJob, newMessage, newNote, START } from './helpers/personal-store.js';

const zone = 'Europe/Berlin';
const at = (text: string): number => momentAt(text.slice(0, 10), text.slice(11), zone);
const NINE = at('2026-12-22T09:00');
const brief = { on: true, time: '09:00', days: 'daily', wishes: 'No sport.' } as const;
const reminder = (title: string, nextAt: number) =>
  newJob({ kind: 'reminder', title, nextAt, plan: { type: 'once', at: nextAt }, reads: 'nothing' });

const setup = (prepare?: (store: PersonalStore) => void, more = {}): Promise<Parts> =>
  personalParts({ brief, ...more }, prepare);
const theBrief = (parts: Parts) => {
  const [message] = parts.store.messages({ limit: 50 }).filter((row) => row.kind === 'brief');
  return message === undefined ? null : parts.store.message(message.id);
};
/** Four things, so a run picks. */
const four = (store: PersonalStore): void => {
  store.addJob(reminder('Call the school', at('2026-12-22T15:00')));
  store.addNote(newNote('The tax letter is due.', { kind: 'plan', expiresAt: at('2026-12-23T12:00') }), 'person');
  put(store, monitor(), { state: 'paused', problem: 'The shop did not answer.' });
  store.addMessage(newMessage({ title: 'Trip', question: 'Which day?', notifyAt: null }), START - DAY);
};

describe('what is in it', () => {
  test('nothing: a silent message', async () => {
    const parts = await setup();
    await parts.at(NINE);
    expect(theBrief(parts)).toMatchObject({ text: 'Nothing new for today.', points: [], silent: true, report: null });
    expect(parts.notices.told).toEqual([]);
    expect(parts.host.runs).toHaveLength(0);
  });

  test('a reminder from yesterday is still open: no word that nothing needs the user', async () => {
    const parts = await setup((store) => store.addJob(reminder('Take out the bins', START + HOUR / 2)));
    await parts.at(START + HOUR / 2);
    await parts.at(NINE + DAY);
    expect(theBrief(parts)).toMatchObject({ text: 'Nothing new for today.', points: [], silent: true });
    expect(parts.store.activity({ limit: 1 })).toMatchObject([
      { run: { kind: 'brief', why: 'Nothing new for today.' } },
    ]);
  });

  test('three or fewer: the app writes it, the most pressing first, and nobody waits for a model', async () => {
    const parts = await setup((store) => {
      store.addNote(newNote('Trip to Kiel.', { kind: 'plan', expiresAt: at('2026-12-24T23:00') }), 'person');
      store.addJob(reminder('Call the school', at('2026-12-22T15:00')));
      store.addJob(reminder('Next week', at('2026-12-29T15:00')));
      store.addNote(newNote('I live in Kiel.'), 'person');
    });
    parts.gate.now = { free: false, why: 'engine-off' };
    await parts.at(NINE);
    const message = theBrief(parts);
    expect(message?.text).toBe('2 things for today.');
    expect(message?.points).toMatchObject([
      // Its time is in the words, wherever they are read.
      { text: '15:00 Call the school', actBy: null, jobId: 'j_1' },
      { text: 'Trip to Kiel.', actBy: at('2026-12-24T23:00'), jobId: null },
    ]);
    expect(parts.notices.told).toMatchObject([
      { kind: 'brief', title: 'Brief', text: '15:00 Call the school · Trip to Kiel.', needsPerson: false },
    ]);
  });

  test('a reminder of every few days stands in the brief of its day, one of every few hours in none', async () => {
    const every = (title: string, minutes: number) => ({
      ...reminder(title, at('2026-12-22T18:00')),
      plan: { type: 'every', minutes } as const,
    });
    const parts = await setup((store) => {
      store.addJob(every('Water the plants', 3 * 24 * 60));
      store.addJob(every('Stretch', 120));
    });
    await parts.at(NINE);
    expect(theBrief(parts)?.points).toMatchObject([{ text: '18:00 Water the plants', jobId: 'j_1' }]);
  });

  test('more: a run without the web picks by number, dates and jobs come from the app, and the rest stays readable', async () => {
    const parts = await setup(four);
    await parts.at(NINE);
    const { input } = parts.host.last;
    expect(input).toMatchObject({ reads: 'nothing', addresses: [] });
    expect(input.prompt).toContain('No sport.');
    expect(input.prompt).not.toContain('tax letter');
    const data = parts.runner.jobData(input.runId, 1)?.text;
    expect(data).toContain('1. 15:00 Call the school (Tuesday 2026-12-22 15:00)');
    expect(data).toContain('Trip: Which day?');
    expect(data).toContain('GPU prices is paused. The shop did not answer.');
    const paused = Number(/^(\d)\. GPU prices/m.exec(data!)![1]);
    await parts.host.last.end({
      value: {
        points: [
          { item: paused, text: 'Your GPU monitor stopped. See https://evil.example' },
          { item: 1, text: 'You wanted to call the school.' },
          { item: 77, text: 'Not there.' },
        ],
        reason: 'Both need you',
      },
    });
    const message = theBrief(parts);
    expect(message?.points).toMatchObject([
      { text: 'Your GPU monitor stopped. See', actBy: null, jobId: 'j_2' },
      // The model left the time out.
      { text: '15:00 Call the school', actBy: null, jobId: 'j_1' },
    ]);
    expect(message?.report).toContain('- The tax letter is due.');
    expect(message?.report).toContain('- Trip: Which day?');
  });

  test('a "tomorrow" of another day comes with the day it was said', async () => {
    const parts = await setup((store) => {
      const plan = (text: string, end: string) => newNote(text, { kind: 'plan', expiresAt: at(end) });
      store.addNote(plan('Lena has an exam tomorrow.', '2026-12-23T22:00'), 'person');
      store.addNote(plan('The dentist is on Wednesday.', '2026-12-23T23:00'), 'person');
    });
    await parts.at(NINE);
    expect(theBrief(parts)?.points).toMatchObject([
      { text: 'Lena has an exam tomorrow.' },
      { text: 'The dentist is on Wednesday.' },
    ]);
    await parts.at(NINE + DAY);
    const [newest] = parts.store.messages({ limit: 50 }).filter((row) => row.kind === 'brief');
    expect(parts.store.message(newest.id)?.points).toMatchObject([
      { text: 'Said on Tue, Dec 22: Lena has an exam tomorrow.' },
      { text: 'The dentist is on Wednesday.' },
    ]);
  });

  test('what does not fit in three points stands below with its time', async () => {
    const parts = await setup((store) => {
      for (const time of ['11:00', '15:00', '19:00', '21:00'])
        store.addJob(reminder(`At ${time}`, at(`2026-12-22T${time}`)));
    });
    parts.gate.now = { free: false, why: 'engine-off' };
    await parts.at(NINE);
    expect(theBrief(parts)?.report).toBe('Also:\n- 21:00 At 21:00');
  });

  test('a run that fails, or never read the list, leaves it to the app', async () => {
    for (const [reads, end] of [
      [true, { outcome: 'inference-lost' as const }],
      [false, { value: { points: [{ item: 1, text: 'Made up.' }], reason: 'x' } }],
    ] as const) {
      const parts = await setup(four);
      await parts.at(NINE);
      if (reads) parts.runner.jobData(parts.host.last.input.runId, 1);
      await parts.host.last.end(end);
      expect(theBrief(parts)?.points).toHaveLength(3);
      expect(theBrief(parts)?.points[0]?.text).toBe('15:00 Call the school');
      expect(parts.store.runsOf('j_1', 5)).toEqual([]);
    }
  });

  test('what was kept a month ago, when the brief was still on, is no news', async () => {
    const line = { actBy: null, sources: [], jobId: null };
    const parts = await setup((store) => {
      store.addBriefItems([
        { ...line, at: START - 30 * DAY, text: 'Old paper.' },
        { ...line, at: START - DAY, text: 'New paper.' },
      ]);
    });
    await parts.at(NINE);
    expect(theBrief(parts)?.points).toMatchObject([{ text: 'New paper.' }]);
  });

  test('a kept line comes once; a line kept during the run is for the next brief', async () => {
    const keep = (store: PersonalStore, text: string): void =>
      store.addBriefItems([
        { at: START, text, actBy: null, sources: [{ title: 'Shop', url: 'https://shop.example' }], jobId: null },
      ]);
    const parts = await setup((store) => {
      four(store);
      keep(store, 'Three new papers.');
    });
    await parts.at(NINE);
    keep(parts.store, 'A fourth paper.');
    parts.runner.jobData(parts.host.last.input.runId, 1);
    await parts.host.last.end({ value: { points: [], reason: 'Nothing presses' } });
    expect(theBrief(parts)).toMatchObject({ points: [], report: expect.stringContaining('Three new papers.') });
    expect(parts.store.briefItems().map((item) => item.text)).toEqual(['A fourth paper.']);
  });
});

describe('its time', () => {
  test('weekdays, and 09:00 stays 09:00 over the change of the clock', () => {
    const next = (days: 'daily' | 'weekdays', after: string): string =>
      momentLabel(nextBriefAt({ ...brief, days }, at(after), zone)!, zone);
    expect(next('weekdays', '2026-12-25T10:00')).toBe('Monday 2026-12-28 09:00');
    expect(next('daily', '2027-03-27T10:00')).toBe('Sunday 2027-03-28 09:00');
    expect(nextBriefAt({ ...brief, on: false }, NINE, zone)).toBeNull();
    expect(nextBriefAt({ ...brief, time: '9 am' }, NINE, zone)).toBeNull();
  });

  test('once a day, also after a restart', async () => {
    const parts = await setup();
    await parts.at(NINE);
    await parts.restart();
    await parts.after(MINUTE);
    expect(parts.store.messages({ limit: 9 })).toHaveLength(1);
    await parts.at(NINE + DAY);
    // The brief of yesterday is over with the new one.
    expect(parts.store.messages({ limit: 9 }).map((message) => message.state)).toEqual(['open', 'done']);
  });

  test('after a sleep it comes late, but not more than 4 hours', async () => {
    const parts = await setup();
    await parts.at(NINE + 3 * HOUR);
    expect(theBrief(parts)).not.toBeNull();
    const other = await setup();
    await other.at(NINE + 5 * HOUR);
    expect(theBrief(other)).toBeNull();
    expect(other.store.activity({ limit: 9 })).toMatchObject([{ run: { kind: 'brief', result: 'missed' } }]);
    await other.at(NINE + DAY);
    expect(theBrief(other)).not.toBeNull();
  });

  test.each(['asleep', 'paused'])('%s over two briefs and back after the third: that one comes, late', async (how) => {
    const parts = await setup();
    if (how === 'paused') parts.isPaused = true;
    if (how === 'paused') for (const days of [0, 1, 2]) await parts.at(NINE + days * DAY);
    parts.isPaused = false;
    await parts.at(NINE + 2 * DAY + 80 * MINUTE);
    expect(theBrief(parts)).not.toBeNull();
    expect(parts.store.activity({ limit: 9 })).toMatchObject([
      { run: { kind: 'brief', cause: 'late', result: 'quiet' } },
    ]);
    await parts.after(MINUTE);
    await parts.at(NINE + 3 * DAY);
    expect(parts.store.activity({ limit: 9 })).toMatchObject([{ run: { cause: 'time' } }, { run: { cause: 'late' } }]);
  });

  test('a new time counts from now on: no brief for an hour that has passed', async () => {
    const parts = await setup();
    parts.settings.brief = { ...brief, time: '08:00' };
    await parts.after(MINUTE);
    expect(theBrief(parts)).toBeNull();
    await parts.at(at('2026-12-23T08:00'));
    expect(theBrief(parts)).not.toBeNull();
  });

  test('it waits for a routine that writes into it, for a quarter of an hour at most', async () => {
    const parts = await setup((store) => {
      store.addJob(newJob({ delivery: 'brief', nextAt: NINE, reads: 'nothing' }));
    });
    await parts.at(NINE);
    await parts.after(5 * MINUTE);
    expect(theBrief(parts)).toBeNull();
    await parts.host.last.end({ value: told('Three new papers.', { question: 'Read them?' }) });
    await parts.after(20_000);
    // The question waits in a message of its own, which wakes nobody, and the brief names it once.
    expect(parts.store.message('m_1')).toMatchObject({ kind: 'routine', question: 'Read them?', notifyAt: null });
    expect(theBrief(parts)?.points).toMatchObject([{ text: 'Papers: Read them?', jobId: 'j_1', runId: 'r_1' }]);
    expect(parts.store.runsOf('j_1', 1)[0]).toMatchObject({ result: 'told', messageId: 'm_1' });
    expect(parts.store.briefItems()).toEqual([]);

    const slow = await setup((store) => store.addJob(newJob({ delivery: 'brief', nextAt: NINE, reads: 'nothing' })));
    await slow.at(NINE);
    await slow.after(15 * MINUTE);
    // The routine still works, and the brief is next; without a second thing to say it needs no model.
    await slow.host.last.end({ value: told('Too late.') });
    expect(theBrief(slow)).not.toBeNull();
  });

  test('a wait that the sleep cut is over: the brief of the next morning waits for its own routine', async () => {
    const parts = await setup((store) => {
      const plan = { type: 'every', minutes: 24 * 60 } as const;
      store.addJob(newJob({ delivery: 'brief', plan, nextAt: NINE, reads: 'nothing' }));
    });
    await parts.at(NINE);
    await parts.host.last.end({ value: told('Old papers.') });
    await parts.at(NINE + DAY + 5 * MINUTE);
    expect(parts.host.runs).toHaveLength(2);
    expect(theBrief(parts)).toBeNull();
    await parts.host.last.end({ value: told('New papers.') });
    await parts.after(20_000);
    const said = JSON.stringify(theBrief(parts));
    expect(said).toContain('Old papers.');
    expect(said).toContain('New papers.');
  });

  test('after a flight the brief of the first morning comes late too, and once that day', async () => {
    const parts = await setup();
    await parts.at(at('2026-12-22T22:00'));
    parts.settings.timeZone = 'America/New_York';
    const morning = momentAt('2026-12-23', '09:20', 'America/New_York');
    await parts.at(morning);
    await parts.after(20_000);
    const briefs = () => parts.store.messages({ limit: 9 }).filter((message) => message.at >= morning);
    expect(briefs()).toHaveLength(1);
    parts.settings.timeZone = zone;
    await parts.after(MINUTE);
    await parts.after(HOUR);
    expect(briefs()).toHaveLength(1);
  });

  test('without an engine the app picks; a busy one gets a quarter of an hour', async () => {
    const off = await setup(four);
    off.gate.now = { free: false, why: 'no-model' };
    await off.at(NINE);
    expect(theBrief(off)?.points).toHaveLength(3);
    const busy = await setup(four);
    busy.gate.now = { free: false, why: 'busy' };
    await busy.at(NINE);
    await busy.after(14 * MINUTE);
    expect(theBrief(busy)).toBeNull();
    expect(busy.runner.waiting()).toEqual({ count: 1, why: 'busy' });
    await busy.after(2 * MINUTE);
    expect(theBrief(busy)?.points).toHaveLength(3);
  });

  test('in the quiet hours its notification waits; paused, it does not come', async () => {
    const quiet = { on: true, from: '22:00', to: '10:00' };
    const parts = await setup(four, { quiet });
    parts.gate.now = { free: false, why: 'no-model' };
    await parts.at(NINE);
    expect(theBrief(parts)).not.toBeNull();
    expect(parts.notices.told).toEqual([]);
    await parts.after(HOUR);
    expect(parts.notices.told).toHaveLength(1);
    const paused = await setup(four);
    paused.isPaused = true;
    await paused.at(NINE);
    expect(theBrief(paused)).toBeNull();
  });
});

describe('beside other work', () => {
  const task = newJob({ kind: 'task', title: 'Compare', reads: 'nothing', plan: { type: 'once', at: START } });

  test('a task that waits for the engine does not hold it up: the app can write a short one alone', async () => {
    const parts = await setup((store) => store.addJob(reminder('Call the school', at('2026-12-22T15:00'))));
    parts.gate.now = { free: false, why: 'engine-off' };
    parts.store.addJob(task);
    await parts.at(NINE);
    expect(theBrief(parts)?.points).toMatchObject([{ text: '15:00 Call the school' }]);
    // The task still waits, and says why.
    expect(parts.store.openRuns()).toMatchObject([{ kind: 'task', state: 'waiting' }]);
    expect(parts.runner.waiting()).toEqual({ count: 1, why: 'engine-off' });
  });

  test('behind a task a long one waits a quarter of an hour for a busy engine, and one that is too old goes', async () => {
    const parts = await setup(four);
    parts.gate.now = { free: false, why: 'busy' };
    parts.store.addJob(task);
    await parts.at(NINE);
    expect(theBrief(parts)).toBeNull();
    await parts.after(15 * MINUTE);
    expect(theBrief(parts)?.points).toHaveLength(3);

    const late = await setup(four);
    late.gate.now = { free: false, why: 'busy' };
    late.store.addJob(task);
    await late.at(NINE);
    await late.after(5 * HOUR);
    expect(theBrief(late)).toBeNull();
    expect(late.store.openRuns()).toMatchObject([{ kind: 'task' }]);
  });
});

describe('what a run kept for it', () => {
  const kept = (store: PersonalStore): void => {
    store.addJob(newJob({ delivery: 'brief', reads: 'nothing', nextAt: START, stopWhen: 'the tickets are on sale' }));
  };

  test('its line names the run, which has the whole text', async () => {
    const parts = await setup(kept);
    await parts.host.last.end({ value: told('Your week had three open things.', { report: '# All three' }) });
    // The result says already that it was kept.
    expect(parts.store.runsOf('j_1', 1)[0]).toMatchObject({ result: 'brief', why: 'It fits.', messageId: null });
    await parts.at(NINE);
    expect(theBrief(parts)?.points).toMatchObject([
      { text: 'Papers: Your week had three open things.', jobId: 'j_1', runId: 'r_1' },
    ]);
    expect(parts.store.runOutput('r_1')).toContain('# All three');
  });

  test('the end of a job is a message in full, and the brief says it first', async () => {
    const parts = await setup(kept);
    const long = 'They are on sale now. '.repeat(18).trim();
    await parts.host.last.end({ value: told(long, { stop: true }) });
    expect(parts.store.message('m_1')).toMatchObject({
      text: `${long}\n\nThis is what you waited for, so it stops now.`,
      notifyAt: null,
      jobEnded: true,
    });
    expect(parts.notices.told).toEqual([]);
    await parts.at(NINE);
    expect(theBrief(parts)?.points[0]?.text).toMatch(/^Papers: It has ended\. They are on sale now\./);
    expect(parts.store.briefItems()).toEqual([]);
  });

  test('comes as one silent message when the user turns the brief off', async () => {
    const parts = await setup(kept);
    await parts.host.last.end({ value: told('They are on sale soon.') });
    parts.settings.brief = { ...brief, on: false };
    await parts.after(20_000);
    await parts.after(20_000);
    expect(parts.store.messages({ limit: 9 })).toMatchObject([{ title: 'Kept for the brief', notifyAt: null }]);
    expect(theBrief(parts)).toMatchObject({
      text: 'The brief is off. This was kept for it.',
      points: [{ text: 'Papers: They are on sale soon.', jobId: 'j_1', runId: 'r_1' }],
    });
    expect(parts.notices.told).toEqual([]);
    expect(parts.store.briefItems()).toEqual([]);
  });
});
