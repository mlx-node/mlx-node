import { describe, expect, test } from 'vite-plus/test';

import { judge, quietEnd, type GateInput } from '../src/personal/gate.js';
import type { RunOutput } from '../src/personal/output.js';
import { momentAt, momentLabel } from '../src/personal/zone-time.js';

const NOW = 1_000_000;
const MORNING = NOW + 5_000;

const output = (more: Partial<RunOutput> = {}): RunOutput => ({
  result: 'tell',
  message: 'The card is back.',
  report: null,
  question: null,
  actBy: null,
  sources: [],
  stop: false,
  reason: 'The price fell',
  ...more,
});
const gate = (more: Partial<GateInput> = {}, told: Partial<RunOutput> = {}) =>
  judge({
    kind: 'monitor',
    byHand: false,
    delivery: 'message',
    tellWhen: 'the price is under 1,900 euros',
    stopWhen: '',
    atNight: false,
    fails: 0,
    outcome: { ok: true, output: output(told) },
    last: null,
    briefOn: true,
    quietUntil: null,
    notified: 0,
    perDay: 8,
    now: NOW,
    ...more,
  });
const broken: Partial<GateInput> = { outcome: { ok: false, why: 'The engine stopped during the run.' } };

describe('line 1: what the user asked for by hand', () => {
  const allOff = { delivery: 'log', quietUntil: MORNING, notified: 9, briefOn: false } as const;

  test('a task and Run now are told at once, past every limit, and count against none', () => {
    for (const asked of [{ kind: 'task' }, { byHand: true }] as const) {
      expect(gate({ ...allOff, ...asked })).toMatchObject({
        to: 'message',
        notifyAt: NOW,
        counts: false,
        failed: false,
      });
    }
  });

  test('a run with only a question has no other words', () => {
    const asks = { message: '', question: 'Which size?' };
    expect(gate({ byHand: true }, asks)).toMatchObject({ to: 'message', text: '' });
    const ended = gate({ byHand: true, stopWhen: 'the user chose' }, { ...asks, stop: true });
    expect(ended).toMatchObject({ text: 'This is what you waited for, so it stops now.' });
  });

  test('they also tell that there is nothing, and what they told before', () => {
    expect(gate({ byHand: true }, { result: 'silent', message: '', reason: 'No change' })).toMatchObject({
      to: 'message',
      text: 'There is nothing new. No change.',
    });
    const last = { text: 'The card is back.', report: null, question: null };
    expect(gate({ byHand: true, last })).toMatchObject({ to: 'message' });
  });

  test('Run now ends only a job that has a condition to end', () => {
    expect(gate({ byHand: true }, { stop: true })).toMatchObject({ ends: false, text: 'The card is back.' });
    expect(gate({ byHand: true, stopWhen: 'it is sold out' }, { stop: true })).toMatchObject({ ends: true });
  });

  test('a failure is told, and pauses nothing', () => {
    expect(gate({ ...broken, kind: 'task', fails: 2 })).toMatchObject({
      to: 'message',
      kind: 'task',
      text: 'This did not work. The engine stopped during the run.',
      failed: true,
      pauses: false,
      fails: 2,
    });
  });
});

describe('line 2: failures', () => {
  test('the first and the second are for the Activity page', () => {
    expect(gate({ ...broken, fails: 0 })).toMatchObject({ to: 'log', failed: true, fails: 1, pauses: false });
    expect(gate({ fails: 1 }, { result: 'failed', reason: 'The shop did not answer' })).toMatchObject({
      to: 'log',
      why: 'The shop did not answer.',
      fails: 2,
    });
  });

  test('the third in a row pauses the job and is told, after the quiet hours, whatever the limit', () => {
    expect(gate({ ...broken, fails: 2, delivery: 'log', notified: 9, quietUntil: MORNING })).toMatchObject({
      to: 'message',
      kind: 'problem',
      pauses: true,
      notifyAt: MORNING,
      counts: false,
      text: expect.stringContaining('The engine stopped during the run.'),
    });
  });

  test('a run that worked ends the row', () => {
    expect(gate({ fails: 2 }, { result: 'silent' })).toMatchObject({ to: 'log', failed: false, fails: 0 });
  });
});

describe('line 3: nothing new', () => {
  test('silent, and the same text as last time', () => {
    expect(gate({}, { result: 'silent' })).toMatchObject({ to: 'log', why: 'The price fell.' });
    const last = { text: 'the card is back', report: null, question: null };
    expect(gate({ last })).toMatchObject({ to: 'log', failed: false, why: 'It told you the same last time.' });
  });

  test('a new report or a new question is new', () => {
    const last = { text: 'The card is back.', report: 'Old list', question: null };
    expect(gate({ last }, { report: 'New list' }).to).toBe('message');
    expect(gate({ last: { ...last, report: null } }, { question: 'Buy it?' }).to).toBe('message');
  });

  test('a job that tells each time is never silenced for saying the same', () => {
    const last = { text: 'The card is back.', report: null, question: null };
    expect(gate({ last, tellWhen: '' }).to).toBe('message');
    expect(gate({ last, tellWhen: 'always' }).to).toBe('message');
  });
});

describe('line 4: where the user wants it', () => {
  test('the Activity page only', () => expect(gate({ delivery: 'log' })).toMatchObject({ to: 'log', failed: false }));

  test('the brief, and a silent message when there is no brief', () => {
    expect(gate({ delivery: 'brief' })).toMatchObject({ to: 'brief', text: 'The card is back.' });
    expect(gate({ delivery: 'brief', briefOn: false })).toMatchObject({ to: 'message', notifyAt: null, counts: false });
  });
});

describe('line 5: a message', () => {
  test('by day at once, in the quiet hours at their end, and at night when the job may', () => {
    expect(gate()).toMatchObject({ to: 'message', kind: 'monitor', notifyAt: NOW, counts: true });
    expect(gate({ quietUntil: MORNING })).toMatchObject({ to: 'message', notifyAt: MORNING });
    expect(gate({ quietUntil: MORNING, atNight: true })).toMatchObject({ notifyAt: NOW });
  });

  test('past the limit of the day it comes without a notification; 0 is no limit', () => {
    expect(gate({ notified: 7 })).toMatchObject({ notifyAt: NOW });
    expect(gate({ notified: 8 })).toMatchObject({ to: 'message', notifyAt: null, counts: false });
    expect(gate({ notified: 500, perDay: 0 })).toMatchObject({ notifyAt: NOW });
  });
});

describe('the end of a job', () => {
  test('counts only when the job has a condition for it', () => {
    expect(gate({}, { stop: true })).toMatchObject({ ends: false, text: 'The card is back.' });
    expect(gate({ stopWhen: 'it is sold out' }, { stop: true })).toMatchObject({
      ends: true,
      text: expect.stringContaining('so it stops now'),
    });
  });

  test('is never silent, but wakes nobody when the job only logs', () => {
    const stop = { stopWhen: 'it is sold out' };
    expect(gate(stop, { stop: true, result: 'silent', message: '' })).toMatchObject({ to: 'message', ends: true });
    expect(gate({ ...stop, delivery: 'log' }, { stop: true })).toMatchObject({
      to: 'message',
      notifyAt: null,
      ends: true,
    });
    // The message has the whole of it, and the brief says it again, with the end before the cut.
    expect(gate({ ...stop, delivery: 'brief' }, { stop: true })).toMatchObject({
      to: 'message',
      text: 'The card is back.\n\nThis is what you waited for, so it stops now.',
      notifyAt: null,
      ends: true,
      briefLine: 'It has ended. The card is back.',
    });
  });

  test('a failed run ends nothing', () => {
    expect(gate({ stopWhen: 'x' }, { result: 'failed', stop: true })).toMatchObject({ ends: false, failed: true });
  });
});

describe('quiet hours', () => {
  const zone = 'Europe/Berlin';
  const end = (at: string, from = '22:00', to = '07:00'): string | null => {
    const moment = quietEnd(momentAt(at.slice(0, 10), at.slice(11), zone), { on: true, from, to }, zone);
    return moment === null ? null : momentLabel(moment, zone);
  };

  test('over midnight and within one day', () => {
    expect(end('2026-12-22T21:59')).toBeNull();
    expect(end('2026-12-22T22:00')).toBe('Wednesday 2026-12-23 07:00');
    expect(end('2026-12-23T06:59')).toBe('Wednesday 2026-12-23 07:00');
    expect(end('2026-12-23T07:00')).toBeNull();
    expect(end('2026-12-23T13:30', '13:00', '15:00')).toBe('Wednesday 2026-12-23 15:00');
  });

  test('the night of the change to summer time still ends at 07:00', () => {
    expect(end('2027-03-27T23:00')).toBe('Sunday 2027-03-28 07:00');
  });

  test('none when they are off, have no length or cannot be read', () => {
    expect(quietEnd(NOW, { on: false, from: '00:00', to: '23:59' }, zone)).toBeNull();
    expect(end('2026-12-22T22:00', '22:00', '22:00')).toBeNull();
    expect(end('2026-12-22T22:00', 'late', '07:00')).toBeNull();
  });
});
