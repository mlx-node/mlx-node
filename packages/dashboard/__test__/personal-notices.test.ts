/** The notices of Personal: what a message, a night of messages and a turn of the thread tell, and what ends each. */

import { beforeEach, describe, expect, it } from 'vite-plus/test';

import type { PersonalNoticeSource } from '../src/notices/personal.js';
import { NoticeTracker } from '../src/notices/tracker.js';
import { type Notice, NOTICE_BODY_MAX, NOTICE_TITLE_MAX, type NoticeEvent } from '../src/notices/types.js';
import type { MessageKind } from '../src/personal/types.js';

const NOW = 1_800_000_000_000;
const NIGHT = NOW - 4 * 3_600_000;

let events: NoticeEvent[];
let tracker: NoticeTracker;
let personal: PersonalNoticeSource;

function start(): void {
  events = [];
  tracker = new NoticeTracker({ emit: (event) => events.push(event), now: () => NOW });
  personal = tracker.personal;
}
beforeEach(start);

const shown = (): Notice[] => events.flatMap((event) => (event.op === 'show' ? [event.notice] : []));
const ended = (): string[] => events.flatMap((event) => (event.op === 'withdraw' ? [event.subject] : []));

function tell(over: Partial<Parameters<PersonalNoticeSource['tell']>[0]> = {}): Notice {
  personal.tell({
    id: 'm1',
    kind: 'routine',
    title: 'GPU prices',
    text: 'The card costs **499 €** now.',
    needsPerson: false,
    at: NOW,
    ...over,
  });
  return shown().at(-1)!;
}

describe('a message', () => {
  it('is one notice with its own words, and with the fixed ones beside them', () => {
    expect(tell()).toEqual({
      id: expect.stringMatching(/^[0-9a-f-]{36}$/) as string,
      subject: 'tell:m1',
      kind: 'tell',
      needsPerson: false,
      mode: null,
      title: 'GPU prices',
      body: 'The card costs 499 € now.',
      fixed: 'Something for you',
      at: NOW,
      tookMs: null,
      fromPeer: false,
    });
  });

  it('that waited for the morning is as new as any other', () => {
    expect(tell({ at: NIGHT }).at).toBe(NOW);
  });

  it('has fixed words for its kind', () => {
    const rows: Array<[MessageKind, boolean, string]> = [
      ['reminder', true, 'A reminder is due'],
      ['routine', true, 'A question for you'],
      ['task', true, 'A question for you'],
      ['problem', true, 'Something for you'],
      ['brief', false, 'Something for you'],
      ['hello', false, 'Something for you'],
    ];
    for (const [kind, needsPerson, fixed] of rows) {
      expect(tell({ kind, needsPerson }).fixed, `${kind} ${String(needsPerson)}`).toBe(fixed);
    }
  });

  it('is one line without Markdown, and keeps the number that begins it', () => {
    const body = (text: string): string => tell({ text }).body;
    expect(body('5. Dezember: Zahnarzt')).toBe('5. Dezember: Zahnarzt');
    expect(body('# Today\n\n- Rent is due\n- `npm audit` found *two*')).toBe('Today Rent is due npm audit found two');
    expect(body('See [the page](https://example.com/secret-token)')).toBe('See the page');
    expect(body('snake_case stays')).toBe('snake_case stays');
  });

  it('drops characters that turn the text around or hide it, and always fits', () => {
    const notice = tell({
      title: `\u202egnp.\u202c${'t'.repeat(500)}`,
      text: `a\u202eb\u200bc\u0007 ${'w '.repeat(400)}`,
    });
    expect(notice.title.startsWith('gnp.ttt')).toBe(true);
    expect(notice.title.length).toBeLessThanOrEqual(NOTICE_TITLE_MAX);
    expect(notice.body.startsWith('abc w w')).toBe(true);
    expect(notice.body.length).toBeLessThanOrEqual(NOTICE_BODY_MAX);
    expect(notice.body.endsWith('…')).toBe(true);
  });

  it('with no words left says the fixed ones: a system shows no empty notification', () => {
    expect(tell({ title: '\u200b', text: '```\ncode\n```' })).toMatchObject({
      title: 'Personal',
      body: 'Something for you',
    });
    // A reminder on time is only its title.
    expect(tell({ kind: 'reminder', title: 'Pills', text: '', needsPerson: true })).toMatchObject({
      title: 'Pills',
      body: 'A reminder is due',
    });
  });
});

describe('the end of a message', () => {
  it('takes its notice back once, and a reminder that comes back is a new notice', () => {
    const first = tell({ kind: 'reminder', needsPerson: true });
    personal.over(['m1']);
    const second = tell({ kind: 'reminder', needsPerson: true });
    personal.over(['m1']);
    expect(second.id).not.toBe(first.id);
    const ids = events.flatMap((event) => (event.op === 'withdraw' && event.subject === 'tell:m1' ? [event.id] : []));
    expect(ids).toEqual([first.id, second.id]);
  });

  it('reaches MAIN also for the messages that an earlier process told, those of a night included', () => {
    tell();
    personal.tellMany(2, NIGHT, ['a', 'b']);
    start();
    personal.over(['m1', 'm2']);
    expect(ended()).toEqual(['tell:m1', 'tell:m2', 'tell:held']);
    personal.over(['a']);
    expect(ended()).toHaveLength(4);
  });
});

describe('the messages of a night', () => {
  it('are one notice with their number', () => {
    personal.tellMany(4, NIGHT, ['a', 'b', 'c', 'd']);
    expect(shown()).toMatchObject([
      {
        subject: 'tell:held',
        kind: 'tell',
        needsPerson: false,
        title: 'Personal',
        body: '4 new messages',
        fixed: '4 new messages',
        at: NOW,
      },
    ]);
  });

  it('end with the first of them that is read, and not with another message', () => {
    personal.tellMany(2, NIGHT, ['a', 'b']);
    tell({ id: 'late' });
    personal.over(['late']);
    expect(ended()).toEqual(['tell:late']);
    personal.over(['b']);
    expect(ended().filter((subject) => subject === 'tell:held')).toHaveLength(1);
    personal.over(['a']);
    expect(ended().filter((subject) => subject === 'tell:held')).toHaveLength(1);
  });

  it('without their ids end with the next message that is read', () => {
    personal.tellMany(2, NIGHT);
    personal.over([]);
    expect(ended()).toEqual([]);
    personal.over(['x']);
    expect(ended()).toContain('tell:held');
  });
});

describe('a turn of the thread', () => {
  it('ends with fixed words under the subject of the page, and the next one takes them back', () => {
    personal.threadWorks();
    personal.threadEnded({ end: 'completed', startedAt: NOW - 20_000, fromPeer: true });
    personal.threadWorks();
    personal.threadEnded({ end: 'failed', startedAt: NOW + 5, fromPeer: false });
    expect(shown()).toMatchObject([
      {
        subject: 'personal',
        kind: 'done',
        needsPerson: false,
        mode: null,
        title: 'Personal',
        body: 'The answer is ready.',
        tookMs: 20_000,
        fromPeer: true,
      },
      { kind: 'failed', body: 'Stopped because of a problem.', tookMs: 0 },
    ]);
    expect(shown()[0]).not.toHaveProperty('fixed');
    expect(ended()).toEqual(['personal']);
  });

  it('that the user stopped tells nothing', () => {
    personal.threadEnded({ end: 'quiet', startedAt: NOW, fromPeer: false });
    expect(events).toEqual([]);
  });

  it('is taken back when a paired device opens the thread', () => {
    personal.threadEnded({ end: 'completed', startedAt: NOW, fromPeer: false });
    tracker.watched('personal', 'local');
    expect(ended()).toEqual([]);
    tracker.watched('personal', 'peer');
    expect(ended()).toEqual(['personal']);
  });
});

it('tells nothing once the process closes', () => {
  tell();
  events.length = 0;
  tracker.close();
  personal.over(['m1']);
  tell();
  personal.tellMany(2, NIGHT);
  expect(events).toEqual([]);
});
