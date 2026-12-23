/** The rules of Personal's pages that need no page: where a card stands, times in words, what a tool row says. */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it, vi } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { headLine, refusalText } from '../src/chat/personal/result-text.js';
import { DashboardApiError } from '../ui/src/lib/api.js';
import { personalProblem } from '../ui/src/lib/personal/api.js';
import { placeCards } from '../ui/src/lib/personal/place-cards.js';
import { problemWords } from '../ui/src/lib/personal/problem-words.js';
import { timeWords } from '../ui/src/lib/personal/times.js';
import { personalCallOf, personalCallWords } from '../ui/src/lib/personal/tools.js';
import { NOW } from './helpers/personal-ui.js';

interface MergeCase {
  name: string;
  entries: TranscriptEntry[];
  messages: Array<{ id: string; at: number }>;
  rows: Array<number | string>;
}

const { cases } = JSON.parse(
  readFileSync(join(import.meta.dirname, 'fixtures/personal-thread-merge.json'), 'utf8'),
) as { cases: MergeCase[] };

describe('the place of a card', () => {
  it.each(cases.map((item) => [item.name, item] as const))('%s', (_name, { entries, messages, rows }) => {
    const placed = placeCards(entries, messages);
    expect(placed.map((row) => (row.type === 'entry' ? row.index : row.message.id))).toEqual(rows);
  });
});

const ZONE = 'Europe/Berlin';
const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

describe('times in words', () => {
  const words = timeWords(NOW, ZONE);

  it('counts minutes within the hour, then names the day and the time', () => {
    expect(words.ahead(NOW)).toBe('now');
    expect(words.ahead(NOW + 20_000)).toBe('in 1 minute');
    expect(words.ahead(NOW + 20 * MINUTE)).toBe('in 20 minutes');
    expect(words.ahead(NOW + 5 * HOUR)).toBe('today at 13:14');
    expect(words.ahead(NOW + DAY)).toBe('tomorrow at 08:14');
    expect(words.ahead(NOW + 3 * DAY)).toBe('Friday at 08:14');
    expect(words.ahead(NOW + 7 * DAY)).toBe('Tue, Dec 29 at 08:14');
    expect(words.ahead(NOW + 11 * DAY)).toBe('Sat, Jan 2, 2027 at 08:14');
  });

  it('does not call an evening of yesterday "hours ago"', () => {
    expect(words.ago(NOW - 30_000)).toBe('just now');
    expect(words.ago(NOW - 4 * MINUTE)).toBe('4 minutes ago');
    expect(words.ago(NOW - 3 * HOUR)).toBe('3 hours ago');
    expect(words.ago(NOW - 10 * HOUR)).toBe('yesterday at 22:14');
  });

  it('takes the day from the zone of the settings, not of the computer', () => {
    const late = Date.UTC(2026, 11, 22, 23, 30);
    expect(timeWords(late, ZONE).dayLine(late - HOUR)).toBe('Yesterday');
    expect(timeWords(late, 'UTC').dayLine(late - HOUR)).toBe('Today');
    expect(words.dayLine(NOW - 3 * DAY)).toBe('Saturday');
    expect(words.dayLine(NOW - 10 * DAY)).toBe('Sat, Dec 12');
    expect(words.local('2026-12-25T17:00')).toBe('Friday at 17:00');
  });

  it('names the date of a set time that is over, so that nobody takes it for the coming week', () => {
    expect(words.local('2026-12-23T09:00')).toBe('tomorrow at 09:00');
    expect(words.local('2026-12-22T07:00')).toBe('today at 07:00');
    expect(words.local('2026-12-21T09:00')).toBe('Mon, Dec 21 at 09:00');
    expect(words.local('2026-12-16T09:00')).toBe('Wed, Dec 16 at 09:00');
    expect(timeWords(NOW + 14 * DAY, ZONE).local('2026-12-30T09:00')).toBe('Wed, Dec 30, 2026 at 09:00');
  });
});

describe('a tool row', () => {
  const { local } = timeWords(NOW, ZONE);
  const row = (more: Partial<Extract<TranscriptEntry, { kind: 'tool' }>>): string | null => {
    const call = personalCallOf({
      kind: 'tool',
      ts: NOW,
      id: 'c1',
      name: 'use_tool',
      title: 'use_tool',
      status: 'completed',
      ...more,
    });
    return call === null ? null : personalCallWords(call, local);
  };
  const reminder = headLine({ kind: 'reminder', id: 'j_4', at: '2026-12-25T17:00' });

  it('says the same for a call through use_tool, one with its input as text, and one by name', () => {
    const tool_name = 'mlx_personal__reminder_set';
    const wanted = 'Reminder set for Friday at 17:00';
    expect(row({ input: JSON.stringify({ tool_name, tool_input: { time: '17:00' } }), output: reminder })).toBe(wanted);
    expect(row({ input: JSON.stringify({ tool_name, tool_input: '{"time":"17:00"}' }), output: reminder })).toBe(
      wanted,
    );
    expect(row({ name: tool_name, input: '{"time":"17:00"}', output: reminder })).toBe(wanted);
  });

  it('says that Web search is off, and nothing more of another refusal', () => {
    const input = JSON.stringify({ tool_name: 'mlx_personal__routine_draft', tool_input: {} });
    expect(row({ input, output: refusalText('no-web', 'Web search is off, so …') })).toBe('Web search is off');
    expect(row({ input, output: refusalText('bad-time', 'There is no such time.') })).toBe('That did not work');
  });

  it('claims nothing for a tool of another server or a result it cannot read', () => {
    const other = JSON.stringify({ tool_name: 'other__reminder_set', tool_input: {} });
    expect(row({ input: other, output: reminder })).toBeNull();
    const own = JSON.stringify({ tool_name: 'mlx_personal__reminder_set', tool_input: {} });
    expect(row({ input: own, output: 'REMINDER_SET at=soon' })).not.toContain('Reminder set');
  });
});

describe('a refusal', () => {
  const refused = (status: number, message: string, reason?: string) =>
    new DashboardApiError(status, 'E_ANY', message, reason);

  it('shows the host sentence only for a plan or an address that cannot work', () => {
    expect(problemWords(refused(422, 'A monitor can look at a page at most every 30 minutes.'))).toBe(
      'A monitor can look at a page at most every 30 minutes.',
    );
    expect(problemWords(refused(500, 'SQLITE_CORRUPT: malformed'))).not.toContain('SQLITE');
  });

  it('tells the cases of the pages apart', () => {
    expect(personalProblem(refused(409, 'x', 'personal-off'))).toBe('off');
    expect(personalProblem(refused(409, 'x', 'personal-store'))).toBe('store');
    expect(personalProblem(refused(409, 'x'))).toBe('moved');
    expect(personalProblem(refused(404, 'x'))).toBe('gone');
    expect(personalProblem(refused(403, 'x'))).toBe('not-here');
  });
});

describe('the typing beat', () => {
  it('goes out once in 5 seconds and never fails the message box', async () => {
    vi.resetModules();
    vi.doMock('../ui/src/lib/connection.js', async (original) => ({
      ...(await original<object>()),
      getTransportUp: () => true,
    }));
    const { createTypingBeat } = await import('../ui/src/lib/personal/typing.js');
    let now = 1_000;
    const send = vi.fn(() => Promise.reject(new Error('no')));
    const beat = createTypingBeat(send, () => now);
    beat();
    beat();
    now += 4_999;
    beat();
    expect(send).toHaveBeenCalledTimes(1);
    now += 1;
    beat();
    expect(send).toHaveBeenCalledTimes(2);
    vi.doUnmock('../ui/src/lib/connection.js');
  });

  it('comes from Chat and Work only while Personal is on', async () => {
    vi.resetModules();
    let state: { on: boolean } | null = null;
    const postTyping = vi.fn(() => Promise.resolve());
    vi.doMock('../ui/src/lib/connection.js', async (original) => ({
      ...(await original<object>()),
      getTransportUp: () => true,
    }));
    vi.doMock('../ui/src/lib/personal/api.js', async (original) => ({ ...(await original<object>()), postTyping }));
    vi.doMock('../ui/src/lib/chat-host.js', () => ({ chatHost: { personal: { getSnapshot: () => state } } }));
    const { typingElsewhere } = await import('../ui/src/lib/personal/typing.js');
    typingElsewhere();
    state = { on: false };
    typingElsewhere();
    expect(postTyping).not.toHaveBeenCalled();
    state = { on: true };
    typingElsewhere();
    expect(postTyping).toHaveBeenCalledTimes(1);
    for (const path of ['connection', 'personal/api', 'chat-host']) vi.doUnmock(`../ui/src/lib/${path}.js`);
  });
});
