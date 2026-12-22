/** What the thread of Personal works out before it draws: the pasted parts of a message, and the lines between turns. */

import { describe, expect, it } from 'vite-plus/test';

import { headLine } from '../src/chat/personal/result-text.js';
import { newestProposals } from '../ui/src/components/personal/proposals.js';
import { subjectWords } from '../ui/src/components/personal/subject.js';
import type { ThreadPart } from '../ui/src/lib/personal/types.js';
import type { TranscriptEntry } from '../ui/src/lib/types.js';
import { markEdit, NO_PASTE, type PasteMark, pastedParts } from '../ui/src/pages/personal/thread/pasted.js';
import { aboutOf, sentAt, threadRows } from '../ui/src/pages/personal/thread/rows.js';
import { NOW, personalMessage } from './helpers/personal-ui.js';

const PAGE = 'A page says that the Alder 3 gets updates until 2029, and that it stays cool on a shelf in the hall.';
const OTHER = 'Another page says that the Birch Pro has four ports, and that its fan can be heard in a quiet room.';

/** A box that a hand uses: the caret stands behind each change. */
class Box {
  mark: PasteMark = NO_PASTE;
  put(at: number, piece: string, kind: string, over = 0): this {
    const { text } = this.mark;
    const next = text.slice(0, at) + piece + text.slice(at + over);
    this.mark = markEdit(this.mark, next, { kind, caret: at + piece.length, from: at });
    return this;
  }
  type(at: number, piece: string): this {
    for (let i = 0; i < piece.length; i++) this.put(at + i, piece.charAt(i), 'insertText');
    return this;
  }
  paste = (at: number, piece: string): this => this.put(at, piece, 'insertFromPaste');
  cut = (at: number, length: number): this => this.put(at, '', 'deleteContentBackward', length);
  get sent(): string[] {
    return pastedParts(this.mark, this.mark.text);
  }
}

describe('the pasted parts of a message', () => {
  it('names a long piece exactly, whatever was typed around it before and after', () => {
    const box = new Box().type(0, 'Is this true? ').paste(14, PAGE);
    box
      .type(14 + PAGE.length, ' Tell me.')
      .type(0, 'Hi. ')
      .cut(4 + 14 + PAGE.length, 5);
    expect(box.mark.text).toBe(`Hi. Is this true? ${PAGE} me.`);
    expect(box.sent).toEqual([PAGE]);
  });

  it('keeps two pieces apart when a word stands between them, and joins them when it goes', () => {
    const box = new Box()
      .paste(0, PAGE)
      .type(PAGE.length, ' and ')
      .paste(PAGE.length + 5, OTHER);
    expect(box.sent).toEqual([PAGE, OTHER]);
    expect(box.cut(PAGE.length, 5).sent).toEqual([PAGE + OTHER]);
  });

  it('has a word put right inside a piece as it stands now', () => {
    const box = new Box().paste(0, PAGE).put(PAGE.indexOf('2029'), '2030', 'insertText', 4);
    expect(box.sent).toEqual([PAGE.replace('2029', '2030')]);
  });

  it('forgets a piece that was cut down to a few words, and has it again after Undo', () => {
    const box = new Box().paste(0, PAGE).cut(20, PAGE.length - 20);
    expect(box.sent).toEqual([]);
    box.mark = markEdit(box.mark, PAGE, { kind: 'historyUndo', caret: PAGE.length, from: PAGE.length });
    expect(box.sent).toEqual([PAGE]);
  });

  it('takes a short piece and a long composition for typed words', () => {
    expect(new Box().paste(0, 'https://shop.example/cards').sent).toEqual([]);
    expect(new Box().put(0, PAGE, 'insertCompositionText').sent).toEqual([]);
  });

  it('finds the piece when the text around it has the same letters', () => {
    const same = 'a'.repeat(90);
    const box = new Box().type(0, 'aa').paste(1, same);
    expect(box.sent).toEqual([same]);
    expect(box.mark.text).toBe('a'.repeat(92));
  });
});

const user = (text: string, ts: number, more: object = {}): TranscriptEntry => ({
  kind: 'user',
  ts,
  text,
  promptIndex: null,
  ...more,
});
const answer = (text: string, ts: number): TranscriptEntry => ({ kind: 'assistant', ts, text });
const part = (more: Partial<ThreadPart> = {}): ThreadPart => ({
  sessionId: 's1',
  startedAt: NOW,
  endedAt: null,
  why: 'first',
  closedFiles: [],
  ...more,
});
const HOUR = 3_600_000;
const date = (at: number): string => new Date(at).toISOString().slice(0, 10);

describe('the lines between the turns', () => {
  const lines = (parts: Parameters<typeof threadRows>[0], newFrom: string | null = null) =>
    threadRows(parts, { date, newFrom }).map(({ before, after }) => ({
      before: [...before].map(([index, all]) => [index, ...all.map(({ type }) => type)]),
      after: after.map(({ type }) => type),
    }));

  it('names a day once, before the card or the message that is the first of it', () => {
    const early = personalMessage({ id: 'm_1', at: NOW + 24 * HOUR });
    const entries = [user('One', NOW), answer('Yes', NOW + 1), user('Two', NOW + 25 * HOUR), answer('No', NOW)];
    expect(lines([{ id: 's1', part: part(), entries, messages: [early] }])).toEqual([
      {
        before: [
          [0, 'day'],
          [2, 'day', 'card'],
        ],
        after: [],
      },
    ]);
  });

  it('says that a new part starts fresh, but not for a new day', () => {
    const first = { id: 's1', part: part(), entries: [user('One', NOW)], messages: [] };
    const next = (more: Partial<ThreadPart>) =>
      lines([first, { id: 's2', part: part(more), entries: [user('Two', NOW + 1)], messages: [] }])[1]!.before;
    expect(next({ why: 'full' })).toEqual([[0, 'fresh']]);
    expect(next({ why: 'forgot' })).toEqual([[0, 'fresh']]);
    expect(next({ why: 'day' })).toEqual([]);
    expect(next({ why: 'day', closedFiles: ['plan.pdf'] })).toEqual([[0, 'fresh']]);
  });

  it('stands "New since" right above its card, with the time of what is before it', () => {
    const cards = [personalMessage({ id: 'm_1', at: NOW + 5 }), personalMessage({ id: 'm_2', at: NOW + 9 })];
    const parts = [{ id: 's1', part: part(), entries: [user('One', NOW)], messages: cards }];
    expect(lines(parts, 'm_2')[0]!.after).toEqual(['card', 'new', 'card']);
    const line = threadRows(parts, { date, newFrom: 'm_2' })[0]!.after[1];
    expect(line).toEqual({ type: 'new', since: NOW + 5 });
  });
});

describe('a message on its way', () => {
  const entries = [user('One', NOW), answer('Yes', NOW), user('Two', NOW, { note: true })];

  it('is in the stream once the session has a message of the user that it had not', () => {
    const sending = { from: 's1', base: 2 };
    expect(sentAt('s1', entries, sending)).toBe(-1);
    expect(sentAt('s1', [...entries, user('Three', NOW)], sending)).toBe(3);
    expect(sentAt('s2', [user('Three', NOW)], sending)).toBe(0);
  });

  it('finds its "To" line by its place among the messages of the user, notes left out', () => {
    const all = [...entries, user('Three', NOW)];
    expect([...aboutOf(all, { 1: 'How many cables?' })]).toEqual([[3, 'How many cables?']]);
    expect(subjectWords({ question: null, title: 'Take out the bins' })).toBe('Take out the bins');
  });
});

describe('the newest card of a job', () => {
  it('is the last one that proposed it, in whichever part it stands', () => {
    const draft = (call: string, id: string): TranscriptEntry => ({
      kind: 'tool',
      ts: NOW,
      id: call,
      name: 'use_tool',
      title: '',
      status: 'completed',
      input: JSON.stringify({ tool_name: 'mlx_personal__routine_propose', tool_input: {} }),
      output: headLine({ kind: 'draft', job: 'routine', id }),
    });
    const places = newestProposals([
      { sessionId: 's1', entries: [draft('c1', 'j_1'), draft('c2', 'j_2')] },
      { sessionId: 's2', entries: [draft('c1', 'j_1')] },
    ]);
    expect(places.get('j_1')).toEqual({ sessionId: 's2', callId: 'c1' });
    expect(places.get('j_2')).toEqual({ sessionId: 's1', callId: 'c2' });
  });
});
