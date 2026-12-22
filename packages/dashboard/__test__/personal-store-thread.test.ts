import { describe, expect, it } from 'vite-plus/test';

import type { PersonalStore, RunEnd } from '../src/personal/ports.js';
import {
  DAY,
  HOUR,
  MINUTE,
  monitor,
  newJob,
  newMessage,
  newNote,
  newRun,
  session,
  START,
  testStore,
} from './helpers/personal-store.js';

const YEAR = { saidDays: 365 };
const DONE: RunEnd = { at: START, state: 'done', result: 'quiet', why: 'Nothing new.' };

function say(store: PersonalStore, sessionId: string, text: string, at = START, about: string | null = null): number {
  return store.addSaid({ sessionId, who: 'user', at, text, about });
}

describe('the sessions of the thread', () => {
  it('are a chain with one live end, also when the app ended between two calls', () => {
    const { store, moves } = testStore();
    expect(store.currentSession()).toBeNull();
    store.openSession(session('s1', { why: 'first', web: true, closedFiles: ['a.pdf'] }));
    store.openSession(session('s2', { startedAt: START + HOUR }));
    expect(store.session('s1')).toMatchObject({ endedAt: START + HOUR, web: true, closedFiles: ['a.pdf'] });
    expect(store.currentSession()!.sessionId).toBe('s2');
    store.endSession('s2', START + DAY);
    store.endSession('s2', START + 2 * DAY);
    expect(store.session('s2')!.endedAt).toBe(START + DAY);
    expect(store.currentSession()).toBeNull();
    expect(moves()).toEqual(['thread', 'thread', 'thread']);
    store.openSession(session('s2'));
    expect(store.currentSession()).toBeNull();
  });

  it('keep their order when the clock went back, and come in pages', () => {
    const { store } = testStore();
    for (const [i, id] of ['s1', 's2', 's3', 's4'].entries())
      store.openSession(session(id, { startedAt: START - i * DAY }));
    const page = store.sessions(3).map((row) => row.sessionId);
    expect(page).toEqual(['s4', 's3', 's2']);
    expect(store.sessions(3, page[2]).map((row) => row.sessionId)).toEqual(['s1']);
    expect(store.currentSession()!.sessionId).toBe('s4');
  });

  it('keep the time of their last message and their hand-over note without moving a list', () => {
    const { store, moves } = testStore();
    store.openSession(session('s1'));
    moves();
    store.touchSession('s1', START + MINUTE);
    store.setHandover('s1', 'Open: a table for four.', 12);
    expect(store.session('s1')).toMatchObject({
      lastAt: START + MINUTE,
      handover: 'Open: a table for four.',
      handoverSeq: 12,
    });
    expect(moves()).toEqual([]);
  });

  it('take what was said with them, and an answer that comes after is not kept', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'My password book');
    const { id } = store.addNote(newNote('Has a book.', { sessionId: 's1' }), 'agent').note;
    expect(store.findSaid('password', { limit: 9 })).toHaveLength(1);
    expect(store.dropSession('s1')).toBe(true);
    expect(store.dropSession('s1')).toBe(false);
    expect(say(store, 's1', 'The late answer about the password')).toBe(0);
    expect(store.findSaid('password', { limit: 9 })).toEqual([]);
    expect(store.said({ limit: 9, hidden: true })).toEqual([]);
    expect(store.note(id)!.sessionId).toBeNull();
  });
});

describe('what was said', () => {
  it('is read forward from a place, or the last rows of a session', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    const seqs = ['a', 'b', 'c'].map((text) => say(store, 's1', text));
    store.openSession(session('s2'));
    say(store, 's2', 'd');
    const read = (options: Parameters<PersonalStore['said']>[0]): string =>
      store
        .said(options)
        .map((row) => row.text)
        .join('');
    expect(read({ limit: 2 })).toBe('ab');
    expect(read({ limit: 9, after: seqs[1] })).toBe('cd');
    expect(read({ limit: 2, last: true, sessionId: 's1' })).toBe('bc');
    expect(read({ limit: 0 })).toBe('');
    expect(read({ limit: -1 })).toBe('');
  });

  it('moves the thread only when it names what it is about', () => {
    const { store, moves } = testStore();
    store.openSession(session('s1'));
    moves();
    say(store, 's1', 'hello');
    expect(moves()).toEqual([]);
    say(store, 's1', 'L', START, 'Which size?');
    expect(moves()).toEqual(['thread']);
  });

  it('is found on the page newest first, page by page, with the words around the match', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    for (let i = 0; i < 5; i++) say(store, 's1', `Table number ${i} ${'at the window '.repeat(30)}`, START + i);
    say(store, 's1', 'Something else', START + 9);
    const first = store.findSaid('table', { limit: 2 });
    expect(first.map((hit) => hit.at)).toEqual([START + 4, START + 3]);
    expect(first[0].text).toMatch(/^Table number 4 .*…$/);
    expect(store.findSaid('table', { limit: 9, before: first[1].at }).map((hit) => hit.at)).toEqual([
      START + 2,
      START + 1,
      START,
    ]);
    expect(store.findSaid('  ', { limit: 9 })).toEqual([]);
  });

  it('is found also when it came while the search was in memory, and the clock went back', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'first needle', START);
    expect(store.findSaid('needle', { limit: 9 })).toHaveLength(1);
    say(store, 's1', 'second needle', START + 5);
    say(store, 's1', 'third needle', START - HOUR);
    expect(store.findSaid('needle', { limit: 9 }).map((hit) => hit.text)).toEqual([
      'second needle',
      'first needle',
      'third needle',
    ]);
    expect(store.searchSaid('needle', 9)).toHaveLength(3);
  });
});

describe('what stands on a card', () => {
  it('is found with what was said, newest first and page by page, and opens at its message', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'Is there a new router?', START);
    const card = (more: Parameters<typeof newMessage>[0], at: number): string =>
      store.addMessage(newMessage({ title: 'x', text: 'x', ...more }), at).id;
    const inText = card({ text: 'The router costs 120 EUR.' }, START + 1);
    say(store, 's1', 'Take that router.', START + 2);
    const inTitle = card({ title: 'Router prices' }, START + 3);
    const inPoint = card(
      { points: [{ text: 'A router arrived.', actBy: null, jobId: null, source: null, runId: null }] },
      START + 4,
    );
    const inQuestion = card({ question: 'Which router?' }, START + 5);
    const inReport = card({ report: 'Router A, router B.' }, START + 6);
    const pageOf = (before?: number) => store.findSaid('router', { limit: 3, before });
    const first = pageOf();
    expect(first.map((hit) => hit.messageId)).toEqual([inReport, inQuestion, inPoint]);
    const second = pageOf(first.at(-1)!.at);
    expect(second.map((hit) => hit.messageId)).toEqual([inTitle, undefined, inText]);
    expect(second[2]).toEqual({
      sessionId: 's1',
      at: START + 1,
      who: 'agent',
      text: 'x · The router costs 120 EUR.',
      messageId: inText,
    });
    expect(pageOf(second.at(-1)!.at)).toMatchObject([{ who: 'user', text: 'Is there a new router?' }]);
  });

  it('opens the part that it stands in, and is found no more once it is deleted', () => {
    const { store, clock } = testStore();
    store.openSession(session('s1'));
    store.addMessage(newMessage({ text: 'The first needle.' }), START - HOUR);
    store.openSession(session('s2', { startedAt: START + HOUR }));
    store.addMessage(newMessage({ text: 'The second needle.' }), START + 2 * HOUR);
    const parts = (): string[] => store.findSaid('needle', { limit: 9 }).map((hit) => hit.sessionId);
    expect(parts()).toEqual(['s2', 's1']);
    store.trim((clock.now += 366 * DAY), YEAR);
    expect(parts()).toEqual([]);
  });
});

describe('activity', () => {
  it('has runs, notes, quiet looks and events in one list, and nothing that is not over', () => {
    const { store, clock } = testStore();
    const job = store.addJob(monitor());
    const end = (slot: string, at: number, result: RunEnd['result']): void => {
      const run = store.claimRun(newRun(job.id, slot, { kind: 'monitor', title: 'GPU prices' }))!;
      store.finishRun(run.id, { ...DONE, at, result, why: `It is ${result}.` });
    };
    end('a', START + 1, 'told');
    end('b', START + 2, 'quiet');
    end('c', START + 3, 'failed');
    end('d', START + 4, 'missed');
    end('e', START + 5, 'cancelled');
    store.claimRun(newRun(job.id, 'f'));
    clock.now = START + 6;
    store.addNote(newNote('Likes tea.'), 'writer');
    store.noteLook(job.id, { at: START + 7, day: '2026-12-22', seen: '', nextAt: 0 });
    store.noteLook(job.id, { at: START + 8, day: '2026-12-22', seen: '', nextAt: 0 });
    store.addEvent({ at: START + 9, title: 'Paused', detail: 'Until 14:00.' });
    const times = (filter?: Parameters<PersonalStore['activity']>[0]['filter']): number[] =>
      store.activity({ limit: 20, filter }).map((item) => item.at - START);
    expect(times()).toEqual([9, 8, 6, 5, 4, 3, 2, 1]);
    expect([times('told'), times('quiet'), times('failed'), times('memory')]).toEqual([[1], [8, 2], [4, 3], [6]]);
    const [event, looks, note] = store.activity({ limit: 3 });
    expect(event).toMatchObject({ id: 'event:1', type: 'event', title: 'Paused', detail: 'Until 14:00.' });
    expect(looks).toMatchObject({
      id: `looks:${job.id}:2026-12-22`,
      title: 'GPU prices',
      detail: 'Looked 2 times, nothing new.',
      looks: { jobId: job.id, count: 2 },
    });
    expect(note).toMatchObject({ id: 'note:1', detail: 'Likes tea.', change: { op: 'add', by: 'writer' } });
    store.deleteJob(job.id);
    expect(store.activity({ limit: 20, filter: 'quiet' }).map((item) => item.type)).toEqual(['run']);
  });

  it('loses nothing between two pages when many things have one time', () => {
    const { store, clock } = testStore();
    for (let i = 0; i < 30; i++) {
      if (i === 5 || i === 25) clock.now += 1;
      store.addNote(newNote(`Note ${i}`), 'tidy');
      if (i % 5 === 0) store.addEvent({ at: clock.now, title: `Event ${i}`, detail: '' });
    }
    const all = store.activity({ limit: 100 }).map((item) => item.id);
    const paged: string[] = [];
    for (let before: number | undefined; ;) {
      const page = store.activity({ limit: 7, before });
      if (page.length === 0) break;
      paged.push(...page.map((item) => item.id));
      before = page.at(-1)!.at;
    }
    expect(all).toHaveLength(36);
    expect(paged).toEqual(all);
  });
});

describe('trim', () => {
  it('keeps each thing its time and no longer', () => {
    const { store } = testStore();
    store.openSession(session('s-old'));
    say(store, 's-old', 'an old word');
    store.addMessage(newMessage(), START);
    const ended = store.addJob(newJob({ kind: 'reminder', state: 'ended' })).id;
    const watch = store.addJob(monitor()).id;
    const draft = store.addJob(newJob({ state: 'draft' })).id;
    const run = store.claimRun(newRun(watch, 'a', { kind: 'monitor' }))!.id;
    store.startRun(run, { at: START, sessionId: 's-run', model: 'm' });
    store.finishRun(run, DONE, { message: newMessage({ jobId: watch }) });
    const open = store.claimRun(newRun(watch, 'b', { kind: 'monitor' }))!.id;
    store.noteLook(watch, { at: START, day: '2026-12-22', seen: '', nextAt: 0 });
    store.addEvent({ at: START, title: 'x', detail: '' });
    const plan = store.addNote(newNote('Flight.', { kind: 'plan' }), 'agent').note.id;
    const change = store.endNote(plan, 'tidy')!;
    store.addNote(newNote('Stays.'), 'person');
    store.openSession(session('s-new', { startedAt: START + 300 * DAY }));

    store.trim(START + 14 * DAY - 1, YEAR);
    expect(store.job(draft)!.state).toBe('draft');
    store.trim(START + 14 * DAY, YEAR);
    expect(store.job(draft)!.state).toBe('ended');

    store.trim(START + 30 * DAY - 1, YEAR);
    expect(store.noteChanges({ limit: 9 })).toHaveLength(3);
    store.trim(START + 30 * DAY, YEAR);
    expect(store.noteChanges({ limit: 9 })).toEqual([]);
    expect(store.undoChange(change.id)).toBeNull();
    expect(store.notes().map((note) => note.text)).toEqual(['Stays.']);

    expect(store.trim(START + 90 * DAY - 1, YEAR).sessions).toEqual([]);
    expect([store.job(ended), store.run(run)].includes(null)).toBe(false);
    expect(store.trim(START + 90 * DAY, YEAR).sessions).toEqual(['s-run']);
    expect([store.job(ended), store.run(run)]).toEqual([null, null]);
    expect(store.job(watch)).not.toBeNull();
    expect(store.run(open)!.state).toBe('waiting');
    expect(store.activity({ limit: 9 })).toEqual([]);
    expect(store.message('m_2')).toMatchObject({ jobId: watch, runId: null });

    store.trim(START + 365 * DAY - 1, YEAR);
    expect(store.said({ limit: 9 })).toHaveLength(1);
    expect(store.trim(START + 365 * DAY, YEAR).sessions).toEqual(['s-old']);
    expect(store.said({ limit: 9 })).toEqual([]);
    expect(store.messages({ limit: 9 })).toEqual([]);
    expect(store.sessions(9).map((row) => row.sessionId)).toEqual(['s-new']);
  });

  it('with Learn off keeps what was said 30 days, and the conversation itself a year', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'old');
    store.setHandover('s1', 'About the old.', 1);
    store.trim(START + 31 * DAY, { saidDays: 30 });
    expect(store.said({ limit: 9 })).toEqual([]);
    expect(store.session('s1')).toMatchObject({ handover: null });
  });

  it('names a session once more the next day, in case the app ended before its files were gone', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    store.dropSession('s1');
    const told = [1, 2, 3].map((day) => store.trim(START + day * DAY, YEAR).sessions);
    expect(told).toEqual([['s1'], ['s1'], []]);
  });

  it('that finds nothing moves no list', () => {
    const { store, moves } = testStore();
    store.addNote(newNote('Stays.'), 'person');
    moves();
    store.trim(START + HOUR, YEAR);
    expect(moves()).toEqual([]);
  });
});

describe('reset', () => {
  function full(store: PersonalStore): void {
    store.openSession(session('s1', { noteIds: ['n_1'] }));
    say(store, 's1', 'the word Rumpelstilzchen');
    store.setHandover('s1', 'Rumpelstilzchen', 1);
    store.forgetNote(store.addNote(newNote('Forgotten Rumpelstilzchen.'), 'agent').note.id, 'person');
    store.addNote(newNote('Rumpelstilzchen.'), 'agent');
    const job = store.addJob(newJob()).id;
    const run = store.claimRun(newRun(job, 'a'))!.id;
    store.startRun(run, { at: START, sessionId: 's-run', model: 'm' });
    store.finishRun(run, DONE, {
      message: newMessage({ jobId: job }),
      brief: [{ text: 'x', actBy: null, sources: [], jobId: job }],
    });
    store.noteLook(job, { at: START, day: '2026-12-22', seen: '', nextAt: 0 });
    store.addEvent({ at: START, title: 'x', detail: '' });
    store.setMeta('writer', '1');
  }

  it('of the memory leaves the jobs and the conversation, and no word of the notes in the files', async () => {
    const { store, moves, dir } = testStore();
    full(store);
    store.findSaid('word', { limit: 1 });
    moves();
    expect(store.reset('memory')).toEqual({ sessions: [] });
    expect(moves()).toEqual(['activity notes thread']);
    expect([store.notes(), store.noteChanges({ limit: 9 }), store.said({ limit: 9, hidden: true })]).toEqual([
      [],
      [],
      [],
    ]);
    expect(store.findSaid('word', { limit: 1 })).toEqual([]);
    expect(store.session('s1')).toMatchObject({ handover: null, noteIds: [], endedAt: START });
    expect([store.jobs().length, store.messages({ limit: 9 }).length]).toEqual([1, 1]);
    const { readdirSync, readFileSync } = await import('node:fs');
    for (const name of readdirSync(dir)) {
      expect(readFileSync(`${dir}/${name}`).includes('Rumpelstilzchen')).toBe(false);
    }
  });

  it('of everything names every session, empties the file and never gives an id again', async () => {
    const { store, moves, dir } = testStore();
    full(store);
    for (let i = 0; i < 400; i++) store.addNote(newNote(`Note ${i} ${'word '.repeat(80)}`), 'person');
    moves();
    expect(store.reset('all').sessions.sort()).toEqual(['s-run', 's1']);
    expect(moves()).toEqual(['activity jobs messages notes thread']);
    expect([store.notes(), store.jobs(), store.messages({ limit: 9 }), store.sessions(9), store.briefItems()]).toEqual([
      [],
      [],
      [],
      [],
      [],
    ]);
    expect([store.activity({ limit: 9 }), store.meta('writer'), store.openRuns()]).toEqual([[], null, []]);
    const { statSync } = await import('node:fs');
    expect(statSync(`${dir}/personal.sqlite`).size).toBeLessThan(200_000);
    expect(statSync(`${dir}/personal.sqlite-wal`).size).toBe(0);
    expect(store.addJob(newJob()).id).toBe('j_2');
    expect(store.addMessage(newMessage(), START).id).toBe('m_2');
  });
});
