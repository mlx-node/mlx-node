import { readdirSync, readFileSync } from 'node:fs';

import { describe, expect, it } from 'vite-plus/test';

import type { PersonalStore } from '../src/personal/ports.js';
import { DAY, HOUR, MINUTE, newJob, newNote, session, START, testStore } from './helpers/personal-store.js';

let said = 0;
const say = (store: PersonalStore, sessionId: string, text: string, who: 'user' | 'agent' = 'user'): number =>
  store.addSaid({ sessionId, who, at: START + said++, text, about: null });

const texts = (store: PersonalStore): string[] => store.notes().map((note) => note.text);

describe('notes', () => {
  it('come in the order the agent needs them: rules, pinned ones, then by use', () => {
    const { store, clock } = testStore();
    const add = (text: string, more = {}): string => {
      clock.now += MINUTE;
      return store.addNote(newNote(text, more), 'person').note.id;
    };
    const fact = add('An old fact.');
    add('Always German.', { kind: 'rule' });
    add('A pinned one.', { pinned: true });
    add('A new fact.');
    add('Never call before nine.', { kind: 'rule' });
    expect(texts(store)).toEqual([
      'Never call before nine.',
      'Always German.',
      'A pinned one.',
      'A new fact.',
      'An old fact.',
    ]);
    store.usedNotes([fact, 'n_99', 'x'], clock.now + MINUTE);
    expect(texts(store).slice(3)).toEqual(['An old fact.', 'A new fact.']);
  });

  it('are found by every word on the page, and by the best words for the agent', () => {
    const { store } = testStore();
    store.addNote(
      newNote('Lena is allergic to nuts.', { kind: 'person', quote: 'my daughter cannot eat peanuts' }),
      'agent',
    );
    store.addNote(newNote('The user likes short answers.', { kind: 'preference' }), 'writer');
    store.addNote(newNote('對花生過敏', { kind: 'fact' }), 'writer');
    expect(store.notes({ query: 'len nut' }).map((note) => note.id)).toEqual(['n_1']);
    expect(store.notes({ query: 'daughter' }).map((note) => note.id)).toEqual(['n_1']);
    expect(store.notes({ query: 'nuts', kind: 'preference' })).toEqual([]);
    expect(store.notes({ query: ' ' })).toHaveLength(3);
    expect(store.searchNotes('what can the daughter of the user not eat?', 5)[0].id).toBe('n_1');
    expect(store.searchNotes('花生', 5).map((note) => note.id)).toEqual(['n_3']);
    expect(store.searchNotes('zebra', 5)).toEqual([]);
  });

  it('know what the agent has in the newest session', () => {
    const { store, moves } = testStore();
    const { id } = store.addNote(newNote('One.'), 'person').note;
    store.openSession(session('s1', { noteIds: [id] }));
    expect(store.note(id)!.inPrompt).toBe(true);
    moves();
    store.openSession(session('s2'));
    expect(moves()).toEqual(['notes thread']);
    expect(store.note(id)!.inPrompt).toBe(false);
  });

  it('never give a number again', () => {
    const { store, clock } = testStore();
    const id = store.addNote(newNote('One.'), 'person').note.id;
    store.forgetNote(id, 'person');
    store.trim((clock.now += 2 * DAY), { saidDays: 365 });
    expect(store.addNote(newNote('Two.'), 'person').note.id).toBe('n_2');
    store.reset('all');
    expect(store.addNote(newNote('Three.'), 'person').note.id).toBe('n_3');
  });

  it('do not take an id that is none', () => {
    const { store } = testStore();
    store.addNote(newNote('One.'), 'person');
    for (const id of ['', '1', 'n_', 'n_0', 'n_01', 'n_1 ', 'n_1.0', 'j_1', 'n_1e0', `n_${'9'.repeat(30)}`]) {
      expect([id, store.note(id), store.forgetNote(id, 'agent')]).toEqual([id, null, null]);
    }
  });
});

describe('an edit', () => {
  it('keeps the text before it, and the day of the words when only the pin moved', () => {
    const { store, clock } = testStore();
    const { id } = store.addNote(newNote('Lives in Berlin.', { quote: 'I live in Berlin' }), 'agent').note;
    clock.now += DAY;
    const pinned = store.editNote(id, { pinned: true }, 'person')!;
    expect(pinned.note).toMatchObject({ pinned: true, updatedAt: START, by: 'agent' });
    const edited = store.editNote(id, { text: 'Lives in Hamburg.' }, 'person')!;
    expect(edited.note).toMatchObject({
      text: 'Lives in Hamburg.',
      updatedAt: START + DAY,
      by: 'person',
      pinned: true,
    });
    expect(edited.change).toMatchObject({ op: 'edit', before: 'Lives in Berlin.', text: 'Lives in Hamburg.' });
  });

  it('that changes nothing writes nothing', () => {
    const { store, moves } = testStore();
    const { note, change } = store.addNote(newNote('Lives in Berlin.'), 'agent');
    moves();
    expect(store.editNote(note.id, { text: 'Lives in Berlin.', kind: 'fact' }, 'person')).toEqual({ note, change });
    expect(moves()).toEqual([]);
    expect(store.noteChanges({ limit: 9 })).toHaveLength(1);
  });

  it('with new words of the user belongs to the session they were typed in', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    const { id } = store.addNote(
      newNote('Lives in Berlin.', { quote: 'I live in Berlin', sessionId: 's1' }),
      'agent',
    ).note;
    store.openSession(session('s2'));
    const patch = { text: 'Lives in Hamburg.', quote: 'I moved to Hamburg' };
    expect(store.editNote(id, patch, 'agent')!.note.sessionId).toBe('s2');
    store.undoChange(2);
    expect(store.note(id)).toMatchObject({ sessionId: 's1', quote: 'I live in Berlin' });
  });
});

describe('forget', () => {
  it('takes the typed sentence out of search, the writer and the next session at once', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'By the way, I’m allergic to NUTS. What can I cook?');
    say(store, 's1', 'Noted. With your allergy to nuts I would cook pasta.', 'agent');
    say(store, 's1', 'Thanks, and are there nuts in pesto?');
    const note = newNote('The user is allergic to nuts.', { quote: "I'm allergic to nuts", sessionId: 's1' });
    const { id } = store.addNote(note, 'agent').note;
    const change = store.forgetNote(id, 'person')!;
    expect(change).toMatchObject({ op: 'forget', text: 'The user is allergic to nuts.' });
    expect(store.note(id)).toBeNull();
    expect(store.searchNotes('nuts', 5)).toEqual([]);
    expect(store.findSaid('allerg', { limit: 9 })).toEqual([]);
    expect(store.said({ limit: 9 }).map((row) => row.seq)).toEqual([3]);
    expect(store.said({ limit: 9, hidden: true }).map((row) => row.hidden)).toEqual([true, true, false]);
  });

  it('hides an answer that says all of the note, in another session too', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'I have gluten intolerance, remember that');
    store.openSession(session('s2'));
    say(store, 's2', 'Lena can have the soup. For gluten she has an intolerance, so no bread.', 'agent');
    say(store, 's2', 'What is gluten, and who is Lena?');
    const note = newNote('Lena has a gluten intolerance.', { quote: 'I have gluten intolerance', sessionId: 's1' });
    store.forgetNote(store.addNote(note, 'agent').note.id, 'agent');
    expect(store.searchSaid('gluten', 9).map((row) => row.seq)).toEqual([3]);
  });

  it('hides an answer that tells of the note in a session that had it, also in fewer words', () => {
    const { store, clock } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'I am allergic to nuts');
    const note = newNote('Allergic to nuts.', { quote: 'I am allergic to nuts', sessionId: 's1' });
    const { id } = store.addNote(note, 'agent').note;
    clock.now += DAY;
    store.openSession(session('s2', { startedAt: clock.now, noteIds: [id] }));
    say(store, 's2', 'What cake can I bake?');
    say(store, 's2', 'Something without nuts, because of your nut allergy: a lemon cake.', 'agent');
    say(store, 's2', 'Where can I buy nuts for the squirrels?');
    clock.now += DAY;
    store.openSession(session('s3', { startedAt: clock.now }));
    say(store, 's3', 'A nut allergy is more frequent in children.', 'agent');
    const change = store.forgetNote(id, 'person')!;
    expect(store.searchSaid('nut allergy', 9).map((row) => row.sessionId)).toEqual(['s3']);
    expect(store.said({ sessionId: 's2', limit: 9 }).map((row) => row.who)).toEqual(['user', 'user']);
    store.undoChange(change.id);
    expect(store.said({ sessionId: 's2', limit: 9 })).toHaveLength(3);
  });

  it('knows the session that was open when a note was made by hand', () => {
    const { store, clock } = testStore();
    store.openSession(session('s1'));
    const { id } = store.addNote(newNote('Vegetarian.'), 'person').note;
    say(store, 's1', 'What can I cook?');
    say(store, 's1', 'As you are vegetarian: a mushroom risotto.', 'agent');
    say(store, 's1', 'My guest is vegetarian too');
    store.touchSession('s1', (clock.now += HOUR));
    store.forgetNote(id, 'person');
    // One word that the user typed can be about anybody.
    expect(store.said({ limit: 9 }).map((row) => row.text)).toEqual(['What can I cook?', 'My guest is vegetarian too']);
  });

  it('hides the message that asked for it with the same change', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    const { id } = store.addNote(newNote('The user is vegetarian.', { quote: "I'm vegetarian" }), 'agent').note;
    store.openSession(session('s2'));
    const asked = say(store, 's2', 'Drop what you know about my diet');
    const change = store.forgetNote(id, 'agent', undefined, [asked])!;
    expect(store.said({ limit: 9 })).toEqual([]);
    store.undoChange(change.id);
    expect(store.said({ limit: 9 }).map((row) => row.seq)).toEqual([asked]);
  });

  it('with a short quote touches only the session it is from', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'Nuts!');
    store.openSession(session('s2'));
    say(store, 's2', 'The tool for the nuts on the wheel');
    const { id } = store.addNote(newNote('Allergic to nuts.', { quote: 'Nuts', sessionId: 's1' }), 'agent').note;
    store.forgetNote(id, 'person');
    expect(store.said({ limit: 9 }).map((row) => row.sessionId)).toEqual(['s2']);
  });

  it('takes the answer that confirms it, and no later one', () => {
    const { store, clock } = testStore();
    store.openSession(session('s1'));
    const tell = (who: 'user' | 'agent', text: string): number =>
      store.addSaid({ sessionId: 's1', who, at: (clock.now += MINUTE), text, about: null });
    const { id } = store.addNote(newNote('Allergic to nuts.'), 'agent').note;
    tell('user', 'forget the thing with the nuts');
    const change = store.forgetNote(id, 'agent')!;
    const confirms = tell('agent', 'Done. Your nut allergy is not in my notes any more.');
    tell('user', 'and who sells allergy tests?');
    const later = tell('agent', 'A pharmacy sells allergy tests.');
    expect(store.searchSaid('allergy', 9).map((row) => row.seq)).toEqual([later, later - 1]);
    store.undoChange(change.id);
    expect(store.findSaid('allergy', { limit: 9 })).toHaveLength(3);
    expect(store.said({ limit: 9 }).map((row) => row.seq)).toContain(confirms);
  });

  it('leaves an answer about something else that ends in the same turn', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'What is the weather in Graz?');
    store.forgetNote(store.addNote(newNote('Allergic to nuts.'), 'agent').note.id, 'person');
    say(store, 's1', 'Sunny, eight degrees.', 'agent');
    expect(store.said({ limit: 9 })).toHaveLength(2);
  });

  it('knows a quote that was made of two short messages, and one that was cut', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'my flight is LH 400');
    say(store, 's1', 'on Friday');
    const long = `I was born in Graz and ${'then I moved to another town and '.repeat(20)}that is it`;
    say(store, 's1', long);
    const joined = newNote('Flight LH 400 on Friday.', { quote: 'my flight is LH 400\non Friday', sessionId: 's1' });
    store.forgetNote(store.addNote(joined, 'agent').note.id, 'person');
    expect(store.said({ limit: 9 }).map((row) => row.seq)).toEqual([3]);
    const cut = newNote('Born in Graz.', { quote: `${long.slice(0, 497)}…`, sessionId: null });
    store.forgetNote(store.addNote(cut, 'writer').note.id, 'person');
    expect(store.said({ limit: 9 })).toEqual([]);
  });

  it('hides the words the note had before its edits', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'I work at Example Corporation');
    say(store, 's1', 'I work at Sample Industries now');
    const first = newNote('Works at Example Corporation.', { quote: 'I work at Example Corporation', sessionId: 's1' });
    const { id } = store.addNote(first, 'agent').note;
    store.editNote(id, { text: 'Works at Sample Industries.', quote: 'I work at Sample Industries now' }, 'agent');
    store.forgetNote(id, 'person');
    expect(store.said({ limit: 9 })).toEqual([]);
  });

  it('drops the hand-over notes written after the sentence and keeps the one before it', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    const before = say(store, 's1', 'What is the weather in Graz?');
    store.setHandover('s1', 'Asked about the weather.', before);
    store.openSession(session('s2'));
    const typed = say(store, 's2', 'I take medicine for my heart');
    store.setHandover('s2', 'Open: a question about a drug.', typed);
    const note = newNote('Takes medicine for the heart.', { quote: 'I take medicine for my heart', sessionId: 's2' });
    const { id } = store.addNote(note, 'agent').note;
    const change = store.forgetNote(id, 'person')!;
    expect(store.session('s1')!.handover).toBe('Asked about the weather.');
    expect(store.session('s2')).toMatchObject({ handover: null, handoverSeq: null });
    store.undoChange(change.id);
    expect(store.session('s2')).toMatchObject({ handover: 'Open: a question about a drug.', handoverSeq: typed });
    expect(store.said({ sessionId: 's2', limit: 9 })).toHaveLength(1);
    expect(store.findSaid('medicine', { limit: 9 })).toHaveLength(1);
  });

  it('leaves a row hidden while a second forgotten note holds it', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'My son Max is five and my wife Anna is a doctor');
    const add = (text: string, quote: string): string =>
      store.addNote(newNote(text, { quote, sessionId: 's1' }), 'agent').note.id;
    const son = store.forgetNote(add('Max is five.', 'My son Max is five'), 'person')!;
    const wife = store.forgetNote(add('Anna is a doctor.', 'my wife Anna is a doctor'), 'person')!;
    store.undoChange(son.id);
    expect(store.said({ limit: 9 })).toEqual([]);
    store.undoChange(wife.id);
    expect(store.said({ limit: 9 })).toHaveLength(1);
  });

  it('is real after a day: note, changes and sentence are gone, from the file too', () => {
    const test = testStore();
    const { store, clock } = test;
    store.openSession(session('s1'));
    say(store, 's1', 'My secret word is Rumpelstilzchen');
    say(store, 's1', 'And the weather?');
    const note = newNote('The word is Rumpelstilzchen.', {
      quote: 'My secret word is Rumpelstilzchen',
      sessionId: 's1',
    });
    const { id } = store.addNote(note, 'agent').note;
    store.editNote(id, { text: 'The secret word is Rumpelstilzchen.' }, 'person');
    const change = store.forgetNote(id, 'person')!;
    store.trim(clock.now + DAY - 1, { saidDays: 365 });
    expect(store.said({ limit: 9, hidden: true })).toHaveLength(2);
    store.trim(clock.now + DAY, { saidDays: 365 });
    expect(store.said({ limit: 9, hidden: true }).map((row) => row.text)).toEqual(['And the weather?']);
    expect(store.noteChanges({ limit: 9 })).toMatchObject([{ id: change.id, op: 'forget', text: '', before: null }]);
    expect(store.undoChange(change.id)).toBeNull();
    for (const name of readdirSync(test.dir)) {
      expect(readFileSync(`${test.dir}/${name}`).includes('Rumpelstilzchen')).toBe(false);
    }
  });

  it('is real without the trim of the day too, with a deleted job, and nothing else goes', () => {
    const { store, clock, dir } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'My secret word is Rumpelstilzchen');
    const quote = 'My secret word is Rumpelstilzchen';
    const { id } = store.addNote(newNote('Rumpelstilzchen.', { quote, sessionId: 's1' }), 'agent').note;
    store.endNote(store.addNote(newNote('An old plan.'), 'agent').note.id, 'tidy');
    const job = store.addJob(newJob()).id;
    store.forgetNote(id, 'person');
    store.deleteJob(job);
    store.dropDeleted(clock.now + DAY - 1);
    expect(store.restoreJob(job)).not.toBeNull();
    store.deleteJob(job);
    store.dropDeleted(clock.now + DAY);
    expect(store.restoreJob(job)).toBeNull();
    expect(store.said({ limit: 9, hidden: true })).toEqual([]);
    expect(store.noteChanges({ limit: 9 }).map((change) => [change.op, change.text])).toEqual([
      ['forget', ''],
      ['end', 'An old plan.'],
      ['add', 'An old plan.'],
    ]);
    for (const name of readdirSync(dir)) {
      expect(readFileSync(`${dir}/${name}`).includes('Rumpelstilzchen')).toBe(false);
    }
  });

  it('is real too when the clock was a year ahead at that time', () => {
    const { store, clock } = testStore();
    clock.now += 365 * DAY;
    store.forgetNote(store.addNote(newNote('One.'), 'person').note.id, 'person');
    clock.now = START;
    store.trim(clock.now, { saidDays: 365 });
    expect(store.noteChanges({ limit: 9 }).map((change) => change.text)).toEqual(['']);
  });
});

describe('undo', () => {
  it('of a new note forgets it, so the writer does not find the sentence again', () => {
    const { store } = testStore();
    store.openSession(session('s1'));
    say(store, 's1', 'I am a vegetarian');
    const { note, change } = store.addNote(
      newNote('Vegetarian.', { quote: 'I am a vegetarian', sessionId: 's1' }),
      'agent',
    );
    expect(store.undoChange(change.id)).toBe('gone');
    expect(store.note(note.id)).toBeNull();
    expect(store.said({ limit: 9 })).toEqual([]);
    expect(store.undoChange(change.id)).toBeNull();
  });

  it('goes back step by step, and a later change is in the way', () => {
    const { store } = testStore();
    const { id } = store.addNote(newNote('A.'), 'agent').note;
    store.editNote(id, { text: 'B.' }, 'person');
    store.editNote(id, { text: 'C.', pinned: true }, 'person');
    expect(store.undoChange(2)).toBe('stale');
    expect(store.undoChange(3)).toMatchObject({ text: 'B.', pinned: false });
    expect(store.undoChange(2)).toMatchObject({ text: 'A.' });
    expect(store.undoChange(1)).toBe('gone');
    expect(store.undoChange(99)).toBeNull();
  });

  it('is offered where it works, and nowhere else', () => {
    const { store } = testStore();
    const { id } = store.addNote(newNote('A.'), 'agent').note;
    store.editNote(id, { text: 'B.' }, 'person');
    store.editNote(id, { text: 'C.' }, 'person');
    const offered = (): number[] =>
      store
        .noteChanges({ limit: 9 })
        .filter((change) => change.canUndo)
        .map((change) => change.id);
    expect(offered()).toEqual([3]);
    expect([store.undoChange(1), store.undoChange(2)]).toEqual(['stale', 'stale']);
    store.undoChange(3);
    // The change before it can go back again, and the way back itself too.
    expect(offered()).toEqual([4, 2]);
    store.forgetNote(id, 'person');
    expect(offered()).toEqual([5]);
    store.undoChange(5);
    expect(store.note(id)?.text).toBe('B.');
  });

  it('can be taken back too, and then counts as a change again', () => {
    const { store } = testStore();
    const { id } = store.addNote(newNote('A.'), 'agent').note;
    store.editNote(id, { text: 'B.' }, 'person');
    store.undoChange(2);
    const [back] = store.noteChanges({ limit: 1 });
    expect(back).toMatchObject({ op: 'edit', text: 'A.', before: 'B.', undone: false });
    expect(store.undoChange(back.id)).toMatchObject({ text: 'B.' });
    expect(store.undoChange(1)).toBe('stale');
    expect(store.undoChange(2)).toMatchObject({ text: 'A.' });
    expect(store.undoChange(1)).toBe('gone');
  });

  it('brings back an ended note, and shows the change by its time', () => {
    const { store, clock } = testStore();
    const { id } = store.addNote(newNote('Flight on Friday.', { kind: 'plan' }), 'agent').note;
    const ended = store.endNote(id, 'tidy')!;
    expect(texts(store)).toEqual([]);
    clock.now += HOUR;
    expect(store.undoChange(ended.id)).toMatchObject({ id, text: 'Flight on Friday.' });
    expect(store.noteChanges({ limit: 9, since: clock.now })).toMatchObject([{ op: 'restore', by: 'person' }]);
    expect(store.noteChanges({ limit: 9, before: 3 }).map((change) => [change.op, change.undone])).toEqual([
      ['end', true],
      ['add', false],
    ]);
  });

  it('brings back a double that a tidy merged away, and takes that back too', () => {
    const { store } = testStore();
    const { id } = store.addNote(newNote('Likes tea.'), 'writer').note;
    const merged = store.endNote(id, 'tidy', 'night', 'merge')!;
    expect(merged).toMatchObject({ op: 'merge', text: 'Likes tea.', before: null, canUndo: true });
    expect(store.undoChange(merged.id)).toMatchObject({ id, text: 'Likes tea.' });
    const [back] = store.noteChanges({ limit: 1 });
    expect(store.undoChange(back!.id)).toBe('gone');
    expect(texts(store)).toEqual([]);
  });

  it('of one night takes back what nobody touched since, in one write', () => {
    const { store, moves } = testStore();
    const ids = ['Likes tea.', 'Likes green tea.', 'Has a cat.', 'The cat is Mia.'].map(
      (text) => store.addNote(newNote(text), 'writer').note.id,
    );
    store.editNote(ids[1], { text: 'Likes tea, green above all.' }, 'tidy', 'night');
    store.endNote(ids[0], 'tidy', 'night', 'merge');
    store.editNote(ids[2], { text: 'Has a cat, Mia.' }, 'tidy', 'night');
    store.endNote(ids[3], 'tidy', 'night');
    store.editNote(ids[2], { text: 'Has two cats.' }, 'person');
    expect(
      store
        .noteChanges({ limit: 9 })
        .map((change) => change.op)
        .slice(0, 5),
    ).toEqual(['edit', 'end', 'edit', 'merge', 'edit']);
    moves();
    expect(store.undoBatch('night')).toBe(3);
    expect(moves()).toEqual(['activity notes']);
    expect(texts(store).sort()).toEqual(['Has two cats.', 'Likes green tea.', 'Likes tea.', 'The cat is Mia.']);
    expect(store.undoBatch('night')).toBe(0);
  });
});
