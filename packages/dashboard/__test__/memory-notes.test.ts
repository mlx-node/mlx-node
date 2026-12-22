/**
 * The parts of the Memory page: groups, search, a row that turns into its editor, the add row, the pill in the thread
 * and the list of what was learned lately.
 *
 * @vitest-environment happy-dom
 */
import { act, createElement, useState, type ReactElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { NoteChange } from '../src/personal/types.js';
import { MemoryAddRow, type NoteDraft } from '../ui/src/components/arc-x/memory-notes/memory-add.js';
import {
  MemoryGroups,
  type MemoryArrival,
  type MemoryDraft,
  type MemoryGroupsProps,
} from '../ui/src/components/arc-x/memory-notes/memory-groups.js';
import { MemoryLearned, type MemoryChange } from '../ui/src/components/arc-x/memory-notes/memory-learned.js';
import { matchesWords, searchWords } from '../ui/src/components/arc-x/memory-notes/memory-parts.js';
import { MemoryPill } from '../ui/src/components/arc-x/memory-notes/memory-pill.js';
import type { MemoryNote } from '../ui/src/components/arc-x/memory-notes/memory-row.js';
import { MemoryLearn, MemoryToolbar } from '../ui/src/components/arc-x/memory-notes/memory-toolbar.js';
import { MEMORY_KINDS } from '../ui/src/components/arc-x/memory-notes/memory-words.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { allByRole, byLabel, byRole, skipAnimations, waitFor } from './render.js';

skipAnimations(true);

type Kind = (typeof MEMORY_KINDS)[number]['id'];

const DAY = new Date(2026, 10, 3, 9, 30).getTime();

function note(id: string, over: Partial<MemoryNote<Kind>> = {}): MemoryNote<Kind> {
  return {
    id,
    kind: 'fact',
    text: `Fact ${id}`,
    quote: null,
    by: 'writer',
    createdAt: DAY,
    updatedAt: DAY,
    expiresAt: null,
    pinned: false,
    inPrompt: false,
    ...over,
  };
}

const NOTES = [
  note('rule', { kind: 'rule', text: 'Never send mail before 9', by: 'person' }),
  note('pref', { kind: 'preference', text: 'Likes short answers', quote: 'keep it short please', pinned: true }),
  note('flat', { text: 'Lives in Vienna', inPrompt: true }),
  note('trip', { kind: 'plan', text: 'Flight to Oslo', expiresAt: new Date(2027, 0, 5).getTime() }),
];

const onEdit = vi.fn<MemoryGroupsProps<Kind>['onEdit']>();
const onDelete = vi.fn<(id: string) => void>();
const onPin = vi.fn<(id: string, pinned: boolean) => void>();
/** The kind an edit moves its note to. */
let moveTo: Kind | null = null;
let setProps: (next: Partial<MemoryGroupsProps<Kind>>) => void = () => undefined;

/** A page that holds the notes, as the real one does. */
function Page(initial: Partial<MemoryGroupsProps<Kind>>): ReactElement {
  const [props, set] = useState(initial);
  setProps = (next) => act(() => set((current) => ({ ...current, ...next })));
  const notes = props.notes ?? NOTES;
  return createElement(MemoryGroups<Kind>, {
    kinds: MEMORY_KINDS,
    ...props,
    notes,
    onEdit: async (id, edit) => {
      await onEdit(id, edit);
      const saved = { ...edit, ...(moveTo === null ? {} : { kind: moveTo }) };
      set((current) => ({ ...current, notes: notes.map((each) => (each.id === id ? { ...each, ...saved } : each)) }));
    },
    onPin,
    onDelete: (id) => {
      onDelete(id);
      set((current) => ({ ...current, notes: (current.notes ?? NOTES).filter((each) => each.id !== id) }));
    },
  });
}

const click = (element: HTMLElement | null): void => {
  if (element === null) throw new Error('nothing to click');
  act(() => {
    element.focus();
    element.click();
  });
};
const type = (field: HTMLInputElement | HTMLTextAreaElement | null, value: string): void => {
  if (field === null) throw new Error('no field');
  const proto = field instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  act(() => {
    Object.getOwnPropertyDescriptor(proto, 'value')?.set?.call(field, value);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
};
const press = (target: Element, key: string, init: KeyboardEventInit = {}): void =>
  act(() => void target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init })));
/** What is leaving is inert, and gone a moment later. */
const stays = (element: HTMLElement): boolean => element.closest('[inert]') === null;
const rows = (page: HTMLElement): string[] =>
  [...page.querySelectorAll<HTMLElement>('li[data-note]')].filter(stays).map((row) => row.dataset.note ?? '');
const groupsShown = (page: HTMLElement): string[] =>
  allByRole(page, 'heading')
    .filter(stays)
    .map((heading) => heading.textContent ?? '');
const editor = (page: HTMLElement): HTMLTextAreaElement | null =>
  [...page.querySelectorAll('textarea')].find(stays) ?? null;
const settle = (): Promise<void> => act(async () => void (await new Promise((resolve) => setTimeout(resolve, 0))));

beforeEach(() => {
  onEdit.mockResolvedValue(undefined);
  moveTo = null;
});

afterEach(async () => {
  vi.useRealTimers();
  await settle();
  unmountAll();
  vi.resetAllMocks();
});

describe('search', () => {
  it('wants every word, in any order, in the text or the quote', () => {
    expect(matchesWords(['Likes short answers', 'keep it SHORT'], searchWords('  answers keep '))).toBe(true);
    expect(matchesWords(['Likes short answers', null], searchWords('answers long'))).toBe(false);
    expect(matchesWords(['anything'], searchWords('   '))).toBe(true);
  });

  it('marks what matched, with letters whose lower case is longer', () => {
    const page = mount(createElement(Page, { notes: [note('tr', { text: 'İzmir and izmir' })], query: 'IZMIR' }));
    expect([...page.querySelectorAll('mark')].map((mark) => mark.textContent)).toEqual(['izmir']);
  });
});

describe('MemoryGroups', () => {
  it('groups by kind in the order of the kinds, and one kind has no headings', () => {
    const page = mount(createElement(Page));
    expect(groupsShown(page)).toEqual(['Rules1', 'Preferences1', 'Facts1', 'Plans1']);
    expect(rows(page)).toEqual(['rule', 'pref', 'flat', 'trip']);
    setProps({ view: 'plan' });
    expect(groupsShown(page)).toEqual([]);
    expect(rows(page)).toEqual(['trip']);
    expect(byRole(page, 'group', 'Plans')).not.toBeNull();
    setProps({ view: 'person' });
    expect(page.textContent).toContain('No people yet.');
  });

  it('says who wrote a note, when, until when, its quote, and that the agent has it in mind', () => {
    vi.setSystemTime(new Date(2026, 11, 22, 12));
    const page = mount(createElement(Page, { agent: 'Nova' }));
    const row = (id: string): string => page.querySelector(`li[data-note="${id}"]`)?.textContent ?? '';
    expect(row('rule')).toContain('Added by you Tue, Nov 3');
    expect(row('pref')).toContain('keep it short please');
    expect(row('flat')).toContain('Nova has this in mind now');
    expect(row('trip')).toContain('Until Tue, Jan 5, 2027');
    expect(row('rule')).not.toContain('Nova has this in mind now');
  });

  it('tells a note that the person wrote from one they changed', () => {
    const later = new Date(2026, 10, 5).getTime();
    const notes = [
      note('own', { by: 'person' }),
      note('changed', { by: 'person', updatedAt: later }),
      note('tidied', { updatedAt: later }),
    ];
    const page = mount(createElement(Page, { notes }));
    const row = (id: string): string => page.querySelector(`li[data-note="${id}"]`)?.textContent ?? '';
    expect(row('own')).toContain('Added by you');
    expect(row('changed')).toContain('Changed by you');
    expect(row('tidied')).toContain('Learned from your messages');
  });

  it('searches every kind, whatever the filter, and says how many match', () => {
    const onClearSearch = vi.fn();
    const page = mount(createElement(Page, { view: 'plan', query: 'short', onClearSearch }));
    expect(rows(page)).toEqual(['pref']);
    expect(groupsShown(page)).toEqual(['Preferences1']);
    expect(byRole(page, 'status')?.textContent).toBe('1 note matches');
    setProps({ query: 'nothing like it' });
    expect(rows(page)).toEqual([]);
    click(byRole(page, 'button', 'Clear search'));
    expect(onClearSearch).toHaveBeenCalledOnce();
  });

  it('pins, with no pin on a rule: rules are always in the conversation', () => {
    const page = mount(createElement(Page));
    expect(byRole(page, 'button', 'Pin note: Never send mail before 9')).toBeNull();
    const pin = byRole(page, 'button', 'Pin note: Likes short answers');
    expect(pin?.getAttribute('aria-pressed')).toBe('true');
    click(pin);
    expect(onPin).toHaveBeenCalledWith('pref', false);
  });

  it('edits in place: Enter saves, and the focus goes in and back', async () => {
    const page = mount(createElement(Page));
    click(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    const field = editor(page)!;
    expect(byLabel(page, 'Note')).toBe(field);
    expect(document.activeElement).toBe(field);
    type(field, '  Lives in\nGraz ');
    press(field, 'Enter');
    await waitFor(() => byRole(page, 'button', 'Edit note: Lives in Graz') !== null);
    expect(onEdit).toHaveBeenCalledExactlyOnceWith('flat', { text: 'Lives in Graz', kind: 'fact' });
    expect(document.activeElement).toBe(byRole(page, 'button', 'Edit note: Lives in Graz'));
  });

  it('leaves the editor with Escape or without a change, and asks nothing of the host', async () => {
    const page = mount(createElement(Page));
    click(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    type(editor(page), 'Something else');
    press(editor(page)!, 'Escape');
    expect(editor(page)).toBeNull();
    expect(document.activeElement).toBe(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    click(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    press(editor(page)!, 'Enter');
    await settle();
    expect(editor(page)).toBeNull();
    expect(onEdit).not.toHaveBeenCalled();
  });

  it('hands over what is typed, and opens again with it', async () => {
    const onDraft = vi.fn<(draft: MemoryDraft<Kind> | null) => void>();
    const page = mount(createElement(Page, { onDraft }));
    click(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    type(editor(page), 'Lives in Li');
    const draft = { id: 'flat', text: 'Lives in Li', kind: 'fact' as const };
    expect(onDraft).toHaveBeenLastCalledWith(draft);
    unmountAll();

    const again = mount(createElement(Page, { onDraft, draft }));
    expect(editor(again)?.value).toBe('Lives in Li');
    press(editor(again)!, 'Escape');
    expect(onDraft).toHaveBeenLastCalledWith(null);
    setProps({ draft: null });
    click(byRole(again, 'button', 'Edit note: Lives in Vienna'));
    expect(editor(again)?.value).toBe('Lives in Vienna');
    type(editor(again), 'Lives in Linz');
    press(editor(again)!, 'Enter');
    await waitFor(() => editor(again) === null);
    expect(onDraft).toHaveBeenLastCalledWith(null);
  });

  it('keeps the words when a save fails, and refuses an empty or a too long note', async () => {
    onEdit.mockRejectedValueOnce(new Error('A note like this is already there.'));
    const page = mount(createElement(Page, { maxLength: 20 }));
    click(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    const field = editor(page)!;
    type(field, 'Lives in Linz');
    press(field, 'Enter');
    await settle();
    expect(page.textContent).toContain('A note like this is already there.');
    expect(field.value).toBe('Lives in Linz');
    type(field, ' ');
    press(field, 'Enter');
    expect(page.textContent).toContain('Write something, or delete the note.');
    type(field, 'Lives in a house by the lake');
    press(field, 'Enter');
    expect(page.textContent).toContain('28 of 20 characters');
    expect(onEdit).toHaveBeenCalledTimes(1);
  });

  it('gives the focus of a deleted row to the next one, then the one before, then the list', () => {
    const page = mount(createElement(Page, { view: 'fact', notes: [note('1'), note('2'), note('3')] }));
    const remove = (id: string): HTMLElement | null => byRole(page, 'button', `Delete note: Fact ${id}`);
    click(remove('2'));
    expect(onDelete).toHaveBeenLastCalledWith('2');
    expect(document.activeElement).toBe(remove('3'));
    click(remove('3'));
    expect(document.activeElement).toBe(remove('1'));
    click(remove('1'));
    expect(document.activeElement).toBe(byRole(page, 'region', 'Notes'));
  });

  it('keeps the focus when the last row of a group leaves with its group, or moves to another', async () => {
    const page = mount(createElement(Page));
    click(byRole(page, 'button', 'Delete note: Likes short answers'));
    expect(groupsShown(page)).toEqual(['Rules1', 'Facts1', 'Plans1']);
    expect(document.activeElement).toBe(byRole(page, 'button', 'Delete note: Lives in Vienna'));

    moveTo = 'plan';
    click(byRole(page, 'button', 'Edit note: Lives in Vienna'));
    type(editor(page), 'Lives in Vienna!');
    press(editor(page)!, 'Enter');
    await waitFor(() => editor(page) === null);
    expect(groupsShown(page)).toEqual(['Rules1', 'Plans2']);
    expect(document.activeElement?.closest<HTMLElement>('[data-note]')?.dataset.note).toBe('flat');
    expect(document.activeElement?.closest('[inert]')).toBeNull();
  });

  it('shows the first rows of a long kind, and always the note that was asked for', async () => {
    const scroll = vi.spyOn(HTMLElement.prototype, 'scrollIntoView').mockImplementation(() => undefined);
    const many = Array.from({ length: 60 }, (_, index) => note(String(index)));
    const page = mount(createElement(Page, { notes: many, limit: 10 }));
    expect(rows(page)).toHaveLength(10);
    const arrival: MemoryArrival = { id: '30', from: null };
    setProps({ arrival });
    expect(rows(page)).toHaveLength(31);
    expect(scroll).toHaveBeenCalledOnce();
    expect(document.activeElement?.closest<HTMLElement>('[data-note]')?.dataset.note).toBe('30');
    // The same arrival is not shown again when the list changes.
    setProps({ notes: many.slice(1) });
    expect(scroll).toHaveBeenCalledOnce();
    await settle();
    click(byRole(page, 'button', 'Show 29 more'));
    expect(rows(page)).toHaveLength(59);
  });

  it('asks for the notes it does not have yet, and the keyboard goes on with the first new row', async () => {
    const onMore = vi.fn();
    const many = Array.from({ length: 12 }, (_, index) => note(String(index)));
    const page = mount(
      createElement(Page, { view: 'fact', notes: many.slice(0, 5), limit: 5, totals: { fact: 1234 }, onMore }),
    );
    click(byRole(page, 'button', 'Show 100 more'));
    expect(onMore).toHaveBeenCalledExactlyOnceWith('fact');
    setProps({ notes: many, totals: { fact: 12 } });
    expect(rows(page)).toHaveLength(12);
    expect(document.activeElement?.closest<HTMLElement>('[data-note]')?.dataset.note).toBe('5');
    setProps({ view: 'all' });
    expect(groupsShown(page)).toEqual(['Facts12']);
  });

  it('shows what the caller found, whatever the words are, and marks them', () => {
    const page = mount(createElement(Page, { query: 'vien', isSearched: true, notes: [NOTES[1]!, NOTES[2]!] }));
    expect(rows(page)).toEqual(['pref', 'flat']);
    expect([...page.querySelectorAll('mark')].map((mark) => mark.textContent)).toEqual(['Vien']);
  });

  it('puts a line in the place of a note, which does not count and takes the focus', () => {
    const line = (of: MemoryNote<Kind>): ReactElement | null =>
      of.id === '2' ? createElement('button', { type: 'button' }, 'Delete that part') : null;
    const page = mount(createElement(Page, { notes: [note('1'), note('2'), note('3')] }));
    act(() => byRole(page, 'button', 'Delete note: Fact 2')!.focus());
    setProps({ instead: line });
    expect(rows(page)).toEqual(['1', '2', '3']);
    expect(groupsShown(page)).toEqual(['Facts2']);
    expect(document.activeElement).toBe(byRole(page, 'button', 'Delete that part'));
  });

  it('links the words of a note to their part of the conversation', () => {
    const quoted = note('q', { quote: 'our flat', quoteTo: '/personal?part=s_1' });
    const page = mount(createElement(MemoryRouter, null, createElement(Page, { notes: [quoted] })));
    expect(byRole(page, 'link')?.getAttribute('href')).toBe('/personal?part=s_1');
  });

  it('is busy while the notes load', () => {
    const page = mount(createElement(Page, { loading: true, notes: [] }));
    expect(byRole(page, 'status', 'Loading notes')?.getAttribute('aria-busy')).toBe('true');
    setProps({ loading: false });
    expect(page.textContent).toContain('No notes yet.');
  });
});

describe('MemoryAddRow', () => {
  it('adds with Enter, names the group, and says where the note comes from', async () => {
    const onAdd = vi.fn(() => Promise.resolve('new'));
    const onArrive = vi.fn();
    const page = mount(
      createElement(MemoryAddRow<Kind>, { kinds: MEMORY_KINDS, defaultKind: 'fact', onAdd, onArrive }),
    );
    const field = byLabel(page, 'Add a note') as HTMLInputElement;
    type(field, '  Has a   cat ');
    act(() => field.form?.requestSubmit());
    await waitFor(() => field.value === '');
    expect(onAdd).toHaveBeenCalledExactlyOnceWith({ text: 'Has a cat', kind: 'fact' });
    expect(onArrive).toHaveBeenCalledWith({ id: 'new', from: { x: expect.any(Number), y: expect.any(Number) } });
    expect(byRole(page, 'status')?.textContent).toBe('Added to Facts');
  });

  it('keeps the text when it fails, and does nothing without text', async () => {
    const onAdd = vi.fn(() => Promise.reject(new Error('')));
    const page = mount(createElement(MemoryAddRow<Kind>, { kinds: MEMORY_KINDS, onAdd }));
    const field = byLabel(page, 'Add a note') as HTMLInputElement;
    act(() => field.form?.requestSubmit());
    expect(onAdd).not.toHaveBeenCalled();
    type(field, 'Has a cat');
    act(() => field.form?.requestSubmit());
    await waitFor(() => page.textContent?.includes('Could not save. Try again.') === true);
    expect(field.value).toBe('Has a cat');
    expect(onAdd).toHaveBeenCalledWith({ text: 'Has a cat', kind: 'rule' });
  });

  it('takes the kind of the filter while it is empty, and keeps the kind of words that are there', async () => {
    const onAdd = vi.fn(() => Promise.resolve('new'));
    const row = (defaultKind: Kind): ReactElement =>
      createElement(MemoryAddRow<Kind>, { kinds: MEMORY_KINDS, defaultKind, onAdd });
    const page = mount(row('fact'));
    const field = byLabel(page, 'Add a note') as HTMLInputElement;
    rerender(row('person'));
    type(field, 'Knows Tom');
    rerender(row('plan'));
    act(() => field.form?.requestSubmit());
    await waitFor(() => field.value === '');
    expect(onAdd).toHaveBeenCalledExactlyOnceWith({ text: 'Knows Tom', kind: 'person' });
  });

  it('hands over the kind of the filter with the words that were typed under it', () => {
    const onDraft = vi.fn<(draft: NoteDraft<Kind>) => void>();
    const onAdd = (): Promise<string> => Promise.resolve('new');
    const page = mount(
      createElement(MemoryAddRow<Kind>, { kinds: MEMORY_KINDS, defaultKind: 'person', onAdd, onDraft }),
    );
    type(byLabel(page, 'Add a note') as HTMLInputElement, 'Knows T');
    expect(onDraft).toHaveBeenLastCalledWith({ text: 'Knows T', kind: 'person' });
  });

  it('hands over what is typed, starts with it again, and is empty after Add', async () => {
    const onDraft = vi.fn<(draft: NoteDraft<Kind>) => void>();
    const props = { kinds: MEMORY_KINDS, onAdd: () => Promise.resolve('new'), onDraft };
    const draft = { text: 'half a note', kind: 'plan' as const };
    const page = mount(createElement(MemoryAddRow<Kind>, { ...props, draft }));
    const field = byLabel(page, 'Add a note') as HTMLInputElement;
    expect(field.value).toBe('half a note');
    type(field, 'half a note, done');
    expect(onDraft).toHaveBeenLastCalledWith({ text: 'half a note, done', kind: 'plan' });
    act(() => field.form?.requestSubmit());
    await waitFor(() => field.value === '');
    expect(onDraft).toHaveBeenLastCalledWith({ text: '', kind: 'plan' });
  });
});

describe('MemoryToolbar and MemoryLearn', () => {
  it('opens the search from its button, and Escape clears it and gives the focus back', () => {
    const onQueryChange = vi.fn();
    const onViewChange = vi.fn();
    const props = { kinds: MEMORY_KINDS, view: 'all' as const, onViewChange, onQueryChange };
    const page = mount(createElement(MemoryToolbar<Kind>, { ...props, query: '' }));
    const toggle = byRole(page, 'button', 'Search notes');
    click(toggle);
    expect(toggle?.getAttribute('aria-expanded')).toBe('true');
    expect(document.activeElement).toBe(page.querySelector('input'));
    type(page.querySelector('input'), 'cat');
    expect(onQueryChange).toHaveBeenLastCalledWith('cat');
    rerender(createElement(MemoryToolbar<Kind>, { ...props, query: 'cat' }));
    press(page.querySelector('input')!, 'Escape');
    expect(onQueryChange).toHaveBeenLastCalledWith('');
    rerender(createElement(MemoryToolbar<Kind>, { ...props, query: '' }));
    expect(toggle?.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(toggle);
    click(byRole(page, 'button', 'Plans'));
    expect(onViewChange).toHaveBeenCalledWith('plan');
  });

  it('is a switch with its words', () => {
    const onChange = vi.fn();
    const page = mount(createElement(MemoryLearn, { on: true, onChange }));
    const control = byRole(page, 'switch');
    expect(control?.getAttribute('aria-checked')).toBe('true');
    const described = control?.getAttribute('aria-describedby') ?? '';
    expect(document.getElementById(described)?.textContent).toBe('New notes are made from your messages');
    click(control);
    expect(onChange).toHaveBeenCalledWith(false);
  });
});

describe('MemoryPill', () => {
  it('takes the note back, says so, and keeps the focus in the pill', async () => {
    const onUndo = vi.fn(() => Promise.resolve());
    const props = { text: 'Has a cat', onUndo, onOpen: vi.fn() };
    const page = mount(createElement(MemoryPill, props));
    const pill = byRole(page, 'group', 'Memory updated: Has a cat');
    click(byRole(page, 'button', 'Open in Memory: Has a cat'));
    expect(props.onOpen).toHaveBeenCalledOnce();
    click(byRole(page, 'button', 'Undo: Has a cat'));
    await settle();
    rerender(createElement(MemoryPill, { ...props, undone: true }));
    expect(onUndo).toHaveBeenCalledOnce();
    expect(byRole(page, 'status')?.textContent).toBe('Undone');
    expect(document.activeElement).toBe(pill);
    await waitFor(() => allByRole(page, 'button').length === 0);
  });

  it('shows why an undo failed and can try again', async () => {
    const onUndo = vi.fn(() => Promise.reject(new Error('')));
    const page = mount(createElement(MemoryPill, { text: 'Has a cat', onUndo }));
    click(byRole(page, 'button', 'Undo: Has a cat'));
    await settle();
    expect(byRole(page, 'status')?.textContent).toBe('Could not undo. Try again.');
    click(byRole(page, 'button', 'Undo: Has a cat'));
    await settle();
    expect(onUndo).toHaveBeenCalledTimes(2);
  });
});

describe('MemoryLearned', () => {
  const change = (id: number, over: Partial<MemoryChange> = {}): MemoryChange => ({
    id,
    noteId: `n${id}`,
    at: DAY,
    by: 'writer',
    op: 'add',
    text: `Learned ${id}`,
    before: null,
    batch: null,
    undone: false,
    canUndo: true,
    ...over,
  });

  it('lists each change with its Undo, and one Undo for one tidy', async () => {
    const onUndo = vi.fn(() => Promise.resolve());
    const onUndoBatch = vi.fn(() => Promise.resolve());
    const onOpen = vi.fn();
    const changes = [
      change(5, { op: 'edit', before: 'Learned four' }),
      change(4, { by: 'tidy', op: 'merge', batch: 'night' }),
      change(3, { by: 'tidy', op: 'forget', batch: 'night' }),
      change(2, { undone: true }),
    ];
    const page = mount(createElement(MemoryLearned, { changes, onUndo, onUndoBatch, onOpen }));
    expect(byRole(page, 'region', 'Learned in the last 7 days3')).not.toBeNull();
    expect(page.textContent).toContain('Was: Learned four');
    expect(allByRole(page, 'button').filter((button) => button.textContent === 'Undo')).toHaveLength(2);
    click(byRole(page, 'button', 'Undo: Learned 5'));
    expect(onUndo).toHaveBeenCalledExactlyOnceWith(changes[0]);
    click(byRole(page, 'button', 'Undo: Tidied up 2 notes'));
    expect(onUndoBatch).toHaveBeenCalledExactlyOnceWith('night');
    await settle();

    const tidy = byRole(page, 'button', 'Tidied up 2 notes');
    expect(tidy?.getAttribute('aria-expanded')).toBe('false');
    click(tidy);
    click(byRole(page, 'button', 'Learned 4'));
    expect(onOpen).toHaveBeenCalledExactlyOnceWith('n4');
    // A note that is gone cannot open.
    expect(byRole(page, 'button', 'Learned 3')).toBeNull();
  });

  it('offers no Undo that cannot work, and one for a tidy while a part of it can go back', () => {
    const night = { by: 'tidy', op: 'merge', batch: 'night' } as const;
    const list = (changes: MemoryChange[]): ReactElement =>
      createElement(MemoryLearned, { changes, onUndo: vi.fn(), onUndoBatch: vi.fn() });
    const undos = (view: HTMLElement): string[] =>
      allByRole(view, 'button')
        .map((button) => button.getAttribute('aria-label') ?? '')
        .filter((name) => name.startsWith('Undo'));
    const old = { canUndo: false };
    const page = mount(list([change(4, old), change(3, { ...night, ...old }), change(2, night)]));
    expect(undos(page)).toEqual(['Undo: Tidied up 2 notes']);
    unmountAll();
    expect(undos(mount(list([change(3, { ...night, ...old }), change(2, { ...night, ...old })])))).toEqual([]);
  });

  it('says who changed a note and what came of it, and a note that is over does not open', () => {
    const changes = [
      change(3, { by: 'person', op: 'edit', text: 'Works on Mondays', before: 'Works on Fridays' }),
      change(2, { by: 'agent', op: 'end', text: 'Dentist on Monday' }),
      change(1),
    ] satisfies NoteChange[];
    const page = mount(createElement(MemoryLearned, { changes, onUndo: vi.fn(), onOpen: vi.fn() }));
    const lines = allByRole(page, 'listitem').map((line) => line.textContent ?? '');
    expect(lines.map((line) => line.slice(0, line.indexOf(':')))).toEqual(['Changed', 'Ended', 'Added']);
    expect(lines[0]).toContain('By you');
    expect(lines[1]).toContain('In the conversation');
    expect(lines[2]).toContain('From your messages');
    expect(byRole(page, 'button', 'Dentist on Monday')).toBeNull();
    expect(byRole(page, 'button', 'Undo: Dentist on Monday')).not.toBeNull();
  });

  it('shows the first lines and then all, and a line when nothing was learned', async () => {
    const changes = Array.from({ length: 8 }, (_, index) => change(index));
    const page = mount(createElement(MemoryLearned, { changes, onUndo: vi.fn() }));
    expect(allByRole(page, 'listitem')).toHaveLength(5);
    const all = byRole(page, 'button', 'Show all 8');
    click(all);
    expect(allByRole(page, 'listitem')).toHaveLength(8);
    expect(all?.getAttribute('aria-expanded')).toBe('true');
    rerender(createElement(MemoryLearned, { changes: [], onUndo: vi.fn() }));
    expect(page.textContent).toContain('Nothing new this week.');
  });

  it('shows the message of a failed undo in its own line', async () => {
    const onUndo = vi.fn(() => Promise.reject(new Error('This is too old to undo.')));
    const page = mount(createElement(MemoryLearned, { changes: [change(1), change(2)], onUndo }));
    click(byRole(page, 'button', 'Undo: Learned 2'));
    await settle();
    expect(allByRole(page, 'listitem').map((line) => line.textContent?.includes('too old'))).toEqual([false, true]);
  });
});
