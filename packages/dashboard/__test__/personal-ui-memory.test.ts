/** @vitest-environment happy-dom */

/** The Memory page: delete with Undo and the words that are left, search, a link to one note, what was learned. */

import { act, createElement, type ReactElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { headLine } from '../src/chat/personal/result-text.js';
import type { NoteChange, PersonalNote, ThreadPartBody } from '../src/personal/types.js';
import type { ApiCall } from '../src/runtime.js';
import { MEMORY } from '../ui/src/components/arc-x/memory-notes/memory-words.js';
import { PersonalRow } from '../ui/src/components/personal/personal-row.js';
import { THREAD } from '../ui/src/components/personal/thread-strings.js';
import { fill } from '../ui/src/lib/chat-strings.js';
import { dayWords } from '../ui/src/lib/personal/moment-words.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { personalCallOf } from '../ui/src/lib/personal/tools.js';
import { toast } from '../ui/src/lib/toast.js';
import type { RemoteState } from '../ui/src/lib/types.js';
import { MEMORY_PAGE as WORDS } from '../ui/src/pages/personal/memory/memory-strings.js';
import { keepOrder } from '../ui/src/pages/personal/memory/note-order.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { NOW, personalNote, personalState } from './helpers/personal-ui.js';
import {
  accessibleName,
  allByRole,
  byLabel,
  byRole,
  deferred,
  press,
  STUB_FAILURE,
  stubApi,
  type ApiStub,
  type StubbedApi,
  stubError,
  waitFor,
} from './render.js';

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let router: ReturnType<typeof createMemoryRouter>;
let host: ApiStub = {};
/** What the host has. A test changes it while the page is open. */
let notes: PersonalNote[] = [];
let pageSize = 100;
/** A kind whose next answer comes when the test says so. */
let held: { kind: string; body: unknown } | null = null;

const change = (more: Partial<NoteChange> = {}): NoteChange => ({
  id: 7,
  noteId: 'n_1',
  at: Date.now(),
  by: 'person',
  op: 'forget',
  text: 'The flat has 80 m².',
  before: null,
  batch: null,
  undone: false,
  canUndo: true,
  ...more,
});

/** The notes of one call: of a kind, with the words, after a note. */
function page(path: string): unknown {
  const asked = new URL(path, 'http://host').searchParams;
  const words = (asked.get('query') ?? '').toLowerCase();
  const all = notes.filter(
    ({ kind, text }) => (asked.get('kind') ?? kind) === kind && text.toLowerCase().includes(words),
  );
  const from = asked.get('before') === null ? 0 : all.findIndex(({ id }) => id === asked.get('before')) + 1;
  return { notes: all.slice(from, from + pageSize), hasMore: all.length > from + pageSize, total: all.length };
}

async function open(address: string, routes: ApiStub = {}): Promise<HTMLElement> {
  calls = [];
  host = {
    '/downloads': { jobs: [] },
    '/personal/state': { state: personalState() },
    '/personal/settings': STUB_FAILURE,
    '/personal/changes': { changes: [], hasMore: false },
    ...routes,
  };
  api = stubApi(host, {
    onCall: (call) => {
      calls.push(call);
      if (call.method === 'GET' && call.path.startsWith('/api/personal/notes')) {
        const isHeld = held !== null && call.path.includes(`kind=${held.kind}`);
        host['GET /personal/notes'] = isHeld ? held!.body : page(call.path);
      }
    },
  });
  const children = APP_ROUTES.map(({ path, element }) => ({ path, element: createElement(element) }));
  router = createMemoryRouter([{ element: createElement(AppShell), children }], { initialEntries: [address] });
  const container = mount(createElement(RouterProvider, { router }));
  await flush();
  await waitFor(() => rows().length > 0, 4_000);
  return container;
}

const stays = (node: HTMLElement): boolean => node.closest('[inert]') === null;
const rows = (): string[] =>
  [...document.querySelectorAll<HTMLElement>('li[data-note]')].filter(stays).map((row) => row.dataset.note!);
const rowIn = (group: string, id: string): boolean =>
  allByRole(document.body, 'group').some(
    (node) => accessibleName(node).startsWith(group) && node.querySelector(`li[data-note="${id}"]`) !== null,
  );
const shows = (words: string): boolean =>
  [...document.body.querySelectorAll<HTMLElement>('*')].some(
    (node) => node.children.length === 0 && stays(node) && node.textContent!.includes(words),
  );
const pause = (ms: number): Promise<void> => act(() => new Promise<void>((resolve) => setTimeout(resolve, ms)));
function control(role: string, name: string): HTMLElement {
  const found = allByRole(document.body, role).find((node) => stays(node) && accessibleName(node) === name);
  if (found === undefined) throw new Error(`no ${role} "${name}"`);
  return found;
}
function type(field: HTMLElement, text: string): void {
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(field, text);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
/** The host says that its notes are other ones now. */
function moved(rev: number): void {
  const state = personalState();
  act(() => api!.emitChatHost({ type: 'personal', state: { ...state, rev: { ...state.rev, notes: rev } } }));
}
/** The Undo of the toast, which has the same name as its group. */
const undo = (): HTMLElement | null =>
  byRole(document.body, 'group', 'Undo')?.querySelector<HTMLElement>('button') ?? null;
const writes = (method: string): ApiCall[] => calls.filter((call) => call.method === method);

const FLAT = personalNote({ id: 'n_1', text: 'The flat has 80 m².', quote: 'our flat, 80 m²', sessionId: 's_1' });
const CAT = personalNote({ id: 'n_2', text: 'The cat is called Mio.' });
const RULE = personalNote({ id: 'n_3', kind: 'rule', text: 'No calls before 9.' });
const DELETE_FLAT = `Delete note: ${FLAT.text}`;

afterEach(async () => {
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  pageSize = 100;
  held = null;
  vi.restoreAllMocks();
});

describe('delete', () => {
  it('leaves a line about the words in the conversation, and Undo brings the note back to its place', async () => {
    notes = [FLAT, CAT, RULE];
    await open('/personal/memory', {
      'DELETE /personal/notes/n_1': { change: change() },
      'POST /personal/changes/7/undo': { note: FLAT },
    });
    expect(rows()).toEqual(['n_3', 'n_1', 'n_2']);
    act(() => control('button', DELETE_FLAT).focus());
    await press(control('button', DELETE_FLAT));
    notes = [CAT, RULE];
    moved(2);
    await waitFor(() => shows('our flat, 80 m²') && undo() !== null);
    expect(rows()).toEqual(['n_3', 'n_1', 'n_2']);
    expect(byRole(document.body, 'button', DELETE_FLAT)).toBeNull();
    expect(document.activeElement).toBe(control('button', WORDS.left.remove));

    notes = [FLAT, CAT, RULE];
    await press(undo()!);
    await waitFor(() => byRole(document.body, 'button', DELETE_FLAT) !== null, 3_000);
    expect(rows()).toEqual(['n_3', 'n_1', 'n_2']);
    expect(writes('POST').map(({ path }) => path)).toEqual(['/api/personal/changes/7/undo']);
  });

  it('that the host refuses shows the note again', async () => {
    notes = [FLAT];
    const error = vi.spyOn(toast, 'error');
    await open('/personal/memory', { 'DELETE /personal/notes/n_1': STUB_FAILURE });
    await press(control('button', DELETE_FLAT));
    await waitFor(() => error.mock.calls.length > 0);
    expect(error.mock.calls[0]![0]).toBe(WORDS.deleteFailed);
    expect(byRole(document.body, 'button', DELETE_FLAT)).not.toBeNull();
    expect(shows(WORDS.left.remove)).toBe(false);
  });

  it('asks before the part of the conversation goes, and waits for an answer that runs in it', async () => {
    notes = [FLAT, CAT];
    const said = (minutes: number, kind: 'user' | 'assistant', text: string): TranscriptEntry =>
      ({ kind, ts: NOW + minutes * 60_000, text, promptIndex: null }) as TranscriptEntry;
    const part = {
      part: { sessionId: 's_1', startedAt: NOW, endedAt: null, why: 'first', closedFiles: [] },
      entries: [
        said(0, 'user', 'I look for a flat.'),
        said(1, 'assistant', 'How big?'),
        said(2, 'user', '80 m²'),
        said(2, 'assistant', 'I keep that.'),
      ],
      turns: [],
      messages: [],
      about: {},
      transcriptError: null,
    } satisfies ThreadPartBody;
    await open('/personal/memory', {
      'DELETE /personal/notes/n_1': { change: change() },
      'DELETE /personal/thread/s_1': stubError('E_CONFLICT', 'busy'),
      '/personal/thread/s_1': part,
    });
    await press(control('button', DELETE_FLAT));
    notes = [CAT];
    moved(2);
    await waitFor(() => shows(WORDS.left.remove));
    await press(control('button', WORDS.left.remove));
    expect(writes('DELETE')).toHaveLength(1);
    const confirm = (): Promise<void> =>
      press(byRole(document.body, 'dialog')!.querySelectorAll<HTMLElement>('button')[2] ?? document.body);
    await waitFor(() => byRole(document.body, 'dialog') !== null);
    // It names the part, and how much of it goes.
    const day = dayWords(NOW, Date.now(), 'Europe/Berlin');
    await waitFor(() => shows(`${day} from 08:14 to 08:16: your 2 messages and their answers.`));
    await confirm();
    await waitFor(() => shows(fill(WORDS.left.busy, { agent: 'Ada' })));

    host['DELETE /personal/thread/s_1'] = { deleted: true };
    await confirm();
    await waitFor(() => byRole(document.body, 'dialog') === null, 3_000);
    await waitFor(() => rows().length === 1);
    expect(rows()).toEqual(['n_2']);
    await waitFor(() => document.activeElement === byRole(document.body, 'region', MEMORY.list), 3_000);
  });
});

describe('search', () => {
  it('asks the host once when the typing rests, keeps the notes until then, and survives a way back', async () => {
    notes = [FLAT, CAT, RULE];
    await open('/personal/memory');
    const asked = (): string[] => [
      ...new Set(calls.flatMap(({ path }) => new URL(path, 'http://host').searchParams.get('query') ?? [])),
    ];
    const field = byRole(document.body, 'searchbox') ?? byLabel(document.body, MEMORY.search);
    for (const words of ['c', 'ca', 'cat']) type(field!, words);
    await flush();
    expect(rows()).toHaveLength(3);
    await waitFor(() => rows().length === 1);
    expect(rows()).toEqual(['n_2']);
    expect(asked().filter((words) => words !== '')).toEqual(['cat']);
    expect(router.state.location.search).toBe('?q=cat');

    await act(() => router.navigate('/personal/activity'));
    await act(() => router.navigate(-1));
    await waitFor(() => rows().length === 1);
    expect((byLabel(document.body, MEMORY.search) as HTMLInputElement).value).toBe('cat');
  });
});

describe('a note that moved to another kind', () => {
  it('shows once while only one of its two lists knows about it', async () => {
    notes = [CAT, RULE];
    await open('/personal/memory');
    const plans = deferred({ notes: [], hasMore: false, total: 0 });
    held = { kind: 'fact', body: plans.body };
    notes = [{ ...CAT, kind: 'plan', updatedAt: CAT.updatedAt + 1 }, RULE];
    moved(2);
    await waitFor(() => rowIn('Plans', 'n_2'));
    expect(rows()).toEqual(['n_3', 'n_2']);
    plans.release();
    await pause(30);
    expect(rows()).toEqual(['n_3', 'n_2']);
  });
});

describe('a link to one note', () => {
  const many = Array.from({ length: 7 }, (_, index) => personalNote({ id: `n_${index}`, text: `Fact ${index}` }));

  it('drops the filter, loads until the note is there, and gives it the focus', async () => {
    vi.spyOn(HTMLElement.prototype, 'scrollIntoView').mockImplementation(() => undefined);
    notes = many;
    pageSize = 2;
    await open('/personal/memory?kind=rule&q=fact&n=n_6');
    await waitFor(() => rows().includes('n_6'), 3_000);
    await waitFor(() => document.activeElement?.closest<HTMLElement>('[data-note]')?.dataset.note === 'n_6');
    expect(router.state.location.search).toBe('');
  });

  it('says so when the note is not there any more', async () => {
    notes = many;
    const info = vi.spyOn(toast, 'info');
    await open('/personal/memory?n=n_99');
    await waitFor(() => info.mock.calls.length > 0);
    await flush();
    expect(info.mock.calls).toEqual([[WORDS.notThere]]);
    expect(router.state.location.search).toBe('');
  });
});

describe('words that are not saved yet', () => {
  const again = async (): Promise<void> => {
    await act(() => router.navigate('/personal/activity'));
    await waitFor(() => rows().length === 0);
    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => rows().length > 0);
  };

  it('are there again after a look at another tab, until they are saved or given up', async () => {
    notes = [CAT];
    await open('/personal/memory');
    const add = (): HTMLInputElement => byLabel(document.body, MEMORY.addField) as HTMLInputElement;
    const editor = (): HTMLTextAreaElement | null => document.querySelector('li[data-note] textarea');
    type(add(), 'half a note');
    await press(control('button', MEMORY.edit(CAT.text)));
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!.call(editor(), 'The cat is Mi');
      editor()!.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await again();
    expect(add().value).toBe('half a note');
    expect(editor()!.value).toBe('The cat is Mi');
    await press(control('button', MEMORY.cancel));
    await again();
    expect(editor()).toBeNull();
    expect(add().value).toBe('half a note');
    act(() => forgetShown());
    await again();
    expect(add().value).toBe('');
  });
});

describe('a list that does not load', () => {
  it('says that it is the notes, not Personal', async () => {
    notes = [CAT];
    await open('/personal/memory');
    held = { kind: 'fact', body: STUB_FAILURE };
    act(() => forgetShown());
    await waitFor(() => shows('The notes did not load'));
    expect(shows('Personal did not load')).toBe(false);
  });
});

describe('what was learned', () => {
  it('shows what others wrote in the last week, and its Undo takes the note out of the list', async () => {
    notes = [FLAT, CAT];
    const learned = change({ id: 9, noteId: 'n_2', by: 'writer', op: 'add', text: CAT.text });
    await open('/personal/memory', {
      '/personal/changes': {
        changes: [
          change({ id: 10, by: 'person', op: 'edit', text: 'My own change' }),
          learned,
          change({ id: 8, noteId: 'n_1', by: 'writer', op: 'add', text: FLAT.text, canUndo: false }),
          change({ id: 3, by: 'writer', op: 'add', text: 'Long ago', at: Date.now() - 8 * 86_400_000 }),
        ],
        hasMore: false,
      },
      'POST /personal/changes/9/undo': { note: null },
    });
    const undos = (): string[] =>
      allByRole(document.body, 'button')
        .map(accessibleName)
        .filter((name) => name.startsWith('Undo: '));
    await waitFor(() => undos().length > 0);
    expect(undos()).toEqual([`Undo: ${CAT.text}`]);
    await press(control('button', `Undo: ${CAT.text}`));
    notes = [FLAT];
    host['/personal/changes'] = { changes: [{ ...learned, undone: true }], hasMore: false };
    moved(2);
    await waitFor(() => rows().length === 1);
    expect(rows()).toEqual(['n_1']);
  });

  it('puts the switch back when the host does not take it', async () => {
    notes = [FLAT];
    const error = vi.spyOn(toast, 'error');
    await open('/personal/memory', {
      '/personal/settings': { settings: { learn: true } },
      'PUT /personal/settings': STUB_FAILURE,
    });
    const learn = (): HTMLElement => control('switch', MEMORY.learn);
    await waitFor(() => learn().getAttribute('aria-checked') === 'true');
    await press(learn());
    await waitFor(() => error.mock.calls.length > 0);
    expect(error.mock.calls[0]![0]).toBe(WORDS.learnFailed);
    expect(learn().getAttribute('aria-checked')).toBe('true');
  });
});

describe('Delete all of Memory', () => {
  it('says how many notes go, asks once, and leaves nothing to undo', async () => {
    notes = [FLAT, CAT, RULE, personalNote({ id: 'n_4', text: 'The bike is blue.' })];
    await open('/personal/memory', {
      'DELETE /personal/notes/n_1': { change: change() },
      'POST /personal/reset': { state: personalState() },
    });
    await press(control('button', DELETE_FLAT));
    notes = notes.slice(1);
    moved(2);
    await waitFor(() => undo() !== null);
    await press(control('button', WORDS.menu));
    await waitFor(() => shows(WORDS.remove));
    await press(allByRole(document.body, 'menuitem').find((item) => item.textContent!.startsWith(WORDS.remove))!);
    await waitFor(() => shows('all 3 notes'));
    expect(writes('POST')).toEqual([]);
    notes = [];
    const dialog = byRole(document.body, 'dialog')!;
    await press(
      [...dialog.querySelectorAll('button')].find((button) => button.textContent === WORDS.removeAll.memory.confirm)!,
    );
    await waitFor(() => rows().length === 0 && undo() === null, 3_000);
    expect(writes('POST').map(({ path, body }) => [path, body])).toEqual([['/api/personal/reset', { what: 'memory' }]]);
  });

  it('is not offered for the Personal of another computer', async () => {
    notes = [FLAT];
    await open('/personal/memory');
    const remote = {
      isRemoteSession: true,
      active: { mode: 'control', hostId: 'h_1', hostName: 'Studio', hostAddress: null },
      savedHosts: [],
    } as unknown as RemoteState;
    act(() => api!.emitLive({ type: 'remote', state: remote } as never));
    await flush();
    await press(control('button', WORDS.menu));
    await waitFor(() => shows(WORDS.exportNote));
    expect(shows(WORDS.removeNote)).toBe(false);
  });
});

describe('the row of a note in the conversation', () => {
  /** Rows of saved notes, by the ids of their changes. */
  async function saved(changes: NoteChange[], routes: ApiStub = {}): Promise<void> {
    host = {
      '/personal/state': { state: personalState() },
      '/personal/changes': { changes, hasMore: false },
      ...routes,
    };
    api = stubApi(host);
    const rowOf = ({ id, text }: NoteChange): ReactElement => {
      const entry: Extract<TranscriptEntry, { kind: 'tool' }> = {
        kind: 'tool',
        ts: NOW,
        id: `c_${id}`,
        name: 'use_tool',
        title: '',
        status: 'completed',
        input: JSON.stringify({ tool_name: 'mlx_personal__memory_save', tool_input: { text } }),
        output: headLine({ kind: 'saved', id: `n_${id}`, change: id }),
      };
      return createElement(PersonalRow, { key: id, entry, call: personalCallOf(entry)!, live: false });
    };
    mount(createElement('div', null, changes.map(rowOf)));
    await flush();
  }
  const undos = (): HTMLElement[] => allByRole(document.body, 'button').filter((node) => node.textContent === 'Undo');

  it('has Undo only while the note is as that change left it', async () => {
    const plain = { op: 'add', by: 'agent' } as const;
    await saved([
      change({ ...plain, id: 1, text: 'Likes tea.' }),
      change({ ...plain, id: 2, text: 'Has a cat.', canUndo: false }),
      change({ ...plain, id: 3, text: 'Runs on Mondays.', canUndo: undefined }),
      change({ ...plain, id: 4, text: 'Sings.', undone: true, canUndo: false }),
    ]);
    await waitFor(() => undos().length > 0);
    expect(undos()).toHaveLength(1);
    expect(shows(THREAD.rows.undone)).toBe(true);
    expect(shows(THREAD.rows.changed)).toBe(false);
  });
});

describe('the order of the notes', () => {
  const row = (id: string): { id: string } => ({ id });
  const ids = (list: ReadonlyArray<{ id: string }>): string => list.map(({ id }) => id).join('');

  it('stays when one is changed, and a new one stands after the one before it', () => {
    expect(ids(keepOrder(['a', 'b', 'c'], ['c', 'a', 'b'].map(row)))).toBe('abc');
    expect(ids(keepOrder(['a', 'b', 'c'], ['x', 'a', 'b', 'y', 'c'].map(row)))).toBe('xabyc');
    expect(ids(keepOrder(['a', 'b', 'c'], ['c', 'a'].map(row)))).toBe('ac');
  });
});
