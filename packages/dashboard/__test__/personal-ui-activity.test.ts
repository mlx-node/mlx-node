/** @vitest-environment happy-dom */

/** The Activity page: its filters, a list that does not load, Undo, and "What it did". */

import { act, createElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import type { ActivityItem, NoteChange, PersonalRun, PersonalState } from '../src/personal/types.js';
import type { ApiCall } from '../src/runtime.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { ACTIVITY } from '../ui/src/pages/personal/activity/activity-strings.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { personalState } from './helpers/personal-ui.js';
import {
  allByRole,
  byRole,
  deferred,
  press,
  sequence,
  STUB_FAILURE,
  stubApi,
  type ApiStub,
  type StubbedApi,
  stubError,
  waitFor,
} from './render.js';

const HOUR = 3_600_000;
const NOW = Date.now();

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let router: ReturnType<typeof createMemoryRouter>;
/** What the host answers. A test changes it while the page is open. */
let host: ApiStub = {};

const runOf = (more: Partial<PersonalRun> = {}): PersonalRun => ({
  id: 'r_1',
  jobId: 'j_1',
  kind: 'monitor',
  title: 'GPU prices',
  cause: 'change',
  state: 'done',
  createdAt: NOW - HOUR,
  startedAt: NOW - HOUR,
  endedAt: NOW - HOUR + 20_000,
  result: 'told',
  why: 'The price is back.',
  messageId: 'm_1',
  sessionId: 's_1',
  model: 'some-model',
  tokens: 2_300,
  sources: [{ title: 'Aurora 70', url: 'https://shop.example/aurora-70' }],
  ...more,
});
const runItem = (run: PersonalRun): ActivityItem => ({
  id: `run:${run.id}`,
  at: run.endedAt ?? run.createdAt,
  type: 'run',
  title: run.title,
  detail: '',
  run,
  change: null,
  looks: null,
});
const noteItem = (more: Partial<NoteChange> = {}): ActivityItem => {
  const change: NoteChange = {
    id: 7,
    noteId: 'n_1',
    at: NOW - 2 * HOUR,
    by: 'writer',
    op: 'add',
    text: 'Drinks no coffee after noon.',
    before: null,
    batch: null,
    undone: false,
    canUndo: true,
    ...more,
  };
  return {
    id: `note:${change.id}`,
    at: change.at,
    type: 'note',
    title: 'Added a note',
    detail: change.text,
    run: null,
    change,
    looks: null,
  };
};
const page = (...items: ActivityItem[]): unknown => ({ items, hasMore: false });

async function open(address: string, routes: ApiStub): Promise<HTMLElement> {
  calls = [];
  host = {
    '/downloads': { jobs: [] },
    '/personal/state': { state: personalState() },
    '/personal/thread': { parts: [], hasMore: false },
    '/personal/settings': STUB_FAILURE,
    ...routes,
  };
  api = stubApi(host, { onCall: (call) => calls.push(call) });
  const children = APP_ROUTES.map(({ path, element }) => ({ path, element: createElement(element) }));
  router = createMemoryRouter([{ element: createElement(AppShell), children }], { initialEntries: [address] });
  const container = mount(createElement(RouterProvider, { router }));
  await flush();
  return container;
}

const shows = (words: string): boolean => (document.body.textContent ?? '').includes(words);
const row = (id: string): HTMLElement | null => document.querySelector(`[data-id="${id}"]`);
const heading = (id: string): HTMLElement => row(id)!.querySelector<HTMLElement>('button[aria-expanded]')!;
const button = (words: string): HTMLElement | undefined =>
  allByRole(document.body, 'button').find((node) => node.textContent!.trim() === words);
const filterBy = (value: string): Promise<void> =>
  press(document.querySelector<HTMLElement>(`main [data-value="${value}"]`)!);
/** The host has these rows now, and says that they changed. */
const nowHas = (rows: unknown, rev: number): void => {
  host['/personal/activity'] = rows;
  const state = personalState();
  act(() => api!.emitChatHost({ type: 'personal', state: { ...state, rev: { ...state.rev, activity: rev } } }));
};

afterEach(async () => {
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  vi.restoreAllMocks();
});

describe('the list', () => {
  it('shows no rows of the last filter while the new one loads', async () => {
    const slow = deferred(page(runItem(runOf({ id: 'r_2', title: 'Scans', result: 'failed' }))));
    await open('/personal/activity', { '/personal/activity': page(runItem(runOf())) });
    await waitFor(() => row('run:r_1') !== null);
    await flush();
    host['/personal/activity'] = slow.body;
    await filterBy('failed');
    expect(row('run:r_1')).toBeNull();
    expect(router.state.location.search).toBe('?show=failed');
    slow.release();
    await waitFor(() => row('run:r_2') !== null);
    expect(calls.at(-1)?.path).toContain('filter=failed');
  });

  it('keeps its rows and says so when it does not load again', async () => {
    const rows = page(runItem(runOf()));
    await open('/personal/activity', { '/personal/activity': rows });
    await waitFor(() => row('run:r_1') !== null);
    nowHas(STUB_FAILURE, 2);
    await waitFor(() => shows(PERSONAL.problems.offline));
    expect(row('run:r_1')).not.toBeNull();
    host['/personal/activity'] = rows;
    await press(button(PERSONAL.load.again)!);
    await waitFor(() => !shows(PERSONAL.problems.offline));
  });

  it('holds back what comes while the user reads, but not a change they made', async () => {
    const first = runItem(runOf());
    const own = { ...noteItem({ id: 8, by: 'person', op: 'forget' }), at: NOW };
    const news = runItem(runOf({ id: 'r_3', title: 'Scans', endedAt: NOW }));
    await open('/personal/activity', { '/personal/activity': page(first) });
    await waitFor(() => row('run:r_1') !== null);
    const loads = (): number => calls.filter(({ path }) => path.startsWith('/api/personal/activity')).length;
    const before = loads();
    nowHas(page(own, first), 2);
    await waitFor(() => loads() > before);
    await flush();
    expect(button('1 new')).toBeUndefined();
    nowHas(page(news, own, first), 3);
    await waitFor(() => button('1 new') !== undefined);
    await press(button('1 new')!);
    expect([row('run:r_3'), row('note:8')]).not.toContain(null);
  });
});

describe('Undo', () => {
  it('of a note that changed since says why, and Undo stays', async () => {
    await open('/personal/activity', {
      '/personal/activity': page(noteItem()),
      'POST /personal/changes/7/undo': sequence(stubError('E_CONFLICT', 'raw words of the host'), { note: null }),
    });
    await waitFor(() => row('note:7') !== null);
    // The row has the name of the note.
    expect(row('note:7')!.querySelector('strong')!.textContent).toBe('Drinks no coffee after noon.');
    await press(button('Undo')!);
    await waitFor(() => shows(PERSONAL.problems.moved));
    expect(shows('raw words')).toBe(false);
    await press(button('Undo')!);
    await waitFor(() => calls.filter(({ path }) => path === '/api/personal/changes/7/undo').length === 2);
  });
});

describe('"What it did"', () => {
  const entries: TranscriptEntry[] = [
    { kind: 'assistant', ts: NOW - HOUR, text: 'See https://evil.example/pay or mail ada@shop.example now.' },
  ];

  it('opens over the page, makes no link of what was written, and gives the focus back', async () => {
    const run = runOf();
    await open('/personal/activity', {
      '/personal/activity': page(runItem(run)),
      '/personal/runs/r_1': { run, message: null, output: null, entries },
    });
    await waitFor(() => row('run:r_1') !== null);
    await press(heading('run:r_1'));
    const opener = button('What it did')!;
    act(() => opener.focus());
    await press(opener);
    const sheet = (): HTMLElement | null => byRole(document.body, 'dialog');
    await waitFor(() => sheet()?.textContent.includes('evil.example') === true, 4_000);
    expect(sheet()!.textContent).toContain('2,300 tokens');
    const links = [...sheet()!.querySelectorAll('a')].map((link) => link.getAttribute('href'));
    expect(links.filter((href) => href !== 'https://shop.example/aurora-70')).toEqual([]);
    expect(sheet()!.querySelector('textarea, input')).toBeNull();
    act(() => {
      sheet()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    await waitFor(() => sheet() === null && document.activeElement === opener);
  });

  it('follows a run that is still at work, step by step', async () => {
    const run = runOf({ state: 'running', result: null, endedAt: null, why: '', sources: [], messageId: null });
    const working = (step: string): PersonalState =>
      personalState({
        now: {
          turn: null,
          running: { runId: 'r_1', jobId: 'j_1', kind: 'monitor', title: run.title, startedAt: NOW - HOUR, step },
          waiting: null,
          next: null,
        },
      });
    await open('/personal/activity', {
      '/personal/state': { state: working('Starting') },
      '/personal/activity': page(runItem(run)),
      '/personal/runs/r_1': { run, message: null, output: null, entries: [] },
    });
    await waitFor(() => row('run:r_1') !== null);
    await press(heading('run:r_1'));
    await press(button('What it did')!);
    await waitFor(() => shows(ACTIVITY.steps.notYet));
    host['/personal/runs/r_1'] = { run, message: null, output: null, entries };
    act(() => api!.emitChatHost({ type: 'personal', state: working('Reading a page') }));
    await waitFor(() => shows('evil.example'));
    expect(shows(ACTIVITY.steps.notYet)).toBe(false);
  });

  it('says that the steps are gone, and lets the user try again when they do not load', async () => {
    const run = runOf();
    await open('/personal/activity', {
      '/personal/activity': page(runItem(run)),
      '/personal/runs/r_1': sequence(STUB_FAILURE, { run, message: null, output: null, entries: [] }),
    });
    await waitFor(() => row('run:r_1') !== null);
    await press(heading('run:r_1'));
    await press(button('What it did')!);
    await waitFor(() => button(PERSONAL.load.again) !== undefined);
    // The page itself works: only this did not load.
    expect(shows(ACTIVITY.steps.failed)).toBe(true);
    expect(shows(PERSONAL.load.title)).toBe(false);
    await press(button(PERSONAL.load.again)!);
    await waitFor(() => shows(ACTIVITY.steps.none));
  });

  it('shows what a run wrote that told no message', async () => {
    const run = runOf({ result: 'brief', messageId: null });
    const output = { message: 'The price is **back**.', report: 'Three shops have it.', question: 'Shall I go on?' };
    await open('/personal/activity', {
      '/personal/activity': page(runItem(run)),
      '/personal/runs/r_1': { run, message: null, output, entries: [] },
    });
    await waitFor(() => row('run:r_1') !== null);
    await press(heading('run:r_1'));
    await press(button('What it did')!);
    const wrote = (): HTMLElement | null => byRole(document.body, 'region', ACTIVITY.steps.wrote);
    await waitFor(() => wrote()?.textContent.includes('Shall I go on?') === true, 4_000);
    expect(wrote()!.textContent).toContain('The price is back.');
    expect(wrote()!.textContent).toContain('Three shops have it.');
  });
});
