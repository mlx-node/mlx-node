/** @vitest-environment happy-dom */

/** Today beside the conversation: what its rows open, and what "Mark all" leaves alone. */

import { act, createElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { MessagePoint, NeedItem, PersonalRun, PersonalToday } from '../src/personal/types.js';
import type { ApiCall } from '../src/runtime.js';
import { THREAD } from '../ui/src/components/personal/thread-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { ACTIVITY } from '../ui/src/pages/personal/activity/activity-strings.js';
import { Today } from '../ui/src/pages/personal/today.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { NOW, personalMessage, personalState } from './helpers/personal-ui.js';
import {
  accessibleName,
  allByRole,
  byRole,
  press,
  STUB_FAILURE,
  stubApi,
  type ApiStub,
  type StubbedApi,
  waitFor,
} from './render.js';

const WORDS = THREAD.today;
const HOUR = 3_600_000;

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let host: ApiStub = {};
let router: ReturnType<typeof createMemoryRouter>;
const onOpenMessage = vi.fn<(id: string) => void>();

const need = (id: string, more: Partial<NeedItem> = {}): NeedItem => ({
  id: `message:${id}`,
  kind: 'message',
  title: `Message ${id}`,
  detail: 'Some words',
  at: NOW,
  jobId: 'j_1',
  messageId: id,
  ...more,
});
const today = (more: Partial<PersonalToday> = {}): PersonalToday => ({
  brief: null,
  needs: [],
  comingUp: [],
  watching: { count: 0, checkedAt: null, changedAt: null },
  ...more,
});

async function open(body: PersonalToday | typeof STUB_FAILURE, routes: ApiStub = {}): Promise<void> {
  calls = [];
  host = { '/personal/state': { state: personalState() }, '/personal/today': body, ...routes };
  api = stubApi(host, { onCall: (call) => calls.push(call) });
  router = createMemoryRouter([{ path: '*', element: createElement(Today, { isDocked: true, onOpenMessage }) }], {
    initialEntries: ['/personal'],
  });
  mount(createElement(RouterProvider, { router }));
  await flush();
}

const shows = (words: string): boolean => (document.body.textContent ?? '').includes(words);
const button = (words: string): HTMLElement | undefined =>
  allByRole(document.body, 'button').find((node) => accessibleName(node).includes(words));

afterEach(async () => {
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  vi.resetAllMocks();
});

describe('"Mark all"', () => {
  it('leaves a question open, says how many are done, and keeps the keyboard in Today', async () => {
    const ask = need('m_3', { asks: true, detail: 'Shall I go on?' });
    await open(today({ needs: [need('m_1'), need('m_2'), ask] }), {
      'POST /personal/messages/done': { done: 2 },
    });
    await waitFor(() => button(WORDS.allButQuestions) !== undefined);
    expect(button(WORDS.allDone)).toBeUndefined();
    const all = button(WORDS.allButQuestions)!;
    act(() => all.focus());
    host['/personal/today'] = today({ needs: [ask] });
    await press(all);
    await waitFor(() => button('Message m_1') === undefined);
    expect(calls.filter(({ method }) => method === 'POST').map(({ body }) => body)).toEqual([{ ids: ['m_1', 'm_2'] }]);
    expect(button('Message m_3')).toBeDefined();
    await waitFor(() => byRole(document.body, 'status')?.textContent === '2 messages are done');
    expect(document.activeElement).not.toBe(document.body);
  });

  it('is not there for questions alone, and has its short name without one', async () => {
    await open(today({ needs: [need('m_1', { asks: true }), need('m_2', { asks: true })] }));
    await waitFor(() => button('Message m_1') !== undefined);
    expect(button(WORDS.allButQuestions)).toBeUndefined();
    unmountAll();
    act(() => forgetShown());
    api?.();
    await open(today({ needs: [need('m_1'), need('m_2')] }));
    await waitFor(() => button(WORDS.allDone) !== undefined);
    expect(button(WORDS.allButQuestions)).toBeUndefined();
  });
});

describe('a row', () => {
  it('of a message that comes back opens that message, not its routine', async () => {
    const at = NOW + HOUR;
    await open(
      today({
        comingUp: [
          { jobId: null, kind: 'reminder', title: 'Water the plants', at, messageId: 'm_7' },
          { jobId: 'j_1', kind: 'routine', title: 'Papers', at },
        ],
      }),
    );
    await waitFor(() => button('Water the plants') !== undefined);
    await press(button('Water the plants')!);
    expect(onOpenMessage).toHaveBeenCalledExactlyOnceWith('m_7');
    expect(router.state.location.pathname).toBe('/personal');
    await press(button('Papers')!);
    expect(router.state.location.pathname).toBe('/personal/routines');
    expect(onOpenMessage).toHaveBeenCalledOnce();
  });

  it('of the brief opens the run its point came from, else the brief', async () => {
    const run: PersonalRun = {
      id: 'r_9',
      jobId: 'j_1',
      kind: 'routine',
      title: 'Papers',
      cause: 'time',
      state: 'done',
      createdAt: NOW,
      startedAt: NOW,
      endedAt: NOW + 60_000,
      result: 'brief',
      why: '',
      messageId: null,
      sessionId: 's_1',
      model: 'some-model',
      tokens: 900,
      sources: [],
    };
    const output = { message: 'Three papers on heat pumps.', report: null, question: null };
    const points: MessagePoint[] = [
      { text: 'Send the tax form', jobId: null, source: null, actBy: null },
      { text: 'New papers are there', jobId: 'j_1', source: null, actBy: null, runId: 'r_9' },
    ];
    await open(today({ brief: personalMessage({ id: 'm_5', kind: 'brief', points }) }), {
      '/personal/runs/r_9': { run, message: null, output, entries: [] },
    });
    await waitFor(() => button('Send the tax form') !== undefined);
    await press(button('Send the tax form')!);
    expect(onOpenMessage).toHaveBeenCalledExactlyOnceWith('m_5');
    await press(button('New papers are there')!);
    await waitFor(() => shows('Three papers on heat pumps.'), 4_000);
    expect(byRole(document.body, 'dialog')!.textContent).toContain(ACTIVITY.results.brief);
    expect(onOpenMessage).toHaveBeenCalledOnce();
  });
});

it('says that Today did not load', async () => {
  await open(STUB_FAILURE);
  await waitFor(() => shows('Today did not load'));
});
