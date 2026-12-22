/** @vitest-environment happy-dom */

/** The thread of Personal in use: what a send, a stream, a card and a failed write do to it. */

import { act, createElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { TranscriptEntry, TurnMetric } from '../src/agent-sessions/types.js';
import { headLine } from '../src/chat/personal/result-text.js';
import type { TranscriptOp, TurnState } from '../src/chat/types.js';
import type { PersonalMessage, ThreadPart, ThreadPartBody } from '../src/personal/types.js';
import type { ApiCall } from '../src/runtime.js';
import { THREAD } from '../ui/src/components/personal/thread-strings.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { toast } from '../ui/src/lib/toast.js';
import { getDraftHostScope, writeFailedInScope } from '../ui/src/pages/chat/drafts.js';
import { forgetConversation } from '../ui/src/pages/chat/use-conversation.js';
import { putDraft } from '../ui/src/pages/personal/thread/draft.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { NOW, personalJob, personalMessage, personalState } from './helpers/personal-ui.js';
import {
  allByRole,
  type ApiStub,
  byRole,
  type ChatSync,
  deferred,
  press,
  sequence,
  STUB_FAILURE,
  stubApi,
  type StubbedApi,
  stubError,
  waitFor,
} from './render.js';

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let router: ReturnType<typeof createMemoryRouter>;

const user = (text: string, ts = NOW): TranscriptEntry => ({ kind: 'user', ts, text, promptIndex: null });
const answer = (text: string, ts = NOW): TranscriptEntry => ({ kind: 'assistant', ts, text });
const draftCall = (id: string, job: string): TranscriptEntry => ({
  kind: 'tool',
  ts: NOW,
  id,
  name: 'use_tool',
  title: '',
  status: 'completed',
  input: JSON.stringify({ tool_name: 'mlx_personal__routine_propose', tool_input: { title: 'Papers' } }),
  output: headLine({ kind: 'draft', job: 'routine', id: job }),
});

const partOf = (sessionId: string, startedAt = NOW, more: Partial<ThreadPart> = {}): ThreadPart => ({
  sessionId,
  startedAt,
  endedAt: null,
  why: 'first',
  closedFiles: [],
  ...more,
});

function bodyOf(part: ThreadPart, entries: TranscriptEntry[], messages: PersonalMessage[] = []): ThreadPartBody {
  const turns: TurnMetric[] = [];
  return { part, entries, turns, messages, about: {}, transcriptError: null };
}

function sync(id: string, entries: TranscriptEntry[], over: Partial<ChatSync> = {}): ChatSync {
  return {
    type: 'sync',
    seq: 0,
    conversation: {
      id,
      mode: 'personal',
      title: 'Personal',
      cwd: null,
      modelId: 'qwen3.5-4b',
      createdAt: NOW,
      updatedAt: NOW,
      hot: true,
      permissionMode: 'ask',
    },
    entries,
    turns: [],
    turn: null,
    interactions: [],
    notices: [],
    transcriptError: null,
    permissionMarks: [],
    runs: [],
    live: { helpers: [], agents: [], tasks: [], schedules: [], reports: [], stoppedByYou: [] },
    ...over,
  };
}

const turn = (turnId: string): TurnState => ({ turnId, phase: 'running', startedAt: NOW, wait: null });

/** Every session with its body, newest first, as the list has them. */
function threadOf(...bodies: ThreadPartBody[]): ApiStub {
  const stub: ApiStub = { '/personal/thread': { parts: bodies.map(({ part }) => part), hasMore: false } };
  for (const body of bodies) stub[`/personal/thread/${body.part.sessionId}`] = body;
  return stub;
}

interface World {
  path?: string;
  routes?: ApiStub;
  conversations?: Record<string, ChatSync>;
  state?: Parameters<typeof personalState>[0];
}

const BASE: ApiStub = {
  '/downloads': { jobs: [] },
  '/personal/jobs': { jobs: [personalJob()] },
  '/personal/changes': { changes: [], hasMore: false },
  '/personal/messages': { messages: [], hasMore: false },
  '/personal/today': {
    brief: null,
    needs: [],
    comingUp: [],
    watching: { count: 0, checkedAt: null, changedAt: null },
  },
  '/personal/settings': STUB_FAILURE,
};

async function open({ path = '/personal', routes = {}, conversations = {}, state = {} }: World): Promise<HTMLElement> {
  calls = [];
  const ids = Object.keys(conversations);
  api = stubApi(
    {
      ...BASE,
      '/personal/state': { state: personalState({ conversationId: ids[0] ?? null, ...state }) },
      ...routes,
    },
    { onCall: (call) => calls.push(call), chat: { conversations } },
  );
  const children = APP_ROUTES.map(({ path: at, element }) => ({ path: at, element: createElement(element) }));
  router = createMemoryRouter([{ element: createElement(AppShell), children }], { initialEntries: [path] });
  const container = mount(createElement(RouterProvider, { router }));
  await flush();
  await waitFor(() => box() !== null, 4_000);
  return container;
}

const S1 = partOf('s1');
/** One session with a question and its answer. */
const ONE = (messages: PersonalMessage[] = []): World => ({
  routes: threadOf(bodyOf(S1, [user('Good morning'), answer('Good morning to you')], messages)),
  conversations: { s1: sync('s1', [user('Good morning'), answer('Good morning to you')]) },
});

const text = (): string => document.body.textContent ?? '';
const shows = (words: string): Promise<void> => waitFor(() => text().includes(words), 4_000);
const box = (): HTMLTextAreaElement | null => document.querySelector('textarea');
const bubbles = (): string[] =>
  [...document.querySelectorAll('[data-part] [data-role=user]')].map((node) => node.textContent!.trim());
const parts = (): string[] =>
  [...document.querySelectorAll('[data-part]')].map((node) => node.getAttribute('data-part')!);
const posts = (path: string): unknown[] => calls.filter((call) => call.path === `/api${path}`).map(({ body }) => body);
const isIn = (words: string): number => bubbles().filter((bubble) => bubble.includes(words)).length;
function button(name: string, scope: ParentNode = document): HTMLElement {
  const found = byRole(scope, 'button', name);
  if (found === null) {
    throw new Error(
      `no button "${name}" in ${allByRole(scope, 'button')
        .map((node) => node.textContent)
        .join(' | ')}`,
    );
  }
  return found;
}
const chat = (id: string, event: Parameters<StubbedApi['emitChat']>[1]): void => act(() => api!.emitChat(id, event));
const ops = (id: string, seq: number, ...list: TranscriptOp[]): void => chat(id, { type: 'ops', seq, ops: list });
const push = (more: Parameters<typeof personalState>[0]): void =>
  act(() => api!.emitChatHost({ type: 'personal', state: personalState(more) }));

function write(words: string, kind = 'insertFromPaste'): void {
  const area = box()!;
  act(() => {
    Reflect.set(HTMLTextAreaElement.prototype, 'value', words, area);
    area.setSelectionRange(words.length, words.length);
    area.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: kind }));
  });
}
const enter = (): Promise<void> =>
  act(async () => {
    box()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  });

afterEach(async () => {
  unmountAll();
  act(() => {
    forgetShown();
    putDraft('', []);
    writeFailedInScope(getDraftHostScope(), 'personal', null);
    for (const id of ['s0', 's1', 's2', 's3']) forgetConversation(id);
  });
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  vi.restoreAllMocks();
});

describe('a message on its way', () => {
  it('stands once in the thread, whether the stream or the answer of the send comes first', async () => {
    const reply = deferred({ conversationId: 's1', reply: { turnId: 't1' } });
    const world = ONE();
    await open({ ...world, routes: { ...world.routes, 'POST /personal/prompt': reply.body } });
    await shows('Good morning to you');
    write('Remind me at 5', 'insertText');
    await enter();
    expect(isIn('Remind me at 5')).toBe(1);
    expect(box()!.value).toBe('');
    // The stream is first.
    chat('s1', { type: 'turn', seq: 1, turn: turn('t1') });
    ops('s1', 2, { op: 'push', entry: user('Remind me at 5') });
    expect(isIn('Remind me at 5')).toBe(1);
    reply.release();
    await waitFor(() => posts('/personal/prompt').length === 1);
    ops('s1', 3, { op: 'push', entry: answer('I will') });
    await shows('I will');
    expect(isIn('Remind me at 5')).toBe(1);
    expect(posts('/personal/prompt')).toEqual([{ text: 'Remind me at 5', pasted: [] }]);
  });

  it('comes back to the box with its pasted parts when it did not go, and goes again whole', async () => {
    const page = 'The page says that the Alder 3 gets updates until 2029, and that it stays cool in a small hall.';
    const world = ONE();
    await open({
      ...world,
      routes: {
        ...world.routes,
        'POST /personal/prompt': sequence(STUB_FAILURE, { conversationId: 's1', reply: { turnId: 't1' } }),
      },
    });
    await shows('Good morning to you');
    write(page);
    write(`${page} Is it true?`, 'insertText');
    await enter();
    await waitFor(() => box()!.value === `${page} Is it true?`);
    await shows(THREAD.message.notSent);
    expect(isIn('Is it true?')).toBe(0);
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 2);
    const body = { text: `${page} Is it true?`, pasted: [page] };
    expect(posts('/personal/prompt')).toEqual([body, body]);
  });

  it('keeps the words that were typed meanwhile, and offers the ones that did not go', async () => {
    const failing = deferred(STUB_FAILURE);
    const world = ONE();
    await open({ ...world, routes: { ...world.routes, 'POST /personal/prompt': failing.body } });
    await shows('Good morning to you');
    write('First thing', 'insertText');
    await enter();
    write('Second thing', 'insertText');
    failing.release();
    await waitFor(() => byRole(document, 'button', 'Try again') !== null);
    expect(box()!.value).toBe('Second thing');
    await press(button('Try again'));
    await waitFor(() => posts('/personal/prompt').length === 2);
    expect(posts('/personal/prompt')[1]).toEqual({ text: 'First thing', pasted: [] });
    expect(box()!.value).toBe('Second thing');
  });

  it('opens the next session under the old one, which stays as it is', async () => {
    const world = ONE();
    await open({
      routes: { ...world.routes, 'POST /personal/prompt': { conversationId: 's2', reply: { turnId: 't1' } } },
      conversations: { ...world.conversations, s2: sync('s2', [user('Next one')], { turn: turn('t1') }) },
    });
    await shows('Good morning to you');
    const old = document.querySelector('[data-part=s1] [data-role=user]');
    write('Next one', 'insertText');
    await enter();
    await waitFor(() => parts().length === 2);
    expect(parts()).toEqual(['s1', 's2']);
    expect(isIn('Next one')).toBe(1);
    // The state names it after the answer, and the list after the state.
    push({ conversationId: 's2', rev: { ...personalState().rev, thread: 2 } });
    expect(parts()).toEqual(['s1', 's2']);
    expect(document.querySelector('[data-part=s1] [data-role=user]')).toBe(old);
  });

  it('waits in the queue while an answer runs, without a second bubble', async () => {
    const world = ONE();
    await open({
      routes: { ...world.routes, 'POST /personal/prompt': { conversationId: 's1', reply: { queued: 'q1' } } },
      conversations: { s1: sync('s1', [user('Good morning')], { turn: turn('t1') }) },
    });
    await waitFor(() => isIn('Good morning') === 1);
    write('And the bins', 'insertText');
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 1);
    expect(isIn('And the bins')).toBe(0);
    expect(box()!.value).toBe('');
  });
});

describe('older parts', () => {
  const many = (id: string, startedAt: number): ThreadPartBody =>
    bodyOf(
      partOf(id, startedAt),
      Array.from({ length: 24 }, (_, i) =>
        i % 2 === 0 ? user(`${id} asks ${i}`, startedAt) : answer(`${id} says`, startedAt),
      ),
    );

  it('come one by one, and none is asked for before the user wants it', async () => {
    await open({
      routes: threadOf(many('s3', NOW), many('s2', NOW - 86_400_000), many('s1', NOW - 2 * 86_400_000)),
      conversations: { s3: sync('s3', many('s3', NOW).entries) },
    });
    await shows('s3 asks 22');
    expect(parts()).toEqual(['s3']);
    expect(calls.some(({ path }) => path.endsWith('/thread/s2'))).toBe(false);
    await press(button(PERSONAL.thread.earlier));
    await waitFor(() => parts().length === 2, 4_000);
    expect(parts()).toEqual(['s2', 's3']);
    expect(calls.some(({ path }) => path.endsWith('/thread/s1'))).toBe(false);
  });

  it('say why one did not load, and ask again only when the user does', async () => {
    await open({
      routes: {
        ...threadOf(many('s2', NOW), many('s1', NOW - 86_400_000)),
        '/personal/thread/s1': sequence(STUB_FAILURE, STUB_FAILURE, many('s1', NOW - 86_400_000)),
      },
      conversations: { s2: sync('s2', many('s2', NOW).entries) },
    });
    await shows('s2 asks 22');
    const asked = (): number => calls.filter(({ path }) => path.endsWith('/thread/s1')).length;
    await press(button(PERSONAL.thread.earlier));
    await shows(THREAD.partFailed);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 60)));
    expect(asked()).toBe(1);
    await press(button(PERSONAL.load.again));
    await waitFor(() => asked() === 2);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 60)));
    expect(asked()).toBe(2);
    await press(button(PERSONAL.load.again));
    await waitFor(() => parts().length === 2, 4_000);
    expect(text()).not.toContain(THREAD.partFailed);
  });

  it('open for an address of a message, which gets the focus; the address is used once', async () => {
    const old = many('s1', NOW - 86_400_000);
    old.messages = [personalMessage({ id: 'm_old', at: NOW - 86_400_000, read: true })];
    await open({
      path: '/personal?m=m_old',
      routes: { ...threadOf(many('s2', NOW), old), '/personal/messages/m_old': { message: old.messages[0] } },
      conversations: { s2: sync('s2', many('s2', NOW).entries) },
    });
    await waitFor(() => document.activeElement?.getAttribute('data-message') === 'm_old', 4_000);
    expect(parts()).toEqual(['s1', 's2']);
    expect(router.state.location.search).toBe('');
  });

  it('says that a message is gone, and stays where it is', async () => {
    const said = vi.spyOn(toast, 'info');
    const world = ONE();
    await open({
      ...world,
      path: '/personal?m=m_9',
      routes: { ...world.routes, '/personal/messages/m_9': stubError('E_NOT_FOUND', 'gone') },
    });
    await waitFor(() => said.mock.calls.length > 0, 4_000);
    expect(said.mock.calls).toEqual([[THREAD.search.messageGone]]);
    expect(parts()).toEqual(['s1']);
    expect(calls.filter(({ path }) => path.endsWith('/messages/m_9'))).toHaveLength(1);
  });
});

describe('a card', () => {
  const question = personalMessage({
    id: 'm_7',
    jobId: 'j_1',
    text: 'Write to me@shop.example or see https://shop.example/a. <b>Now</b>',
    question: 'How many cables?',
    at: NOW + 1,
  });

  it('opens no page from its words, only from its sources', async () => {
    const source = { title: 'The shop', url: 'https://shop.example/a' };
    await open(ONE([{ ...question, sources: [source] }]));
    await shows('Write to me@shop.example');
    const card = document.querySelector('[data-message=m_7]')!;
    const links = [...card.querySelectorAll('a')].map((link) => link.getAttribute('href'));
    expect(links.filter((href) => href?.startsWith('/personal/') !== true)).toEqual(['https://shop.example/a']);
    expect(card.querySelector('b')).toBeNull();
    expect(card.querySelector('a[href^=https]')!.textContent).toContain('The shop');
  });

  it('is answered from the box: the words above it, the focus in it, and the message it answers', async () => {
    const world = ONE([question]);
    await open({
      ...world,
      routes: { ...world.routes, 'POST /personal/prompt': { conversationId: 's1', reply: { turnId: 't1' } } },
    });
    await shows('How many cables?');
    await press(button(THREAD.card.answer));
    await waitFor(() => document.activeElement === box());
    expect(text()).toContain('To: How many cables?');
    write('Two', 'insertText');
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 1);
    expect(posts('/personal/prompt')).toEqual([{ text: 'Two', pasted: [], about: 'message:m_7' }]);
    // The line goes with the message.
    expect(box()!.closest('form')!.textContent).not.toContain('To: How many cables?');
    expect(document.querySelector('[data-part=s1]')!.textContent).toContain('To: How many cables?');
  });

  it('that was deleted meanwhile does not hold the answer back: the words go alone', async () => {
    const world = ONE([question]);
    await open({
      ...world,
      routes: {
        ...world.routes,
        'POST /personal/prompt': sequence(stubError('E_NOT_FOUND', 'gone'), {
          conversationId: 's1',
          reply: { turnId: 't1' },
        }),
      },
    });
    await shows('How many cables?');
    await press(button(THREAD.card.answer));
    write('Two', 'insertText');
    await enter();
    await shows(THREAD.message.aboutGone);
    expect(box()!.value).toBe('Two');
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 2);
    expect(posts('/personal/prompt')[1]).toEqual({ text: 'Two', pasted: [] });
  });

  it('is open again when Done did not work', async () => {
    const world = ONE([question]);
    const failing = deferred(STUB_FAILURE);
    await open({ ...world, routes: { ...world.routes, 'POST /personal/messages/done': failing.body } });
    await shows('How many cables?');
    const card = (): Element => document.querySelector('[data-message=m_7]')!;
    await press(button(THREAD.card.done, card()));
    await waitFor(() => byRole(card(), 'button', THREAD.card.answer) === null);
    failing.release();
    await waitFor(() => byRole(card(), 'button', THREAD.card.answer) !== null);
    expect(byRole(card(), 'alert')).not.toBeNull();
  });

  it('comes with the brief after "Less of this", until Undo', async () => {
    const world = ONE([question]);
    const quiet = { ...question, state: 'done' as const };
    await open({
      ...world,
      routes: {
        ...world.routes,
        'POST /personal/messages/m_7/answer': { message: quiet },
        'PATCH /personal/jobs/j_1': { job: personalJob() },
      },
    });
    await shows('How many cables?');
    await press(button(THREAD.card.less));
    await waitFor(() => posts('/personal/messages/m_7/answer').length === 1);
    expect(posts('/personal/messages/m_7/answer')).toEqual([{ answer: 'quieter' }]);
    await shows('Monitor comes with the brief now');
    const undo = allByRole(document, 'button').find((node) => node.textContent!.startsWith('Undo'))!;
    await press(undo);
    await waitFor(() => posts('/personal/jobs/j_1').length === 1);
    expect(posts('/personal/jobs/j_1')).toEqual([{ delivery: 'message' }]);
  });

  it('is read once it was on the screen for a second, and not before', async () => {
    const seen: Array<(entry: object) => void> = [];
    class Watch {
      constructor(callback: IntersectionObserverCallback) {
        seen.push((entry) => callback([entry as IntersectionObserverEntry], this as unknown as IntersectionObserver));
      }
      observe(): void {}
      unobserve(): void {}
      disconnect(): void {}
    }
    vi.stubGlobal('IntersectionObserver', Watch);
    try {
      const world = ONE([question]);
      await open({ ...world, routes: { ...world.routes, 'POST /personal/messages/read': {} } });
      await shows('How many cables?');
      const target = document.querySelector('[data-message=m_7]')!;
      const entry = { target, isIntersecting: true, intersectionRatio: 1, intersectionRect: { height: 100 } };
      act(() => seen.at(-1)!(entry));
      await act(() => new Promise<void>((resolve) => setTimeout(resolve, 300)));
      expect(posts('/personal/messages/read')).toEqual([]);
      await waitFor(() => posts('/personal/messages/read').length === 1, 3_000);
      expect(posts('/personal/messages/read')).toEqual([{ ids: ['m_7'] }]);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('a proposed job', () => {
  const draft = personalJob({ id: 'j_5', title: 'Papers', state: 'draft', nextAt: null, updatedAt: NOW });
  const entries = [user('Every Friday, papers'), draftCall('c1', 'j_5'), answer('Here it is')];
  const world = (routes: ApiStub): World => ({
    routes: {
      ...threadOf(bodyOf(S1, entries)),
      '/personal/jobs': { jobs: [draft] },
      'POST /personal/jobs/preview': { when: '', next: [], problem: null },
      ...routes,
    },
    conversations: { s1: sync('s1', entries) },
  });

  it('is turned on as it stood on the card, and the focus stays in the card', async () => {
    const on = { ...draft, state: 'on' as const, nextAt: NOW + 86_400_000, updatedAt: NOW + 1 };
    await open(world({ 'POST /personal/jobs/j_5/proposal': { job: on } }));
    await waitFor(() => byRole(document, 'button', THREAD.plan.turnOn) !== null, 4_000);
    const turnOn = button(THREAD.plan.turnOn);
    turnOn.focus();
    await press(turnOn);
    await shows(THREAD.plan.on);
    expect(posts('/personal/jobs/j_5/proposal')).toEqual([{ accept: true, seen: NOW }]);
    expect(document.querySelector('[data-proposal]')!.contains(document.activeElement)).toBe(true);
  });

  it('shows the version of now when it changed meanwhile, and turns that one on only when asked again', async () => {
    const moved = { ...draft, title: 'Papers and talks', updatedAt: NOW + 9 };
    await open(
      world({
        '/personal/jobs': sequence({ jobs: [draft] }, { jobs: [moved] }),
        'POST /personal/jobs/j_5/proposal': sequence(stubError('E_CONFLICT', 'moved', 'job-changed'), {
          job: { ...moved, state: 'on', updatedAt: NOW + 10 },
        }),
      }),
    );
    await waitFor(() => byRole(document, 'button', THREAD.plan.turnOn) !== null, 4_000);
    await press(button(THREAD.plan.turnOn));
    await shows(THREAD.plan.moved);
    await shows('Papers and talks');
    expect(posts('/personal/jobs/j_5/proposal')).toHaveLength(1);
    await press(button(THREAD.plan.turnOn));
    await shows(THREAD.plan.on);
    expect(posts('/personal/jobs/j_5/proposal')[1]).toEqual({ accept: true, seen: NOW + 9 });
  });

  it('has buttons on its newest card only; the older one leads there', async () => {
    const twice = [...entries, user('Rather on Monday'), draftCall('c2', 'j_5'), answer('Changed')];
    await open({
      ...world({ ...threadOf(bodyOf(S1, twice)) }),
      conversations: { s1: sync('s1', twice) },
    });
    await shows(THREAD.plan.below);
    expect(allByRole(document, 'button', THREAD.plan.turnOn)).toHaveLength(1);
    const newest = document.querySelector('[data-proposal="s1/c2"]')!;
    expect(newest.contains(button(THREAD.plan.turnOn))).toBe(true);
    await press(button(THREAD.plan.show));
    await waitFor(() => newest.contains(document.activeElement) || newest === document.activeElement);
  });
});

describe('a promise that set nothing', () => {
  it('says so and opens the form with the words of the user', async () => {
    const world = ONE();
    await open({
      ...world,
      state: { notSet: { sessionId: 's1', text: 'Remind me of the plants', at: NOW + 5 } },
      routes: { ...world.routes, 'POST /personal/jobs/preview': { when: '', next: [], problem: null } },
    });
    await shows(THREAD.notSet.title);
    await press(button(THREAD.notSet.action));
    await waitFor(() => byRole(document, 'dialog') !== null);
    const dialog = byRole(document, 'dialog')!;
    const fields = [...dialog.querySelectorAll<HTMLInputElement>('input, textarea')].map(({ value }) => value);
    expect(fields).toContain('Remind me of the plants');
  });
});

describe('the first page', () => {
  it('puts a starter into the box and waits for the user to send it', async () => {
    await open({ routes: { '/personal/thread': { parts: [], hasMore: false } } });
    const stretch = 'Remind me in 2 minutes to stretch';
    await shows(stretch);
    await press(allByRole(document, 'button').find((node) => node.textContent!.includes(stretch))!);
    await waitFor(() => document.activeElement === box());
    expect(box()!.value).toBe(stretch);
    expect(posts('/personal/prompt')).toEqual([]);
  });
});

describe('the search', () => {
  it('goes to the part of the hit and gives the focus to the message', async () => {
    const old = bodyOf(partOf('s0', NOW - 86_400_000), [
      user('Which routers?', NOW - 86_400_000),
      answer('Three', NOW - 86_399_000),
    ]);
    const filler = Array.from({ length: 24 }, (_, i) => (i % 2 === 0 ? user(`Ask ${i}`) : answer(`Say ${i}`)));
    await open({
      routes: {
        ...threadOf(bodyOf(S1, filler), old),
        '/personal/search': {
          hits: [{ sessionId: 's0', at: NOW - 86_400_000, who: 'user', text: 'Which routers?' }],
          hasMore: false,
        },
      },
      conversations: { s1: sync('s1', filler) },
    });
    await shows('Ask 22');
    expect(parts()).toEqual(['s1']);
    await press(button(THREAD.search.open));
    await waitFor(() => byRole(document, 'searchbox') !== null);
    const field = byRole(document, 'searchbox') as HTMLInputElement;
    act(() => {
      Reflect.set(HTMLInputElement.prototype, 'value', 'routers', field);
      field.dispatchEvent(new InputEvent('input', { bubbles: true }));
    });
    await shows('Which routers?');
    await act(async () => {
      field.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    await waitFor(() => parts().length === 2, 4_000);
    await waitFor(() => document.activeElement?.textContent?.includes('Which routers?') === true, 4_000);
    expect(document.activeElement!.closest('[data-part]')!.getAttribute('data-part')).toBe('s0');
  });
});
