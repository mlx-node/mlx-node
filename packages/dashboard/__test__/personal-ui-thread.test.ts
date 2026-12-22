/** @vitest-environment happy-dom */

/** The thread of Personal in use: what a send, a stream, a card and a failed write do to it. */

import { act, createElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { TranscriptEntry, TurnMetric } from '../src/agent-sessions/types.js';
import { headLine, refusalText } from '../src/chat/personal/result-text.js';
import type { TranscriptOp, TurnState } from '../src/chat/types.js';
import type { MessagePoint, PersonalMessage, PersonalRun, ThreadPart, ThreadPartBody } from '../src/personal/types.js';
import type { ChatScope } from '../src/rpc/protocol.js';
import type { ApiCall } from '../src/runtime.js';
import { ROUTINE_FORM } from '../ui/src/components/arc-x/agent-routines/routine-words.js';
import { THREAD } from '../ui/src/components/personal/thread-strings.js';
import { CHAT } from '../ui/src/lib/chat-strings.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { toast } from '../ui/src/lib/toast.js';
import { getDraftHostScope, writeFailedInScope } from '../ui/src/pages/chat/drafts.js';
import { forgetConversation } from '../ui/src/pages/chat/use-conversation.js';
import { ROUTINES_PAGE } from '../ui/src/pages/personal/routines/routines-strings.js';
import { putDraft } from '../ui/src/pages/personal/thread/draft.js';
import { type ShownPart, useThreadOpen } from '../ui/src/pages/personal/thread/parts.js';
import { READ_MS } from '../ui/src/pages/personal/thread/seen.js';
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
let watched: ChatScope[] = [];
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
  watched = [];
  const ids = Object.keys(conversations);
  api = stubApi(
    {
      ...BASE,
      '/personal/state': { state: personalState({ conversationId: ids[0] ?? null, ...state }) },
      ...routes,
    },
    { onCall: (call) => calls.push(call), onWatch: (scope) => watched.push(scope), chat: { conversations } },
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

describe('the message box', () => {
  it('has the focus when the user comes to the thread', async () => {
    await open(ONE());
    await shows('Good morning to you');
    await waitFor(() => document.activeElement === box());
    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => box() === null);
    await act(() => router.navigate('/personal'));
    await waitFor(() => box() !== null && document.activeElement === box(), 4_000);
  });

  it('leaves the focus on a tab that was pressed, on the card of the address, and on a touch screen', async () => {
    const world = ONE([personalMessage({ id: 'm_7' })]);
    const pause = (): Promise<void> => act(() => new Promise<void>((resolve) => setTimeout(resolve, 60)));
    await open({ ...world, routes: { ...world.routes, '/personal/notes': { notes: [], total: 0, hasMore: false } } });
    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => box() === null);
    const tab = byRole(document, 'tab', PERSONAL.tabs.thread)!;
    act(() => {
      tab.focus();
      void router.navigate('/personal');
    });
    await waitFor(() => box() !== null, 4_000);
    await pause();
    expect(document.activeElement).toBe(byRole(document, 'tab', PERSONAL.tabs.thread));

    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => box() === null);
    act(() => (document.activeElement as HTMLElement).blur());
    await act(() => router.navigate('/personal?m=m_7'));
    await waitFor(() => document.activeElement?.getAttribute('data-message') === 'm_7', 4_000);
    await pause();
    expect(document.activeElement!.getAttribute('data-message')).toBe('m_7');

    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => box() === null);
    act(() => (document.activeElement as HTMLElement).blur());
    const touch = vi.spyOn(navigator, 'maxTouchPoints', 'get').mockReturnValue(5);
    await act(() => router.navigate('/personal'));
    await waitFor(() => box() !== null, 4_000);
    await pause();
    expect(document.activeElement).not.toBe(box());
    touch.mockRestore();
  });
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

  it('keeps every message that did not go, names it, and gives it up only when the user says so', async () => {
    const [first, second] = [deferred(STUB_FAILURE), deferred(STUB_FAILURE)];
    const sentOne = { conversationId: 's1', reply: { queued: 'q1' } };
    const world = ONE();
    await open({
      ...world,
      routes: { ...world.routes, 'POST /personal/prompt': sequence(first.body, second.body, sentOne) },
    });
    await shows('Good morning to you');
    write('First thing', 'insertText');
    await enter();
    write('Second thing', 'insertText');
    first.release();
    await shows('“First thing” was not sent.');
    await enter();
    write('Third thing', 'insertText');
    second.release();
    await waitFor(() => posts('/personal/prompt').length === 2);
    await flush();
    // A message that went is no reason to forget the ones that did not.
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 3);
    await shows('“First thing” was not sent.');
    await press(button(THREAD.message.discard));
    await shows('“Second thing” was not sent.');
    expect(text()).not.toContain('“First thing”');
    await press(button(THREAD.message.discard));
    await waitFor(() => byRole(document, 'button', 'Try again') === null);
    expect(posts('/personal/prompt').map((body) => (body as { text: string }).text)).toEqual([
      'First thing',
      'Second thing',
      'Third thing',
    ]);
  });

  it('says of the message in the box that it was not sent, not of the one that waits beside it', async () => {
    const first = deferred(STUB_FAILURE);
    const world = ONE();
    await open({
      ...world,
      routes: { ...world.routes, 'POST /personal/prompt': sequence(first.body, STUB_FAILURE) },
    });
    await shows('Good morning to you');
    write('First thing', 'insertText');
    await enter();
    write('Second thing', 'insertText');
    first.release();
    await shows('“First thing” was not sent.');
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 2 && box()!.value === 'Second thing');
    await shows(THREAD.message.notSent);
    expect(text()).not.toContain('“First thing” was not sent.');
    write('Second thing, put right', 'insertText');
    await shows('“First thing” was not sent.');
    expect(text()).not.toContain(THREAD.message.notSent);
  });

  it('names what it answers above the new words, also when it goes before the stream is there', async () => {
    const question = personalMessage({ id: 'm_7', question: 'How many cables?', at: NOW + 1 });
    const world = ONE([question]);
    const { s1, ...none } = world.conversations!;
    await open({
      ...world,
      conversations: none,
      state: { conversationId: 's1' },
      routes: {
        ...world.routes,
        'POST /personal/prompt': { conversationId: 's1', reply: { turnId: 't1' } },
      },
    });
    await shows('How many cables?');
    await press(button(THREAD.card.answer));
    write('Three of them', 'insertText');
    await enter();
    await waitFor(() => posts('/personal/prompt').length === 1);
    const about = [...document.querySelectorAll('[data-part=s1] [data-turn]')].filter((node) =>
      node.textContent!.includes('To: How many cables?'),
    );
    expect(about).toHaveLength(1);
    expect(about[0]!.textContent).toContain('Three of them');
    expect(isIn('Three of them')).toBe(1);
    expect(s1!.entries).toHaveLength(2);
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

describe('an answer with the code of a view', () => {
  const VIEW = '```ui\n<Card title="Cards">\n  <Button send="Buy the Aurora 70">Buy it</Button>\n</Card>\n```';
  const ANSWER = `The two cards:\n\n${VIEW}\n\nThe smaller one is cheaper.`;
  const about = (words: string): TranscriptEntry[] => [user('Which card?'), answer(words)];

  it('shows it as code, in the live part and in an older one, and asks the host for no views', async () => {
    const old = partOf('s0', NOW - 1_000, { endedAt: NOW - 500 });
    await open({
      routes: threadOf(bodyOf(S1, about(ANSWER)), bodyOf(old, about(ANSWER))),
      conversations: { s1: sync('s1', about(ANSWER)) },
      path: '/personal',
    });
    await shows('The smaller one is cheaper.');
    // Two short parts: the older one comes with the page.
    await waitFor(() => parts().length === 2, 4_000);
    for (const part of document.querySelectorAll('[data-part]')) {
      expect(part.querySelector('pre')!.textContent).toContain('<Button send="Buy the Aurora 70">Buy it</Button>');
    }
    expect(document.querySelector('[data-gen-ui]')).toBeNull();
    const names = allByRole(document, 'button').map((node) => node.getAttribute('aria-label') ?? node.textContent);
    for (const name of ['Buy it', CHAT.genui.fix, CHAT.genui.openPage]) expect(names).not.toContain(name);
    expect(watched.filter(({ scope }) => scope === 'conversation')).toEqual([
      { scope: 'conversation', conversationId: 's1' },
    ]);
  });

  it('is code from its first line, with no place kept for a view, and is copied whole', async () => {
    const writeText = vi.fn(async () => undefined);
    const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    try {
      await open({
        ...ONE(),
        conversations: { s1: sync('s1', about('The two cards:\n\n```ui\n<Card ti'), { turn: turn('t1') }) },
      });
      await waitFor(() => (document.querySelector('[data-part] pre')?.textContent ?? '').includes('<Card ti'));
      expect(text()).not.toContain(CHAT.genui.building);
      ops('s1', 1, { op: 'text', index: 1, append: 'tle="Cards"/>\n```\n' });
      ops('s1', 2, { op: 'push', entry: { kind: 'turn-end', ts: NOW, stopReason: 'end_turn' } });
      chat('s1', { type: 'turn', seq: 3, turn: null, turnId: 't1' });
      await waitFor(() => byRole(document, 'button', CHAT.copyAnswer) !== null, 4_000);
      await press(button(CHAT.copyAnswer));
      await waitFor(() => writeText.mock.calls.length === 1);
      expect(writeText).toHaveBeenCalledWith('The two cards:\n\n```ui\n<Card title="Cards"/>\n```');
    } finally {
      if (original === undefined) Reflect.deleteProperty(navigator, 'clipboard');
      else Object.defineProperty(navigator, 'clipboard', original);
    }
  });
});

describe('the way back to the end', () => {
  it('names nothing new when the stream brings what the page has read from the files already', async () => {
    vi.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockReturnValue(2_000);
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(500);
    await open({ ...ONE(), state: { conversationId: null } });
    await shows('Good morning to you');
    const isThere = (name: string): boolean => byRole(document, 'button', name) !== null;
    const root = [...document.querySelectorAll('*')].find((node) => node.scrollTop > 0)!;
    act(() => {
      root.dispatchEvent(new WheelEvent('wheel', { deltaY: -40 }));
      root.scrollTop = 100;
      root.dispatchEvent(new Event('scroll'));
    });
    await waitFor(() => isThere(CHAT.jump));
    push({ conversationId: 's1' });
    await waitFor(() => api!.chatWatchers('s1') > 0);
    await flush();
    expect(isThere(CHAT.jumpNew)).toBe(false);
    ops('s1', 1, { op: 'push', entry: answer('One more thing') });
    await waitFor(() => isThere(CHAT.jumpNew));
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

  /** Eight sessions, the newest first: s8 has a page of entries, each one before it `size`. */
  const past = (size: number): ThreadPartBody[] =>
    Array.from({ length: 8 }, (_part, i) => {
      const at = NOW - i * 86_400_000;
      const entries = Array.from({ length: i === 0 ? 20 : size }, (_line, n) =>
        (n % 2 === 0 ? user : answer)(`part ${8 - i} line ${n}`, at),
      );
      return bodyOf(partOf(`s${8 - i}`, at), entries);
    });
  /** How many parts the page had, each time that changed. */
  const counted = (): number[] => {
    const seen: number[] = [parts().length];
    const observer = new MutationObserver(() => {
      if (seen.at(-1) !== parts().length) seen.push(parts().length);
    });
    observer.observe(document.body, { childList: true, subtree: true });
    return seen;
  };

  it('open one after the other down to an old place, and do not all come again with the next visit', async () => {
    const all = past(60);
    await open({ routes: threadOf(...all), conversations: { s8: sync('s8', all[0]!.entries) } });
    await shows('part 8 line 18');
    const seen = counted();
    await act(() => router.navigate('/personal?part=s3'));
    await waitFor(() => document.activeElement?.getAttribute('data-part') === 's3', 8_000);
    expect(seen).toEqual([1, 2, 3, 4, 5, 6]);
    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => box() === null);
    await act(() => router.navigate('/personal'));
    await shows('part 8 line 18');
    expect(parts()).toEqual(['s8']);
  });

  it('stop on the way to an old place when the user presses Escape or scrolls', async () => {
    const all = past(2);
    await open({ routes: threadOf(...all), conversations: { s8: sync('s8', all[0]!.entries) } });
    await shows('part 8 line 18');
    for (const [part, stop] of [
      ['s5', () => window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))],
      ['s1', () => window.dispatchEvent(new WheelEvent('wheel', { deltaY: -40 }))],
    ] as const) {
      const count = parts().length + 1;
      const observer = new MutationObserver(() => {
        if (parts().length < count) return;
        observer.disconnect();
        stop();
      });
      observer.observe(document.body, { childList: true, subtree: true });
      await act(() => router.navigate(`/personal?part=${part}`));
      await waitFor(() => parts().length >= count, 4_000);
      await act(() => new Promise<void>((resolve) => setTimeout(resolve, 100)));
      // One more can be on its way.
      expect(parts().length).toBeLessThanOrEqual(count + 1);
      expect(parts()).not.toContain(part);
    }
    // The way there is still open, and so few parts are there again at the next visit.
    await act(() => router.navigate('/personal?part=s1'));
    await waitFor(() => document.activeElement?.getAttribute('data-part') === 's1', 8_000);
    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => box() === null);
    await act(() => router.navigate('/personal'));
    await shows('part 8 line 18');
    expect(parts()).toHaveLength(8);
  });

  it('open no more of them when the user goes to a card that is there', async () => {
    const all = past(2);
    const card = personalMessage({ id: 'm_9', at: NOW + 1, read: true });
    all[0] = { ...all[0]!, messages: [card] };
    await open({
      routes: { ...threadOf(...all), '/personal/messages/m_9': { message: card } },
      conversations: { s8: sync('s8', all[0]!.entries) },
    });
    await shows('part 8 line 18');
    let count = 0;
    const observer = new MutationObserver(() => {
      if (parts().length < 2) return;
      observer.disconnect();
      count = parts().length;
      void router.navigate('/personal?m=m_9');
    });
    observer.observe(document.body, { childList: true, subtree: true });
    await act(() => router.navigate('/personal?part=s1'));
    await waitFor(() => document.activeElement?.getAttribute('data-message') === 'm_9', 4_000);
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 200)));
    // One more can be on its way.
    expect(parts().length).toBeLessThanOrEqual(count + 1);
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

  it('stay closed when the user presses Escape before the page knows where the message is', async () => {
    const old = many('s1', NOW - 86_400_000);
    old.messages = [personalMessage({ id: 'm_old', at: NOW - 86_400_000, read: true })];
    const where = deferred({ message: old.messages[0] });
    await open({
      path: '/personal?m=m_old',
      routes: { ...threadOf(many('s2', NOW), old), '/personal/messages/m_old': where.body },
      conversations: { s2: sync('s2', many('s2', NOW).entries) },
    });
    await waitFor(() => calls.some(({ path }) => path.endsWith('/messages/m_old')));
    act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })));
    where.release();
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 200)));
    expect(parts()).toEqual(['s2']);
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

describe('"New since"', () => {
  it('stands above the first unread card, also when that card comes with an older part', async () => {
    const day = 86_400_000;
    const card = (id: string, at: number): PersonalMessage => personalMessage({ id, title: `Card ${id}`, at });
    const old = bodyOf(partOf('s0', NOW - day), [user('Yesterday', NOW - day)], [card('m_10', NOW - day + 1)]);
    const late = deferred(old);
    await open({
      routes: {
        ...threadOf(bodyOf(S1, [user('Good morning')], [card('m_15', NOW + 1)]), old),
        '/personal/thread/s0': late.body,
      },
      conversations: { s1: sync('s1', [user('Good morning')]) },
    });
    await flush();
    late.release();
    await shows('Card m_10');
    const line = document.querySelector('[data-new-since]')!;
    expect(line.nextElementSibling!.getAttribute('data-message')).toBe('m_10');
    expect(document.querySelectorAll('[data-new-since]')).toHaveLength(1);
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
    await shows('Monitor comes with the brief from now on');
    const undo = allByRole(document, 'button').find((node) => node.textContent!.startsWith('Undo'))!;
    await press(undo);
    await waitFor(() => posts('/personal/jobs/j_1').length === 1);
    expect(posts('/personal/jobs/j_1')).toEqual([{ delivery: 'message' }]);
    // Undo opens nothing again, and says so.
    await shows('Undone. The message stays done.');
  });

  it('says after "Less of this" that it comes without a notification while the brief is off', async () => {
    const world = ONE([question]);
    const quiet = { ...question, state: 'done' as const };
    const entries = [user('Good morning'), answer('Good morning to you')];
    await open({
      ...world,
      routes: {
        ...world.routes,
        '/personal/settings': { settings: { brief: { on: false, time: '08:00', days: 'daily', wishes: '' } } },
        '/personal/thread/s1': sequence(bodyOf(S1, entries, [question]), bodyOf(S1, entries, [quiet])),
        'POST /personal/messages/m_7/answer': { message: quiet },
      },
    });
    await shows('How many cables?');
    await press(button(THREAD.card.less));
    await shows('Monitor comes without a notification from now on');
    await shows(THREAD.card.quietedSilent);
    expect(text()).not.toContain(THREAD.card.quieted);
  });

  it('of a routine that has ended offers to turn it on again, and one that was deleted offers neither', async () => {
    const ended = { ...question, jobEnded: true };
    const gone = personalMessage({ id: 'm_8', jobId: 'j_8', title: 'Old news', at: NOW + 1, jobGone: true });
    const world = ONE([ended, gone]);
    await open({
      ...world,
      routes: {
        ...world.routes,
        '/personal/jobs': { jobs: [personalJob({ state: 'ended' })] },
        'POST /personal/jobs/j_1/state': { job: personalJob() },
      },
    });
    await shows('Old news');
    const card = (id: string): Element => document.querySelector(`[data-message=${id}]`)!;
    expect(byRole(document, 'button', THREAD.card.less)).toBeNull();
    expect(byRole(card('m_8'), 'button', THREAD.card.again)).toBeNull();
    expect(card('m_8').querySelector('a')).toBeNull();
    await press(button(THREAD.card.again, card('m_7')));
    await waitFor(() => posts('/personal/jobs/j_1/state').length === 1);
    expect(posts('/personal/jobs/j_1/state')).toEqual([{ state: 'on' }]);
    await waitFor(() => card('m_7').textContent!.includes(THREAD.card.isAgain));
  });

  it('is said when it comes while the page is open, and not with the page or with an older part', async () => {
    const later = personalMessage({ id: 'm_9', title: 'GPU prices', text: 'It is back.', at: NOW + 9 });
    const world = ONE([question]);
    await open({
      ...world,
      routes: {
        ...world.routes,
        '/personal/thread/s1': sequence(
          bodyOf(S1, [user('Good morning'), answer('Good morning to you')], [question]),
          bodyOf(S1, [user('Good morning'), answer('Good morning to you')], [question, later]),
        ),
      },
    });
    await shows('How many cables?');
    const said = (): string =>
      [...document.querySelectorAll('[role=status].sr-only')].map((node) => node.textContent).join('|');
    expect(said()).not.toContain('How many cables?');
    push({ conversationId: 's1', rev: { ...personalState().rev, messages: 2 } });
    await waitFor(() => said().includes('Monitor: GPU prices. It is back.'), 4_000);
    expect(said()).not.toContain('me@shop.example');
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

  it('is not read behind another window or a dialog, and the second begins when the user is back', async () => {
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
    const hasFocus = vi.spyOn(document, 'hasFocus').mockReturnValue(false);
    const pause = (ms: number): Promise<void> => act(() => new Promise<void>((resolve) => setTimeout(resolve, ms)));
    try {
      const world = ONE([question]);
      const container = await open({ ...world, routes: { ...world.routes, 'POST /personal/messages/read': {} } });
      await shows('How many cables?');
      const target = document.querySelector('[data-message=m_7]')!;
      const entry = { target, isIntersecting: true, intersectionRatio: 1, intersectionRect: { height: 100 } };
      act(() => seen.at(-1)!(entry));
      await pause(READ_MS + 200);
      expect(posts('/personal/messages/read')).toEqual([]);
      // The window is in front again, with a dialog over the page.
      container.setAttribute('aria-hidden', 'true');
      hasFocus.mockReturnValue(true);
      act(() => void window.dispatchEvent(new Event('focus')));
      await pause(READ_MS + 200);
      expect(posts('/personal/messages/read')).toEqual([]);
      // A real one marks only what was there when it opened, never a card that comes behind it.
      const dialog = document.createElement('div');
      dialog.setAttribute('role', 'dialog');
      document.body.appendChild(dialog);
      container.removeAttribute('aria-hidden');
      await pause(READ_MS + 200);
      expect(posts('/personal/messages/read')).toEqual([]);
      dialog.remove();
      await pause(READ_MS / 2);
      expect(posts('/personal/messages/read')).toEqual([]);
      await waitFor(() => posts('/personal/messages/read').length === 1, 3_000);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('a proposed job', () => {
  const draft = personalJob({ id: 'j_5', title: 'Papers', state: 'draft', nextAt: null, updatedAt: NOW });
  const entries = [user('Every Friday, papers'), draftCall('c1', 'j_5'), answer('Here it is')];
  /** The title of the form in the card. */
  const titleField = (): HTMLInputElement | null => document.querySelector('[data-proposal] form input');
  const retitle = (words: string): void =>
    act(() => {
      const field = titleField()!;
      Reflect.set(HTMLInputElement.prototype, 'value', words, field);
      field.dispatchEvent(new InputEvent('input', { bubbles: true }));
    });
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
    expect(document.body.textContent).not.toContain(THREAD.plan.fromPage);
    expect(posts('/personal/jobs/j_5/proposal')).toEqual([{ accept: true, seen: NOW }]);
    expect(document.querySelector('[data-proposal]')!.contains(document.activeElement)).toBe(true);
  });

  it('says that its words can come from a page, when the chat had one', async () => {
    await open(world({ '/personal/jobs': { jobs: [{ ...draft, fromPage: true }] } }));
    await shows(THREAD.plan.fromPage);
    const id = button(THREAD.plan.turnOn).getAttribute('aria-describedby');
    expect(document.getElementById(id ?? '')?.textContent).toBe(THREAD.plan.fromPage);
  });

  it('of a monitor names no next time before its first look has ended', async () => {
    const look = personalJob({ ...draft, kind: 'monitor', state: 'on', nextAt: Date.now(), updatedAt: NOW + 1 });
    await open(world({ 'POST /personal/jobs/j_5/proposal': { job: look } }));
    await waitFor(() => byRole(document, 'button', THREAD.plan.turnOn) !== null, 4_000);
    await press(button(THREAD.plan.turnOn));
    const card = document.querySelector('[data-proposal]')!;
    await waitFor(() => byRole(card, 'button', THREAD.plan.turnOn) === null);
    expect(card.textContent).toContain(THREAD.plan.on);
    expect(card.textContent).not.toContain('Next');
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

  it('names itself when it asks for its next times, so the app opens no address that nobody has seen', async () => {
    await open(world({}));
    await waitFor(() => posts('/personal/jobs/preview').length === 1, 4_000);
    expect(posts('/personal/jobs/preview')[0]).toMatchObject({ jobId: 'j_5' });
  });

  it('keeps the open form with what was typed while the user looks at another page', async () => {
    await open(world({}));
    await waitFor(() => byRole(document, 'button', 'Change') !== null, 4_000);
    await press(button('Change'));
    await waitFor(() => titleField() !== null, 4_000);
    retitle('Papers on heat pumps');
    await act(() => router.navigate('/personal/memory'));
    await waitFor(() => titleField() === null);
    await act(() => router.navigate('/personal'));
    await waitFor(() => titleField() !== null, 4_000);
    expect(titleField()!.value).toBe('Papers on heat pumps');
    // Cancel forgets it.
    await press(button(ROUTINE_FORM.cancel));
    await waitFor(() => byRole(document, 'button', 'Change') !== null);
    await press(button('Change'));
    await waitFor(() => titleField() !== null);
    expect(titleField()!.value).toBe('Papers');
  });

  it('is not turned on by the second click of a double click on Save', async () => {
    const saved = { ...draft, title: 'Papers on heat pumps', updatedAt: NOW + 5 };
    await open(
      world({
        'PATCH /personal/jobs/j_5': { job: saved },
        'POST /personal/jobs/j_5/proposal': { job: { ...saved, state: 'on', updatedAt: NOW + 6 } },
      }),
    );
    await waitFor(() => byRole(document, 'button', 'Change') !== null, 4_000);
    await press(button('Change'));
    await waitFor(() => titleField() !== null, 4_000);
    retitle(saved.title);
    await press(button(ROUTINES_PAGE.form.save));
    await waitFor(() => byRole(document, 'button', THREAD.plan.turnOn) !== null, 4_000);
    const click = (detail: number): Promise<void> =>
      act(async () => {
        button(THREAD.plan.turnOn).dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, detail }));
      });
    await click(2);
    expect(posts('/personal/jobs/j_5/proposal')).toEqual([]);
    // A key press has no second one.
    await click(0);
    await waitFor(() => posts('/personal/jobs/j_5/proposal').length === 1);
  });

  it('says that it was not turned on, and offers to, when the user said no; one that ran has ended', async () => {
    const refused = { ...draft, state: 'ended' as const, neverOn: true };
    await open(world({ '/personal/jobs': { jobs: [refused] } }));
    await shows(THREAD.plan.notOn);
    expect(byRole(document, 'button', THREAD.plan.turnOn)).not.toBeNull();
  });

  it('of a reminder says it when its time passes on the open card, and cannot be turned on any more', async () => {
    const plan = { type: 'once' as const, at: Date.now() + 1_500 };
    const reminder = { ...draft, kind: 'reminder' as const, task: '', plan };
    const passed = 'This time has passed. Choose a later one.';
    const previews = sequence({ when: '', next: [plan.at], problem: null }, { when: '', next: [], problem: passed });
    await open(world({ '/personal/jobs': { jobs: [reminder] }, 'POST /personal/jobs/preview': previews }));
    await waitFor(() => posts('/personal/jobs/preview').length === 1, 4_000);
    expect(document.body.textContent).not.toContain(passed);
    await waitFor(() => Date.now() > plan.at, 3_000);
    // The clock of the window moves, as it does with each minute.
    act(() => void document.dispatchEvent(new Event('visibilitychange')));
    await shows(passed);
    expect((button(THREAD.plan.turnOn) as HTMLButtonElement).disabled).toBe(true);
  });

  it('of a reminder that nobody turned on offers it only while its time is ahead', async () => {
    const refused = { ...draft, kind: 'reminder' as const, state: 'ended' as const, neverOn: true };
    const jobs = [{ ...refused, plan: { type: 'once' as const, at: Date.now() - 60_000 } }];
    await open(world({ '/personal/jobs': { jobs } }));
    await shows(THREAD.plan.notOn);
    expect(byRole(document, 'button', THREAD.plan.turnOn)).toBeNull();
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

describe('a routine that was changed by name', () => {
  it('says which one and its new time, from the answer of the tool', async () => {
    const call: TranscriptEntry = {
      kind: 'tool',
      ts: NOW,
      id: 'c1',
      name: 'use_tool',
      title: '',
      status: 'completed',
      input: JSON.stringify({ tool_name: 'mlx_personal__routine_draft', tool_input: { id: 'j_1', time: '09:30' } }),
      output: `${headLine({ kind: 'changed', job: 'routine', id: 'j_1' })}\n"New papers", weekdays at 09:30, next Wednesday 2026-12-23 09:30.`,
    };
    const entries = [user('Change New papers to 09:30'), call, answer('It is at 09:30 now')];
    await open({ routes: threadOf(bodyOf(S1, entries)), conversations: { s1: sync('s1', entries) } });
    await shows('New papers · Weekdays at 09:30');
  });
});

describe('a row of a call', () => {
  const call = (tool_name: string, output: string): TranscriptEntry => ({
    kind: 'tool',
    ts: NOW,
    id: 'c1',
    name: 'use_tool',
    title: '',
    status: 'completed',
    input: JSON.stringify({ tool_name: `mlx_personal__${tool_name}`, tool_input: { title: 'Call the school' } }),
    output,
  });
  const page = (row: TranscriptEntry, routes: ApiStub = {}): World => {
    const entries = [user('Remind me at 5 to call the school'), row, answer('I will')];
    return { routes: { ...threadOf(bodyOf(S1, entries)), ...routes }, conversations: { s1: sync('s1', entries) } };
  };
  const change = (): Element | null => byRole(document, 'link', `${THREAD.rows.change}: Call the school`);

  it('that set a reminder leads to its form while the reminder is there', async () => {
    const reminder = headLine({ kind: 'reminder', id: 'j_4', at: '2026-12-23T09:00' });
    const live = personalJob({ id: 'j_4', kind: 'reminder', title: 'Call the school' });
    // The host keeps a job in the list for a while after its end.
    const jobs = sequence({ jobs: [live] }, { jobs: [{ ...live, state: 'ended', nextAt: null }] });
    await open(page(call('reminder_set', reminder), { '/personal/jobs': jobs }));
    await waitFor(() => change() !== null, 4_000);
    expect(change()!.getAttribute('href')).toBe('/personal/routines?j=j_4&edit=1');
    push({ conversationId: 's1', rev: { ...personalState().rev, jobs: 2 } });
    await waitFor(() => change() === null, 4_000);
    expect(text()).toContain('Call the school');
  });

  it('that needs the web says that Web search is off, with the way to its settings', async () => {
    await open(page(call('routine_draft', refusalText('no-web', 'Web search is off. Tell the user.'))));
    await shows(PERSONAL.tools.noWeb);
    expect(byRole(document, 'link', CHAT.webSettings)!.getAttribute('href')).toBe('/providers');
    expect(text()).not.toContain('Tell the user');
  });
});

describe('Pause', () => {
  it('stands in the menu beside Today, and says until when it lasts; Resume takes its place', async () => {
    const until = NOW + 3_600_000;
    const paused = personalState({ conversationId: 's1', isPaused: true, pausedUntil: until });
    const world = ONE();
    await open({
      ...world,
      routes: {
        ...world.routes,
        'POST /personal/pause': { state: paused },
        'POST /personal/resume': { state: personalState({ conversationId: 's1' }) },
      },
    });
    await shows('Good morning to you');
    await press(button(THREAD.menu.label));
    const items = (): string[] =>
      [...document.querySelectorAll('[role=menuitem]')].map((item) => item.getAttribute('data-label') ?? '');
    expect(items()).toEqual(
      [THREAD.menu.hour, THREAD.menu.tomorrow, THREAD.menu.pause, PERSONAL.store.settings].map((label) =>
        label.toLowerCase(),
      ),
    );
    await press(byRole(document, 'menuitem', THREAD.menu.hour)!);
    await waitFor(() => posts('/personal/pause').length === 1);
    expect(posts('/personal/pause')).toEqual([{ until: 'hour' }]);
    await shows('Paused until');
    await press(button(THREAD.menu.label));
    expect(items()).toEqual([THREAD.menu.resume, PERSONAL.store.settings].map((label) => label.toLowerCase()));
    await press(byRole(document, 'menuitem', THREAD.menu.resume)!);
    await waitFor(() => posts('/personal/resume').length === 1);
    await waitFor(() => !text().includes('Paused until'), 4_000);
  });

  it('does not hide why the task of the user does not start', async () => {
    const waiting = { count: 1, why: 'engine-off' as const };
    await open({ ...ONE(), state: { isPaused: true, now: { ...personalState().now, waiting } } });
    await shows(PERSONAL.waiting['engine-off']);
    expect(byRole(document, 'button', THREAD.status.start)).not.toBeNull();
    expect(text()).not.toContain(THREAD.status.paused);
  });
});

describe('older parts by keyboard', () => {
  it('are announced, and the keyboard goes on from the oldest one when the button is gone', async () => {
    const old = bodyOf(partOf('s0', NOW - 86_400_000), [user('Which routers?', NOW - 86_400_000)]);
    const filler = Array.from({ length: 24 }, (_, i) => (i % 2 === 0 ? user(`Ask ${i}`) : answer(`Say ${i}`)));
    await open({ routes: threadOf(bodyOf(S1, filler), old), conversations: { s1: sync('s1', filler) } });
    await shows('Ask 22');
    const earlier = button(PERSONAL.thread.earlier);
    earlier.focus();
    await press(earlier);
    await waitFor(() => parts().length === 2, 4_000);
    await shows(THREAD.earlierLoaded);
    expect(document.activeElement?.getAttribute('data-part')).toBe('s0');
  });
});

describe('the brief', () => {
  it('opens what a routine wrote from its point, and the page of a routine only without that', async () => {
    const points: MessagePoint[] = [
      { text: 'New papers are there', jobId: 'j_1', source: null, actBy: null, runId: 'r_9' },
      { text: 'Send the tax form', jobId: 'j_1', source: null, actBy: null },
    ];
    const brief = personalMessage({ id: 'm_5', kind: 'brief', title: 'Brief', text: '2 things', points, jobId: null });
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
      sessionId: 's_9',
      model: 'some-model',
      tokens: 900,
      sources: [],
    };
    const output = { message: 'Three papers on heat pumps.', report: null, question: null };
    const world = ONE([brief]);
    await open({
      ...world,
      routes: { ...world.routes, '/personal/runs/r_9': { run, message: null, output, entries: [] } },
    });
    await shows('New papers are there');
    await press(button('New papers are there'));
    await waitFor(() => byRole(document, 'dialog')?.textContent?.includes('heat pumps') === true, 4_000);
    expect(router.state.location.pathname).toBe('/personal');
    await press(button('Close drawer'));
    await waitFor(() => byRole(document, 'dialog') === null, 4_000);
    await press(button('Send the tax form'));
    await waitFor(() => router.state.location.pathname === '/personal/routines');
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

  it('shows the ideas that need the web behind the others while no provider is on', async () => {
    await open({ routes: { '/personal/thread': { parts: [], hasMore: false } } });
    await shows('Watch a page for a change');
    expect(text()).toContain('Plan my day');
    expect(text()).not.toContain('Something to read each morning');
  });

  it('keeps its card, and the first message under it, while the new conversation loads', async () => {
    const hello = personalMessage({ id: 'm_1', kind: 'hello', title: 'Hello', text: 'I am here.', at: NOW - 60_000 });
    const first = partOf('s1', NOW);
    const body = deferred(bodyOf(first, [user('Remind me at 5')], [hello]));
    await open({
      routes: {
        '/personal/thread': sequence({ parts: [], hasMore: false }, { parts: [first], hasMore: false }),
        '/personal/thread/s1': body.body,
        '/personal/messages': { messages: [hello], hasMore: false },
        'POST /personal/prompt': { conversationId: 's1', reply: { turnId: 't1' } },
      },
    });
    await shows('I am here.');
    const lost: string[] = [];
    const look = (): void => {
      if (isIn('Remind me at 5') !== 1 || !text().includes('I am here.')) lost.push(text());
      if (text().includes(PERSONAL.loading)) lost.push(PERSONAL.loading);
    };
    write('Remind me at 5', 'insertText');
    await enter();
    look();
    const observer = new MutationObserver(look);
    observer.observe(document.body, { childList: true, subtree: true });
    await waitFor(() => posts('/personal/prompt').length === 1);
    push({ conversationId: 's1', rev: { ...personalState().rev, thread: 2 } });
    await waitFor(() => calls.some(({ path }) => path.endsWith('/thread/s1')), 4_000);
    await flush();
    body.release();
    await waitFor(() => parts()[0] === 's1');
    await flush();
    observer.disconnect();
    expect(lost).toEqual([]);
  });
});

describe('an answer that arrives', () => {
  it('leaves the "To" lines of the part as they are, so that the messages of the user are not drawn again', async () => {
    await open(ONE());
    await shows('Good morning to you');
    let shown: ShownPart | undefined;
    function Probe(): null {
      shown = useThreadOpen('s1').parts.at(-1);
      return null;
    }
    mount(createElement(Probe));
    const last = (): string => JSON.stringify(shown?.entries.at(-1));
    await waitFor(() => last().includes('Good morning to you'));
    const { about } = shown!;
    ops('s1', 1, { op: 'push', entry: answer('One') });
    ops('s1', 2, { op: 'text', index: 2, append: ' word more' });
    await waitFor(() => last().includes('One word more'));
    expect(shown!.about).toBe(about);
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

  it('has the focus on its button on the way, and keeps it when the user presses Escape', async () => {
    const old = bodyOf(partOf('s0', NOW - 86_400_000), [user('Which routers?', NOW - 86_400_000)]);
    const filler = Array.from({ length: 24 }, (_, i) => (i % 2 === 0 ? user(`Ask ${i}`) : answer(`Say ${i}`)));
    const late = deferred(old);
    await open({
      routes: {
        ...threadOf(bodyOf(S1, filler), old),
        '/personal/thread/s0': late.body,
        '/personal/search': {
          hits: [{ sessionId: 's0', at: NOW - 86_400_000, who: 'user', text: 'Which routers?' }],
          hasMore: false,
        },
      },
      conversations: { s1: sync('s1', filler) },
    });
    await shows('Ask 22');
    await press(button(THREAD.search.open));
    await waitFor(() => byRole(document, 'searchbox') !== null);
    const field = byRole(document, 'searchbox') as HTMLInputElement;
    act(() => {
      Reflect.set(HTMLInputElement.prototype, 'value', 'routers', field);
      field.dispatchEvent(new InputEvent('input', { bubbles: true }));
    });
    await waitFor(() => document.querySelector('[data-hits] button') !== null, 4_000);
    act(() => field.focus());
    await act(async () => {
      field.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    const hasFocus = (): boolean => document.activeElement === button(THREAD.search.open);
    await waitFor(hasFocus);
    act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })));
    late.release();
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 200)));
    expect(parts()).toEqual(['s1']);
    expect(hasFocus()).toBe(true);
  });

  it('goes to the card when the words are those of a card', async () => {
    const card = personalMessage({ id: 'm_3', title: 'Router', text: 'The Alder 3 is back.', at: NOW + 1 });
    const world = ONE([card]);
    await open({
      ...world,
      routes: {
        ...world.routes,
        '/personal/messages/m_3': { message: card },
        '/personal/search': {
          hits: [{ sessionId: 's1', at: NOW + 1, who: 'assistant', text: 'The Alder 3 is back.', messageId: 'm_3' }],
          hasMore: false,
        },
      },
    });
    await shows('The Alder 3 is back.');
    await press(button(THREAD.search.open));
    await waitFor(() => byRole(document, 'searchbox') !== null);
    const field = byRole(document, 'searchbox') as HTMLInputElement;
    act(() => {
      Reflect.set(HTMLInputElement.prototype, 'value', 'Alder', field);
      field.dispatchEvent(new InputEvent('input', { bubbles: true }));
    });
    await waitFor(() => document.querySelector('[data-hits] button') !== null, 4_000);
    await press(document.querySelector<HTMLElement>('[data-hits] button')!);
    await waitFor(() => document.activeElement?.getAttribute('data-message') === 'm_3', 4_000);
  });
});
