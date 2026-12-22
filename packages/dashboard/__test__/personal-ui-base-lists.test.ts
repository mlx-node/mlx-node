/** @vitest-environment happy-dom */

/** The state and the lists of Personal over a real port: which answer wins, what shows meanwhile, the way back of a write. */

import { act, createElement, Fragment, type ReactElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { ApiCall } from '../src/runtime.js';
import { TODAY_GAP_MS, useJobs, useMessages, useNotes, useToday } from '../ui/src/lib/personal/lists.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { personalState as personalStateStore, usePersonal } from '../ui/src/lib/personal/state.js';
import { addNote, changeNote, markDone, pausePersonal, setJobState } from '../ui/src/lib/personal/writes.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { personalJob, personalMessage, personalNote, personalState } from './helpers/personal-ui.js';
import { deferred, sequence, STUB_FAILURE, stubApi, type ApiStub, type StubbedApi, waitFor } from './render.js';

let api: StubbedApi | undefined;
let calls: string[] = [];

function serve(routes: ApiStub): StubbedApi {
  calls = [];
  api = stubApi(routes, { onCall: ({ method, path }: ApiCall) => calls.push(`${method} ${path}`) });
  return api;
}

const countOf = (call: string): number => calls.filter((item) => item === call).length;
const text = (): string => document.body.textContent ?? '';
const shows = (words: string): Promise<unknown> => waitFor(() => text().includes(words));

function push(more: Parameters<typeof personalState>[0]): void {
  act(() => api!.emitChatHost({ type: 'personal', state: personalState(more) }));
}

/** Mounts a list as a page does: once the state of this connection is known. */
async function show(list: () => ReactElement): Promise<void> {
  const before = personalStateStore.getSnapshot().state;
  const Probe = (): null => {
    usePersonal();
    return null;
  };
  mount(createElement(Probe));
  await waitFor(() => personalStateStore.getSnapshot().state !== before);
  rerender(createElement(Fragment, null, createElement(Probe), createElement(list)));
}

const revs = (rev: number) => ({ thread: rev, messages: rev, jobs: rev, notes: rev, activity: rev, settings: rev });

afterEach(async () => {
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  vi.useRealTimers();
});

describe('the state', () => {
  function State(): ReactElement {
    const { state, isMissing, error } = usePersonal();
    const words = state === null ? 'none' : `${state.agentName} ${state.isPaused ? 'paused' : 'goes on'}`;
    return createElement('p', null, `${words} missing:${isMissing} error:${error !== null}`);
  }

  it('keeps what the stream pushed when the first answer comes later', async () => {
    const first = deferred({ state: personalState({ agentName: 'Old' }) });
    serve({ '/personal/state': first.body });
    mount(createElement(State));
    await waitFor(() => api!.chatWatchers() > 0 && calls.length > 0);
    push({ agentName: 'New' });
    await shows('New');
    first.release();
    await act(() => new Promise<void>((resolve) => setTimeout(resolve, 20)));
    expect(text()).toContain('New');
  });

  it('keeps a push that came while a switch was on its way', async () => {
    const pause = deferred({ state: personalState({ isPaused: true }) });
    serve({ '/personal/state': { state: personalState() }, 'POST /personal/pause': pause.body });
    mount(createElement(State));
    await shows('goes on');
    const paused = pausePersonal('hour');
    await waitFor(() => countOf('POST /api/personal/pause') === 1);
    push({ agentName: 'Bo' });
    pause.release();
    await act(async () => void (await paused));
    expect(text()).toContain('Bo goes on');
  });

  it('knows an older computer by its 404 and other failures from it', async () => {
    serve({});
    mount(createElement(State));
    await shows('missing:true');
    unmountAll();
    const closed = api!.closed;
    api!();
    await closed;
    serve({ '/personal/state': STUB_FAILURE });
    mount(createElement(State));
    await shows('error:true');
    expect(text()).toContain('missing:false');
  });

  it('reads the state of the next connection and shows the last one until then', async () => {
    serve({ '/personal/state': { state: personalState({ agentName: 'Before' }) } });
    mount(createElement(State));
    await shows('Before');
    const closed = api!.closed;
    api!();
    await closed;
    expect(text()).toContain('Before');
    const next = deferred({ state: personalState({ agentName: 'After' }) });
    serve({ '/personal/state': next.body });
    await waitFor(() => countOf('GET /api/personal/state') === 1);
    expect(text()).toContain('Before');
    next.release();
    await shows('After');
  });
});

describe('a list', () => {
  function Jobs(): ReactElement {
    const { data, isRefreshing, error } = useJobs();
    const rows = data === null ? 'nothing' : data.map((job) => `${job.title}:${job.state}`).join(' ');
    return createElement('p', null, `[${rows}]${isRefreshing ? ' again' : ''}${error === null ? '' : ' failed'}`);
  }

  it('keeps the old rows while it loads again, and loads once more when its rev moved meanwhile', async () => {
    const second = deferred({ jobs: [personalJob({ title: 'Second' })] });
    serve({
      '/personal/state': { state: personalState() },
      '/personal/jobs': sequence({ jobs: [personalJob({ title: 'First' })] }, second.body, {
        jobs: [personalJob({ title: 'Third' })],
      }),
    });
    await show(Jobs);
    await shows('First');
    push({ rev: revs(2) });
    await shows('[First:on] again');
    push({ rev: revs(3) });
    second.release();
    await shows('Third');
    expect(text()).not.toContain('again');
    expect(countOf('GET /api/personal/jobs')).toBe(3);
  });

  it('does not load again when only another list moved', async () => {
    serve({ '/personal/state': { state: personalState() }, '/personal/jobs': { jobs: [personalJob()] } });
    await show(Jobs);
    await shows('Papers');
    push({ rev: { ...revs(1), notes: 9 } });
    await flush();
    expect(countOf('GET /api/personal/jobs')).toBe(1);
  });

  it('shows a change at once and puts the old row back when the host refuses it', async () => {
    serve({
      '/personal/state': { state: personalState() },
      '/personal/jobs': { jobs: [personalJob()] },
      'POST /personal/jobs/j_1/state': STUB_FAILURE,
    });
    await show(Jobs);
    await shows('Papers:on');
    let refused: unknown = null;
    act(() => {
      setJobState('j_1', 'paused').catch((error: unknown) => {
        refused = error;
      });
    });
    expect(text()).toContain('Papers:paused');
    await waitFor(() => refused !== null);
    await shows('Papers:on');
  });

  it('holds a change until a load that began after the write is there', async () => {
    const stale = deferred({ jobs: [personalJob()] });
    serve({
      '/personal/state': { state: personalState() },
      '/personal/jobs': sequence({ jobs: [personalJob()] }, stale.body, { jobs: [personalJob({ state: 'paused' })] }),
      'POST /personal/jobs/j_1/state': { job: personalJob({ state: 'paused' }) },
    });
    await show(Jobs);
    await shows('Papers:on');
    // A load that began before the write still has the old state.
    push({ rev: revs(2) });
    await waitFor(() => countOf('GET /api/personal/jobs') === 2);
    await act(async () => void (await setJobState('j_1', 'paused')));
    stale.release();
    await waitFor(() => countOf('GET /api/personal/jobs') === 3);
    expect(text()).toContain('Papers:paused');
    await waitFor(() => !text().includes('again'));
    expect(text()).toContain('Papers:paused');
  });
});

describe('a list with pages', () => {
  let more = (): void => {};
  function Messages(): ReactElement {
    const { data, loadMore } = useMessages();
    more = loadMore;
    return createElement('p', null, data === null ? 'nothing' : `${data.rows.map(({ id }) => id).join(' ')}.`);
  }
  const page = (ids: string[], hasMore: boolean) => ({
    messages: ids.map((id) => personalMessage({ id })),
    hasMore,
  });

  it('stays open as far as it was when a new row comes, with no row twice', async () => {
    serve({
      '/personal/state': { state: personalState() },
      '/personal/messages': sequence(
        page(['m_4', 'm_3'], true),
        page(['m_2', 'm_1'], false),
        page(['m_5', 'm_4'], true),
        page(['m_4', 'm_3'], true),
        page(['m_2', 'm_1'], false),
      ),
    });
    await show(Messages);
    await shows('m_4 m_3.');
    act(() => more());
    await shows('m_4 m_3 m_2 m_1.');
    expect(calls.at(-1)).toBe('GET /api/personal/messages?before=m_3');
    push({ rev: revs(2) });
    await shows('m_5 m_4 m_3 m_2 m_1.');
  });

  it('marks a message done in the thread and takes it out of Today', async () => {
    const message = personalMessage({ question: 'Which size?' });
    const need = {
      id: 'message:m_1',
      kind: 'message',
      title: 'GPU prices',
      detail: 'Which size?',
      at: 1,
      jobId: 'j_1',
      messageId: 'm_1',
    };
    const today = {
      brief: null,
      needs: [need],
      comingUp: [],
      watching: { count: 0, checkedAt: null, changedAt: null },
    };
    serve({
      '/personal/state': { state: personalState() },
      '/personal/today': today,
      '/personal/messages': { messages: [message], hasMore: false },
      'POST /personal/messages/done': STUB_FAILURE,
    });
    function Both(): ReactElement {
      const needs = useToday().data?.needs.length;
      const state = useMessages().data?.rows[0]?.state;
      return createElement('p', null, `needs:${needs} state:${state}`);
    }
    await show(Both);
    await shows('needs:1 state:open');
    let isBack = false;
    act(() => {
      markDone(['m_1']).catch(() => {
        isBack = true;
      });
    });
    expect(text()).toContain('needs:0 state:done');
    await waitFor(() => isBack);
    await shows('needs:1 state:open');
  });
});

describe('notes', () => {
  it('counts the rows of a search on, and keeps the last rows until the next search answers', async () => {
    const slow = deferred({ notes: [personalNote({ id: 'n_2', text: 'Tea' })], hasMore: false, total: 1 });
    serve({
      '/personal/state': { state: personalState() },
      '/personal/notes': sequence({ notes: [personalNote()], hasMore: false, total: 1 }, slow.body),
      'PATCH /personal/notes/n_2': { note: personalNote({ id: 'n_2', text: 'Green tea' }) },
      'POST /personal/notes': STUB_FAILURE,
    });
    function Notes({ query }: { query: string }): ReactElement {
      const { data, isLoading } = useNotes({ query });
      return createElement('p', null, `${data?.rows.map((note) => note.text).join()} of ${data?.total} ${isLoading}`);
    }
    mount(createElement(Notes, { query: '' }));
    await shows('80 m²');
    rerender(createElement(Notes, { query: 'tea' }));
    expect(text()).toContain('80 m²');
    expect(text()).toContain('false');
    slow.release();
    await shows('Tea of 1');
    await act(async () => {
      await expect(addNote({ kind: 'fact', text: 'x' })).rejects.toThrow();
    });
    let isDone = false;
    act(
      () =>
        void changeNote('n_2', { text: 'Green tea' }).then(
          () => (isDone = true),
          () => (isDone = true),
        ),
    );
    expect(text()).toContain('Green tea');
    await waitFor(() => isDone);
  });
});

describe('the looks of a monitor', () => {
  // A look that found nothing moves no rev.
  const MINUTE = 60_000;
  const today = (count: number) => ({
    brief: null,
    needs: [],
    comingUp: [],
    watching: { count, checkedAt: null, changedAt: null },
  });
  function Both(): ReactElement {
    const [jobs, day] = [useJobs().data, useToday().data];
    return createElement('p', null, jobs === null || day === null ? 'nothing' : 'both');
  }
  /** How often each list loaded in the next two minutes. */
  async function loadsOf(job: Parameters<typeof personalJob>[0], count: number): Promise<number[]> {
    serve({
      '/personal/state': { state: personalState() },
      '/personal/jobs': { jobs: [personalJob(job)] },
      '/personal/today': today(count),
    });
    await show(Both);
    await shows('both');
    const lists = ['GET /api/personal/jobs', 'GET /api/personal/today'];
    const before = lists.map(countOf);
    await act(() => vi.advanceTimersByTimeAsync(2 * MINUTE));
    await flush();
    return lists.map((call, index) => countOf(call) - before[index]!);
  }
  const due = { kind: 'monitor', nextAt: Date.now() - MINUTE } as const;

  it('bring the jobs and Today again once a minute when their time has passed', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], shouldAdvanceTime: true });
    const [jobs, days] = await loadsOf(due, 1);
    expect(jobs).toBe(2);
    expect(days).toBe(2);
  });

  it('load nothing while no monitor looks, while the next look is ahead, or while nobody sees the page', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], shouldAdvanceTime: true });
    expect(await loadsOf({ kind: 'routine', nextAt: due.nextAt }, 0)).toEqual([0, 0]);
    const again = async (): Promise<void> => {
      unmountAll();
      act(() => forgetShown());
      const closed = api!.closed;
      api!();
      await closed;
    };
    await again();
    expect((await loadsOf({ ...due, nextAt: Date.now() + 60 * MINUTE }, 1))[0]).toBe(0);
    await again();
    const seen = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    expect(await loadsOf(due, 1)).toEqual([0, 0]);
    seen.mockRestore();
  });
});

describe('today', () => {
  it('is read at most once in 5 seconds, and the last move is not lost', async () => {
    const today = { brief: null, needs: [], comingUp: [], watching: { count: 0, checkedAt: null, changedAt: null } };
    serve({ '/personal/state': { state: personalState() }, '/personal/today': today });
    function Today(): ReactElement {
      return createElement('p', null, useToday().data === null ? 'nothing' : 'today');
    }
    await show(Today);
    await shows('today');
    const before = countOf('GET /api/personal/today');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    for (let rev = 2; rev < 8; rev++) push({ rev: revs(rev) });
    expect(countOf('GET /api/personal/today')).toBe(before);
    await act(() => vi.advanceTimersByTimeAsync(TODAY_GAP_MS));
    vi.useRealTimers();
    await waitFor(() => countOf('GET /api/personal/today') === before + 1);
  });
});
