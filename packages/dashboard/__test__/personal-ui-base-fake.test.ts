/** The Personal of the dev harness: the real routes over a played agent, so a page can be looked at in each state. */

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { personalWorlds } from '../scripts/dev/fake-personal.js';
import type { ChatHostEvent, ConversationEvent } from '../src/chat/types.js';
import type {
  NoteChange,
  PersonalJob,
  PersonalMessage,
  PersonalRunBody,
  PersonalState,
  PersonalToday,
  ThreadHit,
  ThreadPartBody,
} from '../src/personal/types.js';
import type { RpcRuntime } from '../src/rpc/host.js';
import { READY_CHAT_HOST } from './render.js';

const host: RpcRuntime = {
  call: () => Promise.resolve({ ok: true, status: 200, body: 'the app itself' }),
  subscribe: () => () => {},
  watchLive: () => () => {},
  watchChat: (_scope, send) => {
    send({ type: 'state', state: READY_CHAT_HOST });
    return () => {};
  },
};

async function call<T>(world: RpcRuntime, method: string, path: string, body?: unknown): Promise<T> {
  const answer = await world.call({ method, path: `/api/personal/${path}`, body });
  if (!answer.ok) throw new Error(`${answer.status} ${answer.reason ?? answer.message}`);
  return answer.body as T;
}

afterEach(() => void vi.useRealTimers());

const TIMES = ['00:00', '01:24', '12:00', '23:50'];

describe('the fake Personal', () => {
  // Its messages are minutes and hours old, so the time of day must not change what a page shows.
  it.each(TIMES)('starts with something for every part of the pages at %s', async (time) => {
    vi.useFakeTimers({ toFake: ['Date'], now: new Date(`2026-12-23T${time}`) });
    const world = personalWorlds(host)('full');
    const { state } = await call<{ state: PersonalState }>(world, 'GET', 'state');
    const today = await call<PersonalToday>(world, 'GET', 'today');
    expect(state.needs).toBe(today.needs.length);
    expect(new Set(today.needs.map(({ kind }) => kind))).toEqual(new Set(['draft', 'change', 'message', 'problem']));
    expect(state.now.running).not.toBeNull();
    expect(state.unread.length).toBeGreaterThan(0);
    const { jobs } = await call<{ jobs: PersonalJob[] }>(world, 'GET', 'jobs');
    expect(new Set(jobs.map(({ kind }) => kind)).size).toBe(4);
    const part = await call<ThreadPartBody>(world, 'GET', `thread/${state.conversationId}`);
    expect(part.entries.some(({ kind }) => kind === 'tool')).toBe(true);
  });

  it.each(TIMES)('has an example of what is rare at %s', async (time) => {
    vi.useFakeTimers({ toFake: ['Date'], now: new Date(`2026-12-23T${time}`) });
    const world = personalWorlds(host)('full:rare');
    const { state } = await call<{ state: PersonalState }>(world, 'GET', 'state');
    expect(state.zone).not.toBe('');
    const { changes } = await call<{ changes: NoteChange[] }>(world, 'GET', 'changes');
    expect(new Set(changes.map(({ canUndo }) => canUndo))).toEqual(new Set([true, false]));
    const { jobs } = await call<{ jobs: PersonalJob[] }>(world, 'GET', 'jobs');
    expect(jobs.filter(({ neverOn }) => neverOn).map(({ title }) => title)).toEqual(['Weather at seven']);
    const { messages } = await call<{ messages: PersonalMessage[] }>(world, 'GET', 'messages?limit=100');
    const titles = (which: 'jobEnded' | 'jobGone'): string[] =>
      messages.filter((message) => message[which]).map(({ title }) => title);
    expect([titles('jobEnded'), titles('jobGone')]).toEqual([['Parcel with the lamp'], ['Football results']]);
    const today = await call<PersonalToday>(world, 'GET', 'today');
    expect(new Set(today.needs.map(({ asks }) => asks ?? false))).toEqual(new Set([true, false]));
    expect(today.comingUp.find(({ messageId }) => messageId !== undefined)).toMatchObject({
      title: 'Water the plants',
    });
    const kept = today.brief!.points.find((point) => typeof point.runId === 'string')!;
    const run = await call<PersonalRunBody>(world, 'GET', `runs/${kept.runId}`);
    expect(run).toMatchObject({ message: null, output: { message: expect.stringContaining('9B') } });
    const { hits } = await call<{ hits: ThreadHit[] }>(world, 'GET', 'search?q=quiet');
    expect(hits.map(({ messageId }) => messageId !== undefined)).toContain(true);
  });

  it('answers a message on the stream of the thread and keeps what it made', async () => {
    vi.useFakeTimers();
    const world = personalWorlds(host)('empty');
    const states: PersonalState[] = [];
    const stop = world.watchChat!({ scope: 'host' }, (event) => {
      const { type } = event as ChatHostEvent;
      if (type === 'personal') states.push((event as Extract<ChatHostEvent, { type: 'personal' }>).state);
    });
    const { conversationId } = await call<{ conversationId: string }>(world, 'POST', 'prompt', {
      text: 'Remind me tomorrow to water the plants.',
    });
    const events: ConversationEvent[] = [];
    world.watchChat!({ scope: 'conversation', conversationId }, (event) => events.push(event as ConversationEvent));
    expect(events[0]?.type).toBe('sync');
    await vi.advanceTimersByTimeAsync(10_000);
    expect(events.at(-1)).toMatchObject({ type: 'turn', turn: null, outcome: 'completed' });
    expect(states.at(-1)!.rev.jobs).toBeGreaterThan(states[0]!.rev.jobs);
    const { jobs } = await call<{ jobs: PersonalJob[] }>(world, 'GET', 'jobs');
    expect(jobs.map(({ kind }) => kind)).toEqual(['reminder']);
    stop();
  });

  it('keeps the calls of the app itself, and refuses the ones the thread does not take', async () => {
    const world = personalWorlds(host)('full');
    expect(await world.call({ method: 'GET', path: '/api/health' })).toMatchObject({ body: 'the app itself' });
    const { state } = await call<{ state: PersonalState }>(world, 'GET', 'state');
    const compact = `/api/chat/conversations/${state.conversationId}/compact`;
    expect(await world.call({ method: 'POST', path: compact })).toMatchObject({ reason: 'personal-session' });
  });

  it('plays the states that are hard to reach', async () => {
    const worldOf = personalWorlds(host);
    await expect(call(worldOf('off'), 'GET', 'jobs')).rejects.toThrow('personal-off');
    await expect(call(worldOf('locked'), 'GET', 'notes')).rejects.toThrow('personal-store');
    await expect(call(worldOf('none'), 'GET', 'state')).rejects.toThrow('404');
    await expect(call(worldOf('fail'), 'POST', 'pause', { until: null })).rejects.toThrow('500');
    const { state } = await call<{ state: PersonalState }>(worldOf('unreadable'), 'POST', 'reset', { what: 'aside' });
    expect(state.problem).toBeNull();
    expect(() => worldOf('emty')).toThrow('emty');
  });
});
