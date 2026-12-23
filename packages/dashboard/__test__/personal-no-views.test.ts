/**
 * Personal draws no views (docs/personal-agent.md): in Personal the words of the user allow a note or a job, and a
 * button of a view sends its text as one. The whole app with the real engine of the views: the same answer is a tree in
 * Chat and plain text here.
 */

import { existsSync } from 'node:fs';
import { join } from 'node:path';

import { expect, it } from 'vite-plus/test';

import type { ConversationEvent } from '../src/chat/types.js';
import { UI_CHAT_PROMPT } from '../src/chat/ui/prompt.js';
import type { GenuiModule } from '../src/chat/ui/types.js';
import type { PersonalJob } from '../src/personal/types.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import { until, type Json } from './helpers/chat-fake.js';
import { eventually, type PersonalApp } from './helpers/personal-app.js';
import { told } from './helpers/personal-fakes.js';
import { MINUTE } from './helpers/personal-store.js';
import { answers, app, DONE, now, runOf, task, working, WORKS, type App } from './helpers/scripted-personal.js';

/** An answer with a view, and with the marker of one that the app asks the model for. */
const VIEWS = [
  'Two hotels fit.',
  '```ui\n<Badge tone="success">Booked</Badge>\n```',
  '```ui-request\n{intent: "compare the hotels by price"}\n```',
].join('\n\n');
const genui = (): Promise<GenuiModule> => import('@mlx-node/genui') as Promise<GenuiModule>;

/** A new conversation in Chat on a page that draws views. */
async function chats({ runtime }: PersonalApp): Promise<{ id: string; seen: ConversationEvent[] }> {
  const body = { mode: 'chat', text: 'Which hotel?' };
  const made = await runtime.call({ method: 'POST', path: '/api/chat/conversations', body });
  if (!made.ok) throw new Error(made.message);
  const { id } = (made.body as { conversation: { id: string } }).conversation;
  const seen: ConversationEvent[] = [];
  runtime.watchChat({ scope: 'conversation', conversationId: id, ui: 1 }, (event) =>
    seen.push(event as ConversationEvent),
  );
  return { id, seen };
}
/** How often the app asked the model for a view. */
const passes = ({ engine }: App): number => engine.requests.filter((request) => request.path === '/v1/messages').length;
const hasUi = (event: ConversationEvent): boolean => (event as { ui?: unknown }).ui !== undefined;

it('draws no views: an answer with one is text, whatever a page asks for, and no button writes in the thread', async () => {
  const answer = [{ steps: [{ sleepMs: 100 }, { text: VIEWS }, ...DONE] }];
  const personal = await app({ prompts: answer, chat: answer, runs: [answers(told(VIEWS))] }, { genui });
  const { runtime, paths } = personal;
  const peer = createRemoteScopedRuntime(runtime);
  await personal.start();
  const thread = await personal.say('Which hotel?');
  const seen: ConversationEvent[] = [];
  const scope = { scope: 'conversation', conversationId: thread, ui: 1 } as const;
  for (const side of [runtime, peer]) side.watchChat!(scope, (event) => seen.push(event as ConversationEvent));
  await personal.idle();
  await personal.after(MINUTE);
  const { job } = (await personal.post('jobs', task())) as { job: PersonalJob };
  await eventually(async () => (await runOf(personal, job.id))?.state === 'done');
  const { sessionId } = (await runOf(personal, job.id))!;

  await until(() => seen.filter((event) => event.type === 'sync').length === 2);
  const part = JSON.stringify(await personal.get(`thread/${thread}`));
  expect(part).toContain('<Badge tone=');
  expect(part).toContain('```ui-request');
  expect(seen.filter(hasUi)).toEqual([]);
  expect(passes(personal)).toBe(0);

  // The same answer in Chat is a tree and one call for the marker.
  const chat = await chats(personal);
  await until(() => passes(personal) === 1);
  await until(() => chat.seen.some(hasUi));
  await until(() => existsSync(join(paths.uiState, `${chat.id}.json`)));
  expect(existsSync(join(paths.uiState, `${thread}.json`))).toBe(false);

  // Only Chat tells its model how to write one.
  const prompts = personal.sent('session/new').map(({ _meta }) => {
    const { name, promptBody } = (_meta as { agentProfile: { name: string; promptBody: string } }).agentProfile;
    return [name, promptBody.includes(UI_CHAT_PROMPT) || promptBody.includes('```ui')];
  });
  expect(prompts).toEqual([
    ['mlx-personal', false],
    ['mlx-personal-run', false],
    ['mlx-chat', true],
  ]);

  const fence = { entry: 1, ordinal: 0, key: '1:0:0000000000000000' };
  const uiEvent = { ...fence, node: 'n1', kind: 'send' };
  const calls: Array<[path: string, body: Json]> = [thread, sessionId!].flatMap((id) => {
    const own = `/api/chat/conversations/${id}`;
    return [
      [`${own}/prompt`, { text: 'Book it.', uiEvent }],
      [`${own}/prompt`, { text: 'Book it.', whenBusy: 'queue', uiEvent }],
      [`${own}/ui/input`, { ...fence, name: 'nights', value: 2, client: 'c1', n: 1 }],
      [`${own}/ui/pass`, fence],
    ];
  });
  calls.push(['/api/personal/prompt', { text: 'Book it.', uiEvent }]);
  for (const [path, body] of calls) {
    for (const side of [runtime, peer]) {
      expect(await side.call({ method: 'POST', path, body }), path).toMatchObject({
        ok: false,
        code: 'E_CONFLICT',
        reason: 'personal-session',
      });
    }
  }
  expect(JSON.stringify(personal.sent('session/prompt'))).not.toContain('Book it.');
});

it('a run waits while Chat builds a view, and gives way to one that the user asks for again', async () => {
  const chat = [{ steps: [{ sleepMs: 100 }, { text: VIEWS }, ...DONE] }];
  const personal = await app({ runs: [WORKS], chat }, { genui });
  const { engine, runtime } = personal;
  let built = (): void => {};
  engine.script(({ path }) => {
    if (path !== '/v1/messages') return { json: { input_tokens: 1 } };
    return { status: 500, until: new Promise<void>((resolve) => (built = resolve)) };
  });
  /** Whether a run works after each of a few minutes, with time for one to start. */
  const minutes = async (): Promise<boolean[]> => {
    const works: boolean[] = [];
    for (let minute = 0; minute < 3; minute += 1) {
      await personal.after(MINUTE);
      await new Promise((resolve) => setTimeout(resolve, 60));
      works.push((await now(personal)).running !== null);
    }
    return works;
  };

  await personal.start();
  const jobId = await working(personal);
  const { id } = await chats(personal);
  await until(() => passes(personal) === 1 && runtime.busyConversations().length === 0);
  expect(await minutes()).toEqual([false, false, false]);
  expect(await runOf(personal, jobId)).toMatchObject({ state: 'waiting' });
  built();
  await eventually(async () => (await minutes()).at(-1) === true);

  // No turn runs beside this one, so nothing but the view itself can tell the run.
  const seen: ConversationEvent[] = [];
  runtime.watchChat({ scope: 'conversation', conversationId: id, ui: 1 }, (event) =>
    seen.push(event as ConversationEvent),
  );
  await until(() => seen.length > 0);
  const [entry] = (seen[0] as Extract<ConversationEvent, { type: 'sync' }>).ui!;
  const ordinal = entry!.fences.findIndex((fence) => fence.meta.kind === 'pass');
  const again = { entry: entry!.e, ordinal, key: entry!.fences[ordinal]!.meta.key };
  const path = `/api/chat/conversations/${id}/ui/pass`;
  expect(await runtime.call({ method: 'POST', path, body: again })).toMatchObject({ ok: true });
  await until(() => passes(personal) === 2);
  await eventually(async () => (await now(personal)).running === null);
  expect(await runOf(personal, jobId)).toMatchObject({ state: 'waiting' });
  built();
});
