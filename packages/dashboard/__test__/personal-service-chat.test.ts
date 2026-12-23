/** Personal on the real chat service, with the scripted fake agent: where the two parts meet. */

import { existsSync, readdirSync } from 'node:fs';

import { expect, it, onTestFinished } from 'vite-plus/test';

import { personalPaths } from '../src/chat/paths.js';
import { fakeService, type FakeService, type Json, until } from './helpers/chat-fake.js';
import { told } from './helpers/personal-fakes.js';
import { testService, type TestService } from './helpers/personal-service.js';
import { DAY, jobInput, MINUTE, START } from './helpers/personal-store.js';

const MODEL = 'qwen3.5-4b';
const DONE = [
  { turnCompleted: { inputTokens: 400, outputTokens: 30, totalTokens: 430 } },
  { end: { stopReason: 'end_turn' } },
];

async function rig(script: { prompts?: Json[]; runs?: Json[] }): Promise<{ fake: FakeService; test: TestService }> {
  const clock = { now: START };
  const fake = fakeService('chat-basic', { mutate: (scenario) => (scenario.personal = script), now: () => clock.now });
  onTestFinished(() => fake.close());
  const { threadHost, runHost } = fake.service;
  const test = await testService({
    dir: fake.paths.personal,
    deps: { thread: threadHost, runs: runHost, now: () => clock.now, startModel: () => MODEL },
  });
  test.world.engine.resident = [{ modelId: MODEL, sizeBytes: null }];
  // One clock for both.
  Object.defineProperty(test.clock, 'now', {
    get: () => clock.now,
    set: (now: number) => {
      clock.now = now;
    },
  });
  const { service } = test;
  fake.service.attachPersonal({ agent: service.agent, events: service.events, state: () => service.state() });
  return { fake, test };
}

const promptsOf = (fake: FakeService): string[] =>
  fake
    .sent()
    .filter((m) => m.method === 'session/prompt')
    .map((m) => JSON.stringify((m.params as Json).prompt));

const idle = (test: TestService): Promise<void> => until(() => test.service.state().now.turn === null);

it('talks, starts a new day, stops an answer with Off, and leaves no file after a reset', async () => {
  const { fake, test } = await rig({
    prompts: [
      { match: 'wait', steps: [{ sleepMs: 10_000 }, ...DONE] },
      { steps: [{ text: 'Your flight is on Friday.' }, ...DONE] },
    ],
  });
  const { service } = test;
  const first = await test.say('When is my flight?');
  expect(service.state()).toMatchObject({ conversationId: first.conversationId, now: { turn: { startedAt: START } } });
  await idle(test);
  await until(() => service.search('friday').hits.length === 1);
  const part = await service.threadPart(first.conversationId);
  expect(part.entries.map((entry) => entry.kind)).toContain('assistant');
  expect(JSON.stringify(part.entries)).not.toContain('<now');
  expect(promptsOf(fake)[0]).toContain('Name: Mara');

  await test.after(DAY);
  const second = await test.say('And now?');
  expect(second.conversationId).not.toBe(first.conversationId);
  await idle(test);
  expect(promptsOf(fake)[1]).toContain('Your flight is on Friday.');

  await test.say('wait for it');
  await until(() => promptsOf(fake).length === 3);
  await service.power(false);
  expect(fake.service.busyConversations()).toEqual([]);
  await service.power(true);
  expect((await test.say('Hello again')).conversationId).toBe(second.conversationId);
  await idle(test);

  await service.reset('all');
  const left = readdirSync(test.dir).filter((name) => !name.startsWith('personal.sqlite') && !name.endsWith('.sock'));
  expect(left).toEqual(['settings.json']);
  expect(existsSync(personalPaths(fake.paths).chatAgent)).toBe(false);
  expect(test.faults).toEqual([]);
});

it('tells the result of a run', async () => {
  const value = told('One new paper has measured results.');
  const { test } = await rig({
    runs: [{ steps: [{ end: { stopReason: 'end_turn', meta: { structuredOutput: value } } }] }],
  });
  const { service } = test;
  const { id } = await service.addJob(jobInput({ reads: 'nothing' }));
  await test.after(MINUTE);
  service.runJob(id);
  await until(() => service.job(id).runs[0]?.state === 'done');
  expect(service.messages({}).messages[0]).toMatchObject({ jobId: id, text: 'One new paper has measured results.' });
  expect(await service.run(service.job(id).runs[0]!.id)).toMatchObject({
    run: { state: 'done' },
    message: { jobId: id },
  });
});

it('lets the agent of Chat go at once when the app quits, and the one of Personal after its run', async () => {
  const { fake, test } = await rig({ prompts: [{ steps: [{ text: 'Yes.' }, ...DONE] }] });
  await test.say('Hello');
  await idle(test);
  await fake.service.create({ mode: 'chat', text: 'Hello' });
  const pids = fake.records().flatMap((record) => (record.kind === 'start' ? [record.pid as number] : []));
  expect(pids).toHaveLength(2);
  const [personal, chat] = pids;

  let runEnds = (): void => {};
  const closed = fake.service.close(new Promise((resolve) => (runEnds = resolve)));
  await until(() => !isAlive(chat));
  expect(isAlive(personal)).toBe(true);
  runEnds();
  await closed;
  expect(isAlive(personal)).toBe(false);
});

function isAlive(pid: number): boolean {
  try {
    return process.kill(pid, 0);
  } catch {
    return false;
  }
}
