/**
 * Personal in the whole app, over its routes: a real runtime with its database worker, the store, the clock and the
 * socket of the tools, and the scripted fake agent, whose calls reach the app as the ones of the real one do.
 */

import { mkdirSync, writeFileSync } from 'node:fs';

import { expect, it } from 'vite-plus/test';

import type { PersonalJob, PersonalMessage } from '../src/personal/types.js';
import { until, type Json } from './helpers/chat-fake.js';
import { eventually, type PersonalApp } from './helpers/personal-app.js';
import { told } from './helpers/personal-fakes.js';
import { FIRST_RUN } from './helpers/personal-service.js';
import { DAY, HOUR, MINUTE, START } from './helpers/personal-store.js';
import { answers, app, DONE, now, runOf, task, working, WORKS, type Script } from './helpers/scripted-personal.js';

/** A call that goes to the app and comes back with its answer. */
const calls = (tool: string, input: Json): Json => ({
  webCall: { tool_name: `mlx_personal__${tool}`, tool_input: input, ask: true },
});
const messages = async (it: PersonalApp): Promise<PersonalMessage[]> =>
  (await it.get('messages')).messages as PersonalMessage[];
const jobs = async (it: PersonalApp): Promise<PersonalJob[]> => (await it.get('jobs')).jobs as PersonalJob[];

it('starts, keeps a note, reminds, takes a draft on, runs it now, and turns off', async () => {
  const personal = await app({
    prompts: [
      {
        match: 'Lena',
        steps: [
          calls('memory_save', {
            kind: 'fact',
            text: 'Lena is allergic to nuts.',
            quote: 'Lena is allergic to nuts',
          }),
          calls('reminder_set', { title: 'Buy a cake without nuts', day: 'today', time: '17:00' }),
          { text: 'Saved. I remind you today at 17:00.' },
          ...DONE,
        ],
      },
      {
        steps: [
          calls('routine_draft', {
            title: 'AI papers',
            task: 'Find new papers.',
            reads: 'nothing',
            repeat: 'fri',
            time: '08:00',
            tell_when: 'always',
          }),
          { text: 'The card is there.' },
          ...DONE,
        ],
      },
    ],
    runs: [answers(told('One new paper has measured results.'))],
  });

  expect(await personal.refused('POST', '/api/personal/prompt', { text: 'Hi' })).toBe('personal-off');
  await personal.start({ learn: true });
  const thread = await personal.say('Lena is allergic to nuts. Remind me of the cake at 5');
  await personal.idle();
  expect(((await personal.get('notes')).notes as Json[]).map((note) => note.text)).toEqual([
    'Lena is allergic to nuts.',
  ]);
  const [reminder] = await jobs(personal);
  expect(reminder).toMatchObject({ kind: 'reminder', state: 'on', nextAt: START + 9 * HOUR - 14 * MINUTE });
  const part = JSON.stringify(await personal.get(`thread/${thread}`));
  expect(part).toContain('MEMORY_SAVED id=');
  expect(part).toContain('I remind you today at 17:00.');
  expect(part).not.toContain('<now>');

  await personal.after(9 * HOUR);
  expect((await messages(personal))[0]).toMatchObject({ kind: 'reminder', title: 'Buy a cake without nuts' });
  await until(() => personal.notices.some((event) => JSON.stringify(event).includes('Buy a cake without nuts')));
  expect((await personal.state()).unread).toHaveLength(1);

  await personal.say('Send me new AI papers every Friday');
  await personal.idle();
  const draft = (await jobs(personal)).find((job) => job.kind === 'routine')!;
  expect(draft).toMatchObject({ state: 'draft', title: 'AI papers' });
  await personal.post(`jobs/${draft.id}/state`, { state: 'on' });
  await personal.after(MINUTE);
  await personal.post(`jobs/${draft.id}/run`);
  await eventually(async () => (await messages(personal))[0]?.kind === 'routine');
  const [result] = await messages(personal);
  expect(result).toMatchObject({ jobId: draft.id, text: 'One new paper has measured results.' });
  expect(await personal.get(`runs/${result!.runId}`)).toMatchObject({ run: { state: 'done', result: 'told' } });

  await personal.send('POST', 'power', { on: false });
  expect(await personal.refused('GET', '/api/personal/jobs')).toBe('personal-off');
  await until(() => personal.main?.state?.on === false);
  await personal.after(7 * DAY);
  await personal.send('POST', 'power', { on: true });
  await personal.after(MINUTE);
  expect((await jobs(personal)).map((job) => job.title)).toContain('AI papers');
  expect(await messages(personal)).toHaveLength(3);
});

it('a run gives way to a message in Chat, and waits until the user is done', async () => {
  const personal = await app({
    runs: [WORKS],
    chat: [{ steps: [{ sleepMs: 300 }, { text: 'Hello.' }, ...DONE] }],
  });
  await personal.start();
  const jobId = await working(personal);
  const { runtime } = personal;
  const chat = await runtime.call({
    method: 'POST',
    path: '/api/chat/conversations',
    body: { mode: 'chat', text: 'Hi' },
  });
  expect(chat.ok).toBe(true);
  await eventually(async () => (await now(personal)).running === null);
  expect(await runOf(personal, jobId)).toMatchObject({ state: 'waiting' });
  await until(() => runtime.busyConversations().length === 0);
  // The user could write the next message, so it starts a little later.
  await personal.after(5_000);
  expect((await now(personal)).running).toBeNull();
  await personal.after(MINUTE);
  await eventually(async () => (await now(personal)).running !== null);
});

it('typing in any composer holds a run back', async () => {
  const personal = await app({ runs: [WORKS] });
  await personal.start();
  await personal.after(MINUTE);
  await personal.post('typing');
  const { job } = (await personal.post('jobs', task())) as { job: PersonalJob };
  await personal.after(5_000);
  expect(await runOf(personal, job.id)).toMatchObject({ state: 'waiting' });
  await personal.after(MINUTE);
  await eventually(async () => (await now(personal)).running !== null);
});

it('a message on a model the agent does not know yet ends the run that holds the agent', async () => {
  const script: Script = { runs: [WORKS], prompts: [{ steps: [{ text: 'Here I am.' }, ...DONE] }] };
  const personal = await app(script);
  await personal.start();
  const jobId = await working(personal);

  personal.models = ['qwen3.5-4b', 'gemma-4'];
  personal.script({ ...script, models: personal.models });
  await personal.send('PUT', 'settings', { modelId: 'gemma-4' });
  const thread = await personal.say('Are you there?');
  await personal.idle();
  expect(JSON.stringify(await personal.get(`thread/${thread}`))).toContain('Here I am.');
  expect(await runOf(personal, jobId)).toMatchObject({ state: 'waiting' });
});

it('a run that the quit ends goes on after the next start', async () => {
  const personal = await app({ runs: [WORKS] });
  await personal.start();
  const jobId = await working(personal);
  const [agent] = personal.agents();
  personal.script({ runs: [answers(told('Router B is the better one.'))] });
  await personal.restart();
  expect(() => process.kill(agent!, 0)).toThrow();
  await personal.after(MINUTE);
  await eventually(async () => (await runOf(personal, jobId))?.state === 'done');
  expect((await messages(personal))[0]).toMatchObject({ text: 'Router B is the better one.' });
});

it('its sessions are in no list, and only its own routes change them', async () => {
  const personal = await app({ prompts: [{ steps: [{ text: 'Hello.' }, ...DONE] }] });
  await personal.start();
  const thread = await personal.say('Hi');
  await personal.idle();
  const { runtime } = personal;
  const lists = await Promise.all(
    ['/api/sessions', '/api/chat/conversations?mode=chat', '/api/chat/conversations?mode=work'].map((path) =>
      runtime.call({ method: 'GET', path }),
    ),
  );
  expect(lists.map((list) => list.ok)).toEqual([true, true, true]);
  expect(JSON.stringify(lists)).not.toContain(thread);
  const session = `/api/sessions/${thread}`;
  expect(await personal.refused('PATCH', session, { title: 'Mine' })).toBe('personal-session');
  expect(await personal.refused('DELETE', session)).toBe('personal-session');
  expect(await personal.refused('POST', `${session}/export/scan`)).toBe('personal-session');
  expect(await personal.refused('GET', session)).toBe('E_NOT_FOUND');
  // The read that the Chat service has for itself.
  expect(await personal.refused('GET', `${session}/personal`)).toBe('E_NOT_FOUND');
  expect(await personal.refused('GET', `${session}/pictures/none/0`)).toBe('E_NOT_FOUND');
});

it('the app works without MAIN, and when the folder of Personal cannot be used', async () => {
  const personal = await app(
    { chat: [{ steps: [{ text: 'Hello.' }, ...DONE] }] },
    {
      noMain: true,
      prepare: ({ root, personal: folder }) => {
        mkdirSync(root, { recursive: true });
        writeFileSync(folder, 'not a folder');
      },
    },
  );
  const { runtime } = personal;
  expect((await personal.state()).on).toBe(false);
  expect(await personal.refused('POST', '/api/personal/start', { ...FIRST_RUN })).not.toBe('');
  const body = { mode: 'chat', text: 'Hi' };
  expect((await runtime.call({ method: 'POST', path: '/api/chat/conversations', body })).ok).toBe(true);
  await until(() => runtime.busyConversations().length === 0);
  personal.faults.length = 0;
});
