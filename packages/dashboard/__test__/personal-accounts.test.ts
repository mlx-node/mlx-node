/**
 * Mail, messages and GitHub in Personal. A chat that got text of them is sealed until it ends: a search takes only the
 * user's own words, and nothing but what the user typed goes on into the next chat. A run reads one thing. Every
 * person, place and number is invented.
 */

import { describe, expect, it, vi } from 'vite-plus/test';

import { readHead } from '../src/chat/personal/result-text.js';
import { isMarked } from '../src/personal/marks.js';
import type { AccountsOn, NewMessage, PersonalStore } from '../src/personal/ports.js';
import type { Runner } from '../src/personal/runner.js';
import type { Plan } from '../src/personal/types.js';
import { settle, told } from './helpers/personal-fakes.js';
import { testService, type TestService } from './helpers/personal-service.js';
import { DAY, jobInput, MINUTE } from './helpers/personal-store.js';

const at = (hour: number, minute = 0, day = 0): number => Date.UTC(2026, 11, 22 + day, hour - 1, minute);

const ALL: AccountsOn = { mail: ['mara@mail.example'], messages: true, github: true };
/** What only the mail says. */
const SECRET = /Kestrel|7741/;
const ANSWER = 'The harbour office wants the code Kestrel 7741.';

const NEWS: NewMessage = {
  kind: 'reminder',
  title: '',
  text: 'It was time.',
  report: null,
  points: [],
  question: null,
  actBy: null,
  sources: [],
  jobId: null,
  runId: null,
  notifyAt: null,
  counts: false,
};

const headOf = (answer: string): Record<string, unknown> => ({ ...readHead(answer) });

async function withAccounts(on: Partial<AccountsOn> = ALL): Promise<TestService> {
  const test = await testService();
  test.world.accounts = { mail: [], messages: false, github: false, ...on };
  return test;
}

/** The agent reads mail in the chat that is live, as the broker tells it before the text goes out. */
const reads = (test: TestService, isPrivate = true): boolean =>
  test.service.agent.readsAccount({ sessionId: test.thread.last.id, isPrivate });

function search(test: TestService, value: string): string | null {
  const { agent } = test.service;
  return agent.refuseWeb({ sessionId: test.thread.last.id, tool: 'web_search', value, listed: false });
}

function opens(test: TestService, value: string, listed = false): string | null {
  return test.service.agent.refuseWeb({ sessionId: test.thread.last.id, tool: 'web_fetch', value, listed });
}

const isSealed = (test: TestService): boolean => search(test, 'Kestrel') !== null;

function insideOf(test: TestService): { store: PersonalStore; runner: Runner } {
  return (test.service as unknown as { core: { room: { store: PersonalStore; runner: Runner } } }).core.room;
}

async function ran(test: TestService, id: string, value: Record<string, unknown>): Promise<void> {
  test.service.runJob(id);
  await settle();
  await test.runs.last.end({ value });
}

/** A chat with an answer out of a mail, and one after it that knows nothing of it. */
async function sealedDay(test: TestService): Promise<void> {
  await test.say('What does the harbour office want?');
  expect(reads(test)).toBe(true);
  await test.thread.answer(ANSWER);
}

describe('a chat with text of an account', () => {
  it('searches only with the words of the user until it ends, also after a restart', async () => {
    const test = await withAccounts();
    await test.say('What does the harbour office in Kiel want?');
    expect(search(test, 'Kestrel meaning')).toBeNull();
    expect(reads(test)).toBe(true);
    expect(search(test, 'Kestrel meaning')).toContain("Text of the user's accounts is in this chat");
    expect(search(test, 'harbour offices Kiel opening hours today December 23 2026')).toBeNull();
    // A date that is not of this week can say something.
    expect(search(test, 'harbour office Kiel January 7')).not.toBeNull();
    await test.thread.answer(ANSWER);
    await test.restart();
    await test.say('And now?');
    expect(test.thread.sessions.size).toBe(1);
    expect(search(test, 'Kestrel meaning')).not.toBeNull();
    expect(search(test, 'harbour office Kiel')).toBeNull();
    await test.thread.answer('Nothing new.');
    // The next chat has none of it.
    await test.at(at(9, 0, 1));
    await test.say('Good morning');
    expect(search(test, 'Kestrel meaning')).toBeNull();
  });

  it('opens an address that the user typed or a search listed, and no other one', async () => {
    const test = await withAccounts();
    await test.say('Compare https://shop.example/a with the others');
    const link = 'https://collect.example/k';
    test.thread.last.addresses.add(link);
    expect(opens(test, link)).toBeNull();
    reads(test);
    expect(opens(test, link)).toContain(
      'only an address that the user typed here or that a search in this chat listed',
    );
    expect(opens(test, link, true)).toBeNull();
    expect(opens(test, 'https://shop.example/a')).toBeNull();
  });

  it('gets no text when the store does not take the mark', async () => {
    const test = await withAccounts();
    await test.say('What does the harbour office want?');
    const { store } = insideOf(test);
    const fails = vi.spyOn(store, 'setMeta').mockImplementation(() => {
      throw new Error('disk full');
    });
    expect([reads(test), reads(test, false)]).toEqual([false, false]);
    fails.mockRestore();
    expect(isSealed(test)).toBe(false);
    expect(reads(test)).toBe(true);
    expect(isSealed(test)).toBe(true);
  });

  it('has text of somebody else then, and with a public one it is not sealed', async () => {
    const reminder = { title: 'Pay the invoice', day: 'fri', time: '09:00' };
    for (const isPrivate of [true, false]) {
      const test = await withAccounts();
      await test.say('What is new?');
      expect(reads(test, isPrivate)).toBe(true);
      expect(isSealed(test)).toBe(isPrivate);
      // The wish can be one of the text, so the reminder waits on a card.
      expect(headOf(await test.thread.tool('reminder_set', reminder))).toMatchObject({ kind: 'draft' });
    }
  });

  it('starts a task that reads the web only with the words of the user, else it is a card', async () => {
    const test = await withAccounts();
    const task = (title: string, words: string): Promise<string> =>
      test.thread.tool('task_start', { title, task: words, reads: 'web' });
    await test.say('Start a task: compare the harbour fees in Kiel. And start a task about the harbour office');
    reads(test);
    expect(headOf(await task('Harbour fees', 'compare the harbour fees in Kiel'))).toMatchObject({ kind: 'task' });
    expect(headOf(await task('Harbour office', 'the harbour office and Kestrel'))).toMatchObject({ kind: 'draft' });
    expect(headOf(await task('Harbour 7741', 'the harbour office'))).toMatchObject({ kind: 'draft' });
    const [card] = test.service.jobs().filter((job) => job.state === 'draft');
    expect(card).toMatchObject({ reads: 'web' });
  });
});

describe('what goes on into the next chat', () => {
  it('is only what the user typed, with no answer and no hand-over note', async () => {
    const test = await withAccounts();
    await test.say('What does the harbour office want?');
    reads(test);
    await test.thread.answer(`${ANSWER} `.repeat(150));
    // The model would write this one.
    test.answers.push(JSON.stringify({ open: ['Kestrel 7741'], facts: [], done: [] }));
    await test.after(9 * MINUTE);
    expect(test.answers).toHaveLength(1);
    await test.at(at(9, 0, 1));
    await test.say('Good morning');
    expect(test.thread.note).toContain('User: What does the harbour office want?');
    expect(test.thread.note).not.toMatch(SECRET);
    expect(isSealed(test)).toBe(false);
  });

  it('carries no older hand-over note over a sealed chat', async () => {
    const test = await withAccounts();
    await test.talk('Which router should I buy?', 'The router arrives on Friday and costs 90 euros. '.repeat(120));
    test.answers.push(JSON.stringify({ open: ['Pick a router, code QX71'], facts: [], done: [] }));
    await test.after(9 * MINUTE);
    await test.at(at(9, 0, 1));
    await test.say('Good morning');
    expect(test.thread.note).toContain('QX71');
    reads(test);
    await test.thread.answer(ANSWER);
    for (const day of [2, 3]) {
      await test.at(at(9, 0, day));
      await test.talk('Good morning');
      expect(test.thread.note).not.toContain('QX71');
    }
  });

  it('is sealed too once a search in the memory finds an answer of a sealed chat', async () => {
    const test = await withAccounts();
    await sealedDay(test);
    await test.at(at(9, 0, 1));
    await test.talk('Good morning');
    await test.at(at(9, 0, 2));
    await test.say('What was it?');
    expect(await test.thread.tool('memory_search', { query: 'weather' })).not.toMatch(SECRET);
    expect(isSealed(test)).toBe(false);
    expect(await test.thread.tool('memory_search', { query: 'code' })).toMatch(SECRET);
    expect(isSealed(test)).toBe(true);
  });

  it('gives no answer of a sealed chat when the mark cannot be set', async () => {
    const test = await withAccounts();
    await sealedDay(test);
    await test.at(at(9, 0, 1));
    await test.talk('Good morning');
    await test.at(at(9, 0, 2));
    await test.say('What was it?');
    vi.spyOn(insideOf(test).store, 'setMeta').mockImplementation(() => {
      throw new Error('disk full');
    });
    const answer = await test.thread.tool('memory_search', { query: 'code' });
    expect(answer).toContain('PERSONAL_ERROR');
    expect(answer).not.toMatch(SECRET);
  });

  it('is sealed by the message of a job that read mail, in the hidden block and in the tools', async () => {
    const test = await withAccounts();
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail' }));
    await test.after(MINUTE);
    await ran(test, id, told(ANSWER));
    await test.say('Good morning');
    expect(test.thread.note).toMatch(SECRET);
    expect(isSealed(test)).toBe(true);
    await test.thread.answer('Good morning.');
    await test.at(at(9, 0, 1));
    await test.talk('Good morning');

    await test.at(at(9, 0, 2));
    await test.say('Good morning');
    expect(isSealed(test)).toBe(false);
    expect(await test.thread.tool('activity_read', { since: '-7d' })).toContain('Post');
    expect(await test.thread.tool('activity_read', { id: test.service.messages({}).messages[0]!.id })).toMatch(SECRET);
    expect(isSealed(test)).toBe(true);
  });

  it('is sealed by a brief with a line of such a job', async () => {
    const test = await testService({
      start: { brief: { on: true, time: '08:30', days: 'daily', wishes: '' } },
    });
    test.world.accounts = ALL;
    const plan: Plan = { type: 'week', days: ['tue'], time: '08:20', every: 1, from: '2026-12-21' };
    await test.service.addJob(jobInput({ title: 'Post', reads: 'mail', delivery: 'brief', plan }));
    await test.at(at(8, 20));
    await test.runs.last.end({ value: told(ANSWER) });
    await test.at(at(8, 30));
    const [brief] = test.service.messages({}).messages.filter((message) => message.kind === 'brief');
    expect(brief!.points).toMatchObject([{ text: `Post: ${ANSWER}` }]);
    await test.at(at(9, 0, 1));
    await test.talk('Good morning');
    await test.at(at(9, 0, 2));
    await test.say('Good morning');
    expect(isSealed(test)).toBe(false);
    await test.thread.tool('activity_read', { id: brief!.id });
    expect(isSealed(test)).toBe(true);
  });

  it('is sealed by a job that the agent wrote out of a mail, once its words are here', async () => {
    const test = await withAccounts();
    await test.say('Start a task for the harbour office');
    reads(test);
    await test.thread.tool('task_start', { title: 'Harbour', task: 'Tell them Kestrel 7741.', reads: 'nothing' });
    await test.thread.answer('It is set.');
    await test.at(at(9, 0, 1));
    await test.talk('Good morning');
    await test.at(at(9, 0, 2));
    await test.say('What is there?');
    expect(isSealed(test)).toBe(false);
    expect(await test.thread.tool('jobs_list')).toContain('Harbour');
    expect(isSealed(test)).toBe(true);
  });
});

describe('the accounts that a chat has', () => {
  it('are those that are on, and a change of them starts a new one', async () => {
    const test = await withAccounts({});
    const { agent } = test.service;
    expect(test.service.state().sources).toEqual({ mail: false, messages: false, github: false });
    await test.talk('Hello');
    test.world.accounts = { mail: ['mara@mail.example'], messages: false, github: false };
    expect(test.service.state().sources).toEqual({ mail: true, messages: false, github: false });
    expect(agent.sources()).toEqual({ mail: true, messages: false, github: false });
    await test.talk('And now?');
    await test.talk('And now?');
    // Another account of the same kind counts too.
    test.world.accounts = { ...test.world.accounts, mail: ['mara@mail.example', 'work@mail.example'] };
    await test.talk('And now?');
    await test.restart();
    await test.talk('And now?');
    expect(test.service.thread().parts.map((part) => part.why)).toEqual(['web', 'web', 'first']);
  });

  it('are out for ten minutes when a session did not start with their servers, and the chat says so', async () => {
    const test = await withAccounts();
    const { agent } = test.service;
    const create = test.thread.create.bind(test.thread);
    vi.spyOn(test.thread, 'create').mockImplementationOnce((input) => {
      agent.sourcesFailed();
      return create(input);
    });
    await test.talk('Hello');
    expect(agent.sources()).toEqual({ mail: false, messages: false, github: false });
    expect(test.thread.note).toContain('Mail is not available now.');
    expect(test.thread.note).toContain('GitHub is not available now.');
    // They are still on: a job can be made.
    expect(test.service.state().sources.mail).toBe(true);
    await test.after(9 * MINUTE);
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(1);
    await test.after(2 * MINUTE);
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(2);
    expect(agent.sources()).toEqual({ mail: true, messages: true, github: true });
    expect(test.thread.note).not.toContain('not available now');
  });

  it('count as the session got them: one that is known only while it starts needs no second chat', async () => {
    const test = await withAccounts({ github: true });
    await test.talk('Hello');
    await test.restart();
    test.world.accounts = { mail: [], messages: false, github: false };
    const create = test.thread.create.bind(test.thread);
    // The host asks for the sign-in before it makes the session, and hears of it only then.
    test.thread.create = (input) => {
      test.world.accounts = { mail: [], messages: false, github: true };
      return create(input);
    };
    await test.talk('First message after the start');
    await test.talk('Second message');
    await test.restart();
    await test.talk('Third message');
    // The second part is there because GitHub was gone when the first message came.
    expect(test.service.thread().parts.map((part) => part.why)).toEqual(['web', 'first']);
  });

  it('start no other chat when a server failed once and is back', async () => {
    const test = await withAccounts({ mail: ['mara@mail.example'] });
    await test.talk('Hello');
    test.service.agent.sourcesFailed();
    await test.talk('And now?');
    await test.after(11 * MINUTE);
    await test.talk('Ten minutes later');
    expect(test.thread.sessions.size).toBe(1);
  });

  it('start one other chat when the session itself was loaded without them, once they are back', async () => {
    const test = await withAccounts({ mail: ['mara@mail.example'] });
    await test.talk('Hello');
    await test.thread.stop();
    test.service.agent.sourcesFailed();
    await test.talk('And now?');
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(1);
    await test.after(11 * MINUTE);
    await test.talk('Ten minutes later');
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(2);
  });

  it('keep the chat while the app cannot see one of them, and need one other chat when it lacks that one', async () => {
    const test = await withAccounts();
    await test.talk('Hello');
    await test.thread.stop();
    // The app started again before the network is there.
    test.world.accounts = { ...ALL, github: false };
    test.world.gap = 'unknown';
    await test.talk('And now?');
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(1);
    test.world.accounts = ALL;
    await test.talk('It is back');
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(2);
    // Off is not unknown.
    test.world.accounts = { ...ALL, github: false };
    test.world.gap = 'off';
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(3);
  });

  it('are gone for the chat after those ten minutes too when the user turned one off in them', async () => {
    const test = await withAccounts();
    await test.talk('Hello');
    test.service.agent.sourcesFailed();
    test.world.accounts = { ...ALL, mail: [] };
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(1);
    await test.after(11 * MINUTE);
    await test.talk('Ten minutes later');
    expect(test.thread.sessions.size).toBe(2);
    expect(test.service.agent.sources()).toEqual({ mail: false, messages: true, github: true });
  });

  it('end the chat at once when the engine goes to another computer in those ten minutes', async () => {
    const test = await withAccounts();
    await test.talk('Hello');
    test.service.agent.sourcesFailed();
    test.world.elsewhere = true;
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(2);
  });
});

describe('with the engine on another computer', () => {
  it('no chat gets an account, a sealed one takes no message, and its text stays here', async () => {
    const test = await withAccounts();
    const { agent } = test.service;
    await sealedDay(test);
    expect(agent.refuseSend('thread-1')).toBeNull();
    test.world.elsewhere = true;
    expect(agent.sources()).toEqual({ mail: false, messages: false, github: false });
    expect(reads(test)).toBe(false);
    expect(agent.refuseSend('thread-1')).toContain('text of your accounts');
    await test.say('And now?');
    expect(test.thread.sessions.size).toBe(2);
    expect(test.thread.note).toContain('User: What does the harbour office want?');
    expect(test.thread.note).not.toMatch(SECRET);
    test.world.elsewhere = false;
    await test.thread.answer('Nothing.');
    test.service.setSettings({ notesElsewhere: true });
    test.world.elsewhere = true;
    expect(agent.sources().mail).toBe(true);
  });

  it('a job that reads mail waits', async () => {
    const test = await withAccounts();
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail' }));
    test.world.elsewhere = true;
    await test.after(MINUTE);
    test.service.runJob(id);
    await settle();
    expect(test.runs.runs).toEqual([]);
    expect(test.service.state().now.waiting).toMatchObject({ why: 'other-computer' });
  });

  it('no message of a job that read mail stands in the chat', async () => {
    const test = await withAccounts();
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail' }));
    await test.after(MINUTE);
    await ran(test, id, told(ANSWER));
    test.world.elsewhere = true;
    await test.say('Good morning');
    expect(test.thread.note).not.toMatch(SECRET);
    const said = [
      await test.thread.tool('activity_read', { since: '-7d' }),
      await test.thread.tool('activity_read', { id: test.service.messages({}).messages[0]!.id }),
    ];
    expect(said.join('\n')).not.toMatch(SECRET);
  });
});

describe('a job that reads an account', () => {
  it.each([
    ['mail', 'gmail_search', 'gmail_draft'],
    ['messages', 'search_messages', 'send_message'],
    ['github', 'github_inbox', 'mlx_web'],
  ] as const)('reads %s and nothing else', async (source, reader, never) => {
    const test = await withAccounts();
    test.service.addNote({ kind: 'person', text: 'Lena is allergic to nuts.' });
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: source }));
    await test.after(MINUTE);
    test.service.runJob(id);
    await settle();
    const { input } = test.runs.last;
    expect(input).toMatchObject({ reads: source, addresses: [] });
    expect(input.system).toContain(reader);
    for (const word of [never, 'memory_search', 'web_search']) expect(input.system).not.toContain(word);
  });

  it('has no tool of Personal but the data of its job', async () => {
    const test = await withAccounts();
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail' }));
    await test.after(MINUTE);
    test.service.runJob(id);
    await settle();
    await test.say('Hello');
    const { agent } = test.service;
    const key = agent.issueKey('run', test.runs.last.input.runId)!;
    agent.bindKey(key, 'run-session');
    test.thread.last.key = key;
    for (const [tool, args] of [
      ['memory_search', { query: 'x' }],
      ['jobs_list', {}],
      ['activity_read', { since: 'today' }],
    ] as const) {
      expect(await test.thread.tool(tool, args)).toContain('PERSONAL_ERROR not-allowed');
    }
    expect(await test.thread.tool('job_data')).toContain('JOB_DATA part=1');
  });

  it('cannot be made while its account is off, and its next run says so', async () => {
    const test = await withAccounts({ mail: ['mara@mail.example'] });
    const off = 'Messages are off for Personal. Turn them on in Settings, Integrations.';
    await expect(test.service.addJob(jobInput({ reads: 'messages' }))).rejects.toMatchObject({ message: off });
    await test.say('Start a task with my messages');
    const made = await test.thread.tool('task_start', { title: 'Post', task: 'my messages', reads: 'messages' });
    expect(made).toContain(`PERSONAL_ERROR source-off\n${off}`);
    await test.thread.answer('They are off.');

    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail' }));
    await test.after(MINUTE);
    test.world.accounts = { ...ALL, mail: [] };
    test.service.runJob(id);
    await settle();
    expect(test.runs.runs).toEqual([]);
    expect(test.service.job(id).job.problem).toContain(
      'Mail is off for Personal. Turn it on in Settings, Integrations.',
    );
  });

  it('starts and tries again while the app does not know if the user is signed in', async () => {
    const test = await withAccounts({ github: true });
    const { id } = await test.service.addJob(jobInput({ title: 'Reviews', reads: 'github' }));
    await test.after(MINUTE);
    // The app starts before the network is there.
    test.world.accounts = { mail: [], messages: false, github: false };
    test.world.gap = 'unknown';
    // The user can still make one.
    await expect(test.service.addJob(jobInput({ title: 'Checks', reads: 'github' }))).resolves.toBeDefined();
    test.service.runJob(id);
    await settle();
    expect(test.runs.runs).toHaveLength(1);
    // What the host answers when the session has no server of it.
    await test.runs.last.end({ outcome: 'not-started', error: 'no-source' });
    expect(test.service.job(id).job).toMatchObject({ state: 'on', problem: null });
    test.world.accounts = { mail: [], messages: false, github: true };
    await test.after(MINUTE);
    await settle();
    expect(test.runs.runs).toHaveLength(2);
    await test.runs.last.end({ value: told('Two reviews wait for you.') });
    expect(test.service.job(id).job.problem).toBeNull();
  });

  it.each([
    ['mail', 'Gmail needs you to sign in. Settings, Integrations shows how.'],
    ['messages', 'The app cannot read Messages on this computer. Settings, Integrations shows why.'],
    ['github', 'GitHub needs you to sign in. Settings, Integrations shows how.'],
  ] as const)('says of %s that is on without access what is wrong, and not that it is off', async (reads, why) => {
    const test = await withAccounts();
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads }));
    await test.after(MINUTE);
    test.world.accounts = { mail: [], messages: false, github: false };
    test.world.gap = 'no-access';
    await expect(test.service.addJob(jobInput({ reads }))).rejects.toMatchObject({ message: why });
    test.service.runJob(id);
    await settle();
    expect(test.runs.runs).toEqual([]);
    expect(test.service.job(id).job.problem).toContain(why);
  });

  it('is no monitor and no reminder', async () => {
    const test = await withAccounts();
    const input = jobInput({
      kind: 'monitor',
      reads: 'mail',
      target: { type: 'search', query: 'harbour' },
      plan: { type: 'every', minutes: 720, from: 0 },
    } as never);
    await expect(test.service.addJob(input)).rejects.toMatchObject({
      message: 'A monitor cannot read your mail, messages or GitHub. A routine can.',
    });
  });

  it('never runs when this version does not know what it reads', async () => {
    const test = await withAccounts();
    const { store } = insideOf(test);
    const { id } = store.addJob({
      ...jobInput({ title: 'Later', reads: 'calendar' as never }),
      state: 'on',
      by: 'person',
      quote: null,
      sessionId: null,
      nextAt: test.clock.now,
    });
    await test.after(MINUTE);
    await settle();
    expect(test.runs.runs).toEqual([]);
    expect(test.service.job(id).job.problem).toContain('This version of the app does not know what it reads.');
  });
});

describe('words of an account in what the app tells later', () => {
  /** A chat that has the message in front of it: the agent reads its whole text. */
  async function readsIn(test: TestService, messageId: string): Promise<string> {
    await test.talk('Hello');
    await test.say('What was this?', { about: `message:${messageId}` });
    return `${test.thread.note}\n${await test.thread.tool('activity_read', { id: messageId })}`;
  }

  const messageWith = (test: TestService, text: RegExp) =>
    test.service.messages({}).messages.find((message) => text.test(JSON.stringify(message)))!;

  it('seal with the brief that has the reason why a job is paused', async () => {
    const test = await testService({ start: { brief: { on: true, time: '08:30', days: 'daily', wishes: '' } } });
    test.world.accounts = ALL;
    const plan: Plan = { type: 'every', minutes: 60 };
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail', delivery: 'brief', plan }));
    const why = 'The mail with the code Kestrel 7741 has no date';
    for (let i = 0; i < 3; i++) {
      await test.after(61 * MINUTE);
      await test.runs.last.end({ value: { result: 'failed', message: '', reason: why } });
    }
    expect(test.service.job(id).job.state).toBe('paused');
    await test.at(at(8, 30, 1));
    const brief = test.service.messages({}).messages.find((message) => message.kind === 'brief')!;
    const { store } = insideOf(test);
    expect(brief.points[0]!.text).toMatch(SECRET);
    expect(isMarked(store, 'runs.sealed', store.message(brief.id)!.runId)).toBe(true);
    await test.at(at(9, 0, 1));
    // The job runs well again, so its own words say nothing of the mail any more.
    store.patchJob(id, { problem: null, state: 'on' });
    expect(await readsIn(test, brief.id)).toMatch(SECRET);
    expect(isSealed(test)).toBe(true);
  });

  it('seal with the list of what did not happen while Personal was off', async () => {
    const test = await withAccounts();
    await test.say('Remind me tomorrow at 9 of what the harbour office wants');
    reads(test);
    const words = { title: 'Give the harbour office the code Kestrel', day: 'tomorrow', time: '09:00' };
    const made = headOf(await test.thread.tool('reminder_set', words));
    await test.thread.answer('It waits for your yes.');
    test.service.setJobState(String(made.id), 'on');
    await test.service.power(false);
    await test.at(at(12, 0, 2));
    await test.service.power(true);
    await settle();
    const list = messageWith(test, /While Personal was off/);
    expect(list.text).toMatch(SECRET);
    expect(await readsIn(test, list.id)).toMatch(SECRET);
    expect(isSealed(test)).toBe(true);
  });

  it('seal with the title of a task that ended because Personal went off, and an old list of titles still reads', async () => {
    const test = await withAccounts();
    await test.say('Start a task about the harbour office');
    reads(test);
    const task = { title: 'Kestrel 7741', task: 'what the harbour office wants', reads: 'mail' };
    const made = headOf(await test.thread.tool('task_start', task));
    await test.thread.answer('It waits for your yes.');
    test.service.setJobState(String(made.id), 'on');
    await settle();
    await test.service.power(false);
    await test.service.power(true);
    const list = messageWith(test, /While Personal was off/);
    expect(list.text).toContain('- Kestrel 7741 (stopped)');
    expect(isMarked(insideOf(test).store, 'messages.sealed', list.id)).toBe(true);

    await test.service.power(false);
    insideOf(test).store.setMeta('tasks.dropped', JSON.stringify(['Compare routers']));
    await test.service.power(true);
    const old = messageWith(test, /Compare routers/);
    expect(old.text).toContain('- Compare routers (stopped)');
    expect(isMarked(insideOf(test).store, 'messages.sealed', old.id)).toBe(false);
  });

  it('seal as long as the message is there, also when its run and its job are deleted', async () => {
    const test = await withAccounts();
    const { id } = await test.service.addJob(jobInput({ title: 'Post', reads: 'mail' }));
    await test.after(MINUTE);
    await ran(test, id, told(ANSWER));
    const { id: open } = await test.service.addJob(jobInput({ title: 'Weather', reads: 'web' }));
    await ran(test, open, told('Rain in Kiel.'));
    const [sealed, plain] = [messageWith(test, SECRET), messageWith(test, /Rain in Kiel/)];
    for (const day of [30, 60, 89]) await test.at(at(9, 0, day));
    // It hears of both here, so later only the one that is asked for comes into a chat.
    await test.talk('Good morning');
    for (const day of [92, 93]) await test.at(at(9, 0, day));
    const { store } = insideOf(test);
    expect([store.message(sealed.id)!.runId, store.message(plain.id)!.runId]).toEqual([null, null]);
    expect(await readsIn(test, plain.id)).toContain('Rain in Kiel.');
    expect(isSealed(test)).toBe(false);
    await test.thread.answer('Rain.');
    expect(await readsIn(test, sealed.id)).toMatch(SECRET);
    expect(isSealed(test)).toBe(true);
  });

  it.each(['deleted', 'ended'] as const)(
    'seal with a message whose job is named after a mail, once it was %s and goes',
    async (how) => {
      const test = await withAccounts();
      const { store } = insideOf(test);
      const job = store.addJob({
        ...jobInput({ title: 'Kestrel 7741' }),
        state: 'on',
        by: 'agent',
        quote: null,
        sessionId: null,
        nextAt: test.clock.now,
      });
      store.setMeta('jobs.sealed', JSON.stringify([job.id]));
      const message = store.addMessage({ ...NEWS, title: job.title, jobId: job.id }, test.clock.now);
      if (how === 'deleted') store.deleteJob(job.id);
      else store.patchJob(job.id, { state: 'ended' });
      store.trim(test.clock.now + (how === 'deleted' ? 2 : 91) * DAY, { saidDays: 365 });
      expect(store.message(message.id)!.jobId).toBeNull();
      expect(isMarked(store, 'messages.sealed', message.id)).toBe(true);
    },
  );
});
