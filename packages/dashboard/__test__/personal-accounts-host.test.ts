/**
 * The servers of the user's accounts in Personal, with the scripted fake agent: which session gets which, what goes to
 * Personal before text of one leaves the host, and what stays when a server does not start. Every key and name is
 * invented.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { AgentHost } from '../src/chat/agent/agent-host.js';
import { personalToolKeys } from '../src/chat/agent/profiles.js';
import type { GithubHooks } from '../src/chat/github-account/source.js';
import type { GmailHooks } from '../src/chat/gmail-account/service.js';
import type { IMessageHooks } from '../src/chat/imessage-account/service.js';
import type { KeyUse } from '../src/chat/key-use.js';
import { CHAT_MODES, type ChatMode } from '../src/chat/types.js';
import type { HostRunInput } from '../src/personal/ports.js';
import {
  FakePersonal,
  fakeService,
  memoryProviders,
  page,
  type FakeService,
  type FakeServiceOptions,
  type Json,
} from './helpers/chat-fake.js';

const MODEL = 'qwen3.5-4b';
const DONE = [
  { turnCompleted: { inputTokens: 400, outputTokens: 30, totalTokens: 430 } },
  { end: { stopReason: 'end_turn' } },
];

const call = (tool_name: string, tool_input: Json = {}, okayOutput = 'TEXT'): Json => ({
  webCall: { shape: 'use_tool', tool_name, tool_input },
  onAllow: { okayOutput },
});

/** One account as the chat service has it: its switch is `isOn`, and it hands out keys. */
class Account<Hooks> {
  isOn = true;
  readonly keys: Array<{ key: string; mode: ChatMode; use: KeyUse }> = [];
  readonly revoked: string[] = [];
  readonly forgotten: string[] = [];
  hooks!: Hooks;
  readonly source: unknown;

  constructor(readonly name: string) {
    this.source = {
      attach: (hooks: Hooks) => void (this.hooks = hooks),
      serves: (mode: ChatMode) => this.isOn && mode === 'personal',
      accounts: () => (this.isOn ? ['mara@mail.example'] : []),
      endpoint: `/tmp/fake-${name}.sock`,
      issueKey: (mode: ChatMode, use: KeyUse = 'session') => {
        const key = `${name}-key-${this.keys.length}`;
        this.keys.push({ key, mode, use });
        return key;
      },
      revokeKey: (key: string | null) => {
        if (key !== null) this.revoked.push(key);
      },
      fresh: () => Promise.resolve(),
      secretNeedles: () => this.liveKeys(),
      asksBeforeWeb: () => true,
      forgetConversation: (id: string) => {
        this.forgotten.push(id);
        return Promise.resolve();
      },
      state: () => ({ useInPersonal: this.isOn }),
    };
  }

  liveKeys(): string[] {
    return this.keys.map(({ key }) => key).filter((key) => !this.revoked.includes(key));
  }
}

interface Rig {
  fake: FakeService;
  personal: FakePersonal;
  mail: Account<GmailHooks>;
  messages: Account<IMessageHooks>;
  github: Account<GithubHooks>;
}

const open: FakeService[] = [];
afterEach(async () => {
  for (const fake of open.splice(0)) await fake.close();
});

function rig(script: { prompts?: Json[]; runs?: Json[]; dead?: string[] } = {}, more: FakeServiceOptions = {}): Rig {
  const personal = new FakePersonal();
  personal.accounts = { mail: true, messages: true, github: true };
  const mail = new Account<GmailHooks>('mail');
  const messages = new Account<IMessageHooks>('messages');
  const github = new Account<GithubHooks>('github');
  const { dead, ...said } = script;
  const fake = fakeService('chat-basic', {
    personal,
    gmail: mail.source as FakeServiceOptions['gmail'],
    imessage: messages.source as FakeServiceOptions['imessage'],
    github: github.source as FakeServiceOptions['github'],
    mutate: (scenario) => {
      scenario.personal = said;
      if (dead !== undefined) scenario.faults = { deadServers: dead };
    },
    ...more,
  });
  open.push(fake);
  return { fake, personal, mail, messages, github };
}

const thread = async (fake: FakeService): Promise<string> =>
  (await fake.service.threadHost.create({ modelId: null, thinking: 'low', addresses: [] })).conversationId;

async function say(fake: FakeService, id: string, text: string) {
  const view = page(fake.service, id);
  await view.synced;
  const reply = await fake.service.threadHost.prompt(id, { text, pasted: [], about: null }, null, false);
  if (!('turnId' in reply)) throw new Error('queued');
  const end = await view.endOf(reply.turnId);
  view.off();
  await new Promise((resolve) => setTimeout(resolve, 20));
  return { end, view };
}

const runInput = (more: Partial<HostRunInput>): HostRunInput => ({
  runId: 'run-1',
  modelId: MODEL,
  system: 'PERSONAL RUN SYSTEM',
  prompt: 'Job',
  addresses: [],
  reads: 'nothing',
  schema: { type: 'object' },
  askAgain: 'Once more.',
  maxTurns: 6,
  maxMs: 20_000,
  thinking: 'low',
  signal: new AbortController().signal,
  onSession: () => {},
  onPrompt: () => {},
  onText: () => {},
  onStep: () => {},
  ...more,
});

const sent = (fake: FakeService, method: string): Json[] =>
  fake
    .sent()
    .filter((message) => message.method === method)
    .map((message) => message.params as Json);

const serversOf = (params: Json | undefined): string[] =>
  (params as { mcpServers: Array<{ name: string }> }).mcpServers.map(({ name }) => name);

const ACCOUNTS = ['mlx_gmail', 'mlx_imessage', 'mlx_github'];

/** What the app wrote to the model instead of running a call. */
const notesOf = (fake: FakeService): string[] =>
  fake
    .records()
    .filter((record) => record.kind === 'note')
    .map((record) => String(record.note));

describe('a chat of Personal', () => {
  it('gets the servers of the accounts that are on, with keys of their own and their tools in the prompt', async () => {
    const { fake, personal, mail, messages, github } = rig();
    await thread(fake);
    const [params] = sent(fake, 'session/new');
    expect(serversOf(params)).toEqual(['mlx_personal', ...ACCOUNTS]);
    for (const account of [mail, messages, github]) {
      expect(account.keys).toEqual([{ key: `${account.name}-key-0`, mode: 'personal', use: 'session' }]);
      expect(JSON.stringify(params!.mcpServers)).toContain(account.keys[0]!.key);
    }
    const { _meta: meta } = params as { _meta: Json };
    expect((meta.agentProfile as Json).promptBody).toBe(
      'PERSONAL THREAD SYSTEM\nACCOUNT mail\nACCOUNT messages\nACCOUNT github',
    );
    // Only what is on.
    personal.accounts = { mail: false, messages: false, github: true };
    await thread(fake);
    expect(serversOf(sent(fake, 'session/new').at(-1))).toEqual(['mlx_personal', 'mlx_github']);
    expect(mail.keys).toHaveLength(1);
  });

  it('drafts without a card and never opens one', async () => {
    const { fake } = rig({
      prompts: [
        {
          steps: [
            call('mlx_gmail__gmail_search', { query: 'invoice' }),
            call('mlx_gmail__gmail_draft', { to: 'lena@mail.example', subject: 'Hello', body: 'On my way.' }),
            call('mlx_imessage__send_message', { target: 'me', text: 'On my way.' }),
            call('mlx_github__github_inbox', {}),
            // Not one of its tools: no card for that either.
            call('mlx_gmail__gmail_send', { to: 'lena@mail.example' }),
            { text: 'Both wait for you.' },
            ...DONE,
          ],
        },
      ],
    });
    const { end, view } = await say(fake, await thread(fake), 'Write to Lena');
    expect(end).toMatchObject({ outcome: 'completed' });
    expect(view.events.some((event) => event.type === 'interaction')).toBe(false);
    const [note, ...others] = notesOf(fake);
    expect(others).toEqual([]);
    expect(note).toContain('mlx_gmail__gmail_draft');
  });

  it('is told of before text of an account leaves the host, and nothing leaves without its yes', async () => {
    const { fake, personal, mail, messages, github } = rig();
    const id = await thread(fake);
    const ask = (): unknown[] => [
      mail.hooks.mailRead?.('mail-key-0', 'personal'),
      messages.hooks.privateRead?.('messages-key-0', 'personal'),
      github.hooks.privateRead('github-key-0'),
      github.hooks.textRead('github-key-0'),
    ];
    expect(ask()).toEqual([true, true, true, true]);
    expect(personal.accountReads).toEqual([
      { sessionId: id, isPrivate: true },
      { sessionId: id, isPrivate: true },
      { sessionId: id, isPrivate: true },
      { sessionId: id, isPrivate: false },
    ]);
    personal.takesMark = false;
    expect(ask()).toEqual([false, false, false, false]);
    personal.takesMark = true;
    // A key that no session has now.
    expect(mail.hooks.mailRead?.('mail-key-9', 'personal')).toBe(false);
    expect(github.hooks.textRead('mail-key-9')).toBe(false);
    await fake.service.threadHost.close(id);
    expect(ask()).toEqual([false, false, false, false]);
  });

  it('gives its keys back when it ends, and the drafts go with a deleted one', async () => {
    const { fake, mail, messages, github } = rig();
    const all = [mail, messages, github];
    const first = await thread(fake);
    await fake.service.threadHost.close(first);
    expect(all.flatMap((account) => account.liveKeys())).toEqual([]);
    expect(mail.forgotten).toEqual([]);
    await fake.service.threadHost.remove([first]);
    expect([mail.forgotten, messages.forgotten]).toEqual([[first], [first]]);
    const second = await thread(fake);
    await fake.service.threadHost.wipe();
    expect([mail.forgotten, messages.forgotten]).toEqual([
      [first, second],
      [first, second],
    ]);
    expect(all.flatMap((account) => account.liveKeys())).toEqual([]);
  });

  it('a switch of an account starts the agent again and tells Personal', async () => {
    const { fake, personal, mail, github } = rig();
    await thread(fake);
    const starts = (): number => fake.records().filter((record) => record.kind === 'start').length;
    const before = starts();
    const moved = personal.moved.length;
    mail.hooks.servedChanged(['personal']);
    expect(personal.moved.length).toBe(moved + 1);
    await thread(fake);
    expect(starts()).toBe(before + 1);
    github.hooks.servedChanged(['personal']);
    expect(personal.moved.length).toBe(moved + 2);
  });

  it('leaves the agents alone that a switch is not for: a run of Work can wait for the user there', async () => {
    const { fake, personal, mail, messages, github } = rig();
    const { hosts } = fake.service as unknown as { hosts: Record<ChatMode, AgentHost> };
    const spies = CHAT_MODES.map((mode) => vi.spyOn(hosts[mode], 'markStale'));
    const marked = (): number[] => spies.map((spy) => spy.mock.calls.length);
    for (const account of [mail, messages, github]) account.hooks.servedChanged(['personal']);
    expect(marked()).toEqual([0, 0, 3]);
    const moved = personal.moved.length;
    mail.hooks.servedChanged(['work']);
    messages.hooks.servedChanged(['chat', 'work']);
    expect(marked()).toEqual([1, 2, 3]);
    expect(personal.moved.length).toBe(moved);
  });

  it('knows which accounts a session has servers for, and none of one that is not loaded', async () => {
    const { fake, personal } = rig();
    const { threadHost } = fake.service;
    const id = await thread(fake);
    const all = { mail: ['mara@mail.example'], messages: true, github: true };
    expect(threadHost.accounts(id)).toEqual(all);
    await say(fake, id, 'Hello');
    await threadHost.stop();
    expect(threadHost.accounts(id)).toBeNull();
    personal.accounts = { mail: false, messages: true, github: false };
    await say(fake, id, 'And now?');
    expect(threadHost.accounts(id)).toEqual({ mail: [], messages: true, github: false });
    expect(threadHost.accounts('no-session')).toBeNull();
  });

  it('asks each account why it is not there', () => {
    const { fake, mail, github } = rig();
    Object.assign(mail.source as object, { gap: () => 'no-access' });
    Object.assign(github.source as object, { gap: () => 'unknown' });
    expect([fake.service.personalGap('mail'), fake.service.personalGap('github')]).toEqual(['no-access', 'unknown']);
  });

  it('tells Personal which accounts are on for it', () => {
    const { fake, mail, github } = rig();
    expect(fake.service.personalAccounts()).toEqual({ mail: ['mara@mail.example'], messages: true, github: true });
    mail.isOn = false;
    github.isOn = false;
    expect(fake.service.personalAccounts()).toEqual({ mail: [], messages: true, github: false });
  });
});

describe('a server of an account that does not start', () => {
  const timings = { mcpReadyMs: 250 };

  it('does not stop Personal: the chat starts without the accounts', async () => {
    const { fake, personal, mail, messages, github } = rig({ dead: ['mlx_imessage'] }, { timings });
    const id = await thread(fake);
    expect(personal.accountsFailed).toBe(1);
    const created = sent(fake, 'session/new');
    expect(created.map(serversOf)).toEqual([['mlx_personal', ...ACCOUNTS], ['mlx_personal']]);
    expect([mail, messages, github].flatMap((account) => account.liveKeys())).toEqual([]);
    expect(await say(fake, id, 'Hello')).toMatchObject({ end: { outcome: 'completed' } });
    expect(personal.keys.filter(({ sessionId }) => sessionId === id)).toHaveLength(1);
  });

  it('does not stop a chat that is there: it loads without them, with a prompt that names none', async () => {
    const { fake, personal } = rig({}, { timings });
    const id = await thread(fake);
    await say(fake, id, 'Hello');
    await fake.service.close();
    const file = join(fake.root, 'scenario.json');
    const scenario = JSON.parse(readFileSync(file, 'utf8')) as Json;
    writeFileSync(file, JSON.stringify({ ...scenario, faults: { deadServers: ['mlx_gmail'] } }));
    const service = fake.restart();
    personal.accounts = { mail: true, messages: true, github: true };
    service.attachPersonal(personal);
    expect(await say(fake, id, 'And now?')).toMatchObject({ end: { outcome: 'completed' } });
    expect(personal.accountsFailed).toBe(1);
    const loads = sent(fake, 'session/load');
    expect(loads.map(serversOf)).toEqual([['mlx_personal', ...ACCOUNTS], ['mlx_personal']]);
    expect(JSON.stringify(loads.at(-1))).not.toContain('ACCOUNT mail');
  });

  it('never counts as a wrong agent, and a server of Personal itself still does', async () => {
    const accounts = rig({ dead: ['mlx_gmail'] }, { timings });
    for (let i = 0; i < 4; i++) {
      const end = await accounts.fake.service.runHost.run(runInput({ runId: `run-${i}`, reads: 'mail' }));
      expect(end).toMatchObject({ outcome: 'not-started' });
    }
    expect((await accounts.fake.service.state()).modes.personal.state).toBe('ready');
    const own = rig({ dead: ['mlx_personal'] }, { timings });
    own.personal.accounts = { mail: false, messages: false, github: false };
    for (let i = 0; i < 3; i++) await expect(thread(own.fake)).rejects.toBeDefined();
    expect(own.personal.accountsFailed).toBe(0);
    expect((await own.fake.service.state()).modes.personal.state).toBe('blocked');
  });
});

describe('a background run that reads an account', () => {
  const value = { result: 'silent', reason: 'nothing' };
  const ends = { end: { stopReason: 'end_turn', meta: { structuredOutput: value } } };

  it.each([
    ['mail', 'mlx_gmail', 'mail'],
    ['messages', 'mlx_imessage', 'messages'],
    ['github', 'mlx_github', 'github'],
  ] as const)('of %s has that server alone, with a key that only reads', async (reads, server, name) => {
    const { fake, personal, ...accounts } = rig({ runs: [{ steps: [ends] }] });
    // What the thread has now says nothing of a run.
    personal.accounts = { mail: false, messages: false, github: false };
    expect(await fake.service.runHost.run(runInput({ reads }))).toMatchObject({ outcome: 'completed', value });
    expect(serversOf(sent(fake, 'session/new')[0])).toEqual(['mlx_personal', server]);
    for (const account of [accounts.mail, accounts.messages, accounts.github]) {
      expect(account.keys.map(({ use }) => use)).toEqual(account.name === name ? ['run'] : []);
      expect(account.liveKeys()).toEqual([]);
    }
  });

  it.each(['web', 'private', 'nothing'] as const)('of %s has none of them', async (reads) => {
    const { fake, mail, messages, github } = rig({ runs: [{ steps: [ends] }] });
    // No search provider is set here, so a run of the web does not start at all.
    const end = await fake.service.runHost.run(runInput({ reads }));
    expect(end).toMatchObject(reads === 'web' ? { outcome: 'not-started', error: 'no-web' } : { outcome: 'completed' });
    expect(serversOf(sent(fake, 'session/new')[0])).toEqual(['mlx_personal']);
    expect([mail, messages, github].flatMap((account) => account.keys)).toEqual([]);
  });

  it('has no web tool, also while a search provider is set', async () => {
    const { fake } = rig(
      { runs: [{ steps: [ends] }] },
      {
        providers: (paths) => {
          mkdirSync(paths.root, { recursive: true });
          writeFileSync(paths.providers, JSON.stringify({ version: 1, search: 'duckduckgo' }));
          return memoryProviders(paths);
        },
      },
    );
    await thread(fake);
    await fake.service.runHost.run(runInput({ reads: 'web' }));
    await fake.service.runHost.run(runInput({ runId: 'run-2', reads: 'mail' }));
    expect(sent(fake, 'session/new').map(serversOf)).toEqual([
      ['mlx_personal', 'mlx_web', ...ACCOUNTS],
      ['mlx_personal', 'mlx_web'],
      ['mlx_personal', 'mlx_gmail'],
    ]);
  });

  it('may only read: a draft, a note and the web are no tool of it', async () => {
    const steps = [
      call('mlx_gmail__gmail_search', { query: 'invoice' }),
      call('mlx_gmail__gmail_draft', { to: 'lena@mail.example', subject: 'Hello', body: 'Hi' }),
      call('mlx_personal__memory_search', { query: 'Lena' }),
      ends,
    ];
    const { fake, mail, personal } = rig({ runs: [{ steps }] });
    const read: unknown[] = [];
    const end = await fake.service.runHost.run(
      runInput({ reads: 'mail', onStep: () => read.push(mail.hooks.mailRead?.('mail-key-0', 'personal')) }),
    );
    expect(end).toMatchObject({ outcome: 'completed' });
    expect(notesOf(fake)).toHaveLength(2);
    expect(notesOf(fake)[0]).toContain('mlx_gmail__gmail_read');
    expect(notesOf(fake)[0]).not.toContain('gmail_draft');
    // It has a store entry of its own: no chat is marked by it.
    expect(read[0]).toBe(true);
    expect(personal.accountReads).toEqual([]);
  });

  it('does not run when its account is off', async () => {
    const { fake, mail } = rig({ runs: [{ steps: [ends] }] });
    mail.isOn = false;
    const end = await fake.service.runHost.run(runInput({ reads: 'mail' }));
    expect(end).toMatchObject({ outcome: 'not-started', error: 'no-source', value: null });
    expect(sent(fake, 'session/prompt')).toEqual([]);
  });

  it('ends when its server does not start: it reads that or nothing', async () => {
    const { fake, personal } = rig(
      { runs: [{ steps: [ends] }], dead: ['mlx_gmail'] },
      { timings: { mcpReadyMs: 250 } },
    );
    const end = await fake.service.runHost.run(runInput({ reads: 'mail' }));
    expect(end).toMatchObject({ outcome: 'not-started', value: null });
    expect(sent(fake, 'session/new')).toHaveLength(1);
    expect(personal.accountsFailed).toBe(0);
  });
});

describe('the tools of a session of Personal', () => {
  const ON = { mail: true, messages: true, github: true };

  const READS = {
    mail: ['mlx_gmail__gmail_search', 'mlx_gmail__gmail_read'],
    messages: ['mlx_imessage__list_chats', 'mlx_imessage__get_messages', 'mlx_imessage__search_messages'],
    github: [
      'mlx_github__github_inbox',
      'mlx_github__github_search',
      'mlx_github__github_read',
      'mlx_github__github_checks',
    ],
  };
  const DRAFTS = ['mlx_gmail__gmail_draft', 'mlx_imessage__send_message'];

  it('are those of what is on, and a run has no tool that drafts', () => {
    const none = personalToolKeys('personal', false);
    expect(none.every((name) => name.startsWith('mlx_personal__'))).toBe(true);
    const more = personalToolKeys('personal', false, ON).filter((name) => !none.includes(name));
    expect(more.toSorted()).toEqual([...Object.values(READS).flat(), ...DRAFTS].toSorted());
    for (const [source, names] of Object.entries(READS)) {
      const only = { mail: false, messages: false, github: false, [source]: true };
      const run = personalToolKeys('personal-run', false, only);
      expect(run.toSorted()).toEqual(['mlx_personal__job_data', ...names].toSorted());
    }
  });
});
