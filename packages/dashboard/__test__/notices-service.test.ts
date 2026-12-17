/**
 * The notices of the Chat service on the scripted fake agent: what it tells the tracker of requests, ends, queues,
 * goals, runs, wakes and viewers, and how long a request waits while a device away from here can tell the person. The
 * agent is a real child process; the tracker's waits are run by hand.
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { GmailService } from '../src/chat/gmail-account/service.js';
import { formatDraftText } from '../src/chat/gmail/result-text.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ConversationEvent, Interaction } from '../src/chat/types.js';
import { NoticeTracker } from '../src/notices/tracker.js';
import type { Notice, NoticeEvent } from '../src/notices/types.js';
import {
  fakeService,
  type FakeService,
  type FakeServiceOptions,
  type Json,
  memoryProviders,
  page,
  type Page,
  until,
} from './helpers/chat-fake.js';

const END = [
  { text: 'Done.', chunk: 5 },
  { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
  { end: { stopReason: 'end_turn' } },
];
const COMMAND = { permission: { toolName: 'run_terminal_command', kind: 'execute', rawInput: { command: 'ls' } } };

/** The tracker's waits: none passes until the test runs it. */
class Waits {
  private waiting: Array<() => void> = [];

  readonly after = (_ms: number, work: () => void): (() => void) => {
    this.waiting.push(work);
    return () => void (this.waiting = this.waiting.filter((other) => other !== work));
  };

  get open(): number {
    return this.waiting.length;
  }

  /** Every wait passes, and what the tracker then reads is read. */
  async pass(): Promise<void> {
    for (const work of this.waiting.splice(0)) work();
    await new Promise((resolve) => setImmediate(resolve));
  }
}

interface Desk {
  fake: FakeService;
  waits: Waits;
  project: string;
  /** Makes the gate file `name` of the scenario. */
  opens(name: string): void;
  shown(): Notice[];
  kinds(): string[];
  withdrawn(): string[];
  viewers(): unknown[];
  /** Waits until `kinds()` is `expected`, with every wait of the tracker passed. */
  tells(expected: string[]): Promise<void>;
  make(text: string, mode?: 'chat' | 'work', peer?: boolean): Promise<{ id: string; page: Page }>;
}

let base: string | null = null;
let open: FakeService | null = null;

afterEach(async () => {
  await open?.close();
  open = null;
  if (base !== null) rmSync(base, { recursive: true, force: true });
  base = null;
});

/** The agent started a turn itself, and it runs. */
const woke = (watched: Page): Promise<void> =>
  until(() => watched.events.some((event) => event.type === 'turn' && event.turn?.origin === 'wake'), 5_000);

/**
 * `prompts` gets the path of a gate file by its name. Every answer waits for the gate `start`, which `make` opens once
 * its page is attached: an answer that ended before would be missing from the page's events.
 */
function desk(prompts: (gate: (name: string) => string) => Json[], options: FakeServiceOptions = {}): Desk {
  const gates = mkdtempSync(join(tmpdir(), 'mlx-notices-'));
  base = gates;
  const waits = new Waits();
  const events: NoticeEvent[] = [];
  const fake = fakeService('work-workflow-run', {
    ...options,
    notices: () => new NoticeTracker({ emit: (event) => events.push(event), after: waits.after }),
    mutate: (scenario) => {
      scenario.prompts = prompts((name) => join(gates, name)).map((prompt) => ({
        ...prompt,
        steps: [{ holdOn: join(gates, 'start') }, ...(prompt.steps as Json[])],
      }));
      options.mutate?.(scenario);
    },
  });
  open = fake;
  const project = join(fake.root, 'home', 'code', 'app');
  mkdirSync(project, { recursive: true });
  const shown = (): Notice[] => events.flatMap((event) => (event.op === 'show' ? [event.notice] : []));
  const kinds = (): string[] => shown().map((notice) => notice.kind);
  return {
    fake,
    waits,
    project,
    opens: (name) => writeFileSync(join(gates, name), ''),
    shown,
    kinds,
    withdrawn: () => events.flatMap((event) => (event.op === 'withdraw' ? [event.id] : [])),
    viewers: () => events.flatMap((event) => (event.op === 'viewers' ? [event.viewers] : [])),
    tells: async (expected) => {
      const end = Date.now() + 5_000;
      while (kinds().length < expected.length && Date.now() < end) {
        await waits.pass();
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
      await waits.pass();
      expect(kinds()).toEqual(expected);
    },
    make: async (text, mode = 'work', peer = false) => {
      const input = mode === 'work' ? { mode, text, cwd: project } : { mode, text };
      rmSync(join(gates, 'start'), { force: true });
      const { conversation } = await fake.service.create(input, peer);
      const watched = page(fake.service, conversation.id);
      await watched.synced;
      writeFileSync(join(gates, 'start'), '');
      return { id: conversation.id, page: watched };
    },
  };
}

function cards(events: readonly ConversationEvent[]): Interaction[] {
  return events.flatMap((e) => (e.type === 'interaction' ? [e.interaction] : e.type === 'sync' ? e.interactions : []));
}

const asks = async (watched: Page, n: number): Promise<Interaction> => {
  await until(() => cards(watched.events).length >= n, 5_000);
  return cards(watched.events)[n - 1]!;
};

describe('a request and an end', () => {
  it('in Work: the request is told and taken back by the answer, then the end is told once', async () => {
    const h = desk(() => [{ match: '', steps: [COMMAND, ...END] }]);
    const { id, page: watched } = await h.make('List the files');
    const card = await asks(watched, 1);
    expect(h.shown()).toMatchObject([
      {
        subject: id,
        kind: 'permission',
        needsPerson: true,
        mode: 'work',
        title: 'List the files',
        body: 'Wants to run a command.',
        fromPeer: false,
      },
    ]);
    await h.fake.service.answer(id, card.id, { optionId: 'allow-once' });
    expect(h.withdrawn()).toEqual([h.shown()[0]!.id]);
    await watched.ended(1);
    // Not before the wait passed.
    expect(h.kinds()).toEqual(['permission']);
    await h.tells(['permission', 'done']);
    expect(h.shown()[1]).toMatchObject({ subject: id, body: 'The work is finished.', needsPerson: false });
    expect(h.shown()[1]!.tookMs).toBeGreaterThan(0);
  }, 8_000);

  it('in Chat has its own words, and a peer that leads it is named', async () => {
    const h = desk(() => [{ match: '', steps: END }], {
      mutate: (scenario) => {
        scenario.session = {
          ...(scenario.session as Json),
          agentName: 'mlx-chat',
          toolDefinitionsCount: 2,
          mcpServers: 1,
        };
      },
    });
    const { page: watched } = await h.make('hello', 'chat', true);
    await watched.ended(1);
    await h.tells(['done']);
    expect(h.shown()[0]).toMatchObject({ mode: 'chat', body: 'The answer is ready.', fromPeer: true });
  }, 8_000);

  it('two requests: the second one is told once the first one is gone', async () => {
    const h = desk((gate) => [
      { match: '', steps: [{ giveUp: { background: true, on: gate('gone'), id: 'toolu_gone' } }, COMMAND, ...END] },
    ]);
    const { id, page: watched } = await h.make('Two things');
    const second = await asks(watched, 2);
    expect(h.shown()).toHaveLength(1);
    h.opens('gone');
    await until(() => watched.events.some((e) => e.type === 'interaction-closed'), 5_000);
    await h.waits.pass();
    expect(h.shown()).toHaveLength(2);
    expect(h.withdrawn()).toEqual([]);
    await h.fake.service.answer(id, second.id, { optionId: 'allow-once' });
    expect(h.withdrawn()).toEqual([h.shown()[1]!.id]);
  }, 8_000);

  it('a Stop and a Deny tell nothing; a failed turn does', async () => {
    const h = desk((gate) => [
      { match: 'hold', steps: [{ holdOn: gate('never') }, ...END] },
      { match: 'ask', steps: [COMMAND, ...END] },
      { match: 'fail', steps: [{ error: { code: -32603, message: 'Internal error' } }] },
    ]);
    const { id, page: watched } = await h.make('hold');
    await h.fake.service.cancel(id);
    await watched.ended(1);
    await h.waits.pass();
    expect(h.shown()).toEqual([]);

    await h.fake.service.prompt(id, 'ask');
    await h.fake.service.answer(id, (await asks(watched, 1)).id, { optionId: 'reject-once' });
    await watched.ended(2);
    await h.waits.pass();
    expect(h.kinds()).toEqual(['permission']);

    await h.fake.service.prompt(id, 'fail');
    await watched.ended(3);
    await h.tells(['permission', 'failed']);
  }, 8_000);

  it('a title holds no key, as in the list', async () => {
    const key = 'exa-KEY-in-a-title-0123456789';
    const secrets = new MemorySecretStore();
    await secrets.set('exa', key);
    const h = desk(() => [{ match: '', steps: END }], { providers: (paths) => memoryProviders(paths, { secrets }) });
    await h.fake.service.state();
    const { page: watched } = await h.make(`use ${key}`);
    await watched.ended(1);
    await h.tells(['done']);
    expect(h.shown()[0]!.title).toBe('use [redacted]');
  }, 8_000);

  it('a new message takes the end back; a delete too', async () => {
    const h = desk((gate) => [
      { match: 'hold', steps: [{ holdOn: gate('go') }, ...END] },
      { match: '', steps: END },
    ]);
    const { id, page: watched } = await h.make('one');
    await watched.ended(1);
    await h.tells(['done']);
    await h.fake.service.prompt(id, 'hold');
    expect(h.withdrawn()).toEqual([h.shown()[0]!.id]);
    h.opens('go');
    await watched.ended(2);
    await h.tells(['done', 'done']);
    await h.fake.service.delete(id);
    expect(h.withdrawn()).toEqual(h.shown().map((notice) => notice.id));
  }, 8_000);

  it('what a load replays of an old conversation tells nothing', async () => {
    const h = desk((gate) => [
      { match: '/goal fix', goal: { wakeRounds: 1, gapMs: 20, end: 'complete' }, steps: END },
      { match: 'hold', steps: [{ holdOn: gate('go') }, ...END] },
    ]);
    const { id, page: watched } = await h.make('/goal fix it');
    await watched.ended(2);
    await h.tells(['goal']);
    await h.fake.service.close();
    const svc = h.fake.restart();
    const again = page(svc, id);
    await again.synced;
    await svc.prompt(id, 'hold');
    await until(() => h.fake.sent().some((m) => m.method === 'session/load'), 5_000);
    await until(() => h.fake.sent().filter((m) => m.method === 'session/prompt').length === 2, 5_000);
    await h.waits.pass();
    expect(h.kinds()).toEqual(['goal']);
    h.opens('go');
    await again.ended(1);
    await h.tells(['goal', 'done']);
  }, 8_000);
});

describe('work that goes on by itself', () => {
  it('a queued message: one end for both answers; a held queue does not hold the end back', async () => {
    const h = desk((gate) => [
      { match: 'hold one', steps: [{ holdOn: gate('one') }, ...END] },
      { match: 'hold two', steps: [{ holdOn: gate('two') }, ...END] },
      { match: 'fail', steps: [{ holdOn: gate('fail') }, { error: { code: -32603, message: 'Internal error' } }] },
    ]);
    const { id, page: watched } = await h.make('hold one');
    await h.fake.service.prompt(id, 'hold two', [], undefined, 'queue');
    h.opens('one');
    await watched.ended(1);
    await h.waits.pass();
    await until(() => watched.events.some((e) => e.type === 'turn' && e.turn?.phase === 'running'), 5_000);
    await h.waits.pass();
    expect(h.shown()).toEqual([]);
    h.opens('two');
    await watched.ended(2);
    await h.tells(['done']);

    await h.fake.service.prompt(id, 'fail');
    await h.fake.service.prompt(id, 'after it', [], undefined, 'queue');
    h.opens('fail');
    await watched.ended(3);
    await h.tells(['done', 'failed']);
  }, 8_000);

  it('a goal: nothing for its rounds, `goal` when it is complete', async () => {
    const h = desk((gate) => [
      {
        match: '/goal fix',
        goal: { wakeRounds: 2, wakeEndOn: gate('rounds'), gapMs: 20, end: 'complete' },
        steps: END,
      },
    ]);
    const { page: watched } = await h.make('/goal fix it');
    await watched.ended(1);
    await h.waits.pass();
    await until(() => watched.events.some((e) => e.type === 'turn' && e.turn?.origin === 'wake'), 5_000);
    await h.waits.pass();
    expect(h.shown()).toEqual([]);
    h.opens('rounds');
    await watched.ended(3);
    await h.tells(['goal']);
  }, 8_000);

  it('a goal that cannot go on is `stuck`; a Stop of one tells nothing', async () => {
    const h = desk((gate) => [
      { match: '/goal stall', goal: { after: { ms: 50, status: 'no_progress_paused' } }, steps: END },
      { match: '/goal hold', goal: {}, steps: [{ holdOn: gate('never') }, ...END] },
    ]);
    const { page: watched } = await h.make('/goal stall');
    await watched.ended(1);
    await h.tells(['stuck']);
    expect(h.shown()[0]).toMatchObject({ needsPerson: true, tookMs: null });

    const held = await h.make('/goal hold');
    await h.fake.service.cancel(held.id);
    await held.page.ended(1);
    await h.waits.pass();
    expect(h.kinds()).toEqual(['stuck']);
  }, 8_000);

  it('a workflow run: one end, after the run and the wake that reads it', async () => {
    const h = desk((gate) => [
      {
        match: '',
        steps: [
          {
            workflow: {
              runId: 'wf_1',
              name: 'deep-research',
              label: 'r',
              ask: false,
              completeOn: gate('run'),
              wakeEndOn: gate('wake'),
            },
          },
          ...END,
        ],
      },
    ]);
    const { page: watched } = await h.make('Research it');
    await watched.ended(1);
    await h.waits.pass();
    expect(h.shown()).toEqual([]);
    h.opens('run');
    await until(() => watched.events.some((e) => e.type === 'turn' && e.turn?.origin === 'wake'), 5_000);
    await h.waits.pass();
    expect(h.shown()).toEqual([]);
    h.opens('wake');
    await watched.ended(2);
    await h.tells(['done']);
  }, 8_000);

  it('a workflow run that only the person can go on with is `stuck`; one that they stop tells nothing', async () => {
    const h = desk((gate) => [
      {
        match: 'pause',
        steps: [
          {
            workflow: {
              runId: 'wf_1',
              name: 'a',
              label: 'r',
              ask: false,
              completeOn: gate('run'),
              status: 'infra_paused',
            },
          },
          ...END,
        ],
      },
      {
        match: 'stop',
        steps: [{ workflow: { runId: 'wf_2', name: 'b', label: 'r', ask: false, completeOn: gate('never') } }, ...END],
      },
    ]);
    const first = await h.make('pause');
    await first.page.ended(1);
    h.opens('run');
    await h.tells(['stuck']);

    const second = await h.make('stop');
    await second.page.ended(1);
    await h.waits.pass();
    await h.fake.service.stopRun(second.id, 'wf_2');
    await until(
      () => second.page.events.some((e) => e.type === 'runs' && e.runs.some((run) => run.status === 'cancelled')),
      5_000,
    );
    await h.waits.pass();
    expect(h.kinds()).toEqual(['stuck']);
  }, 8_000);

  it('an agent that crashes while its run goes on is `failed`', async () => {
    const h = desk((gate) => [
      { match: '', steps: [{ workflow: { runId: 'wf_1', name: 'a', ask: false, completeOn: gate('never') } }, ...END] },
    ]);
    const { page: watched } = await h.make('Research it');
    await watched.ended(1);
    await h.waits.pass();
    expect(h.shown()).toEqual([]);
    process.kill(h.fake.records().find((record) => record.kind === 'start')!.pid as number, 'SIGKILL');
    await h.tells(['failed']);
  }, 8_000);

  it('a background command does not hold the end back, and the answer after it is told', async () => {
    const h = desk((gate) => [
      { match: '', steps: [{ background: { endOn: gate('end'), wakeEndOn: gate('wake') } }, ...END] },
    ]);
    const { page: watched } = await h.make('Run the tests');
    await watched.ended(1);
    await h.tells(['done']);
    h.opens('end');
    await woke(watched);
    expect(h.withdrawn()).toEqual([]);
    h.opens('wake');
    await watched.ended(2);
    await h.tells(['done', 'done']);
  }, 8_000);

  it('a monitor event that wakes the agent tells nothing at its end', async () => {
    const h = desk((gate) => [
      {
        match: '',
        steps: [
          { background: { monitor: true, taskId: 'mon-1' } },
          { monitorEvents: { on: gate('event'), events: ['error'], wake: true } },
          ...END,
        ],
      },
    ]);
    const { page: watched } = await h.make('Watch the log');
    await watched.ended(1);
    await h.tells(['done']);
    h.opens('event');
    await watched.ended(2);
    expect(h.waits.open).toBe(1);
    await h.waits.pass();
    expect(h.kinds()).toEqual(['done']);
  }, 8_000);

  it.each([
    ['a schedule that goes on tells nothing of its run', {}, ['done']],
    ['a one-time schedule tells the end of its run', { once: true }, ['done', 'done']],
    ['a schedule that the agent ends while it answers its run tells that end', { ends: true }, ['done', 'done']],
  ])(
    '%s',
    async (_name, { once, ends }: { once?: boolean; ends?: boolean }, expected) => {
      const h = desk((gate) => [
        {
          match: '',
          steps: [
            {
              schedule: {
                taskId: 's1',
                fireAfterMs: 150,
                runMs: 100,
                wake: true,
                once: once === true,
                endOn: gate('gone'),
                wakeEndOn: gate('wake'),
              },
            },
            ...END,
          ],
        },
      ]);
      const { page: watched } = await h.make('Check the deploy');
      await watched.ended(1);
      await h.tells(['done']);
      await woke(watched);
      if (ends === true) {
        h.opens('gone');
        await until(() => watched.events.findLast((e) => e.type === 'activity')?.live.schedules.length === 0, 5_000);
      }
      h.opens('wake');
      await watched.ended(2);
      expect(h.waits.open).toBe(1);
      await h.waits.pass();
      expect(h.kinds()).toEqual(expected);
    },
    20_000,
  );
});

describe('an email draft', () => {
  it('that waits for Send is `mail`; one that was thrown away is `done`', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-notices-mail-'));
    const gmail = new GmailService({
      paths: { settings: join(root, 'gmail.json'), brokerDir: join(root, 'gmail'), drafts: join(root, 'drafts') },
      client: null,
      secrets: new MemoryGmailSecretStore(),
    });
    const draft = (id: string): Json => ({
      webCall: {
        shape: 'use_tool',
        id,
        tool_name: 'mlx_gmail__gmail_draft',
        tool_input: { to: 'sam@example.com', subject: 'Hi', body: 'Hello' },
      },
      onAllow: { okayOutput: formatDraftText() },
    });
    const h = desk(
      (gate) => [
        { match: 'write', steps: [draft('toolu_d1'), ...END] },
        { match: 'again', steps: [draft('toolu_d2'), { holdOn: gate('go') }, ...END] },
        { match: '', steps: END },
      ],
      { gmail },
    );
    try {
      const { id, page: watched } = await h.make('write to Sam');
      await h.fake.service.answer(id, (await asks(watched, 1)).id, { optionId: 'allow-once' });
      await watched.ended(1);
      await h.tells(['permission', 'mail']);
      expect(h.shown()[1]).toMatchObject({ needsPerson: false, body: 'An email draft waits for you.' });

      // The draft of the earlier work still waits: it is not told again.
      await h.fake.service.prompt(id, 'thanks');
      await watched.ended(2);
      await h.tells(['permission', 'mail', 'done']);

      await h.fake.service.prompt(id, 'again');
      await h.fake.service.answer(id, (await asks(watched, 2)).id, { optionId: 'allow-once' });
      await gmail.discard(id, 'toolu_d2');
      h.opens('go');
      await watched.ended(3);
      await h.tells(['permission', 'mail', 'done', 'permission', 'done']);
    } finally {
      await h.fake.close();
      open = null;
      await gmail.close();
      rmSync(root, { recursive: true, force: true });
    }
  }, 8_000);
});

describe('who looks', () => {
  it('names the conversations on a screen, and a peer that opens one takes its end back', async () => {
    const h = desk(() => [{ match: '', steps: END }]);
    const { id, page: watched } = await h.make('hello');
    expect(h.viewers()).toEqual([{ local: [id], peer: [] }]);
    await watched.ended(1);
    await h.tells(['done']);
    const svc = h.fake.service;
    const off = svc.watch({ scope: 'conversation', conversationId: id }, () => {}, 'peer');
    await until(() => h.withdrawn().length === 1, 5_000);
    watched.off();
    off();
    expect(h.viewers()).toEqual([
      { local: [id], peer: [] },
      { local: [id], peer: [id] },
      { local: [], peer: [id] },
      { local: [], peer: [] },
    ]);
  }, 8_000);

  it('never names an id that is no conversation, nor a stream that was closed before it opened', async () => {
    const h = desk(() => [{ match: '', steps: END }]);
    const { id, page: watched } = await h.make('hello');
    await watched.ended(1);
    const before = h.viewers().length;
    const gone: ConversationEvent[] = [];
    const unknown = '01a1d519-7b3c-7d4e-8f50-61728394a5b6';
    h.fake.service.watch(
      { scope: 'conversation', conversationId: unknown },
      (e) => gone.push(e as ConversationEvent),
      'peer',
    );
    h.fake.service.watch({ scope: 'conversation', conversationId: id }, () => {}, 'peer')();
    await until(() => gone.length > 0, 5_000);
    expect(h.viewers()).toHaveLength(before);
  }, 8_000);
});

describe('a request with no window', () => {
  it('stays open while a device can tell the person, and the wait begins when it cannot any more', async () => {
    let reach = true;
    const h = desk(() => [{ match: '', steps: [COMMAND, ...END] }], { pageGoneMs: 30, canReachPerson: () => reach });
    const { page: watched } = await h.make('ask');
    await asks(watched, 1);
    // Far past the wait.
    await new Promise((resolve) => setTimeout(resolve, 150));
    h.fake.service.reachChanged();
    expect(watched.events.some((e) => e.type === 'interaction-closed')).toBe(false);
    reach = false;
    h.fake.service.reachChanged();
    await watched.ended(1);
    expect(watched.events.some((e) => e.type === 'interaction-closed' && e.reason === 'expired')).toBe(true);
  }, 8_000);

  it('is not denied when a device can tell the person again before the wait is over', async () => {
    let reach = false;
    const h = desk(() => [{ match: '', steps: [COMMAND, ...END] }], { pageGoneMs: 300, canReachPerson: () => reach });
    const { page: watched } = await h.make('ask');
    await asks(watched, 1);
    reach = true;
    await new Promise((resolve) => setTimeout(resolve, 450));
    expect(watched.events.some((e) => e.type === 'interaction-closed')).toBe(false);
  }, 8_000);
});
