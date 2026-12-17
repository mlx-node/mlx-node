/**
 * The notice tracker on its own: what it tells for a request, for an end and for a pause, when it takes a notice back,
 * and who looks. Fake timers; the source is a plain record the test changes.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { Interaction, PermissionInteraction } from '../src/chat/types.js';
import {
  type ConversationFacts,
  NoticeTracker,
  type RunFacts,
  SETTLE_MS,
  type WorkCause,
  type WorkEnd,
} from '../src/notices/tracker.js';
import {
  IMAGES_SUBJECT,
  type Notice,
  NOTICE_BODY_MAX,
  NOTICE_TITLE_MAX,
  NOTICE_VIEWERS_MAX,
  type NoticeEvent,
} from '../src/notices/types.js';
import { conversationTitle, requestWords } from '../src/notices/words.js';

const START = new Date(2026, 11, 17, 9, 0, 0).getTime();
const COMMAND = { kind: 'permission', body: 'Wants to run a command.' } as const;
const QUESTION = { kind: 'question', body: 'Has a question for you.' } as const;

let events: NoticeEvent[];
let facts: Map<string, ConversationFacts>;
let draft: boolean | Error;
let drafts: Array<{ id: string; since: number }>;
let tracker: NoticeTracker;

beforeEach(() => {
  vi.useFakeTimers({ now: START });
  events = [];
  draft = false;
  drafts = [];
  facts = new Map([['a', { mode: 'work', title: 'Fix the build', fromPeer: false, settled: true }]]);
  tracker = new NoticeTracker({ emit: (event) => events.push(event) });
  tracker.follow({
    read: (id) => facts.get(id) ?? null,
    draftWaits: (id, since) => {
      drafts.push({ id, since });
      return draft instanceof Error ? Promise.reject(draft) : Promise.resolve(draft);
    },
  });
});

afterEach(() => {
  vi.useRealTimers();
});

const shown = (): Notice[] => events.flatMap((event) => (event.op === 'show' ? [event.notice] : []));
const kinds = (): string[] => shown().map((notice) => notice.kind);
const withdrawn = (): string[] => events.flatMap((event) => (event.op === 'withdraw' ? [event.id] : []));
const pass = (ms: number): Promise<unknown> => vi.advanceTimersByTimeAsync(ms);
const is = (change: Partial<ConversationFacts>): void => void facts.set('a', { ...facts.get('a')!, ...change });

/** A typed turn of `ms`, to the moment it ends. */
async function turn(turnId: string, ms = 20_000, end: WorkEnd = 'completed'): Promise<void> {
  tracker.working('a', Date.now(), turnId);
  await pass(ms);
  tracker.workEnded('a', end, 'typed');
}

/** A turn the agent started by itself. */
async function wake(cause: WorkCause, end: WorkEnd = 'completed'): Promise<void> {
  tracker.working('a', Date.now(), null);
  await pass(1_000);
  tracker.workEnded('a', end, cause);
}

describe('a turn that the agent started itself', () => {
  it('leaves the notice of the end before it until its own end is told', async () => {
    await turn('t1');
    await pass(SETTLE_MS);
    await wake('event');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['done']);
    expect(withdrawn()).toEqual([]);
    await wake('finished');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['done', 'done']);
    expect(withdrawn()).toEqual([]);
    tracker.working('a', Date.now(), 't2');
    expect(withdrawn()).toEqual([shown()[1]!.id]);
  });

  it('takes a pause back, which no longer waits for the person', async () => {
    tracker.working('a', Date.now(), 't1');
    tracker.goalChanged('a', 'active');
    tracker.goalChanged('a', 'blocked');
    tracker.workEnded('a', 'completed', 'typed');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['stuck']);
    tracker.working('a', Date.now(), null);
    expect(withdrawn()).toEqual([shown()[0]!.id]);
  });
});

describe('a request', () => {
  it('is told at once, and is taken back when it closes', () => {
    tracker.requestOpened('a', 'r1', COMMAND);
    expect(events).toEqual([
      {
        op: 'show',
        notice: {
          id: expect.stringMatching(/^[0-9a-f-]{36}$/) as string,
          subject: 'a',
          kind: 'permission',
          needsPerson: true,
          mode: 'work',
          title: 'Fix the build',
          body: 'Wants to run a command.',
          at: START,
          tookMs: null,
          fromPeer: false,
        },
      },
    ]);
    tracker.requestClosed('a', 'r1');
    expect(events.slice(1)).toEqual([{ op: 'withdraw', subject: 'a', id: shown()[0]!.id }]);
  });

  it('a second one waits for its turn, and is told once the first one closes', async () => {
    tracker.requestOpened('a', 'r1', COMMAND);
    tracker.requestOpened('a', 'r2', QUESTION);
    await pass(60_000);
    expect(kinds()).toEqual(['permission']);
    tracker.requestClosed('a', 'r1');
    await pass(0);
    expect(kinds()).toEqual(['permission', 'question']);
    // It takes the place of the first one, so nothing is taken back between them.
    expect(withdrawn()).toEqual([]);
    tracker.requestClosed('a', 'r2');
    expect(withdrawn()).toEqual([shown()[1]!.id]);
  });

  it('a second one that closes first is never told', async () => {
    tracker.requestOpened('a', 'r1', COMMAND);
    tracker.requestOpened('a', 'r2', QUESTION);
    tracker.requestClosed('a', 'r2');
    await pass(0);
    expect(kinds()).toEqual(['permission']);
    expect(withdrawn()).toEqual([]);
  });

  it('a Stop that closes all of them tells none of the others', async () => {
    for (const id of ['r1', 'r2', 'r3']) tracker.requestOpened('a', id, COMMAND);
    for (const id of ['r1', 'r2', 'r3']) tracker.requestClosed('a', id);
    await pass(1_000);
    expect(shown()).toHaveLength(1);
    expect(withdrawn()).toEqual([shown()[0]!.id]);
  });

  it('of one conversation does not hold back that of another', () => {
    facts.set('b', { mode: 'chat', title: '', fromPeer: true, settled: true });
    tracker.requestOpened('a', 'r1', COMMAND);
    tracker.requestOpened('b', 'r2', QUESTION);
    expect(shown().map(({ subject, title, mode, fromPeer }) => [subject, title, mode, fromPeer])).toEqual([
      ['a', 'Fix the build', 'work', false],
      ['b', 'New chat', 'chat', true],
    ]);
  });

  it('stays while a turn event of its own answer comes', () => {
    tracker.working('a', START, 't1');
    tracker.requestOpened('a', 'r1', COMMAND);
    tracker.working('a', START, 't1');
    expect(withdrawn()).toEqual([]);
  });

  it('holds an end back that came before its answer', async () => {
    await turn('t1');
    tracker.requestOpened('a', 'r1', COMMAND);
    await pass(5_000);
    expect(kinds()).toEqual(['permission']);
    tracker.requestClosed('a', 'r1');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['permission', 'done']);
  });
});

describe('an end', () => {
  it('is told once the conversation came to rest, with the time of the whole work', async () => {
    await turn('t1', 20_000);
    await pass(SETTLE_MS - 1);
    expect(events).toEqual([]);
    await pass(1);
    expect(shown()).toMatchObject([
      {
        kind: 'done',
        needsPerson: false,
        body: 'The work is finished.',
        tookMs: 20_000,
        at: START + 20_000 + SETTLE_MS,
      },
    ]);
    await pass(60_000);
    expect(shown()).toHaveLength(1);
  });

  it('in Chat has its own words', async () => {
    is({ mode: 'chat' });
    await turn('t1');
    await pass(SETTLE_MS);
    expect(shown()[0]!.body).toBe('The answer is ready.');
  });

  it('waits while the next message goes, and is told once with the time from the first turn', async () => {
    await turn('t1', 20_000);
    await pass(100);
    await turn('t2', 10_000);
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'done', tookMs: 30_100 }]);
  });

  it('waits for what still runs, and looks again only when something changes', async () => {
    is({ settled: false });
    await turn('t1', 20_000);
    await pass(60_000);
    expect(events).toEqual([]);
    is({ settled: true });
    tracker.somethingChanged();
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'done', tookMs: 80_000 }]);
  });

  it('of a goal round or a run that the app woke up for counts as one work', async () => {
    is({ settled: false });
    await turn('t1', 20_000);
    await pass(1_000);
    await wake('other');
    is({ settled: true });
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'done', tookMs: 22_000 }]);
  });

  it('with a problem is `failed`; one that the person made, and a start that was held back, tells nothing', async () => {
    await turn('t1', 20_000, 'failed');
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'failed', needsPerson: false, body: 'Stopped because of a problem.' }]);
    await turn('t2', 20_000, 'quiet');
    await pass(60_000);
    expect(shown()).toHaveLength(1);
  });

  it('a second stop after the end of the first turn decides', async () => {
    await turn('t1', 20_000);
    await pass(100);
    await turn('t2', 1_000, 'quiet');
    await pass(60_000);
    expect(events).toEqual([]);
  });

  it('is `mail` when a draft of this work waits, and `done` when the records cannot be read', async () => {
    draft = true;
    await turn('t1', 20_000);
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'mail', body: 'An email draft waits for you.', tookMs: 20_000 }]);
    expect(drafts).toEqual([{ id: 'a', since: START }]);
    draft = new Error('unreadable');
    await turn('t2');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['mail', 'done']);
  });

  it('is not told when the conversation goes on while the drafts are read', async () => {
    let answer = (_waits: boolean): void => {};
    tracker.follow({
      read: (id) => facts.get(id) ?? null,
      draftWaits: () => new Promise((resolve) => (answer = resolve)),
    });
    await turn('t1');
    await pass(SETTLE_MS);
    tracker.working('a', Date.now(), 't2');
    answer(true);
    await pass(60_000);
    expect(events).toEqual([]);
  });

  it('is the newest end when another turn ends while the drafts are read', async () => {
    const answers: Array<(waits: boolean) => void> = [];
    tracker.follow({
      read: (id) => facts.get(id) ?? null,
      draftWaits: () => new Promise((resolve) => answers.push(resolve)),
    });
    await turn('t1');
    await pass(SETTLE_MS);
    await turn('t2', 5, 'failed');
    answers[0]!(true);
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['failed']);
  });

  it('is taken back when the conversation works again, and when it is deleted', async () => {
    await turn('t1');
    await pass(SETTLE_MS);
    tracker.working('a', Date.now(), 't2');
    expect(withdrawn()).toEqual([shown()[0]!.id]);
    tracker.workEnded('a', 'completed', 'typed');
    await pass(SETTLE_MS);
    tracker.deleted('a');
    expect(withdrawn()).toEqual(shown().map(({ id }) => id));
  });

  it('of a conversation that is deleted before it came to rest tells nothing', async () => {
    await turn('t1');
    tracker.deleted('a');
    await pass(60_000);
    expect(events).toEqual([]);
  });

  it('reads the title when it tells, not when the work began', async () => {
    is({ title: '' });
    await turn('t1');
    is({ title: 'A new name', fromPeer: true });
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ title: 'A new name', fromPeer: true }]);
  });
});

describe('work that the agent started by itself', () => {
  it('after a finished command, helper or run tells its end', async () => {
    await wake('finished');
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'done', tookMs: 1_000 }]);
  });

  it('for a monitor event or a live schedule tells nothing, also when it fails', async () => {
    await wake('event');
    await pass(60_000);
    await wake('event', 'failed');
    await pass(60_000);
    expect(events).toEqual([]);
  });

  it('for an event and then for a finished command tells the end', async () => {
    await wake('event');
    await pass(100);
    await wake('finished');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['done']);
  });
});

describe('a goal', () => {
  it('that became complete is `goal`', async () => {
    tracker.working('a', Date.now(), 't1');
    tracker.goalChanged('a', 'active');
    is({ settled: false });
    await pass(5_000);
    tracker.workEnded('a', 'completed', 'typed');
    await pass(5_000);
    expect(events).toEqual([]);
    tracker.working('a', Date.now(), null);
    tracker.goalChanged('a', 'complete');
    is({ settled: true });
    tracker.workEnded('a', 'completed', 'other');
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([
      { kind: 'goal', needsPerson: false, body: 'The goal is complete.', tookMs: 10_000 },
    ]);
  });

  it.each(['back_off_paused', 'no_progress_paused', 'infra_paused', 'blocked', 'budget_limited'])(
    'that paused as %s is `stuck`, with no turn of its own',
    async (status) => {
      tracker.working('a', Date.now(), 't1');
      tracker.goalChanged('a', 'active');
      is({ settled: false });
      tracker.workEnded('a', 'completed', 'typed');
      await pass(5_000);
      is({ settled: true });
      tracker.goalChanged('a', status);
      await pass(SETTLE_MS);
      expect(shown()).toMatchObject([
        { kind: 'stuck', needsPerson: true, body: 'Paused. Only you can go on with it.', tookMs: null },
      ]);
    },
  );

  it('that the person paused or cleared tells nothing', async () => {
    for (const status of ['user_paused', 'cleared']) {
      tracker.working('a', Date.now(), `t-${status}`);
      tracker.goalChanged('a', 'active');
      tracker.goalChanged('a', status);
      tracker.workEnded('a', 'completed', 'typed');
      await pass(60_000);
    }
    expect(events).toEqual([]);
  });

  it('that ended long ago and is named again does not change the end of a later turn', async () => {
    tracker.working('a', Date.now(), 't1');
    tracker.goalChanged('a', 'complete');
    tracker.workEnded('a', 'completed', 'typed');
    await pass(SETTLE_MS);
    tracker.working('a', Date.now(), 't2');
    tracker.goalChanged('a', 'no_progress_paused');
    tracker.workEnded('a', 'completed', 'typed');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['done', 'done']);
  });
});

describe('a workflow run', () => {
  const run = (state: RunFacts['state']): void => tracker.runsChanged('a', [{ id: 'wf', state }]);

  /** The turn that started the run is over and the run goes on. */
  async function running(): Promise<void> {
    tracker.working('a', Date.now(), 't1');
    run('live');
    is({ settled: false });
    tracker.workEnded('a', 'completed', 'typed');
    await pass(5_000);
    is({ settled: true });
  }

  it('that only the person can go on with is `stuck`', async () => {
    await running();
    run('stuck');
    await pass(SETTLE_MS);
    expect(shown()).toMatchObject([{ kind: 'stuck', needsPerson: true, tookMs: null }]);
  });

  it('takes its notice back when the person stops it, and keeps it while its agent is gone', async () => {
    await running();
    run('stuck');
    await pass(SETTLE_MS);
    const [told] = events;
    tracker.runsChanged('a', []);
    expect(events).toEqual([told]);
    run('stopped');
    expect(events).toMatchObject([told, { op: 'withdraw', subject: 'a' }]);
  });

  it('that the person stopped leaves the notice of a request', async () => {
    await running();
    run('stuck');
    await pass(SETTLE_MS);
    tracker.requestOpened('a', 'r1', COMMAND);
    const before = events.length;
    run('stopped');
    expect(events).toHaveLength(before);
  });

  it('that the person stopped tells nothing', async () => {
    await running();
    run('stopped');
    await pass(60_000);
    expect(events).toEqual([]);
  });

  it('that the app stopped for an engine change is `failed`', async () => {
    await running();
    run('broken');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['failed']);
  });

  it('that was paused before this work began does not make its end `stuck`', async () => {
    run('stuck');
    await turn('t1');
    run('stuck');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['done']);
  });

  it('that went on again before the rest is not `stuck`', async () => {
    await running();
    run('stuck');
    run('live');
    run('over');
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['done']);
  });
});

describe('an agent that is gone', () => {
  it('by a crash while work went on is `failed`; by an idle stop the end stays as it was', async () => {
    is({ settled: false });
    await turn('t1');
    await pass(SETTLE_MS);
    is({ settled: true });
    tracker.wentCold(['a'], true);
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['failed']);

    is({ settled: false });
    await turn('t2');
    await pass(SETTLE_MS);
    is({ settled: true });
    tracker.wentCold(['a'], false);
    await pass(SETTLE_MS);
    expect(kinds()).toEqual(['failed', 'done']);
  });

  it('of a conversation that did not work tells nothing', async () => {
    tracker.wentCold(['a'], true);
    await pass(60_000);
    expect(events).toEqual([]);
  });
});

describe('pictures and downloads', () => {
  const line = { saved: 0, failed: 0, startedAt: START - 9_000, fromPeer: false };

  it.each([
    [1, 0, 'Your picture is ready.'],
    [3, 0, 'Your 3 pictures are ready.'],
    [0, 1, 'A picture could not be made.'],
    [0, 2, '2 pictures could not be made.'],
    [2, 1, 'Your 2 pictures are ready. A picture could not be made.'],
  ])('%i saved and %i failed: %s', (saved, failed, body) => {
    tracker.picturesEnded({ ...line, saved, failed });
    expect(shown()).toMatchObject([
      {
        subject: IMAGES_SUBJECT,
        kind: failed > 0 ? 'failed' : 'picture',
        title: 'Images',
        mode: null,
        needsPerson: false,
        body,
        tookMs: 9_000,
      },
    ]);
  });

  it('a new picture run takes the notice back, once', () => {
    tracker.picturesEnded({ ...line, saved: 1, fromPeer: true });
    tracker.picturesBegan();
    tracker.picturesBegan();
    expect(shown()[0]!.fromPeer).toBe(true);
    expect(withdrawn()).toEqual([shown()[0]!.id]);
  });

  it('a download is told by the name of its model, and each job has its own subject', () => {
    const end = { failed: false, startedAt: START - 5_000, fromPeer: false };
    tracker.downloadEnded({ ...end, id: 'j1', models: ['Qwen3.8-27B'] });
    tracker.downloadEnded({ ...end, id: 'j2', models: ['Qwen3.8-27B'], failed: true, fromPeer: true });
    tracker.downloadEnded({ ...end, id: 'j3', models: ['Qwen-Image-2512', 'Qwen-Image-Edit-2511'] });
    expect(shown().map(({ subject, kind, title, body, fromPeer }) => [subject, kind, title, body, fromPeer])).toEqual([
      ['download:j1', 'download', 'Qwen3.8-27B', 'The model is ready to use.', false],
      ['download:j2', 'download', 'Qwen3.8-27B', 'The download stopped because of a problem.', true],
      ['download:j3', 'download', 'Qwen-Image-2512 and Qwen-Image-Edit-2511', 'The models are ready to use.', false],
    ]);
    expect(withdrawn()).toEqual([]);
  });
});

describe('who looks', () => {
  const viewers = (): unknown[] => events.flatMap((event) => (event.op === 'viewers' ? [event.viewers] : []));

  it('tells MAIN each change of a list, and not a second screen on the same subject', () => {
    const first = tracker.watched('a', 'local');
    const second = tracker.watched('a', 'local');
    const peer = tracker.watched('a', 'peer');
    first();
    first();
    second();
    peer();
    expect(viewers()).toEqual([
      { local: ['a'], peer: [] },
      { local: ['a'], peer: ['a'] },
      { local: [], peer: ['a'] },
      { local: [], peer: [] },
    ]);
  });

  it('names the newest subjects when there are too many', () => {
    const leaves = tracker.watched('c0', 'peer');
    for (let i = 1; i <= NOTICE_VIEWERS_MAX; i++) tracker.watched(`c${i}`, 'peer');
    const last = viewers().at(-1) as { peer: string[] };
    expect(last.peer).toHaveLength(NOTICE_VIEWERS_MAX);
    expect(last.peer[0]).toBe('c1');
    expect(last.peer.at(-1)).toBe(`c${NOTICE_VIEWERS_MAX}`);
    // One that is not named leaves: the list is the same.
    const told = viewers().length;
    leaves();
    expect(viewers()).toHaveLength(told);
  });

  it('a paired device that opens the conversation takes an end back; this computer does not', async () => {
    await turn('t1');
    await pass(SETTLE_MS);
    tracker.watched('a', 'local');
    expect(withdrawn()).toEqual([]);
    tracker.watched('a', 'peer');
    expect(withdrawn()).toEqual([shown()[0]!.id]);
  });

  it('a paired device that opens the conversation leaves an open request', () => {
    tracker.requestOpened('a', 'r1', COMMAND);
    tracker.watched('a', 'peer');
    expect(withdrawn()).toEqual([]);
  });
});

describe('the process', () => {
  it('tells nothing after the close, of what ends because of it', async () => {
    await turn('t1');
    tracker.requestOpened('a', 'r1', COMMAND);
    events.length = 0;
    tracker.close();
    tracker.requestClosed('a', 'r1');
    tracker.workEnded('a', 'failed', 'typed');
    tracker.picturesEnded({ saved: 1, failed: 0, startedAt: START, fromPeer: false });
    tracker.watched('a', 'local');
    await pass(60_000);
    expect(events).toEqual([]);
  });

  it('a MAIN that does not take a notice never breaks the work', () => {
    const broken = new NoticeTracker({
      emit: () => {
        throw new Error('port closed');
      },
    });
    broken.follow({ read: (id) => facts.get(id) ?? null, draftWaits: () => Promise.resolve(false) });
    expect(() => broken.requestOpened('a', 'r1', COMMAND)).not.toThrow();
  });
});

describe('the words', () => {
  const asks = (fields: object): Interaction => ({ id: 'i', createdAt: 0, ...fields }) as unknown as Interaction;

  it('of each request', () => {
    const permission = (access: PermissionInteraction['access']) =>
      asks({ kind: 'permission', access, title: 'Execute `rm -rf /secret`', toolName: 'run_terminal_command' });
    const rows: Array<[Interaction, string, string]> = [
      [permission('bash'), 'permission', 'Wants to run a command.'],
      [permission('edit'), 'permission', 'Wants to change a file.'],
      [permission('mcp'), 'permission', 'Wants to use a tool.'],
      [permission('other'), 'permission', 'Wants to use a tool.'],
      [asks({ kind: 'question' }), 'question', 'Has a question for you.'],
      [asks({ kind: 'plan' }), 'plan', 'The plan is ready for your review.'],
      [asks({ kind: 'mcp-input', server: 'Linear' }), 'form', 'Linear asks you for some details.'],
      [asks({ kind: 'mcp-input', server: '‮\n' }), 'form', 'A tool asks you for some details.'],
      [asks({ kind: 'web', tool: 'search', host: null }), 'web', 'Wants to search the web.'],
      [asks({ kind: 'web', tool: 'fetch', host: 'github.com' }), 'web', 'Wants to open github.com.'],
      [asks({ kind: 'web', tool: 'fetch', host: null }), 'web', 'Wants to open a web page.'],
      [asks({ kind: 'browser', origin: 'https://github.com' }), 'browser', 'Wants to use github.com.'],
      [asks({ kind: 'browser', origin: 'nothing' }), 'browser', 'Wants to use a web page.'],
      [asks({ kind: 'login', site: 'github.com' }), 'login', 'Wants to sign in to github.com.'],
    ];
    for (const [asked, kind, body] of rows) expect(requestWords(asked)).toEqual({ kind, body });
  });

  it('cut a long name and drop hidden characters, so a body always fits', () => {
    const { body } = requestWords(asks({ kind: 'mcp-input', server: `​Lin\u0007ear ${'x'.repeat(500)}` }));
    expect(body.startsWith('Linear xxx')).toBe(true);
    expect(body.endsWith('x… asks you for some details.')).toBe(true);
    expect(body.length).toBeLessThanOrEqual(NOTICE_BODY_MAX);
    expect(body.indexOf('…')).toBe(59);
  });

  it('give a title for a conversation with none, and cut a long one between characters', () => {
    expect(conversationTitle('', 'chat')).toBe('New chat');
    expect(conversationTitle(' ​ ', 'work')).toBe('New work');
    const long = conversationTitle('🦊'.repeat(200), 'chat');
    expect(long.length).toBeLessThanOrEqual(NOTICE_TITLE_MAX);
    expect(long).toBe(`${'🦊'.repeat(59)}…`);
  });
});
