/**
 * The UI pass on the real engine against a fake loopback engine that streams server-sent events: the text feeds the
 * fence while it streams, a block with errors gets one repair round, a new turn closes the pass and it runs again
 * after, and a busy engine is asked again 2 s later. Every wait is a fake timer; only the loopback socket is real.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import type { TranscriptOp } from '../src/chat/types.js';
import { ConversationUiFeed, type UiFenceRef } from '../src/chat/ui/feed.js';
import { PASS_BUSY_RETRY_MS, PASS_FEED_MS, UiPassRunner, type PassHold } from '../src/chat/ui/pass.js';
import { UI_CATALOG, UI_CHAT_PROMPT, UI_PASS_PROMPT } from '../src/chat/ui/prompt.js';
import { noUiRecords } from '../src/chat/ui/store.js';
import type { GenuiModule, UiOp, UiPassAsk, UiStoredPass } from '../src/chat/ui/types.js';

const genui = (await import('@mlx-node/genui')) as GenuiModule;

const TOKEN = 'tok-pass-0001';
const ID = 'c-pass';
const MARKER =
  'I can compare the hotels.\n\n```ui-request\n' +
  '{intent: "compare the hotels by price", data: {hotels: [{name: "Sora", price: 120}, {name: "Mori", price: 95}]}}\n```\n';
const GOOD = ['```ui\n<Card title="Hotels">\n', '  <Stat label="Sora" value={120}/>\n', '</Card>\n```\n'];
const BROKEN = ['```ui\n<Card title="Hotels"\n', '  <Stat label="Sora" value={120}/>\n', '</Card>\n```\n'];

interface Reply {
  status?: number;
  parts?: string[];
  /** The stream waits here after its first part. */
  hold?: Promise<void>;
  /** The stream ends with no `message_stop`. */
  cut?: boolean;
}

type Body = {
  model: string;
  max_tokens: number;
  stream: boolean;
  thinking: unknown;
  system: string;
  messages: Array<{ role: string; content: string }>;
};

function sse(type: string, data: object): string {
  return `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
}

const delta = (text: string) => sse('content_block_delta', { index: 0, delta: { type: 'text_delta', text } });

let server: Server;
let url: string;
let replies: Reply[];
let bodies: Body[];
let keys: Array<string | undefined>;
let closed: number;

async function answer(req: IncomingMessage, res: ServerResponse): Promise<void> {
  let raw = '';
  for await (const part of req) raw += String(part);
  bodies.push(JSON.parse(raw) as Body);
  keys.push(req.headers['x-api-key'] as string | undefined);
  const reply = replies.shift() ?? { status: 500 };
  if (reply.status !== undefined && reply.status !== 200) {
    res.writeHead(reply.status, { 'content-type': 'application/json' });
    res.end('{"type":"error"}');
    return;
  }
  res.on('close', () => {
    if (!res.writableFinished) closed += 1;
  });
  res.writeHead(200, { 'content-type': 'text/event-stream' });
  res.write(sse('message_start', { message: { id: 'm1' } }));
  const [first, ...rest] = reply.parts ?? [];
  if (first !== undefined) res.write(delta(first));
  if (reply.hold !== undefined) await reply.hold;
  if (res.destroyed) return;
  for (const part of rest) res.write(delta(part));
  if (reply.cut === true) res.end();
  else res.end(sse('message_stop', {}));
}

/** Turns of the real event loop (loopback I/O) until `done` holds; the fake clock does not move. */
async function io(done: () => boolean): Promise<void> {
  for (let i = 0; i < 2_000 && !done(); i++) await new Promise((resolve) => setImmediate(resolve));
  expect(done()).toBe(true);
}

beforeEach(async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
  replies = [];
  bodies = [];
  keys = [];
  closed = 0;
  server = createServer((req, res) => void answer(req, res));
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterEach(async () => {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
  vi.useRealTimers();
});

interface Rig {
  feed: ConversationUiFeed;
  runner: UiPassRunner;
  ref: UiFenceRef;
  published: UiOp[];
  stored: UiStoredPass[];
  releases: () => number;
  busy: { now: boolean };
  /** `workingOn` at each `onWork`. */
  works: Array<string | null>;
}

async function rig(): Promise<Rig> {
  const view: TranscriptEntry[] = [
    { kind: 'user', ts: 1, text: 'hotels', promptIndex: 0 },
    { kind: 'assistant', ts: 2, text: MARKER },
  ];
  const asks: UiPassAsk[] = [];
  const feed = new ConversationUiFeed({
    docs: new genui.UiDocs(null),
    view: () => view,
    records: noUiRecords(),
    writable: false,
    save: async () => {},
    onAsks: (more) => asks.push(...more),
  });
  const ops: TranscriptOp[] = view.map((entry) => ({ op: 'push', entry }));
  feed.changes(ops, new Set<number>());
  await Promise.resolve();
  expect(asks).toHaveLength(1);
  const ask = asks[0]!;
  const published: UiOp[] = [];
  const stored: UiStoredPass[] = [];
  let released = 0;
  const busy = { now: false };
  const works: Array<string | null> = [];
  const held = {
    ask: (ref: UiFenceRef) => feed.ask(ref),
    pass: (ref: UiFenceRef, text: string, done: boolean, last?: boolean) => feed.pass(ref, text, done, last),
    passFailed: (ref: UiFenceRef, reason: string) => feed.passFailed(ref, reason),
    meta: (ref: UiFenceRef) => feed.meta(ref),
    storePass: (key: string, pass: UiStoredPass) => {
      stored.push(pass);
      feed.storePass(key, pass);
    },
  };
  const runner: UiPassRunner = new UiPassRunner({
    hold: async (): Promise<PassHold> => ({
      feed: held,
      publish: (more) => published.push(...more),
      release: () => {
        released += 1;
      },
    }),
    target: async () => ({ url, token: TOKEN }),
    model: () => 'qwen3.5-4b',
    busy: () => busy.now,
    needles: () => [TOKEN],
    onWork: () => works.push(runner.workingOn),
  });
  return {
    feed,
    runner,
    ref: { entry: ask.entry, ordinal: ask.ordinal, key: ask.key },
    published,
    stored,
    releases: () => released,
    busy,
    works,
  };
}

function passStatus(feed: ConversationUiFeed, ref: UiFenceRef): string | undefined {
  return feed.meta(ref)?.status;
}

describe('the UI pass', () => {
  // Mutation: publish only at the end, not on the 33 ms tick → no streaming ops (red).
  it('streams into the fence every 33 ms, then settles and stores the result', async () => {
    const { feed, runner, ref, published, stored, releases } = await rig();
    let open!: () => void;
    replies.push({ parts: GOOD, hold: new Promise<void>((resolve) => (open = resolve)) });
    runner.enqueue(ID, ref);
    await io(() => bodies.length === 1);
    const body = bodies[0]!;
    expect(keys[0]).toBe(TOKEN);
    expect(body).toMatchObject({ model: 'qwen3.5-4b', max_tokens: 4096, stream: true, thinking: { type: 'disabled' } });
    expect(body.system).toBe(UI_PASS_PROMPT);
    expect(body.messages).toHaveLength(1);
    expect(body.messages[0]!.content).toContain('Request: {"intent":"compare the hotels by price"');
    expect(body.messages[0]!.content).toContain('The end of the answer:');

    await io(() => runner.isRunning(ID, ref.key));
    await new Promise((resolve) => setImmediate(resolve));
    await vi.advanceTimersByTimeAsync(PASS_FEED_MS);
    expect(published.length).toBeGreaterThan(0);
    expect(passStatus(feed, ref)).toBe('streaming');

    open();
    await io(() => releases() === 1);
    expect(passStatus(feed, ref)).toBe('settled');
    expect(stored).toEqual([
      { text: GOOD.join(''), status: 'settled', rounds: 1, model: 'qwen3.5-4b', at: expect.any(Number) },
    ]);
    expect(runner.isRunning(ID, ref.key)).toBe(false);
  });

  // Mutation: no repair round → the broken block is stored as failed (red).
  it('a block with errors gets a repair round with its error lines', async () => {
    const { feed, runner, ref, stored, releases } = await rig();
    replies.push({ parts: BROKEN }, { parts: GOOD });
    runner.enqueue(ID, ref);
    await io(() => releases() === 1);
    expect(bodies).toHaveLength(2);
    const repair = bodies[1]!.messages;
    expect(repair.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
    expect(repair[1]!.content).toBe(BROKEN.join(''));
    expect(repair[2]!.content.startsWith('Your ui block had these errors:\n- ')).toBe(true);
    expect(repair[2]!.content.endsWith('\nWrite the whole block again, fixed. Only the fence.')).toBe(true);
    expect(passStatus(feed, ref)).toBe('settled');
    expect(stored.map((s) => [s.status, s.rounds])).toEqual([['settled', 2]]);
  });

  // Mutation: the last round is not marked as last → a view with one broken part is thrown away (red).
  it('after the last repair round the parts that draw are kept', async () => {
    const { feed, runner, ref, stored, releases } = await rig();
    replies.push({ parts: BROKEN }, { parts: BROKEN }, { parts: BROKEN });
    runner.enqueue(ID, ref);
    await io(() => releases() === 1);
    expect(passStatus(feed, ref)).toBe('settled');
    expect(stored.map((s) => [s.status, s.rounds])).toEqual([['settled', 3]]);
  });

  it('after the last repair round a view that draws nothing fails and is stored as failed', async () => {
    const { feed, runner, ref, stored, releases } = await rig();
    const nothing = { parts: ['```ui\n<Table/>\n```\n'] };
    replies.push(nothing, nothing, nothing);
    runner.enqueue(ID, ref);
    await io(() => releases() === 1);
    expect(bodies).toHaveLength(3);
    expect(passStatus(feed, ref)).toBe('failed');
    expect(stored.map((s) => [s.status, s.rounds])).toEqual([['failed', 3]]);
  });

  // Mutation: the failure only marks the run → the engine keeps the last 33 ms tick and the live view differs from
  // the stored text a reload draws (red).
  it('a stream cut before the next tick fails with the view of the stored text', async () => {
    const { feed, runner, ref, published, stored, releases } = await rig();
    replies.push({ parts: GOOD, cut: true });
    runner.enqueue(ID, ref);
    await io(() => releases() === 1);
    expect(passStatus(feed, ref)).toBe('failed');
    expect(stored.map((s) => [s.status, s.text])).toEqual([['failed', GOOD.join('')]]);
    expect(published.some((op) => op.op === 'node' && op.node.tag === 'Stat')).toBe(true);
  });

  // Mutation: the pass text goes to the engine and the store as the model wrote it → the key shows (red).
  it('a key the pass writes is redacted in every tick, the view and the stored result', async () => {
    const { feed, runner, ref, published, stored, releases } = await rig();
    let open!: () => void;
    const parts = ['```ui\n<Card title="Key">\n  <Badge>tok-pa', 'ss-0001 ok</Badge>\n', '</Card>\n```\n'];
    replies.push({ parts, hold: new Promise<void>((resolve) => (open = resolve)) });
    runner.enqueue(ID, ref);
    await io(() => bodies.length === 1 && runner.isRunning(ID, ref.key));
    await new Promise((resolve) => setImmediate(resolve));
    await vi.advanceTimersByTimeAsync(PASS_FEED_MS);
    expect(published.length).toBeGreaterThan(0);
    open();
    await io(() => releases() === 1);
    expect(JSON.stringify(published)).not.toContain('tok-pa');
    expect(JSON.stringify(feed.snapshot())).not.toContain('tok-pa');
    expect(stored.map((s) => s.status)).toEqual(['settled']);
    expect(stored[0]!.text).toContain('<Badge>[redacted] ok</Badge>');
  });

  // Mutation: a new turn leaves the pass streaming → the engine serves both at once (red).
  it('a new turn closes the pass; it runs again once the conversation is free', async () => {
    const { feed, runner, ref, stored, releases, busy } = await rig();
    replies.push({ parts: GOOD, hold: new Promise<void>(() => {}) }, { parts: GOOD });
    runner.enqueue(ID, ref);
    await io(() => bodies.length === 1 && runner.isRunning(ID, ref.key));
    busy.now = true;
    runner.turnStarted(ID);
    await io(() => releases() === 1 && closed === 1);
    expect(runner.isRunning(ID, ref.key)).toBe(false);
    expect(runner.isQueued(ID, ref.key)).toBe(true);
    expect(stored).toEqual([]);

    busy.now = false;
    runner.kick();
    await io(() => releases() === 2);
    expect(bodies).toHaveLength(2);
    expect(passStatus(feed, ref)).toBe('settled');
    expect(stored.map((s) => s.status)).toEqual(['settled']);
  });

  // Mutation: `onWork` before the next pass is taken from the queue → a run of Personal starts between two passes (red).
  it('says when it begins and when it is done, and nothing between two passes that follow each other', async () => {
    const { runner, ref, releases, works } = await rig();
    replies.push({ parts: GOOD }, { parts: GOOD });
    expect(runner.workingOn).toBeNull();
    runner.enqueue(ID, ref);
    runner.enqueue('other', ref);
    expect(runner.workingOn).toBe(ID);
    await io(() => releases() === 2 && runner.workingOn === null);
    await new Promise((resolve) => setImmediate(resolve));
    expect(works).toEqual([ID, 'other', null]);
  });

  // Mutation: a repeated enqueue of a queued marker returns before the kick → Try again does nothing (red).
  it('Try again on a marker that waits for its busy conversation starts it once the conversation is free', async () => {
    const { feed, runner, ref, releases, busy } = await rig();
    replies.push({ parts: GOOD });
    busy.now = true;
    runner.enqueue(ID, ref);
    for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
    expect([bodies.length, runner.isQueued(ID, ref.key)]).toEqual([0, true]);
    busy.now = false;
    runner.enqueue(ID, ref);
    await io(() => releases() === 1);
    expect(bodies).toHaveLength(1);
    expect(passStatus(feed, ref)).toBe('settled');
  });

  // Mutation: no wait before the next try → the second call goes at once (red).
  it('a busy engine is asked again 2 s later', async () => {
    const { feed, runner, ref, releases } = await rig();
    replies.push({ status: 503 }, { parts: GOOD });
    runner.enqueue(ID, ref);
    await io(() => bodies.length === 1);
    for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
    await vi.advanceTimersByTimeAsync(PASS_BUSY_RETRY_MS - 1);
    expect(bodies).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    await io(() => releases() === 1);
    expect(bodies).toHaveLength(2);
    expect(passStatus(feed, ref)).toBe('settled');
  });

  // Mutation: drop the same-fence check before the failure's store → the cut fence's result is stored (red).
  it('a rewind while the pass streams: its later failure stores nothing for the cut fence', async () => {
    const { feed, runner, ref, stored, releases } = await rig();
    let open!: () => void;
    replies.push({ parts: GOOD, hold: new Promise<void>((resolve) => (open = resolve)), cut: true });
    runner.enqueue(ID, ref);
    await io(() => bodies.length === 1 && runner.isRunning(ID, ref.key));
    feed.cut(ref.entry);
    open();
    await io(() => releases() === 1);
    expect(stored).toEqual([]);
    expect(feed.storedPass(ref.key)).toBeNull();
  });

  it('a stored result draws again with no call when the marker is read again', async () => {
    const { feed, runner, ref, releases } = await rig();
    replies.push({ parts: GOOD });
    runner.enqueue(ID, ref);
    await io(() => releases() === 1);
    const pass = feed.storedPass(ref.key);
    expect(pass?.status).toBe('settled');

    const docs = new genui.UiDocs(null);
    const view: TranscriptEntry[] = [
      { kind: 'user', ts: 1, text: 'hotels', promptIndex: 0 },
      { kind: 'assistant', ts: 2, text: MARKER },
    ];
    const again = new ConversationUiFeed({
      docs,
      view: () => view,
      records: noUiRecords(),
      writable: false,
      save: async () => {},
    });
    again.changes(
      view.map((entry) => ({ op: 'push', entry })),
      new Set<number>(),
    );
    again.pass(ref, pass!.text, true);
    expect(passStatus(again, ref)).toBe('settled');
    expect(bodies).toHaveLength(1);
  });
});

/** The tag lines of the catalog, each with the lines that continue it. */
function catalogTags(): string[] {
  const items: string[] = [];
  let open = false;
  for (const line of UI_CATALOG.slice(UI_CATALOG.indexOf('## Tags')).split('\n')) {
    if (line.startsWith('- ')) {
      open = line.startsWith('- <');
      if (open) items.push(line.slice(2));
    } else if (line.startsWith('  ') && open) {
      items[items.length - 1] += `\n${line}`;
    } else {
      open = false;
    }
  }
  return items;
}

function inlineFences(text: string) {
  const docs = new genui.UiDocs(null);
  docs.update([{ entry: 0, text, done: true }]);
  return (docs.snapshot()[0]?.fences ?? []).filter((fence) => fence.meta.kind === 'inline');
}

describe('the view prompts on the engine', () => {
  // Mutation: teach a tag, a prop or a kind that the engine does not have → red.
  it('every tag line of the catalog draws its tag with no error', () => {
    const items = catalogTags();
    expect(items.length).toBeGreaterThan(30);
    for (const item of items) {
      const tag = item.slice(1).split('>')[0]!.split(' ')[0]!;
      const [fence] = inlineFences(`\`\`\`ui\n${item.replace('tone="…"', 'tone="info"')}\n\`\`\`\n`);
      expect({ item, errors: fence?.meta.errors }).toEqual({ item, errors: [] });
      const drawn = fence!.nodes.map((node) => node.tag);
      expect(drawn).not.toContain('Broken');
      if (tag !== 'State') expect(drawn[0]).toBe(tag);
    }
  });

  it('every example draws with no error', () => {
    for (const [prompt, count] of [
      [UI_CHAT_PROMPT, 4],
      [UI_PASS_PROMPT, 4],
    ] as const) {
      const fences = inlineFences(prompt);
      expect(fences.map((fence) => [fence.meta.status, fence.meta.errors])).toEqual(
        Array.from({ length: count }, () => ['settled', []]),
      );
    }
  });
});
