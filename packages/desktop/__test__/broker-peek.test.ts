/**
 * Peek sign-in in MAIN's Control Panel broker (`src/main/broker.ts`) and its parent-port messages
 * (`src/control-panel/liveness.ts`): a valid `mlx-peek` call goes to the coordinator and its reply back to the same
 * live child; a bad one is reported and dropped; a missing or failing coordinator answers `failed` with no error text;
 * no reply reaches a child that is gone or was replaced. The dashboard's copy of the wire is pinned to MAIN's. Fake
 * children; the broker's timers run by hand.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import type * as Dash from '@mlx-node/dashboard';
import {
  PEEK_APPROVAL_MS,
  PEEK_NEVER_SAVE_MAX as DASH_NEVER_SAVE_MAX,
  PEEK_PASSWORD_UPDATE_ENABLED,
} from '@mlx-node/dashboard';
import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import {
  PEEK_CALL_MESSAGE,
  PEEK_KEPT_MESSAGE,
  PEEK_REPLY_MESSAGE,
  PEEK_SAVES_MAX,
  PEEK_SAVES_MESSAGE,
  readPeekCallMessage,
  readPeekKeptMessage,
  readPeekReplyPost,
  readPeekSavesPost,
  type PeekKeptMessage,
} from '../src/control-panel/liveness.js';
import {
  createControlPanelBroker,
  type BrokerDeps,
  type BrokerEvent,
  type BrokerPort,
  type ControlPanelChild,
} from '../src/main/broker.js';
import { createPeekSignin, type FrameHandle, type GuestHandle } from '../src/main/peek-signin.js';
import type * as Main from '../src/onepassword/peek-protocol.js';
import {
  CODE_GRANT_MS,
  FRAME_ASK_USERNAME_CHANNEL,
  FRAME_CLEAR_CHANNEL,
  FRAME_FILL_CHANNEL,
  type FrameFill,
  PEEK_NEVER_SAVE_MAX,
  readPeekRequest,
} from '../src/onepassword/peek-protocol.js';
import { type HelperRequest, PASSWORD_UPDATE_ENABLED } from '../src/onepassword/protocol.js';

interface Spawn {
  replies: Array<{ id: string; reply: unknown }>;
  saves: unknown[][];
  /** The next posts throw, as when the channel is gone. */
  closed: boolean;
  exit(code: number | null): void;
  say(message: unknown): void;
}

function harness(peek?: (request: Main.PeekRequest) => Promise<unknown>) {
  const spawns: Spawn[] = [];
  const events: BrokerEvent[] = [];
  const timers: Array<{ fn: () => void; cancelled: boolean }> = [];
  const port = (): BrokerPort => ({ close(): void {} });
  const deps: BrokerDeps<object> = {
    spawn(handlers): ControlPanelChild {
      const record: Spawn = {
        replies: [],
        saves: [],
        closed: false,
        exit: (code) => handlers.onExit(code),
        say: (message) => handlers.onMessage(message),
      };
      spawns.push(record);
      return {
        sendPort(): void {},
        kill(): void {},
        forceKill(): void {},
        ping(): void {},
        sendAppUpdate(): void {},
        sendPeekReply(id: string, reply: unknown): void {
          if (record.closed) throw new Error('channel closed');
          record.replies.push({ id, reply: structuredClone(reply) });
        },
        sendPeekSaves(saves: unknown[]): void {
          if (record.closed) throw new Error('channel closed');
          record.saves.push(structuredClone(saves));
        },
        pid: () => 1,
      };
    },
    createChannel: () => ({ port1: port(), port2: port() }),
    sendToRenderer(): void {},
    isRendererAlive: () => true,
    report: (event) => events.push(event),
    engine(): void {},
    appUpdate(): void {},
    ...(peek === undefined ? {} : { peek }),
    record: () => null,
    now: () => 1_000,
    delay(fn): () => void {
      const timer = { fn, cancelled: false };
      timers.push(timer);
      return () => {
        timer.cancelled = true;
      };
    },
  };
  const broker = createControlPanelBroker(deps, { restart: { backoffBaseMs: 10 } });
  broker.attach({});
  return {
    broker,
    spawns,
    events,
    /** Runs every timer set so far: the ping, and the restart after an exit. */
    fire(): void {
      for (const timer of timers.splice(0)) if (!timer.cancelled) timer.fn();
    },
  };
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 10; i += 1) await Promise.resolve();
};

const FILL: Main.PeekRequest = {
  op: 'fill',
  guest: 7,
  frame: 'f1',
  origin: 'https://github.com',
  account: 'Personal',
  vaultId: 'v1',
  itemId: 'github',
  title: 'GitHub',
  step: 'login',
  owner: 'person',
  // The approval's 2 minutes, from MAIN's clock here (1 000).
  until: 121_000,
};

const call = (id: string, request: unknown) => ({ type: PEEK_CALL_MESSAGE, id, request });
const kept = (place: { account: string; vaultId: string; itemId: string }) => ({ type: PEEK_KEPT_MESSAGE, ...place });

const SAVED: Main.PeekSaved = {
  vaultId: 'v1',
  itemId: 'new1',
  vault: 'Personal',
  title: 'github.com',
  username: 'octo',
  url: 'https://github.com',
};
const SAVE: Main.PeekRequest = { op: 'save', guest: 7, account: 'Personal', vaultId: null, until: 1 };
const MAKE: Main.PeekRequest = {
  op: 'make',
  guest: 7,
  frame: 'f1',
  origin: 'https://github.com',
  account: 'Work',
  vaultId: null,
};

describe('the parent-port messages', () => {
  it('reads a call with a request MAIN takes, and a reply with an id', () => {
    for (const request of [FILL, { op: 'targets' }, { op: 'cancel', guest: 7 }, { op: 'clear', guest: 1 }]) {
      expect(readPeekCallMessage(call('1', request))).toEqual({ type: PEEK_CALL_MESSAGE, id: '1', request });
    }
    expect(readPeekCallMessage(call('x'.repeat(128), { op: 'targets' }))).not.toBe('invalid');
    expect(readPeekCallMessage({ type: 'mlx-onepassword', id: '1', request: { op: 'targets' } })).toBeNull();
    expect(readPeekCallMessage(null)).toBeNull();
    expect(readPeekCallMessage([PEEK_CALL_MESSAGE])).toBeNull();
    for (const bad of [
      { type: PEEK_CALL_MESSAGE, id: '1' },
      call('', { op: 'targets' }),
      call('x'.repeat(129), { op: 'targets' }),
      call(1 as unknown as string, { op: 'targets' }),
      { ...call('1', { op: 'targets' }), extra: 1 },
      call('1', { op: 'reveal-login', account: 'a', vaultId: 'v', itemId: 'i', origin: 'https://x.test' }),
      call('1', { ...FILL, password: 'S3CRET' }),
      call('1', { ...FILL, owner: 'agent:' }),
      call('1', { op: 'cancel', guest: 0 }),
    ]) {
      expect(readPeekCallMessage(bad), JSON.stringify(bad)).toBe('invalid');
    }
    expect(readPeekReplyPost({ type: PEEK_REPLY_MESSAGE, id: '1', reply: { kind: 'ok' } })).toEqual({
      id: '1',
      reply: { kind: 'ok' },
    });
    for (const bad of [
      { type: PEEK_REPLY_MESSAGE, id: '1' },
      { type: PEEK_REPLY_MESSAGE, id: '', reply: null },
      { type: PEEK_REPLY_MESSAGE, id: 'x'.repeat(129), reply: null },
      { type: PEEK_REPLY_MESSAGE, id: '1', reply: null, extra: 1 },
    ]) {
      expect(readPeekReplyPost(bad)).toBe('invalid');
    }
    expect(readPeekReplyPost({ type: 'mlx-onepassword-reply', id: '1', reply: null })).toBeUndefined();
    expect(readPeekReplyPost('mlx-peek-reply')).toBeUndefined();

    const one = { account: 'Personal', saved: SAVED };
    expect(readPeekSavesPost({ type: PEEK_SAVES_MESSAGE, saves: [one] })).toEqual({ saves: [one] });
    const full = Array.from({ length: PEEK_SAVES_MAX }, () => one);
    expect(readPeekSavesPost({ type: PEEK_SAVES_MESSAGE, saves: full })).toEqual({ saves: full });
    for (const bad of [
      { type: PEEK_SAVES_MESSAGE },
      { type: PEEK_SAVES_MESSAGE, saves: [] },
      { type: PEEK_SAVES_MESSAGE, saves: [...full, one] },
      { type: PEEK_SAVES_MESSAGE, saves: one },
      { type: PEEK_SAVES_MESSAGE, saves: [one], extra: 1 },
    ]) {
      expect(readPeekSavesPost(bad)).toBe('invalid');
    }
    expect(readPeekSavesPost({ type: PEEK_REPLY_MESSAGE, id: '1', reply: null })).toBeUndefined();
    expect(readPeekSavesPost(null)).toBeUndefined();

    const place = { account: 'Personal', vaultId: 'v1', itemId: 'new1' };
    expect(readPeekKeptMessage(kept(place))).toEqual(place);
    expect(readPeekKeptMessage({ type: PEEK_SAVES_MESSAGE, saves: [one] })).toBeNull();
    expect(readPeekKeptMessage(null)).toBeNull();
  });

  it('are the shapes the panel and MAIN post', () => {
    const read = (relative: string): string => readFileSync(fileURLToPath(new URL(relative, import.meta.url)), 'utf8');
    expect(read('../src/control-panel/index.ts')).toContain(
      'toMain.postMessage({ type: PEEK_CALL_MESSAGE, id, request });',
    );
    expect(read('../src/main/control-panel-child.ts')).toContain(
      'child.postMessage({ type: PEEK_REPLY_MESSAGE, id, reply });',
    );
    expect(read('../src/main/control-panel-child.ts')).toContain(
      'child.postMessage({ type: PEEK_SAVES_MESSAGE, saves });',
    );
    expect(read('../src/control-panel/index.ts')).toContain('void runtime.addPeekSaves(saves);');
    expect(read('../src/control-panel/index.ts')).toContain(
      'peekKept: (place) => post({ type: PEEK_KEPT_MESSAGE, ...place }),',
    );
    expect(read('../src/main/index.ts')).toContain('peek: (request) => peekSignin.call(request),');
  });

  it('a closing panel answers the calls MAIN still runs with no reply, so a save is lost, not refused', () => {
    const panel = readFileSync(fileURLToPath(new URL('../src/control-panel/index.ts', import.meta.url)), 'utf8');
    const start = panel.indexOf('function failAllPendingPeekCalls(');
    const body = panel.slice(start, panel.indexOf('\n}\n', start));
    expect(start).toBeGreaterThan(-1);
    expect(body).toContain('entry.resolve(null);');
    expect(body).not.toContain('refused');
  });
});

describe('broker Peek sign-in', () => {
  it('hands a valid call to the coordinator and its reply to the live child', async () => {
    const asked: unknown[] = [];
    const h = harness((request) => {
      asked.push(request);
      return Promise.resolve({ kind: 'filled', filled: ['username', 'password'] });
    });
    h.spawns[0]?.say(call('c1', FILL));
    await flush();
    expect(asked).toEqual([FILL]);
    expect(h.spawns[0]?.replies).toEqual([{ id: 'c1', reply: { kind: 'filled', filled: ['username', 'password'] } }]);
    expect(h.events.filter((event) => event.type !== 'brokered')).toEqual([]);
  });

  it('reports a bad call and asks the coordinator nothing', async () => {
    const asked: unknown[] = [];
    const h = harness((request) => {
      asked.push(request);
      return Promise.resolve({ kind: 'ok' });
    });
    h.spawns[0]?.say(call('c1', { op: 'fill', guest: 7 }));
    h.spawns[0]?.say({ ...call('c2', { op: 'targets' }), extra: true });
    await flush();
    expect(asked).toEqual([]);
    expect(h.events.filter((event) => event.type !== 'brokered')).toEqual([
      { type: 'peek-message-ignored' },
      { type: 'peek-message-ignored' },
    ]);
    expect(h.spawns[0]?.replies).toEqual([]);
  });

  it('answers failed with no coordinator, and never sends a thrown error to the panel', async () => {
    const none = harness();
    none.spawns[0]?.say(call('c1', { op: 'targets' }));
    await flush();
    expect(none.spawns[0]?.replies).toEqual([{ id: 'c1', reply: { kind: 'refused', code: 'failed' } }]);

    const rejected = harness(() => Promise.reject(new Error('secret-ish')));
    rejected.spawns[0]?.say(call('c2', FILL));
    await flush();
    expect(rejected.spawns[0]?.replies).toEqual([{ id: 'c2', reply: { kind: 'refused', code: 'failed' } }]);
    expect(JSON.stringify(rejected.spawns[0]?.replies)).not.toContain('secret-ish');

    const thrown = harness(() => {
      throw new Error('secret-ish');
    });
    thrown.spawns[0]?.say(call('c3', FILL));
    await flush();
    expect(thrown.spawns[0]?.replies).toEqual([{ id: 'c3', reply: { kind: 'refused', code: 'failed' } }]);
    expect(JSON.stringify(thrown.spawns[0]?.replies)).not.toContain('secret-ish');
  });

  it('sends no late reply to a child that exited, nor to the one that replaced it', async () => {
    let answer: (reply: unknown) => void = () => {};
    const asked: Main.PeekRequest[] = [];
    const h = harness((request) => {
      asked.push(request);
      if (request.op !== 'fill') return Promise.resolve({ kind: 'ok' });
      return new Promise((resolve) => (answer = resolve));
    });
    h.spawns[0]?.say(call('c1', FILL));
    await flush();
    h.spawns[0]?.exit(1);
    h.fire();
    expect(h.spawns).toHaveLength(2);
    // No one is left to cancel the fill, so MAIN's broker does.
    expect(asked).toEqual([FILL, { op: 'cancel', guest: 7 }]);
    answer({ kind: 'filled', filled: ['password'] });
    await flush();
    expect(h.spawns[0]?.replies).toEqual([]);
    expect(h.spawns[1]?.replies).toEqual([]);
  });

  it('hands a save or make 1Password finished after its child was gone to the next child, and only those', async () => {
    const answers = new Map<string, (reply: unknown) => void>();
    const h = harness(
      (request) => new Promise((resolve) => answers.set(request.op === 'fill' ? 'fill' : request.op, resolve)),
    );
    h.spawns[0]?.say(call('s', SAVE));
    h.spawns[0]?.say(call('f', FILL));
    await flush();
    h.spawns[0]?.exit(1);
    // Answered with no child at all: kept until the next one forks.
    answers.get('save')?.({ kind: 'saved', saved: SAVED });
    answers.get('fill')?.({ kind: 'filled', filled: ['password'] });
    await flush();
    h.fire();
    expect(h.spawns).toHaveLength(2);
    expect(h.spawns[0]?.replies).toEqual([]);
    expect(h.spawns[1]?.replies).toEqual([]);
    expect(h.spawns[1]?.saves).toEqual([[{ account: 'Personal', saved: SAVED }]]);
    h.spawns[1]?.say(kept({ account: 'Personal', vaultId: 'v1', itemId: 'new1' }));

    // Answered once the next child is live: it gets it at once, and a refusal is nothing to keep.
    h.spawns[1]?.say(call('m', MAKE));
    h.spawns[1]?.say(call('s2', SAVE));
    await flush();
    h.spawns[1]?.exit(1);
    h.fire();
    answers.get('make')?.({ kind: 'made', saved: SAVED, code: 'no-form' });
    answers.get('save')?.({ kind: 'refused', code: 'timed-out' });
    await flush();
    expect(h.spawns[2]?.saves).toEqual([[{ account: 'Work', saved: SAVED }]]);
    expect(h.spawns[2]?.replies).toEqual([]);
  });

  it('keeps a save whose reply could not be posted, for the next child', async () => {
    let answer: (reply: unknown) => void = () => {};
    const h = harness(() => new Promise((resolve) => (answer = resolve)));
    h.spawns[0]?.say(call('s', SAVE));
    await flush();
    if (h.spawns[0] !== undefined) h.spawns[0].closed = true;
    answer({ kind: 'saved', saved: SAVED });
    await flush();
    h.spawns[0]?.exit(1);
    h.fire();
    expect(h.spawns[1]?.saves).toEqual([[{ account: 'Personal', saved: SAVED }]]);
  });

  it('keeps a save or make posted to a child until its book took it, and gives the next child the ones it did not', async () => {
    const answers = new Map<string, (reply: unknown) => void>();
    const h = harness((request) => new Promise((resolve) => answers.set(request.op, resolve)));
    h.spawns[0]?.say(call('s', SAVE));
    h.spawns[0]?.say(call('m', MAKE));
    await flush();
    answers.get('save')?.({ kind: 'saved', saved: SAVED });
    answers.get('make')?.({ kind: 'made', saved: { ...SAVED, itemId: 'new2' }, code: null });
    await flush();
    expect(h.spawns[0]?.replies.map((one) => one.id)).toEqual(['s', 'm']);
    // The book took the save; the child went before it wrote the make.
    h.spawns[0]?.say(kept({ account: 'Personal', vaultId: 'v1', itemId: 'new1' }));
    h.spawns[0]?.exit(1);
    h.fire();
    expect(h.spawns[1]?.saves).toEqual([[{ account: 'Work', saved: { ...SAVED, itemId: 'new2' } }]]);

    // That child went before its book took it too: the next one gets it again, and nothing once its book took it.
    h.spawns[1]?.exit(1);
    h.fire();
    expect(h.spawns[2]?.saves).toEqual([[{ account: 'Work', saved: { ...SAVED, itemId: 'new2' } }]]);
    h.spawns[2]?.say(kept({ account: 'Work', vaultId: 'v1', itemId: 'new2' }));
    h.spawns[2]?.exit(1);
    h.fire();
    expect(h.spawns[3]?.saves).toEqual([]);
    expect(h.events.filter((event) => event.type === 'peek-message-ignored')).toEqual([]);
  });

  it('sends a live child no save twice, and forgets only the login its book names', async () => {
    const answers = new Map<string, (reply: unknown) => void>();
    const h = harness((request) => new Promise((resolve) => answers.set(request.op, resolve)));
    h.spawns[0]?.say(call('s', SAVE));
    h.spawns[0]?.say(call('m', MAKE));
    await flush();
    answers.get('save')?.({ kind: 'saved', saved: SAVED });
    await flush();
    h.spawns[0]?.exit(1);
    h.fire();
    expect(h.spawns[1]?.saves).toEqual([[{ account: 'Personal', saved: SAVED }]]);
    // A make answered after its child went goes to the live child, with only what that child does not have yet.
    answers.get('make')?.({ kind: 'made', saved: { ...SAVED, itemId: 'new2' }, code: null });
    await flush();
    expect(h.spawns[1]?.saves).toEqual([
      [{ account: 'Personal', saved: SAVED }],
      [{ account: 'Work', saved: { ...SAVED, itemId: 'new2' } }],
    ]);
    expect(h.spawns[1]?.replies).toEqual([]);
    for (const other of [
      { account: 'Work', vaultId: 'v1', itemId: 'new1' },
      { account: 'Personal', vaultId: 'v2', itemId: 'new1' },
      { account: 'Personal', vaultId: 'v1', itemId: 'new2' },
    ]) {
      h.spawns[1]?.say(kept(other));
    }
    h.spawns[1]?.exit(1);
    h.fire();
    expect(h.spawns[2]?.saves).toEqual([
      [
        { account: 'Personal', saved: SAVED },
        { account: 'Work', saved: { ...SAVED, itemId: 'new2' } },
      ],
    ]);
    expect(h.events.filter((event) => event.type === 'peek-message-ignored')).toEqual([]);
  });

  it('gives a live child no save its own reply carried', async () => {
    const answers = new Map<string, (reply: unknown) => void>();
    const h = harness((request) => new Promise((resolve) => answers.set(request.op, resolve)));
    h.spawns[0]?.say(call('m', MAKE));
    await flush();
    h.spawns[0]?.exit(1);
    h.fire();
    h.spawns[1]?.say(call('s', SAVE));
    await flush();
    answers.get('save')?.({ kind: 'saved', saved: SAVED });
    await flush();
    expect(h.spawns[1]?.replies).toEqual([{ id: 's', reply: { kind: 'saved', saved: SAVED } }]);
    answers.get('make')?.({ kind: 'made', saved: { ...SAVED, itemId: 'new2' }, code: null });
    await flush();
    expect(h.spawns[1]?.saves).toEqual([[{ account: 'Work', saved: { ...SAVED, itemId: 'new2' } }]]);
  });

  it('reports a kept message of another shape, and forgets nothing for it', async () => {
    let answer: (reply: unknown) => void = () => {};
    const h = harness(() => new Promise((resolve) => (answer = resolve)));
    h.spawns[0]?.say(call('s', SAVE));
    await flush();
    answer({ kind: 'saved', saved: SAVED });
    await flush();
    const place = { account: 'Personal', vaultId: 'v1', itemId: 'new1' };
    for (const bad of [
      { type: PEEK_KEPT_MESSAGE, account: 'Personal', vaultId: 'v1' },
      { ...kept(place), extra: 1 },
      { ...kept(place), itemId: '' },
      { ...kept(place), account: 7 },
      { ...kept(place), saved: SAVED },
    ]) {
      h.spawns[0]?.say(bad);
    }
    expect(h.events.filter((event) => event.type !== 'brokered')).toEqual(
      Array.from({ length: 5 }, () => ({ type: 'peek-message-ignored' })),
    );
    h.spawns[0]?.exit(1);
    h.fire();
    expect(h.spawns[1]?.saves).toEqual([[{ account: 'Personal', saved: SAVED }]]);
  });

  it("answers each call of the live child with that call's id", async () => {
    const answers = new Map<string, (reply: unknown) => void>();
    const h = harness(
      (request) => new Promise((resolve) => answers.set(request.op === 'fill' ? 'fill' : request.op, resolve)),
    );
    h.spawns[0]?.say(call('a', FILL));
    h.spawns[0]?.say(call('b', { op: 'cancel', guest: 7 }));
    await flush();
    answers.get('cancel')?.({ kind: 'ok' });
    answers.get('fill')?.({ kind: 'refused', code: 'cancelled' });
    await flush();
    expect(h.spawns[0]?.replies).toEqual([
      { id: 'b', reply: { kind: 'ok' } },
      { id: 'a', reply: { kind: 'refused', code: 'cancelled' } },
    ]);
  });
});

/**
 * The real broker in front of the real coordinator: a fake helper whose answers the test gives, one guest with one
 * frame on github.com, and the coordinator's own timers held (never run).
 */
function mainHarness() {
  const asked: Array<{ request: HelperRequest; answer: (reply: unknown) => void }> = [];
  const sent: Array<{ channel: string; payload: unknown }> = [];
  const signin = createPeekSignin({
    helper: (request) => new Promise((answer) => asked.push({ request, answer })),
    now: () => 1_000,
    delay: () => () => {},
    push(): void {},
    pushField(): void {},
    log(): void {},
    openApp(): void {},
  });
  const guest: GuestHandle = {
    id: 7,
    title: () => 'GitHub',
    mainOrigin: () => 'https://github.com',
    mainPath: () => 'https://github.com/login',
    alive: () => true,
  };
  const frame: FrameHandle = {
    key: 'f1',
    top: true,
    origin: () => 'https://github.com',
    send(channel, payload): boolean {
      sent.push({ channel, payload: structuredClone(payload) });
      return true;
    },
  };
  signin.report(guest, frame, { v: 1, login: true, code: false, signup: true, signupGet: false, codeLength: null });
  const h = harness((request) => signin.call(request));
  const helper = (op: HelperRequest['op']) => {
    const found = asked.find((one) => one.request.op === op);
    if (found === undefined) throw new Error(`the helper was not asked ${op}`);
    return found;
  };
  return {
    ...h,
    signin,
    asked,
    helper,
    sent: (channel: string) => sent.filter((one) => one.channel === channel),
    grant: async () => {
      const reply = await signin.call({ op: 'targets' });
      return reply.kind === 'targets' ? (reply.targets[0]?.grant ?? null) : null;
    },
  };
}

const LOGIN_SECRET = { kind: 'login-secret', username: 'octo', password: 'S3CRET-pw' };
const MADE_SECRET = { kind: 'made', vaultId: 'v1', itemId: 'new1', vault: 'Personal', password: 'S3CRET-made' };
const CLOSING = { type: 'mlx-closing', convs: [] };
const AGENT_FILL: Main.PeekRequest = { ...FILL, owner: 'agent:s1' };

describe('a panel that goes while MAIN fills or makes for it', () => {
  for (const [name, leave] of [
    ['exits', (h: ReturnType<typeof mainHarness>) => h.spawns[0]?.exit(1)],
    ['says it is closing', (h: ReturnType<typeof mainHarness>) => h.spawns[0]?.say(CLOSING)],
  ] as const) {
    it(`${name} before 1Password answers a fill: nothing reaches the frame, and no grant is left`, async () => {
      const h = mainHarness();
      h.spawns[0]?.say(call('c1', AGENT_FILL));
      await flush();
      expect(h.asked.map((one) => one.request.op)).toEqual(['reveal-login']);
      leave(h);
      h.helper('reveal-login').answer(LOGIN_SECRET);
      await flush();
      expect(h.sent(FRAME_FILL_CHANNEL)).toEqual([]);
      expect(await h.grant()).toBeNull();
      expect(h.signin.heldValues()).toBe(0);
      expect(h.spawns[0]?.replies).toEqual([]);
    });
  }

  it('exits while MAIN waits for the frame to say what it filled: MAIN empties it', async () => {
    const h = mainHarness();
    h.spawns[0]?.say(call('c1', FILL));
    await flush();
    h.helper('reveal-login').answer(LOGIN_SECRET);
    await flush();
    const fill = h.sent(FRAME_FILL_CHANNEL)[0]?.payload as FrameFill;
    expect(fill.password).toBe('S3CRET-pw');
    h.spawns[0]?.exit(1);
    await flush();
    expect(h.sent(FRAME_CLEAR_CHANNEL)).toEqual([{ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: fill.fillId } }]);
    h.signin.frameAnswer(7, 'f1', { fillId: fill.fillId, filled: ['username', 'password'] });
    await flush();
    expect(await h.grant()).toBeNull();
  });

  for (const [name, closes] of [
    ['exits', false],
    ['says it is closing, then exits,', true],
  ] as const) {
    it(`${name} while 1Password makes a login: no fill, and the next panel's book gets the login`, async () => {
      const h = mainHarness();
      h.spawns[0]?.say(call('m', MAKE));
      await flush();
      const ask = h.sent(FRAME_ASK_USERNAME_CHANNEL)[0]?.payload as { fillId: string };
      h.signin.frameUsername(7, 'f1', { fillId: ask.fillId, username: 'octo' });
      await flush();
      expect(h.asked.map((one) => one.request.op)).toEqual(['make-login']);
      if (closes) h.spawns[0]?.say(CLOSING);
      else h.spawns[0]?.exit(1);
      h.helper('make-login').answer(MADE_SECRET);
      await flush();
      expect(h.sent(FRAME_FILL_CHANNEL)).toEqual([]);
      expect(h.spawns[0]?.replies).toEqual([]);
      expect(h.spawns[0]?.saves).toEqual([]);
      if (closes) h.spawns[0]?.exit(0);
      h.fire();
      expect(h.spawns).toHaveLength(2);
      expect(h.spawns[1]?.saves).toEqual([
        [
          {
            account: 'Work',
            saved: {
              vaultId: 'v1',
              itemId: 'new1',
              vault: 'Personal',
              title: 'github.com',
              username: 'octo',
              url: 'https://github.com',
            },
          },
        ],
      ]);
      expect(JSON.stringify(h.spawns[1]?.saves)).not.toContain('S3CRET');
    });
  }

  it('leaves a fill of a live panel alone', async () => {
    const h = mainHarness();
    h.spawns[0]?.say(call('c1', FILL));
    await flush();
    h.helper('reveal-login').answer(LOGIN_SECRET);
    await flush();
    expect(h.sent(FRAME_FILL_CHANNEL)).toHaveLength(1);
    expect(h.sent(FRAME_CLEAR_CHANNEL)).toEqual([]);
  });
});

describe("the dashboard's copy of the Peek wire", () => {
  it('has the same types as MAIN', () => {
    expectTypeOf<Dash.PeekRequest>().toEqualTypeOf<Main.PeekRequest>();
    expectTypeOf<Dash.PeekReply>().toEqualTypeOf<Main.PeekReply>();
    expectTypeOf<Dash.PeekTarget>().toEqualTypeOf<Main.PeekTarget>();
    expectTypeOf<Dash.PeekGrant>().toEqualTypeOf<Main.PeekGrant>();
    expectTypeOf<Dash.PeekForm>().toEqualTypeOf<Main.PeekForm>();
    expectTypeOf<Dash.PeekCode>().toEqualTypeOf<Main.PeekCode>();
    expectTypeOf<Dash.PeekOwner>().toEqualTypeOf<Main.PeekOwner>();
    expectTypeOf<Dash.PeekStep>().toEqualTypeOf<Main.PeekStep>();
    expectTypeOf<Dash.PeekFilledPart>().toEqualTypeOf<Main.FilledPart>();
    expectTypeOf<Dash.PeekHeld>().toEqualTypeOf<Main.PeekHeld>();
    expectTypeOf<Dash.PeekSaved>().toEqualTypeOf<Main.PeekSaved>();
    expectTypeOf<Dash.PeekKept>().toEqualTypeOf<PeekKeptMessage>();
  });

  it("keeps MAIN's update switch", () => {
    expect(PEEK_PASSWORD_UPDATE_ENABLED).toBe(PASSWORD_UPDATE_ENABLED);
  });

  it("keeps MAIN's bound on never-save sites, so a capture call is never one MAIN drops", () => {
    expect(DASH_NEVER_SAVE_MAX).toBe(PEEK_NEVER_SAVE_MAX);
  });

  it("gives an approval MAIN's 2 minutes, so the end it sends is not one MAIN cuts", () => {
    expect(PEEK_APPROVAL_MS).toBe(CODE_GRANT_MS);
  });
});

describe('the save calls as MAIN reads them', () => {
  it('takes capture, typed, drop-typed, save, update and make with exactly their keys', () => {
    const good: Main.PeekRequest[] = [
      { op: 'capture', on: true, neverSave: ['github.com', 'http://localhost:3000'] },
      { op: 'capture', on: false, neverSave: [] },
      { op: 'typed', guest: 7 },
      { op: 'drop-typed', guest: 7, until: 1_700_000_120_000 },
      { op: 'save', guest: 7, account: 'Personal', vaultId: null, until: 1_700_000_120_000 },
      { op: 'save', guest: 7, account: 'Personal', vaultId: 'v2', until: 0 },
      { op: 'update', guest: 7, account: 'Personal', vaultId: 'v1', itemId: 'github', until: 1 },
      { op: 'make', guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null },
    ];
    for (const request of good) {
      expect(readPeekRequest(structuredClone(request))).toEqual(request);
      expect(readPeekCallMessage(call('1', request))).toEqual({ type: PEEK_CALL_MESSAGE, id: '1', request });
    }
  });

  it('refuses any other shape, and any that carries a password', () => {
    for (const bad of [
      { op: 'capture', on: 'yes', neverSave: [] },
      { op: 'capture', on: true },
      { op: 'capture', on: true, neverSave: [''] },
      { op: 'capture', on: true, neverSave: ['a\nb'] },
      { op: 'capture', on: true, neverSave: Array.from({ length: PEEK_NEVER_SAVE_MAX + 1 }, (_, at) => `s${at}.test`) },
      { op: 'typed', guest: 0 },
      { op: 'typed', guest: 7, extra: 1 },
      { op: 'drop-typed', guest: 7 },
      { op: 'drop-typed', guest: 7, until: -1 },
      { op: 'drop-typed', guest: 7, until: 1, extra: 1 },
      { op: 'save', guest: 7, account: 'Personal', until: 1 },
      { op: 'save', guest: 7, account: 'Personal', vaultId: null },
      { op: 'save', guest: 7, account: 'Personal', vaultId: '', until: 1 },
      { op: 'save', guest: 7, account: 'Personal', vaultId: null, until: -1 },
      { op: 'save', guest: 7, account: 'Personal', vaultId: null, until: '1' },
      { op: 'save', guest: 7, account: 'Personal', vaultId: null, until: 1, password: 'S3CRET' },
      { op: 'update', guest: 7, account: 'Personal', vaultId: null, itemId: 'github', until: 1 },
      { op: 'update', guest: 7, account: 'Personal', vaultId: 'v1', until: 1 },
      { op: 'update', guest: 7, account: 'Personal', vaultId: 'v1', itemId: 'github' },
      { op: 'update', guest: 7, account: 'Personal', vaultId: 'v1', itemId: 'github', until: 1, password: 'S3CRET' },
      { op: 'make', guest: 7, origin: 'https://github.com', account: 'Personal', vaultId: null },
      { op: 'make', guest: 7, frame: 'f1', account: 'Personal', vaultId: null },
      { op: 'make', guest: 7, frame: 'f1', origin: '', account: 'Personal', vaultId: null },
      { op: 'make', guest: 7, frame: '', origin: 'https://github.com', account: 'Personal', vaultId: null },
      { op: 'make', guest: 7, frame: 'f1', origin: 'https://github.com', account: '', vaultId: null },
    ]) {
      expect(readPeekRequest(bad), JSON.stringify(bad)).toBeNull();
      expect(readPeekCallMessage(call('1', bad)), JSON.stringify(bad)).toBe('invalid');
    }
  });
});
