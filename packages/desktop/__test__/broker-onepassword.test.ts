/**
 * The 1Password relay in MAIN's Control Panel broker (`src/main/broker.ts`) and its parent-port messages
 * (`src/control-panel/liveness.ts`): a valid relay call goes to the helper and its reply back to the same live child;
 * a bad one, or an op only MAIN may send (`reveal-login`, `reveal-code`, `create-login`, `update-password`,
 * `make-login`), is reported and dropped; a reply of a kind the op cannot have goes back as
 * `failed`; no reply reaches a child that is gone. Fake children and ports; no timers run.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import type { RemoteTokenLink } from '@mlx-node/dashboard';
import { describe, expect, it } from 'vite-plus/test';

import {
  ONEPASSWORD_CALL_MESSAGE,
  ONEPASSWORD_CANCEL_MESSAGE,
  ONEPASSWORD_REPLY_MESSAGE,
  readOnePasswordCallMessage,
  readOnePasswordCancelMessage,
  readOnePasswordReplyPost,
} from '../src/control-panel/liveness.js';
import {
  createControlPanelBroker,
  type BrokerDeps,
  type BrokerEvent,
  type BrokerPort,
  type ControlPanelChild,
} from '../src/main/broker.js';
import { readHelperRequest } from '../src/onepassword/protocol.js';

interface Spawn {
  replies: Array<{ id: string; reply: unknown }>;
  exit(code: number | null): void;
  say(message: unknown): void;
}

function harness(
  onePassword?: (request: unknown, cancel?: AbortSignal) => Promise<unknown>,
  tokenLinks?: () => RemoteTokenLink[],
) {
  const spawns: Spawn[] = [];
  const events: BrokerEvent[] = [];
  const port = (): BrokerPort => ({ close(): void {} });
  const deps: BrokerDeps<object> = {
    spawn(handlers): ControlPanelChild {
      const record: Spawn = {
        replies: [],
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
        sendOnePasswordReply(id: string, reply: unknown): void {
          record.replies.push({ id, reply });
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
    ...(onePassword === undefined ? {} : { onePassword }),
    ...(tokenLinks === undefined ? {} : { tokenLinks }),
    record: () => null,
    now: () => 1_000,
    delay: () => () => {},
  };
  const broker = createControlPanelBroker(deps);
  broker.attach({});
  return { broker, spawns, events };
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 10; i += 1) await Promise.resolve();
};

/** The ops only MAIN may send to the helper: they read a login's password or its one-time code. */
const REVEAL = { op: 'reveal-login', account: 'a', vaultId: 'v', itemId: 'i', origin: 'https://x.test' };
const REVEAL_CODE = { op: 'reveal-code', account: 'a', vaultId: 'v', itemId: 'i', origin: 'https://x.test' };
/** The ops only MAIN may send to save: they carry a typed password, or answer a made one. */
const CREATE = {
  op: 'create-login',
  account: 'a',
  vaultId: null,
  title: 'x.test',
  username: 'u',
  password: 'S3CRET',
  url: 'https://x.test',
};
const UPDATE = {
  op: 'update-password',
  account: 'a',
  vaultId: 'v',
  itemId: 'i',
  password: 'S3CRET',
  origin: 'https://x.test',
};
const MAKE = { op: 'make-login', account: 'a', vaultId: 'v', title: 'x.test', username: null, url: 'https://x.test' };
const MAIN_ONLY = [REVEAL, REVEAL_CODE, CREATE, UPDATE, MAKE];

describe('the parent-port messages', () => {
  it('reads a call with a known request and a reply with an id', () => {
    expect(
      readOnePasswordCallMessage({
        type: ONEPASSWORD_CALL_MESSAGE,
        id: '1',
        request: { op: 'connect', account: 'Personal' },
      }),
    ).toEqual({ type: ONEPASSWORD_CALL_MESSAGE, id: '1', request: { op: 'connect', account: 'Personal' } });
    expect(readOnePasswordCallMessage({ type: 'mlx-remote-call', id: '1', request: {} })).toBeNull();
    for (const request of [
      { op: 'vaults', account: 'P' },
      { op: 'items', account: 'P', kind: 'keys' },
      { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'i1' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'exa', sectionId: null, fieldId: 'credential' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'exa', sectionId: 's1', fieldId: 'credential' },
    ]) {
      expect(readOnePasswordCallMessage({ type: ONEPASSWORD_CALL_MESSAGE, id: '2', request })).toEqual({
        type: ONEPASSWORD_CALL_MESSAGE,
        id: '2',
        request,
      });
    }
    for (const bad of [
      { type: ONEPASSWORD_CALL_MESSAGE, id: '1' },
      { type: ONEPASSWORD_CALL_MESSAGE, id: '', request: { op: 'connect', account: 'P' } },
      { type: ONEPASSWORD_CALL_MESSAGE, id: '1', request: { op: 'resolve', account: 'P' } },
      { type: ONEPASSWORD_CALL_MESSAGE, id: '1', request: { op: 'connect', account: 'P' }, extra: 1 },
      ...MAIN_ONLY.map((request) => ({ type: ONEPASSWORD_CALL_MESSAGE, id: '1', request })),
    ]) {
      expect(readOnePasswordCallMessage(bad)).toBe('invalid');
    }
    expect(readOnePasswordReplyPost({ type: ONEPASSWORD_REPLY_MESSAGE, id: '1', reply: { kind: 'ok' } })).toEqual({
      id: '1',
      reply: { kind: 'ok' },
    });
    expect(readOnePasswordReplyPost({ type: ONEPASSWORD_REPLY_MESSAGE, id: '1' })).toBe('invalid');
    expect(readOnePasswordReplyPost({ type: 'other' })).toBeUndefined();
    expect(readOnePasswordCancelMessage({ type: ONEPASSWORD_CANCEL_MESSAGE, id: '7' })).toEqual({ id: '7' });
    for (const bad of [
      { type: ONEPASSWORD_CANCEL_MESSAGE },
      { type: ONEPASSWORD_CANCEL_MESSAGE, id: '' },
      { type: ONEPASSWORD_CANCEL_MESSAGE, id: 7 },
      { type: ONEPASSWORD_CANCEL_MESSAGE, id: 'x'.repeat(200) },
      { type: ONEPASSWORD_CANCEL_MESSAGE, id: '7', request: {} },
    ]) {
      expect(readOnePasswordCancelMessage(bad)).toBe('invalid');
    }
    expect(readOnePasswordCancelMessage({ type: ONEPASSWORD_CALL_MESSAGE, id: '7' })).toBeNull();
  });
});

describe('broker 1Password relay', () => {
  it('hands a valid call to the helper and its reply to the live child', async () => {
    const asked: unknown[] = [];
    const h = harness((request) => {
      asked.push(request);
      return Promise.resolve({ kind: 'ok' });
    });
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: { op: 'connect', account: 'Personal' } });
    await flush();
    expect(asked).toEqual([{ op: 'connect', account: 'Personal' }]);
    expect(h.spawns[0]?.replies).toEqual([{ id: 'c1', reply: { kind: 'ok' } }]);
  });

  it('reports a bad call and asks the helper nothing', async () => {
    const asked: unknown[] = [];
    const h = harness((request) => {
      asked.push(request);
      return Promise.resolve({ kind: 'ok' });
    });
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: { op: 'resolve', account: 'x' } });
    await flush();
    expect(asked).toEqual([]);
    expect(h.events).toContainEqual({ type: 'onepassword-message-ignored' });
    expect(h.spawns[0]?.replies).toEqual([]);
  });

  it('reports an op only MAIN may send, well formed as it is, and never calls the helper', async () => {
    for (const request of MAIN_ONLY) {
      // MAIN's own reader takes it: only the relay refuses it.
      expect(readHelperRequest(request)).toEqual(request);
      const asked: unknown[] = [];
      const h = harness((call) => {
        asked.push(call);
        return Promise.resolve({ kind: 'ok' });
      });
      h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: '1', request });
      await flush();
      expect(asked).toEqual([]);
      expect(h.events).toContainEqual({ type: 'onepassword-message-ignored' });
      expect(h.spawns[0]?.replies).toEqual([]);
    }
  });

  it('turns a reply carrying a login value into failed, so the value never reaches the panel', async () => {
    const h = harness(() => Promise.resolve({ kind: 'login-secret', username: null, password: 'S3CRET' }));
    h.spawns[0]?.say({
      type: ONEPASSWORD_CALL_MESSAGE,
      id: 'd1',
      request: { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'i1' },
    });
    await flush();
    expect(h.spawns[0]?.replies).toEqual([{ id: 'd1', reply: { kind: 'code', code: 'failed' } }]);
    expect(JSON.stringify(h.spawns[0]?.replies)).not.toContain('S3CRET');
  });

  it('lets a linked key back only to resolve-key, and turns a login value answered to it into failed', async () => {
    const resolve = { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'exa', sectionId: null, fieldId: 'f1' };
    const describe = { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'exa' };
    const key = { kind: 'key-secret', value: 'S3CRET-key' };
    const failed = { kind: 'code', code: 'failed' };
    const cases: Array<[unknown, unknown, unknown]> = [
      [resolve, key, key],
      [resolve, { kind: 'code', code: 'not-allowed' }, { kind: 'code', code: 'not-allowed' }],
      [resolve, { kind: 'login-secret', username: 'octo', password: 'S3CRET' }, failed],
      [resolve, { kind: 'code-secret', code: 'S3CRET' }, failed],
      [resolve, { kind: 'made', vaultId: 'v1', itemId: 'i1', vault: 'Personal', password: 'S3CRET' }, failed],
      [describe, key, failed],
      [{ op: 'items', account: 'P', kind: 'keys' }, key, failed],
      [{ op: 'connect', account: 'P' }, key, failed],
    ];
    for (const [request, answer, expected] of cases) {
      const asked: unknown[] = [];
      const h = harness((call) => {
        asked.push(call);
        return Promise.resolve(answer);
      });
      h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'k', request });
      await flush();
      expect(asked).toEqual([request]);
      expect(h.spawns[0]?.replies).toEqual([{ id: 'k', reply: expected }]);
    }
  });

  it("answers a read of a saved server's token link not-allowed, never asking the helper", async () => {
    const link: RemoteTokenLink = { account: 'P', vaultId: 'v1', itemId: 'lab', sectionId: null, fieldId: 'token' };
    const asked: unknown[] = [];
    let links: RemoteTokenLink[] = [link];
    const h = harness(
      (call) => {
        asked.push(call);
        return Promise.resolve({ kind: 'key-secret', value: 'S3CRET-bearer' });
      },
      () => links,
    );
    const say = async (id: string, change: Partial<RemoteTokenLink>): Promise<void> => {
      h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id, request: { op: 'resolve-key', ...link, ...change } });
      await flush();
    };
    await say('t1', {});
    expect(h.spawns[0]?.replies).toEqual([{ id: 't1', reply: { kind: 'code', code: 'not-allowed' } }]);
    expect(asked).toEqual([]);
    // Another field of the same item, or the same field in a section, is not the token.
    await say('t2', { fieldId: 'username' });
    await say('t3', { sectionId: 'more' });
    expect(asked).toHaveLength(2);
    // Once the link is cleared, the field is a field like any other.
    links = [];
    await say('t4', {});
    expect(asked).toHaveLength(3);
    expect(h.spawns[0]?.replies.map((reply) => reply.id)).toEqual(['t1', 't2', 't3', 't4']);
  });

  it('passes a reply only when its kind belongs to the op', async () => {
    const item = {
      kind: 'item',
      item: {
        vaultId: 'v1',
        itemId: 'i1',
        title: 'GitHub',
        category: 'login',
        websites: [],
        username: 'octo',
        methods: { password: true, otp: false },
        fields: [],
      },
    };
    const cases: Array<[unknown, unknown, unknown]> = [
      [{ op: 'describe', account: 'P', vaultId: 'v1', itemId: 'i1' }, item, item],
      [{ op: 'connect', account: 'P' }, item, { kind: 'code', code: 'failed' }],
      [
        { op: 'vaults', account: 'P' },
        { kind: 'vaults', vaults: [] },
        { kind: 'vaults', vaults: [] },
      ],
      [
        { op: 'items', account: 'P', kind: 'logins' },
        { kind: 'vaults', vaults: [] },
        { kind: 'code', code: 'failed' },
      ],
      [
        { op: 'items', account: 'P', kind: 'logins' },
        { kind: 'code', code: 'busy' },
        { kind: 'code', code: 'busy' },
      ],
      [{ op: 'forget', account: 'P' }, 'S3CRET', { kind: 'code', code: 'failed' }],
      [
        { op: 'connect', account: 'P' },
        { kind: 'code-secret', code: '123456' },
        { kind: 'code', code: 'failed' },
      ],
    ];
    for (const [request, answer, expected] of cases) {
      const h = harness(() => Promise.resolve(answer));
      h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c', request });
      await flush();
      expect(h.spawns[0]?.replies).toEqual([{ id: 'c', reply: expected }]);
    }
  });

  it('answers stopped with no helper, and turns a thrown helper into stopped', async () => {
    const none = harness();
    none.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: { op: 'connect', account: 'P' } });
    await flush();
    expect(none.spawns[0]?.replies).toEqual([
      { id: 'c1', reply: { kind: 'stopped', message: '1Password is not available in this session.' } },
    ]);
    const thrown = harness(() => Promise.reject(new Error('boom')));
    thrown.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c2', request: { op: 'connect', account: 'P' } });
    await flush();
    expect(thrown.spawns[0]?.replies).toEqual([{ id: 'c2', reply: { kind: 'stopped', message: 'boom' } }]);
  });

  // Mutation: the broker drops the panel's cancel, or hands the helper no signal → a read nobody waits for goes on.
  it("aborts the call's cancel when the panel says nobody waits for it, and still sends the answer", async () => {
    const signals: AbortSignal[] = [];
    const answers: Array<(reply: unknown) => void> = [];
    const h = harness((_request, cancel) => {
      if (cancel !== undefined) signals.push(cancel);
      return new Promise((resolve) => answers.push(resolve));
    });
    const key = { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'exa', sectionId: null, fieldId: 'f' };
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: key });
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c2', request: key });
    await flush();
    expect(signals.map((one) => one.aborted)).toEqual([false, false]);
    h.spawns[0]?.say({ type: ONEPASSWORD_CANCEL_MESSAGE, id: 'c2' });
    h.spawns[0]?.say({ type: ONEPASSWORD_CANCEL_MESSAGE, id: 'c9' });
    expect(signals.map((one) => one.aborted)).toEqual([false, true]);
    h.spawns[0]?.say({ type: ONEPASSWORD_CANCEL_MESSAGE, id: 7 });
    expect(h.events).toContainEqual({ type: 'onepassword-message-ignored' });
    answers[1]?.({ kind: 'code', code: 'timed-out' });
    answers[0]?.({ kind: 'key-secret', value: 'k' });
    await flush();
    expect(h.spawns[0]?.replies).toEqual([
      { id: 'c2', reply: { kind: 'code', code: 'timed-out' } },
      { id: 'c1', reply: { kind: 'key-secret', value: 'k' } },
    ]);
    // A cancel after the answer reaches nothing.
    h.spawns[0]?.say({ type: ONEPASSWORD_CANCEL_MESSAGE, id: 'c1' });
    expect(signals[0]?.aborted).toBe(false);
  });

  // Mutations: the panel posts no cancel when its signal aborts, or MAIN hands the host no cancel → a key read nobody
  // waits for is never dropped.
  it("is wired: the panel's call posts a cancel when its signal aborts, and MAIN hands the host that cancel", () => {
    const read = (relative: string): string => readFileSync(fileURLToPath(new URL(relative, import.meta.url)), 'utf8');
    const panel = read('../src/control-panel/index.ts');
    const start = panel.indexOf(
      'function sendOnePasswordCall(request: OnePasswordHelperRequest, signal?: AbortSignal)',
    );
    const body = panel.slice(start, panel.indexOf('\n}\n', start));
    expect(start).toBeGreaterThan(-1);
    expect(body).toContain('toMain.postMessage({ type: ONEPASSWORD_CANCEL_MESSAGE, id });');
    expect(body).toContain("signal?.addEventListener('abort', cancel, { once: true });");
    expect(panel).toContain('onePasswordControl: (request, signal) => sendOnePasswordCall(request, signal),');
    expect(read('../src/main/index.ts')).toContain(
      'onePassword: (request, cancel) => onePasswordHost.call(request, cancel),',
    );
  });

  // Mutation: the broker keeps a gone child's calls running → a key read nobody waits for prompts and reads later.
  it('aborts every call of a child that says it is closing or exits, and of no other child', async () => {
    const signals: AbortSignal[] = [];
    const h = harness((_request, cancel) => {
      if (cancel !== undefined) signals.push(cancel);
      return new Promise(() => {});
    });
    const key = { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'exa', sectionId: null, fieldId: 'f' };
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: key });
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c2', request: { op: 'vaults', account: 'P' } });
    await flush();
    expect(signals.map((one) => one.aborted)).toEqual([false, false]);
    h.spawns[0]?.say({ type: 'mlx-closing', convs: [] });
    expect(signals.map((one) => one.aborted)).toEqual([true, true]);

    // A call it asks once it said so, and the calls of a child that exits without saying so, end with it.
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c3', request: key });
    await flush();
    expect(signals[2]?.aborted).toBe(false);
    h.spawns[0]?.exit(1);
    expect(signals[2]?.aborted).toBe(true);

    h.broker.attach({});
    await flush();
    const next = h.spawns.at(-1);
    expect(next).not.toBe(h.spawns[0]);
    next?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: key });
    await flush();
    expect(signals[3]?.aborted).toBe(false);
  });

  it('sends no late reply to a child that exited', async () => {
    let answer: (reply: unknown) => void = () => {};
    const h = harness(() => new Promise((resolve) => (answer = resolve)));
    h.spawns[0]?.say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'c1', request: { op: 'connect', account: 'P' } });
    await flush();
    h.spawns[0]?.exit(1);
    answer({ kind: 'ok' });
    await flush();
    expect(h.spawns[0]?.replies).toEqual([]);
  });
});
