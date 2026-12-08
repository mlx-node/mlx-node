/**
 * What the CONTROL PANEL process tells MAIN: the pong (one synchronous function over two in-memory lookups), the
 * worker restart note (never an exit), and the closing note.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { createOpenCalls } from '@mlx-node/dashboard';
import { describe, expect, it } from 'vite-plus/test';

import {
  closingOf,
  firstClosing,
  onRuntimeLifecycle,
  pongOf,
  readAppUpdatePost,
  readRemoteCallMessage,
  readRemotePortMessage,
  readRemotePortReadyMessage,
  readRemoteReplyPost,
  readRemoteStatePost,
  REMOTE_CALL_MESSAGE,
  REMOTE_PORT_MESSAGE,
  REMOTE_PORT_READY_MESSAGE,
  REMOTE_REPLY_MESSAGE,
  REMOTE_STATE_MESSAGE,
  type PongRuntime,
} from '../src/control-panel/lifecycle.js';
import { readPanelMessage, type PanelMessage } from '../src/control-panel/liveness.js';

const CONV = '019a1f2e-7b3c-7d4e-8f50-61728394a5b6';

function stub(busy: string[], closing: string[] = busy): PongRuntime & { calls: number } {
  const runtime = {
    calls: 0,
    busyConversations: () => busy,
    closingConversations: () => closing,
    workerQueue: () => ({ wq: 2, wbusyMs: 41_000, wroute: 'GET /api/sessions/:id' }),
    call: () => {
      runtime.calls += 1;
      return Promise.resolve({ ok: true, status: 200, body: null });
    },
  };
  return runtime;
}

describe('the pong', () => {
  it('is synchronous, reads only the runtime’s in-memory lookups, and names the oldest slow call by pattern', () => {
    let now = 1_000;
    const calls = createOpenCalls(() => now);
    const close = calls.open({ method: 'GET', path: '/api/sessions/019a1f2e-7b3c-7d4e-8f50-61728394a5b6?x=1' });
    now += 6_000;
    const runtime = stub([CONV]);
    const pong = pongOf(4, runtime, calls, now);
    expect(pong).not.toBeInstanceOf(Promise);
    expect(runtime.calls).toBe(0);
    expect(pong).toEqual({
      type: 'mlx-pong',
      n: 4,
      open: 1,
      convs: [CONV],
      slow: {
        call: 1,
        route: 'GET /api/sessions/:id',
        thread: 'worker',
        ageMs: 6_000,
        wq: 2,
        wbusyMs: 41_000,
        wroute: 'GET /api/sessions/:id',
      },
    });
    expect(readPanelMessage(pong)).toEqual(pong);
    close();
    expect(pongOf(5, runtime, calls, now)).toMatchObject({ slow: null });
  });

  it('answers before the runtime exists', () => {
    expect(pongOf(1, null, createOpenCalls(), 0)).toEqual({ type: 'mlx-pong', n: 1, open: 0, convs: [], slow: null });
  });

  it('carries at most 8 conversations', () => {
    const many = Array.from({ length: 12 }, () => CONV);
    const pong = pongOf(1, stub(many), createOpenCalls(), 0);
    expect(pong.type === 'mlx-pong' ? [pong.open, pong.convs.length] : null).toEqual([12, 8]);
  });
});

describe('a database worker event', () => {
  it('is told to MAIN and never ends the process', () => {
    const posted: PanelMessage[] = [];
    const logged: string[] = [];
    const exit = process.exit.bind(process);
    let exits = 0;
    process.exit = ((): never => {
      exits += 1;
      throw new Error('exit');
    }) as typeof process.exit;
    try {
      onRuntimeLifecycle(
        { type: 'worker-restarted', reason: 'no-ack', route: 'GET /api/chat/conversations', ageMs: 64_000, attempt: 1 },
        (message) => posted.push(message),
        () => 1,
        (line) => logged.push(line),
      );
      onRuntimeLifecycle(
        { type: 'worker-gave-up', reason: 'exit', route: null, ageMs: null, attempt: 6 },
        (message) => posted.push(message),
        () => 0,
        (line) => logged.push(line),
      );
      onRuntimeLifecycle(
        { type: 'db-closed' },
        (message) => posted.push(message),
        () => 0,
        (line) => logged.push(line),
      );
    } finally {
      process.exit = exit;
    }
    expect(exits).toBe(0);
    expect(posted).toEqual([
      {
        type: 'mlx-worker',
        reason: 'no-ack',
        route: 'GET /api/chat/conversations',
        ageMs: 64_000,
        attempt: 1,
        open: 1,
      },
      { type: 'mlx-worker', reason: 'gave-up', route: null, ageMs: null, attempt: 6, open: 0 },
    ]);
    expect(logged).toHaveLength(2);
  });

  it('the entry has no exit path for a worker event', () => {
    const entry = readFileSync(fileURLToPath(new URL('../src/control-panel/index.ts', import.meta.url)), 'utf8');
    expect(entry).not.toContain('worker-down');
    expect(entry).not.toContain('teardown(70)');
    expect(entry).toContain('onRuntimeLifecycle(event, post');
  });
});

describe('the closing note', () => {
  it('lists the turns the teardown is about to cancel', () => {
    expect(closingOf(stub([CONV]))).toEqual({ type: 'mlx-closing', convs: [CONV] });
    expect(closingOf(stub([CONV], []))).toEqual({ type: 'mlx-closing', convs: [] });
    expect(closingOf(null)).toEqual({ type: 'mlx-closing', convs: [] });
  });

  it('goes once: a second signal sends no note to replace the first list', () => {
    const closing = firstClosing();
    expect(closing(stub([CONV]))).toEqual({ type: 'mlx-closing', convs: [CONV] });
    expect(closing(stub([]))).toBeNull();
  });
});

describe("MAIN's app update message", () => {
  it('passes the state of exactly {type, state} on, and nothing of other messages', () => {
    const state = { status: 'ready' };
    expect(readAppUpdatePost({ type: 'mlx-app-update', state })).toEqual({ state });
    expect(readAppUpdatePost({ type: 'mlx-app-update', state: null })).toEqual({ state: null });
    expect(readAppUpdatePost({ type: 'mlx-app-update' })).toBe('invalid');
    expect(readAppUpdatePost({ type: 'mlx-app-update', action: 'restart' })).toBe('invalid');
    expect(readAppUpdatePost({ type: 'mlx-app-update', state, extra: 1 })).toBe('invalid');
    expect(readAppUpdatePost({ type: 'mlx-ping', n: 1 })).toBe(undefined);
    expect(readAppUpdatePost(null)).toBe(undefined);
  });
});

describe('remote access parent-port messages', () => {
  it('validates mlx-remote-state posts', () => {
    const state = { available: true };
    expect(readRemoteStatePost({ type: REMOTE_STATE_MESSAGE, state })).toEqual({ state });
    expect(readRemoteStatePost({ type: REMOTE_STATE_MESSAGE, state: null })).toEqual({ state: null });
    expect(readRemoteStatePost({ type: REMOTE_STATE_MESSAGE })).toBe('invalid');
    expect(readRemoteStatePost({ type: REMOTE_STATE_MESSAGE, state, extra: 1 })).toBe('invalid');
    expect(readRemoteStatePost({ type: 'mlx-ping', n: 1 })).toBe(undefined);
    expect(readRemoteStatePost(null)).toBe(undefined);
  });

  it('validates mlx-remote-port and mlx-remote-port-ready messages', () => {
    expect(readRemotePortMessage({ type: REMOTE_PORT_MESSAGE, portId: 'p-1' })).toEqual({
      type: REMOTE_PORT_MESSAGE,
      portId: 'p-1',
    });
    expect(readRemotePortMessage({ type: REMOTE_PORT_MESSAGE })).toBe('invalid');
    expect(readRemotePortMessage({ type: REMOTE_PORT_MESSAGE, portId: '' })).toBe('invalid');
    expect(readRemotePortMessage({ type: REMOTE_PORT_MESSAGE, portId: 'p-1', extra: true })).toBe('invalid');
    expect(readRemotePortMessage({ type: 'mlx-ping', n: 1 })).toBeNull();
    expect(readRemotePortMessage(null)).toBeNull();

    expect(readRemotePortReadyMessage({ type: REMOTE_PORT_READY_MESSAGE, portId: 'p-1', ok: true })).toEqual({
      type: REMOTE_PORT_READY_MESSAGE,
      portId: 'p-1',
      ok: true,
    });
    expect(readRemotePortReadyMessage({ type: REMOTE_PORT_READY_MESSAGE, portId: 'p-1', ok: false })).toEqual({
      type: REMOTE_PORT_READY_MESSAGE,
      portId: 'p-1',
      ok: false,
    });
    expect(readRemotePortReadyMessage({ type: REMOTE_PORT_READY_MESSAGE, portId: '', ok: true })).toBe('invalid');
    expect(readRemotePortReadyMessage({ type: REMOTE_PORT_READY_MESSAGE, portId: 'p-1' })).toBe('invalid');
    expect(readRemotePortReadyMessage({ type: REMOTE_PORT_READY_MESSAGE, portId: 'p-1', ok: 'yes' })).toBe('invalid');
    expect(readRemotePortReadyMessage({ type: REMOTE_PORT_READY_MESSAGE, portId: 'p-1', ok: true, extra: 1 })).toBe(
      'invalid',
    );
    expect(readRemotePortReadyMessage({ type: 'mlx-ping', n: 1 })).toBeNull();
    expect(readRemotePortReadyMessage(null)).toBeNull();
  });

  it('validates mlx-remote-reply posts', () => {
    const response = { ok: true, status: 200, body: { available: true } };
    expect(readRemoteReplyPost({ type: REMOTE_REPLY_MESSAGE, id: '1', response })).toEqual({ id: '1', response });
    expect(readRemoteReplyPost({ type: REMOTE_REPLY_MESSAGE, id: '', response })).toBe('invalid');
    expect(readRemoteReplyPost({ type: REMOTE_REPLY_MESSAGE, id: '1' })).toBe('invalid');
    expect(readRemoteReplyPost({ type: REMOTE_REPLY_MESSAGE, id: '1', response, extra: 1 })).toBe('invalid');
    expect(readRemoteReplyPost({ type: REMOTE_STATE_MESSAGE, state: null })).toBe(undefined);
  });

  it('validates all 22 mlx-remote-call request shapes and rejects invalid ones', () => {
    const validRequests = [
      { action: 'get-state' },
      { action: 'cancel-pairing' },
      { action: 'discover' },
      { action: 'approve-pair-request', id: 'req-1', scope: 'inference' },
      { action: 'deny-pair-request', id: 'req-1' },
      { action: 'request-pair', payload: { id: 'out-1', hostId: 'host-1' } },
      { action: 'cancel-pair-request', id: 'out-1' },
      { action: 'clear-pair-request', id: 'out-1' },
      { action: 'revoke-device', deviceId: 'dev-1' },
      { action: 'forget-host', hostId: 'host-1' },
      { action: 'update-host', payload: { mode: 'control' } },
      { action: 'start-pairing', payload: { scope: 'control' } },
      { action: 'pair-host', payload: { pairingCode: 'portato-pair-v1:abc' } },
      { action: 'add-manual-host', payload: { name: 'box', url: 'http://127.0.0.1:8080' } },
      { action: 'connect', payload: { mode: 'local' } },
      { action: 'cloudflare-set-up' },
      { action: 'cloudflare-set-up-token', token: 'cf-token' },
      { action: 'cloudflare-sign-in' },
      { action: 'cloudflare-retry' },
      { action: 'cloudflare-pick-account', accountId: 'acc-2' },
      { action: 'cloudflare-cancel' },
      { action: 'cloudflare-turn-off' },
      { action: 'cloudflare-address' },
    ];
    for (const request of validRequests) {
      expect(readRemoteCallMessage({ type: REMOTE_CALL_MESSAGE, id: 'call-1', request })).toEqual({
        type: REMOTE_CALL_MESSAGE,
        id: 'call-1',
        request,
      });
    }

    const invalidMessages = [
      { type: REMOTE_CALL_MESSAGE, id: '', request: { action: 'get-state' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'unknown' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'get-state', extra: true } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'revoke-device', deviceId: '' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'forget-host', hostId: 123 } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'connect', payload: null } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'connect', payload: [] } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'discover' }, extra: 1 },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'approve-pair-request', id: 'req-1' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'approve-pair-request', id: 'req-1', scope: 'admin' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'approve-pair-request', id: '', scope: 'control' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'deny-pair-request', id: 7 } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'request-pair', payload: null } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cancel-pair-request' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cancel-pair-request', requestSecret: 'x' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'clear-pair-request', id: '' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'clear-pair-request', id: 'out-1', extra: true } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-set-up', token: 'x' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-set-up-token' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-set-up-token', token: '' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-set-up-token', token: 'x'.repeat(513) } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-address', hostId: 'h' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-pick-account' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-pick-account', accountId: '' } },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-pick-account', accountId: 7 } },
      {
        type: REMOTE_CALL_MESSAGE,
        id: '1',
        request: { action: 'cloudflare-pick-account', accountId: 'a'.repeat(257) },
      },
      { type: REMOTE_CALL_MESSAGE, id: '1', request: { action: 'cloudflare-pick-account', accountId: 'a', id: 'b' } },
    ];
    for (const bad of invalidMessages) {
      expect(readRemoteCallMessage(bad)).toBe('invalid');
    }
    expect(readRemoteCallMessage({ type: 'mlx-engine', action: 'start' })).toBeNull();
    expect(readRemoteCallMessage(null)).toBeNull();
  });
});
