/**
 * Remote Access wiring in MAIN's Control Panel broker:
 * - `sendRemoteState` delivery and replay across crashes
 * - `mlx-remote-call` / `mlx-remote-reply` request-response dispatch
 * - `openRemotePort` concurrent host-side remote channels + cleanup on exit/dispose
 * - `setExternalRenderer` Mode 1 Remote Control port handoff, reload persistence,
 *   local CP crash isolation, and seamless restoration to local Control Panel
 */

import { mkdtemp, rm } from 'node:fs/promises';
import https from 'node:https';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type tls from 'node:tls';
import { MessageChannel, type MessagePort } from 'node:worker_threads';

import type { ApiCall, ApiResponse, RpcRequest } from '@mlx-node/dashboard';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  readRemoteCallMessage,
  REMOTE_CALL_MESSAGE,
  REMOTE_PORT_READY_MESSAGE,
} from '../src/control-panel/liveness.js';
import {
  bindMainPort,
  createControlPanelBroker,
  type BrokerDeps,
  type BrokerEvent,
  type BrokerPort,
  type BrokerRpcPort,
  type ControlPanelChild,
  type ExternalRendererConnector,
} from '../src/main/broker.js';
import { createRemoteControlBridge } from '../src/remote/control-bridge.js';
import { createPqTlsServerOptions, loadOrCreateHostIdentity, verifyPqServerSocket } from '../src/remote/pq-tls.js';
import { acceptWebSocketUpgrade, createWsRpcPort, rejectHttpUpgrade, type RemoteWebSocket } from '../src/remote/ws.js';

interface Renderer {
  id: string;
  alive: boolean;
  received: Array<{ port: MessagePort; generation: number }>;
  refuse?: boolean;
}

interface Spawn {
  child: ControlPanelChild;
  localPorts: MessagePort[];
  remotePorts: MessagePort[];
  remotePortIds: string[];
  remoteStates: unknown[];
  remoteReplies: Array<{ id: string; response: unknown }>;
  refuseRemotePort: boolean;
  refuseRemoteState: boolean;
  killed: number;
  exit(code: number | null): void;
  say(message: unknown): void;
}

const openedPorts: MessagePort[] = [];
const extraCleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  while (extraCleanups.length > 0) {
    const fn = extraCleanups.pop();
    try {
      await fn?.();
    } catch {
      // Already cleaned up.
    }
  }
  for (const port of openedPorts.splice(0)) {
    try {
      port.close();
    } catch {
      // Already closed.
    }
  }
});

function createHarness(options: { remoteCall?: (request: unknown) => Promise<unknown> } = {}) {
  const spawns: Spawn[] = [];
  const events: BrokerEvent[] = [];
  const timers: Array<{ fn: () => void; ms: number; cancelled: boolean }> = [];
  const clock = { now: 1_000 };

  const deps: BrokerDeps<Renderer> = {
    spawn(handlers): ControlPanelChild {
      const record: Spawn = {
        localPorts: [],
        remotePorts: [],
        remotePortIds: [],
        remoteStates: [],
        remoteReplies: [],
        refuseRemotePort: false,
        refuseRemoteState: false,
        killed: 0,
        exit: (code) => handlers.onExit(code),
        say: (message) => handlers.onMessage(message),
        child: {
          sendPort(port: BrokerPort): void {
            record.localPorts.push(port as unknown as MessagePort);
          },
          sendRemotePort(port: BrokerPort, portId: string): void {
            if (record.refuseRemotePort) throw new Error('channel closed');
            record.remotePorts.push(port as unknown as MessagePort);
            record.remotePortIds.push(portId);
          },
          sendRemoteState(state: unknown): void {
            if (record.refuseRemoteState) throw new Error('channel closed');
            record.remoteStates.push(state);
          },
          sendRemoteReply(id: string, response: unknown): void {
            record.remoteReplies.push({ id, response });
          },
          kill(): void {
            record.killed += 1;
          },
          forceKill(): void {},
          ping(): void {},
          sendAppUpdate(): void {},
          pid: () => 4_242,
        },
      };
      spawns.push(record);
      return record.child;
    },
    createChannel() {
      const { port1, port2 } = new MessageChannel();
      openedPorts.push(port1, port2);
      return {
        port1: port1 as unknown as BrokerPort,
        port2: port2 as unknown as BrokerPort,
      };
    },
    sendToRenderer(target: Renderer, port: BrokerPort, generation: number): void {
      if (target.refuse === true) throw new Error('WebContents destroyed');
      target.received.push({ port: port as unknown as MessagePort, generation });
    },
    isRendererAlive: (target) => target.alive,
    report: (event) => events.push(event),
    engine(): void {},
    appUpdate(): void {},
    ...(options.remoteCall !== undefined ? { remoteCall: options.remoteCall } : {}),
    record: () => null,
    now: () => clock.now,
    delay(fn, ms): () => void {
      const timer = { fn, ms, cancelled: false };
      timers.push(timer);
      return () => {
        timer.cancelled = true;
      };
    },
  };

  return {
    deps,
    spawns,
    events,
    timers,
    fire(): void {
      for (const timer of timers.splice(0)) {
        if (!timer.cancelled) timer.fn();
      }
    },
  };
}

const renderer = (id = 'win'): Renderer => ({ id, alive: true, received: [] });

function nextMessage(port: MessagePort, timeoutMs = 500): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timed out waiting for message')), timeoutMs);
    port.once('message', (data: unknown) => {
      clearTimeout(timer);
      resolve(data);
    });
  });
}

function waitClose(port: MessagePort, timeoutMs = 500): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timed out waiting for port close')), timeoutMs);
    port.once('close', () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

const flush = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 15));

async function waitFor(predicate: () => boolean, timeoutMs = 3_000, label = 'condition'): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 15));
  }
  throw new Error(`Timed out waiting for ${label} after ${String(timeoutMs)} ms`);
}

describe('broker sendRemoteState', () => {
  it('buffers state before first spawn, delivers updates to live child, and replays after a crash', () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });

    broker.sendRemoteState({ available: true, seq: 1 });
    broker.attach(renderer());
    expect(h.spawns[0].remoteStates).toEqual([{ available: true, seq: 1 }]);

    broker.sendRemoteState({ available: true, seq: 2 });
    expect(h.spawns[0].remoteStates).toEqual([
      { available: true, seq: 1 },
      { available: true, seq: 2 },
    ]);

    h.spawns[0].exit(1);
    broker.sendRemoteState({ available: true, seq: 3 });
    h.fire();
    expect(h.spawns).toHaveLength(2);
    expect(h.spawns[1].remoteStates).toEqual([{ available: true, seq: 3 }]);
  });

  it('never throws if the child refuses sendRemoteState', () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps);
    broker.attach(renderer());
    h.spawns[0].refuseRemoteState = true;
    expect(() => broker.sendRemoteState({ available: true })).not.toThrow();
  });
});

describe('broker mlx-remote-call / mlx-remote-reply', () => {
  it('dispatches valid remote calls to deps.remoteCall and replies to the live child', async () => {
    const calls: unknown[] = [];
    const h = createHarness({
      remoteCall: async (request) => {
        calls.push(request);
        return { ok: true, status: 200, body: { echoed: request } };
      },
    });
    const broker = createControlPanelBroker(h.deps);
    broker.attach(renderer());

    h.spawns[0].say({ type: REMOTE_CALL_MESSAGE, id: 'c1', request: { action: 'get-state' } });
    h.spawns[0].say({
      type: REMOTE_CALL_MESSAGE,
      id: 'c2',
      request: { action: 'update-host', payload: { mode: 'control' } },
    });
    await flush();

    expect(calls).toEqual([{ action: 'get-state' }, { action: 'update-host', payload: { mode: 'control' } }]);
    expect(h.spawns[0].remoteReplies).toEqual([
      { id: 'c1', response: { ok: true, status: 200, body: { echoed: { action: 'get-state' } } } },
      {
        id: 'c2',
        response: {
          ok: true,
          status: 200,
          body: { echoed: { action: 'update-host', payload: { mode: 'control' } } },
        },
      },
    ]);
  });

  it('converts remoteCall errors into clean 500 E_INTERNAL envelopes and handles missing remoteCall', async () => {
    const hErr = createHarness({
      remoteCall: async () => {
        throw new Error('boom');
      },
    });
    createControlPanelBroker(hErr.deps).attach(renderer());
    hErr.spawns[0].say({ type: REMOTE_CALL_MESSAGE, id: 'e1', request: { action: 'discover' } });
    await flush();
    expect(hErr.spawns[0].remoteReplies).toEqual([
      { id: 'e1', response: { ok: false, status: 500, code: 'E_INTERNAL', message: 'boom' } },
    ]);

    const hMissing = createHarness();
    createControlPanelBroker(hMissing.deps).attach(renderer());
    hMissing.spawns[0].say({ type: REMOTE_CALL_MESSAGE, id: 'm1', request: { action: 'get-state' } });
    await flush();
    expect(hMissing.spawns[0].remoteReplies).toEqual([
      {
        id: 'm1',
        response: {
          ok: false,
          status: 503,
          code: 'E_UNAVAILABLE',
          message: 'Remote access is not available in this session.',
        },
      },
    ]);
  });

  it('drops invalid remote call messages and does not send late replies to a dead or respawned child', async () => {
    let resolveInFlight!: (value: unknown) => void;
    const h = createHarness({
      remoteCall: () =>
        new Promise((resolve) => {
          resolveInFlight = resolve;
        }),
    });
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });
    broker.attach(renderer());

    h.spawns[0].say({ type: REMOTE_CALL_MESSAGE, id: 'bad', request: { action: 'nope' } });
    expect(h.events.filter((e) => e.type === 'remote-call-message-ignored')).toHaveLength(1);

    h.spawns[0].say({ type: REMOTE_CALL_MESSAGE, id: 'slow', request: { action: 'get-state' } });
    await flush();
    h.spawns[0].exit(1);
    h.fire();
    expect(h.spawns).toHaveLength(2);

    resolveInFlight({ ok: true, status: 200, body: {} });
    await flush();
    expect(h.spawns[0].remoteReplies).toEqual([]);
    expect(h.spawns[1].remoteReplies).toEqual([]);
  });

  it('validates remote-engine-live and remote-engine-series IPC call shapes in readRemoteCallMessage and dispatches valid ones', async () => {
    // Valid shapes accepted by readRemoteCallMessage.
    expect(
      readRemoteCallMessage({
        type: REMOTE_CALL_MESSAGE,
        id: 'tel-live',
        request: { action: 'remote-engine-live' },
      }),
    ).toEqual({
      type: REMOTE_CALL_MESSAGE,
      id: 'tel-live',
      request: { action: 'remote-engine-live' },
    });

    expect(
      readRemoteCallMessage({
        type: REMOTE_CALL_MESSAGE,
        id: 'tel-live-host',
        request: { action: 'remote-engine-live', hostId: 'host-studio-1' },
      }),
    ).toEqual({
      type: REMOTE_CALL_MESSAGE,
      id: 'tel-live-host',
      request: { action: 'remote-engine-live', hostId: 'host-studio-1' },
    });

    expect(
      readRemoteCallMessage({
        type: REMOTE_CALL_MESSAGE,
        id: 'tel-series',
        request: { action: 'remote-engine-series', from: 1_700_000_000_000, to: 1_700_000_060_000, bucketMs: 5_000 },
      }),
    ).toEqual({
      type: REMOTE_CALL_MESSAGE,
      id: 'tel-series',
      request: { action: 'remote-engine-series', from: 1_700_000_000_000, to: 1_700_000_060_000, bucketMs: 5_000 },
    });

    expect(
      readRemoteCallMessage({
        type: REMOTE_CALL_MESSAGE,
        id: 'tel-series-host',
        request: {
          action: 'remote-engine-series',
          from: 1_700_000_000_000,
          to: 1_700_000_060_000,
          bucketMs: 5_000,
          hostId: 'host-studio-1',
        },
      }),
    ).toEqual({
      type: REMOTE_CALL_MESSAGE,
      id: 'tel-series-host',
      request: {
        action: 'remote-engine-series',
        from: 1_700_000_000_000,
        to: 1_700_000_060_000,
        bucketMs: 5_000,
        hostId: 'host-studio-1',
      },
    });

    // Invalid shapes rejected as 'invalid'.
    const invalidRequests: unknown[] = [
      { action: 'remote-engine-live', extra: 1 },
      { action: 'remote-engine-live', hostId: '' },
      { action: 'remote-engine-live', hostId: 123 },
      { action: 'remote-engine-live', hostId: 'x'.repeat(257) },
      { action: 'remote-engine-live', hostId: 'host-1', extra: true },
      { action: 'remote-engine-series' },
      { action: 'remote-engine-series', from: 1000, to: 2000 },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: 5000, extra: true },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: 5000, hostId: '' },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: 5000, hostId: 42 },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: 5000, hostId: 'x'.repeat(257) },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: 5000, hostId: 'host-1', extra: 1 },
      { action: 'remote-engine-series', from: 1000.5, to: 2000, bucketMs: 5000 },
      { action: 'remote-engine-series', from: '1000', to: 2000, bucketMs: 5000 },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: 0 },
      { action: 'remote-engine-series', from: 1000, to: 2000, bucketMs: -5000 },
      { action: 'remote-engine-series', from: 3000, to: 2000, bucketMs: 5000 },
      { action: 'remote-engine-series', from: Number.NaN, to: 2000, bucketMs: 5000 },
    ];
    for (const request of invalidRequests) {
      expect(readRemoteCallMessage({ type: REMOTE_CALL_MESSAGE, id: 'bad', request })).toBe('invalid');
    }

    // Valid telemetry IPC calls dispatch through broker and return replies cleanly.
    const calls: unknown[] = [];
    const h = createHarness({
      remoteCall: async (request) => {
        calls.push(request);
        return { ok: true, status: 200, body: { echoed: request } };
      },
    });
    const broker = createControlPanelBroker(h.deps);
    broker.attach(renderer());

    h.spawns[0].say({
      type: REMOTE_CALL_MESSAGE,
      id: 'rl1',
      request: { action: 'remote-engine-live', hostId: 'host-studio-1' },
    });
    h.spawns[0].say({
      type: REMOTE_CALL_MESSAGE,
      id: 'rs1',
      request: { action: 'remote-engine-series', from: 1_000, to: 61_000, bucketMs: 5_000, hostId: 'host-studio-1' },
    });
    h.spawns[0].say({
      type: REMOTE_CALL_MESSAGE,
      id: 'rs-bad',
      request: { action: 'remote-engine-series', from: 61_000, to: 1_000, bucketMs: 5_000 },
    });
    await flush();

    expect(calls).toEqual([
      { action: 'remote-engine-live', hostId: 'host-studio-1' },
      { action: 'remote-engine-series', from: 1_000, to: 61_000, bucketMs: 5_000, hostId: 'host-studio-1' },
    ]);
    expect(h.spawns[0].remoteReplies).toHaveLength(2);
    expect(h.events.filter((e) => e.type === 'remote-call-message-ignored')).toHaveLength(1);
  });
});

describe('broker openRemotePort', () => {
  it('waits for mlx-remote-port-ready (ok: true), supports concurrent ports over bindMainPort, and closes them on child exit/dispose', async () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });

    let resolvedA = false;
    let resolvedB = false;
    const pAPromise = broker.openRemotePort().then((port) => {
      resolvedA = true;
      return port;
    });
    const pBPromise = broker.openRemotePort().then((port) => {
      resolvedB = true;
      return port;
    });

    expect(h.spawns).toHaveLength(1);
    expect(h.spawns[0].remotePorts).toHaveLength(2);
    expect(h.spawns[0].remotePortIds).toHaveLength(2);
    const [portIdA, portIdB] = h.spawns[0].remotePortIds;
    expect(portIdA).not.toBe(portIdB);

    // Must NOT resolve before the control panel acknowledges readiness.
    await flush();
    expect(resolvedA).toBe(false);
    expect(resolvedB).toBe(false);

    // Invalid ack shape is reported and ignored without settling pending opens.
    h.spawns[0].say({ type: REMOTE_PORT_READY_MESSAGE, portId: portIdA, ok: 'nope' });
    expect(h.events.filter((e) => e.type === 'remote-port-ready-message-ignored')).toHaveLength(1);
    await flush();
    expect(resolvedA).toBe(false);

    // Out-of-order acks settle only the matching portId.
    h.spawns[0].say({ type: REMOTE_PORT_READY_MESSAGE, portId: portIdB, ok: true });
    const pB = await pBPromise;
    expect(pB).not.toBeNull();
    expect(resolvedB).toBe(true);
    expect(resolvedA).toBe(false);

    h.spawns[0].say({ type: REMOTE_PORT_READY_MESSAGE, portId: portIdA, ok: true });
    const pA = await pAPromise;
    expect(pA).not.toBeNull();
    expect(resolvedA).toBe(true);

    // Verify bidirectional delivery via bindMainPort on pA.
    const rpcA = bindMainPort(pA!);
    const receivedOnMain: unknown[] = [];
    const detachA = rpcA.listen({
      onMessage(data) {
        receivedOnMain.push(data);
      },
      onClose() {},
    });
    const hostPortA = h.spawns[0].remotePorts[0];
    const fromMainPromise = nextMessage(hostPortA);
    rpcA.postMessage({ kind: 'ping', value: 1 });
    expect(await fromMainPromise).toEqual({ kind: 'ping', value: 1 });

    hostPortA.postMessage({ kind: 'pong', value: 2 });
    await flush();
    expect(receivedOnMain).toEqual([{ kind: 'pong', value: 2 }]);
    detachA();

    // Closing pA on its own removes it cleanly; child exit closes remaining pB.
    const hostPortAClosed = waitClose(hostPortA);
    pA!.close();
    await hostPortAClosed;

    const hostPortBClosed = waitClose(h.spawns[0].remotePorts[1]);
    h.spawns[0].exit(1);
    await hostPortBClosed;

    // After restart, open another remote port and verify dispose() closes it.
    h.fire();
    const pCPromise = broker.openRemotePort();
    const portIdC = h.spawns[1].remotePortIds[0];
    h.spawns[1].say({ type: REMOTE_PORT_READY_MESSAGE, portId: portIdC, ok: true });
    const pC = await pCPromise;
    expect(pC).not.toBeNull();
    const hostPortCClosed = waitClose(h.spawns[1].remotePorts[0]);
    const done = broker.dispose();
    h.spawns[1].exit(0);
    await done;
    await hostPortCClosed;
    expect(await broker.openRemotePort()).toBeNull();
  });

  it('returns null and closes port2 when child replies ok: false, exits before acking, disposes, or misses timeout', async () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });

    // 1. Child replies ok: false -> resolves null and closes port2 (peer port1 sees close).
    const rejectedPromise = broker.openRemotePort();
    const port1Rejected = h.spawns[0].remotePorts[0];
    const portIdRejected = h.spawns[0].remotePortIds[0];
    const rejectedClosed = waitClose(port1Rejected);
    h.spawns[0].say({ type: REMOTE_PORT_READY_MESSAGE, portId: portIdRejected, ok: false });
    expect(await rejectedPromise).toBeNull();
    await rejectedClosed;

    // 2. Timeout fires before child acks -> resolves null and closes port2.
    const timedOutPromise = broker.openRemotePort(250);
    const port1TimedOut = h.spawns[0].remotePorts[1];
    const timedOutClosed = waitClose(port1TimedOut);
    const timeoutEntry = h.timers.find((t) => !t.cancelled && t.ms === 250);
    expect(timeoutEntry).toBeDefined();
    timeoutEntry!.fn();
    expect(await timedOutPromise).toBeNull();
    await timedOutClosed;

    // 3. Child exits before acking -> resolves null and closes port2.
    const exitedPromise = broker.openRemotePort();
    const port1Exited = h.spawns[0].remotePorts[2];
    const exitedClosed = waitClose(port1Exited);
    h.spawns[0].exit(1);
    expect(await exitedPromise).toBeNull();
    await exitedClosed;

    // 4. Broker disposes before acking -> resolves null and closes port2.
    h.fire();
    expect(h.spawns).toHaveLength(2);
    const disposedPromise = broker.openRemotePort();
    const port1Disposed = h.spawns[1].remotePorts[0];
    const disposedClosed = waitClose(port1Disposed);
    const disposeDone = broker.dispose();
    h.spawns[1].exit(0);
    await disposeDone;
    expect(await disposedPromise).toBeNull();
    await disposedClosed;
  });

  it('returns null and closes both ends when sendRemotePort throws', async () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps);
    broker.attach(renderer());
    h.spawns[0].refuseRemotePort = true;
    expect(await broker.openRemotePort()).toBeNull();
  });
});

describe('broker setExternalRenderer (Mode 1 Remote Control)', () => {
  it('swaps live renderer to external connector, communicates bidirectionally, survives reloads & local CP crashes, and restores local CP with response drain', async () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });
    const win = renderer('main-win');

    // Start in Local mode.
    broker.attach(win);
    expect(broker.generation()).toBe(1);
    expect(win.received).toHaveLength(1);
    expect(h.spawns).toHaveLength(1);

    // Calling setExternalRenderer(null) while already local is a no-op.
    broker.setExternalRenderer(null);
    expect(broker.generation()).toBe(1);
    expect(win.received).toHaveLength(1);

    // Switch to Mode 1 Remote Control via ExternalRendererConnector.
    interface AttachedRecord {
      port: BrokerRpcPort;
      received: unknown[];
      onCloseCount: number;
      detachCount: number;
    }
    const attachments: AttachedRecord[] = [];
    const connector: ExternalRendererConnector = {
      attachPort(port: BrokerRpcPort): () => void {
        const rec: AttachedRecord = { port, received: [], onCloseCount: 0, detachCount: 0 };
        attachments.push(rec);
        const stopListening = port.listen({
          onMessage(data) {
            rec.received.push(data);
            port.postMessage({ kind: 'reply', echo: data });
          },
          onClose() {
            rec.onCloseCount += 1;
          },
        });
        return () => {
          rec.detachCount += 1;
          stopListening();
        };
      },
    };

    broker.setExternalRenderer(connector);
    expect(broker.generation()).toBe(2);
    expect(win.received).toHaveLength(2);
    expect(win.received[1].generation).toBe(2);
    expect(attachments).toHaveLength(1);

    // Bidirectional messaging between renderer's port2 and attached port1.
    const rendererPort1 = win.received[1].port;
    const replyPromise1 = nextMessage(rendererPort1);
    rendererPort1.postMessage({ kind: 'call', id: 1 });
    expect(await replyPromise1).toEqual({ kind: 'reply', echo: { kind: 'call', id: 1 } });
    expect(attachments[0].received).toEqual([{ kind: 'call', id: 1 }]);

    // Window reloads while in Mode 1: closing rendererPort1 fires onClose & detach immediately,
    // and broker.attach(win) hands a brand-new port to connector without touching local CP.
    rendererPort1.close();
    await waitFor(() => attachments[0].onCloseCount === 1 && attachments[0].detachCount === 1, 1_000, 'gen 1 detach');

    broker.attach(win);
    expect(broker.generation()).toBe(3);
    expect(win.received).toHaveLength(3);
    expect(attachments).toHaveLength(2);
    expect(attachments[1].port).not.toBe(attachments[0].port);
    expect(h.spawns[0].localPorts).toHaveLength(1);

    const rendererPort2 = win.received[2].port;
    const replyPromise2 = nextMessage(rendererPort2);
    rendererPort2.postMessage({ kind: 'call', id: 2 });
    expect(await replyPromise2).toEqual({ kind: 'reply', echo: { kind: 'call', id: 2 } });

    // Local Control Panel crashes while in Mode 1: respawns in background without hijacking remote renderer.
    h.spawns[0].exit(1);
    h.fire();
    expect(h.spawns).toHaveLength(2);
    expect(h.spawns[1].localPorts).toHaveLength(0);
    expect(win.received).toHaveLength(3);

    const replyPromise3 = nextMessage(rendererPort2);
    rendererPort2.postMessage({ kind: 'call', id: 3 });
    expect(await replyPromise3).toEqual({ kind: 'reply', echo: { kind: 'call', id: 3 } });

    // Switch back to Local mode while a local `/api/remote/connect` response is still draining:
    // the renderer gets BOTH the fresh local Control Panel port AND the authoritative final
    // response on the retiring port before the retiring connector closes it cleanly.
    const externalPortClosed = waitClose(rendererPort2);
    const finalReplyPromise = nextMessage(rendererPort2);
    broker.setExternalRenderer(null);
    expect(broker.generation()).toBe(4);
    expect(win.received).toHaveLength(4);
    expect(h.spawns[1].localPorts).toHaveLength(1);
    expect(attachments[1].detachCount).toBe(1);

    // Non-response events from the retiring connector are suppressed, while the final response crosses cleanly.
    attachments[1].port.postMessage({ kind: 'live', id: 9, event: { type: 'remote' } });
    attachments[1].port.postMessage({
      kind: 'response',
      id: 42,
      response: { ok: true, status: 200, body: { mode: 'local' } },
    });
    attachments[1].port.close();
    expect(await finalReplyPromise).toEqual({
      kind: 'response',
      id: 42,
      response: { ok: true, status: 200, body: { mode: 'local' } },
    });
    await externalPortClosed;

    const done = broker.dispose();
    h.spawns[1].exit(0);
    await done;
  });

  it('detaches and closes previous external attachment when replaced (once drained or capped) or when disposed', async () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps);
    const win = renderer('win');
    broker.attach(win);

    let detached1 = 0;
    let detached2 = 0;
    const connector1: ExternalRendererConnector = {
      attachPort(port: BrokerRpcPort): () => void {
        const stop = port.listen({ onMessage() {}, onClose() {} });
        return () => {
          detached1 += 1;
          stop();
        };
      },
    };
    const connector2: ExternalRendererConnector = {
      attachPort(port: BrokerRpcPort): () => void {
        const stop = port.listen({ onMessage() {}, onClose() {} });
        return () => {
          detached2 += 1;
          stop();
        };
      },
    };

    broker.setExternalRenderer(connector1);
    const firstExtPortClosed = waitClose(win.received[1].port);
    broker.setExternalRenderer(connector2);
    expect(detached1).toBe(1);
    expect(detached2).toBe(0);
    // Drain safety cap closes a retiring port whose connector never called close().
    h.fire();
    await firstExtPortClosed;

    const secondExtPortClosed = waitClose(win.received[2].port);
    const done = broker.dispose();
    h.spawns[0].exit(0);
    await done;
    await secondExtPortClosed;
    expect(detached2).toBe(1);
  });

  it('detaches old port immediately on abrupt renderer close and prevents late gen-1 RPC replies from reaching gen-2', async () => {
    const h = createHarness();
    const broker = createControlPanelBroker(h.deps);
    const win = renderer('reload-win');
    broker.attach(win);

    const attachedPorts: Array<{
      port: BrokerRpcPort;
      messages: unknown[];
      onCloseCount: number;
      detachCount: number;
    }> = [];

    const connector: ExternalRendererConnector = {
      attachPort(port: BrokerRpcPort): () => void {
        const record = { port, messages: [] as unknown[], onCloseCount: 0, detachCount: 0 };
        attachedPorts.push(record);
        const stop = port.listen({
          onMessage(data) {
            record.messages.push(data);
          },
          onClose() {
            record.onCloseCount += 1;
          },
        });
        return () => {
          record.detachCount += 1;
          stop();
        };
      },
    };

    broker.setExternalRenderer(connector);
    expect(attachedPorts).toHaveLength(1);
    const gen1Port = win.received[1].port;

    // Gen 1 starts pending RPC (id: 1) and subscription (id: 2), then crashes/closes abruptly.
    gen1Port.postMessage({ kind: 'call', id: 1, call: { method: 'GET', path: '/api/slow' } });
    gen1Port.postMessage({ kind: 'watch', id: 2, topic: 'live' });
    await waitFor(() => attachedPorts[0].messages.length === 2, 1_000, 'gen 1 messages received');

    gen1Port.close();
    await waitFor(
      () => attachedPorts[0].onCloseCount === 1 && attachedPorts[0].detachCount === 1,
      1_000,
      'gen 1 abrupt close cleanup',
    );

    // Reloaded renderer (gen 2) attaches and starts RPC IDs back from 1.
    broker.attach(win);
    expect(attachedPorts).toHaveLength(2);
    expect(attachedPorts[1].port).not.toBe(attachedPorts[0].port);

    const gen2Port = win.received[2].port;
    const gen2Received: unknown[] = [];
    gen2Port.on('message', (msg) => gen2Received.push(msg));
    gen2Port.postMessage({ kind: 'call', id: 1, call: { method: 'GET', path: '/api/gen2' } });
    await waitFor(() => attachedPorts[1].messages.length === 1, 1_000, 'gen 2 call received');

    // A late reply posted to gen 1's retired port MUST NEVER reach gen 2.
    attachedPorts[0].port.postMessage({
      kind: 'response',
      id: 1,
      response: { ok: true, status: 200, body: { stale: 'gen-1' } },
    });
    attachedPorts[1].port.postMessage({
      kind: 'response',
      id: 1,
      response: { ok: true, status: 200, body: { fresh: 'gen-2' } },
    });
    await waitFor(() => gen2Received.length >= 1, 1_000, 'gen 2 reply');
    await flush();

    expect(gen2Received).toEqual([
      {
        kind: 'response',
        id: 1,
        response: { ok: true, status: 200, body: { fresh: 'gen-2' } },
      },
    ]);

    const done = broker.dispose();
    h.spawns[0].exit(0);
    await done;
  });

  it('end-to-end with real createRemoteControlBridge: abrupt renderer close cancels/unsubscribes on Mac Studio, drops late gen-1 replies, keeps WS alive, and drains local switch-back cleanly', async () => {
    const tmpDir = await mkdtemp(join(tmpdir(), 'portato-broker-remote-e2e-'));
    extraCleanups.push(() => rm(tmpDir, { recursive: true, force: true }));
    const identity = await loadOrCreateHostIdentity(tmpDir, 'Mac Studio E2E');
    const deviceToken = 'broker-e2e-token';

    const studioRequests: RpcRequest[] = [];
    const studioSockets: RemoteWebSocket[] = [];
    let activeWsPort: ReturnType<typeof createWsRpcPort> | null = null;

    const server = https.createServer(createPqTlsServerOptions(identity));
    server.on('upgrade', (req, socket, head) => {
      const pq = verifyPqServerSocket(socket as tls.TLSSocket);
      if (!pq.ok) {
        rejectHttpUpgrade(socket, 426, pq.reason);
        return;
      }
      if (req.url !== '/remote/rpc' || req.headers.authorization !== `Bearer ${deviceToken}`) {
        rejectHttpUpgrade(socket, 401, 'Unauthorized');
        return;
      }
      const ws = acceptWebSocketUpgrade(req, socket, head, { pingIntervalMs: 0, pongTimeoutMs: 0 });
      if (ws === null) return;
      studioSockets.push(ws);
      const wsPort = createWsRpcPort(ws);
      activeWsPort = wsPort;
      const stopListening = wsPort.listen({
        onMessage(data) {
          studioRequests.push(data as RpcRequest);
        },
        onClose() {},
      });
      ws.once('close', () => {
        stopListening();
      });
    });

    const serverPort = await new Promise<number>((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        const addr = server.address() as AddressInfo;
        resolve(addr.port);
      });
    });
    extraCleanups.push(async () => {
      for (const ws of studioSockets) {
        ws.terminate();
      }
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        server.closeAllConnections();
      });
    });

    const h = createHarness();
    const broker = createControlPanelBroker(h.deps);
    const win = renderer('e2e-win');
    broker.attach(win);

    let localSwitchRequested = false;
    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: serverPort,
      certFingerprint256: identity.certFingerprint256,
      deviceToken,
      // No initial rendererPort — attached on demand by the broker connector!
      handleLocalRemoteCall: async (call: ApiCall): Promise<ApiResponse> => {
        if (call.method === 'POST' && call.path === '/api/remote/connect') {
          localSwitchRequested = true;
          // Mirror manager.ts: stop bridge and restore local renderer BEFORE returning 200!
          bridge.stop();
          broker.setExternalRenderer(null);
          return { ok: true, status: 200, body: { mode: 'local', switched: true } };
        }
        return { ok: true, status: 200, body: { localPath: call.path } };
      },
      wsOptions: { pingIntervalMs: 0, pongTimeoutMs: 0 },
    });
    extraCleanups.push(() => bridge.stop());

    await bridge.start();
    expect(studioSockets).toHaveLength(1);

    broker.setExternalRenderer({
      attachPort: (port) => bridge.attachRendererPort(port),
    });

    // Gen 1 renderer sends pending remote call (id: 1) + live watch (id: 2) + job subscribe (id: 3).
    const gen1Port = win.received[1].port;
    gen1Port.postMessage({ kind: 'call', id: 1, call: { method: 'GET', path: '/api/slow-gen1' } });
    gen1Port.postMessage({ kind: 'watch', id: 2, topic: 'live' });
    gen1Port.postMessage({ kind: 'subscribe', id: 3, jobId: 'job-gen1' });

    await waitFor(() => studioRequests.length === 3, 3_000, 'gen 1 RPC + subscriptions reaching Mac Studio');
    const gen1CallReq = studioRequests.find((r) => r.kind === 'call')!;
    const gen1WatchReq = studioRequests.find((r) => r.kind === 'watch')!;
    const gen1SubReq = studioRequests.find((r) => r.kind === 'subscribe')!;

    // Abrupt renderer close (crash / reload) while calls & subscriptions are active!
    gen1Port.close();

    // Mac Studio MUST immediately receive cancel for gen 1's call AND unsubscribe for both subscriptions!
    await waitFor(
      () =>
        studioRequests.some((r) => r.kind === 'cancel' && r.id === gen1CallReq.id) &&
        studioRequests.some((r) => r.kind === 'unsubscribe' && r.id === gen1WatchReq.id) &&
        studioRequests.some((r) => r.kind === 'unsubscribe' && r.id === gen1SubReq.id),
      3_000,
      'cancel + unsubscribe sent to Mac Studio on abrupt renderer close',
    );
    // Upstream PQ TLS WebSocket stays alive so reload reconnects instantaneously.
    expect(studioSockets).toHaveLength(1);
    expect(studioSockets[0].readyState).toBe('open');

    // While NO renderer is attached, Mac Studio emits stray events for the old subscriptions
    // AND a late response for gen 1's cancelled call — zero events may queue or leak!
    activeWsPort!.postMessage({
      kind: 'live',
      id: gen1WatchReq.id,
      event: { type: 'data', version: 101, traces: true, runtime: false },
    });
    activeWsPort!.postMessage({
      kind: 'event',
      id: gen1SubReq.id,
      event: { type: 'progress', pct: 50 },
    });
    activeWsPort!.postMessage({
      kind: 'response',
      id: gen1CallReq.id,
      response: { ok: true, status: 200, body: { stale: 'gen1-while-detached' } },
    });
    await flush();

    // Reloaded renderer (gen 2) attaches and starts fresh RPC IDs from 1!
    broker.attach(win);
    expect(studioSockets).toHaveLength(1);
    const gen2Port = win.received[2].port;
    const gen2Messages: unknown[] = [];
    gen2Port.on('message', (msg) => gen2Messages.push(msg));

    gen2Port.postMessage({ kind: 'call', id: 1, call: { method: 'GET', path: '/api/fresh-gen2' } });
    await waitFor(
      () => studioRequests.some((r) => r.kind === 'call' && r.call.path === '/api/fresh-gen2'),
      3_000,
      'gen 2 call reaching Mac Studio',
    );
    const gen2CallReq = studioRequests.find((r) => r.kind === 'call' && r.call.path === '/api/fresh-gen2')!;
    expect(gen2CallReq.id).not.toBe(gen1CallReq.id);

    // Even if Mac Studio sends another late reply for gen 1's remoteId BEFORE gen 2's reply,
    // gen 2 MUST receive ONLY its own response for local id: 1 (zero ID collision, zero queued stale events)!
    activeWsPort!.postMessage({
      kind: 'response',
      id: gen1CallReq.id,
      response: { ok: true, status: 200, body: { stale: 'gen1-late-collision-attempt' } },
    });
    activeWsPort!.postMessage({
      kind: 'response',
      id: gen2CallReq.id,
      response: { ok: true, status: 200, body: { fresh: 'gen2-ok' } },
    });

    await waitFor(() => gen2Messages.length >= 1, 3_000, 'gen 2 response delivered');
    await flush();
    expect(gen2Messages).toEqual([
      {
        kind: 'response',
        id: 1,
        response: { ok: true, status: 200, body: { fresh: 'gen2-ok' } },
      },
    ]);

    // Switch back to Local via POST /api/remote/connect { mode: 'local' } over gen 2's port:
    // renderer receives the new local CP port AND receives the 200 response on retiring gen2Port before it closes!
    const gen2Closed = waitClose(gen2Port);
    const switchReplyPromise = nextMessage(gen2Port);
    gen2Port.postMessage({
      kind: 'call',
      id: 5,
      call: { method: 'POST', path: '/api/remote/connect', body: { mode: 'local' } },
    });

    const switchReply = await switchReplyPromise;
    await gen2Closed;
    expect(localSwitchRequested).toBe(true);
    expect(switchReply).toEqual({
      kind: 'response',
      id: 5,
      response: { ok: true, status: 200, body: { mode: 'local', switched: true } },
    });
    expect(win.received).toHaveLength(4);
    expect(h.spawns[0].localPorts).toHaveLength(2);

    const done = broker.dispose();
    h.spawns[0].exit(0);
    await done;
  });

  it('Round-4 Fix 4: calling setExternalRenderer(freshConnector) inside bridge onReconnected mints generation + 1 and skips replaying retired subscriptions', async () => {
    const tmpDir = await mkdtemp(join(tmpdir(), 'portato-broker-reconnect-'));
    extraCleanups.push(() => rm(tmpDir, { recursive: true, force: true }));
    const identity = await loadOrCreateHostIdentity(tmpDir, 'Mac Studio Reconnect');
    const deviceToken = 'broker-reconnect-token';

    let acceptUpgrades = true;
    const studioSockets: RemoteWebSocket[] = [];
    const requestsPerWs: RpcRequest[][] = [];

    const server = https.createServer(createPqTlsServerOptions(identity));
    server.on('upgrade', (req, socket, head) => {
      const pq = verifyPqServerSocket(socket as tls.TLSSocket);
      if (!pq.ok) {
        rejectHttpUpgrade(socket, 426, pq.reason);
        return;
      }
      if (!acceptUpgrades) {
        rejectHttpUpgrade(socket, 503, 'Temporarily offline');
        return;
      }
      if (req.url !== '/remote/rpc' || req.headers.authorization !== `Bearer ${deviceToken}`) {
        rejectHttpUpgrade(socket, 401, 'Unauthorized');
        return;
      }
      const ws = acceptWebSocketUpgrade(req, socket, head, { pingIntervalMs: 0, pongTimeoutMs: 0 });
      if (ws === null) return;
      const wsIndex = studioSockets.length;
      studioSockets.push(ws);
      const wsRequests: RpcRequest[] = [];
      requestsPerWs.push(wsRequests);
      const wsPort = createWsRpcPort(ws);
      const stopListening = wsPort.listen({
        onMessage(data) {
          const reqMsg = data as RpcRequest;
          wsRequests.push(reqMsg);
          if (reqMsg.kind === 'call') {
            wsPort.postMessage({
              kind: 'response',
              id: reqMsg.id,
              response: { ok: true, status: 200, body: { wsIndex, path: reqMsg.call.path } },
            });
          }
        },
        onClose() {},
      });
      ws.once('close', () => {
        stopListening();
      });
    });

    const serverPort = await new Promise<number>((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        resolve((server.address() as AddressInfo).port);
      });
    });
    extraCleanups.push(async () => {
      for (const ws of studioSockets) ws.terminate();
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        server.closeAllConnections();
      });
    });

    const h = createHarness();
    const broker = createControlPanelBroker(h.deps);
    const win = renderer('reconnect-win');
    broker.attach(win);
    expect(broker.generation()).toBe(1);

    const makeConnector = (): ExternalRendererConnector => ({
      attachPort: (port) => bridge.attachRendererPort(port),
    });

    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: serverPort,
      certFingerprint256: identity.certFingerprint256,
      deviceToken,
      handleLocalRemoteCall: async () => ({ ok: true, status: 200, body: {} }),
      reconnectBaseMs: 25,
      reconnectMaxMs: 50,
      wsOptions: { pingIntervalMs: 0, pongTimeoutMs: 0 },
      onReconnected: () => {
        broker.setExternalRenderer(makeConnector());
      },
    });
    extraCleanups.push(() => bridge.stop());

    await bridge.start();
    broker.setExternalRenderer(makeConnector());
    expect(broker.generation()).toBe(2);
    expect(win.received).toHaveLength(2);
    expect(win.received[1].generation).toBe(2);

    // Open a watch subscription on gen 2's port.
    const gen2Port = win.received[1].port;
    const gen2Closed = waitClose(gen2Port);
    gen2Port.postMessage({ kind: 'watch', id: 7, topic: 'live' });
    await waitFor(() => requestsPerWs[0].some((r) => r.kind === 'watch'), 3_000, 'initial watch on WS #0');

    // Drop WS #0, then bring server back -> bridge auto-reconnects to WS #1 and bumps broker generation to 3!
    acceptUpgrades = false;
    studioSockets[0].terminate();
    await flush();
    acceptUpgrades = true;

    await waitFor(
      () => studioSockets.length === 2 && broker.generation() === 3 && win.received.length === 3,
      3_000,
      'broker generation incremented on WS reconnect',
    );
    await gen2Closed;
    expect(win.received[2].generation).toBe(3);

    // Retired gen-2 watch MUST NOT be replayed onto WS #1!
    await flush();
    expect(requestsPerWs[1].some((r) => r.kind === 'watch')).toBe(false);

    // Gen 3's fresh port talks to WS #1 cleanly!
    const gen3Port = win.received[2].port;
    const replyPromise = nextMessage(gen3Port);
    gen3Port.postMessage({ kind: 'call', id: 1, call: { method: 'GET', path: '/api/after-reconnect' } });
    expect(await replyPromise).toEqual({
      kind: 'response',
      id: 1,
      response: { ok: true, status: 200, body: { wsIndex: 1, path: '/api/after-reconnect' } },
    });

    const done = broker.dispose();
    h.spawns[0].exit(0);
    await done;
  });
});
