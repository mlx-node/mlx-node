import { createDecipheriv, randomBytes } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import net, { type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

import type {
  ApiCall,
  ApiResponse,
  CloudflareAddressResponse,
  IncomingPairRequest,
  LiveEvent,
  Notice,
  OutgoingPairRequest,
  PairingSessionInfo,
  HostSharingMode,
  RemoteState,
  RpcPort,
  RuntimeLive,
  RuntimeSeries,
  SavedRemoteHost,
} from '@mlx-node/dashboard';
import {
  publishDesktopEndpoint,
  readDesktopEndpoint,
  type DesktopEndpoint,
} from '@mlx-node/server/host/desktop-endpoint';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { createRemoteScopedRuntime } from '../../dashboard/src/remote/scope.js';
import { isRemoteState } from '../../dashboard/src/remote/types.js';
import { createRpcClient } from '../../dashboard/src/rpc/client.js';
import { serveRuntimeOverPort, type RpcRuntime } from '../../dashboard/src/rpc/host.js';
import { createDashboardRuntime } from '../../dashboard/src/runtime.js';
import { CLOUDFLARE_REVOKE_ENDPOINT } from '../src/remote/cloudflare/oauth.js';
import {
  fetchRemoteHostInfo,
  PAIR_REQUEST_SECRET_HEADER,
  requestOverPqTls,
  type PairCompletionResult,
  type RemotePingResult,
} from '../src/remote/gateway.js';
import {
  createPairedRpcPorts,
  createRemoteManager,
  dispatchLocalRemoteCall,
  type ExternalRendererConnector,
  type RemoteManager,
  type RemoteManagerOptions,
} from '../src/remote/manager.js';
import {
  MDNS_PORT,
  MdnsAdvertiser,
  type LocalLanAddresses,
  type MdnsMessageHandler,
  type MdnsSocket,
} from '../src/remote/mdns.js';
import {
  computePairingPinProof,
  createPqTlsServerOptions,
  loadOrCreateHostIdentity,
  PQ_TLS_GROUP,
} from '../src/remote/pq-tls.js';
import { PUSH_ENDPOINT } from '../src/remote/push.js';
import { newRelayKey, type RelayEndpoint } from '../src/remote/relay/address.js';
import { connectRelaySocket, RelayConnectError, type RelaySocketConnector } from '../src/remote/relay/connect.js';
import { connectDirectTcp } from '../src/remote/relay/dialer.js';
import {
  atomicWritePrivateFile,
  encodePairingCode,
  openRemoteStore,
  parsePairingCode,
  type SecretBox,
} from '../src/remote/store.js';
import type { WsOptions } from '../src/remote/ws.js';
import { createFakeCloudflare, FAKE_ACCOUNT, FAKE_API_BASE } from './fixtures/cloudflare-api.js';
import { startFakeRelay } from './fixtures/relay-harness.js';

const NO_KEEPALIVE: WsOptions = { pingIntervalMs: 0, pongTimeoutMs: 0 };

/** Every host ping the manager sends, so a test can wait for its reply to be handled. */
const pings = vi.hoisted(() => ({
  calls: [] as Array<{ port: number; token: string; settled: Promise<void> }>,
  /** When set, the next ping waits for it and then fails, like a ping the dropped link cut off. */
  cutNext: null as Promise<void> | null,
  /** When set, answers every ping in place of the host. */
  answer: null as (() => Promise<RemotePingResult>) | null,
}));

/** When set, changes the host's pair reply before the manager reads it. */
const pairs = vi.hoisted(() => ({
  edit: null as ((result: PairCompletionResult) => PairCompletionResult) | null,
}));

vi.mock('../src/remote/gateway.js', async (importActual) => {
  const actual = await importActual<typeof import('../src/remote/gateway.js')>();
  return {
    ...actual,
    pingRemoteHost: (opts: Parameters<typeof actual.pingRemoteHost>[0]) => {
      const cut = pings.cutNext;
      pings.cutNext = null;
      const reply: ReturnType<typeof actual.pingRemoteHost> =
        pings.answer !== null
          ? pings.answer()
          : cut === null
            ? actual.pingRemoteHost(opts)
            : cut.then(() => {
                throw new Error('The ping timed out.');
              });
      pings.calls.push({
        port: opts.port,
        token: opts.deviceToken,
        settled: reply.then(
          () => undefined,
          () => undefined,
        ),
      });
      return reply;
    },
    pairWithRemoteHost: async (opts: Parameters<typeof actual.pairWithRemoteHost>[0]) => {
      const result = await actual.pairWithRemoteHost(opts);
      return pairs.edit === null ? result : pairs.edit(result);
    },
  };
});

const cleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  vi.useRealTimers();
  while (cleanups.length > 0) {
    const fn = cleanups.pop();
    try {
      await fn?.();
    } catch {
      // Ignore secondary cleanup errors.
    }
  }
});

// ---------------------------------------------------------------------------
// Test Helpers
// ---------------------------------------------------------------------------

async function makeTempDir(prefix = 'portato-remote-mgr-'): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  cleanups.push(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

/** Deterministic encrypted SecretBox verifying tokens are encrypted at rest. */
function createTestSecretBox(keyByte = 0x5a): SecretBox {
  return {
    isAvailable(): boolean {
      return true;
    },
    isOsBacked(): boolean {
      return true;
    },
    encrypt(plaintext: string): Buffer {
      const raw = Buffer.from(plaintext, 'utf8');
      const out = Buffer.allocUnsafe(raw.length);
      for (let i = 0; i < raw.length; i += 1) {
        out[i] = raw[i]! ^ keyByte;
      }
      return out;
    },
    decrypt(ciphertext: Buffer): string {
      const out = Buffer.allocUnsafe(ciphertext.length);
      for (let i = 0; i < ciphertext.length; i += 1) {
        out[i] = ciphertext[i]! ^ keyByte;
      }
      return out.toString('utf8');
    },
  };
}

interface MockMdnsBus {
  createSocketFactory(peerAddress?: string): () => Promise<MdnsSocket>;
}

function createMockMdnsBus(): MockMdnsBus {
  const endpoints = new Set<{
    address: string;
    handlers: Set<MdnsMessageHandler>;
    closed: boolean;
  }>();
  let nextOctet = 10;

  const deliver = (buf: Buffer, fromAddress: string): void => {
    const copy = Buffer.from(buf);
    for (const ep of Array.from(endpoints)) {
      if (ep.closed) continue;
      for (const cb of Array.from(ep.handlers)) {
        cb(copy, { address: fromAddress, port: MDNS_PORT });
      }
    }
  };

  return {
    createSocketFactory(peerAddress?: string): () => Promise<MdnsSocket> {
      return async () => {
        const address = peerAddress ?? `192.168.1.${String(nextOctet++)}`;
        const endpoint = {
          address,
          handlers: new Set<MdnsMessageHandler>(),
          closed: false,
        };
        endpoints.add(endpoint);

        return {
          send(buf: Buffer): void {
            if (endpoint.closed) return;
            deliver(buf, address);
          },
          onMessage(cb: MdnsMessageHandler): () => void {
            endpoint.handlers.add(cb);
            return () => {
              endpoint.handlers.delete(cb);
            };
          },
          async close(): Promise<void> {
            endpoint.closed = true;
            endpoint.handlers.clear();
            endpoints.delete(endpoint);
          },
        };
      };
    },
  };
}

/**
 * Real event-loop turns until `predicate` holds: socket I/O runs, fake timers stay where they are. The deadline is on
 * the one clock no test here fakes.
 */
async function waitFor(predicate: () => boolean, timeoutMs = 5_000, label = 'condition'): Promise<void> {
  const deadline = process.hrtime.bigint() + BigInt(timeoutMs) * 1_000_000n;
  while (!predicate()) {
    if (process.hrtime.bigint() > deadline) {
      throw new Error(`Timed out waiting for ${label} after ${String(timeoutMs)} ms`);
    }
    await new Promise((resolve) => setImmediate(resolve));
  }
}

/** Fires the Mode 1 bridge's pending backoff once; the reconnect it starts runs over real I/O. */
async function fireReconnectBackoff(peer: TestPeerHarness, reconnectMaxMs: number): Promise<void> {
  await waitFor(() => peer.manager.getState().active.status === 'reconnecting', 3_000, 'the reconnect backoff');
  await vi.advanceTimersByTimeAsync(reconnectMaxMs);
}

function httpRequest(
  url: string,
  opts: { method?: string; headers?: Record<string, string>; body?: string } = {},
): Promise<{ status: number; headers: http.IncomingHttpHeaders; body: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(url);
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port),
        path: `${parsed.pathname}${parsed.search}`,
        method: opts.method ?? 'GET',
        headers: opts.headers,
        agent: false,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk: Buffer) => chunks.push(chunk));
        res.on('end', () => {
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString('utf8'),
          });
        });
        res.on('error', reject);
      },
    );
    req.on('error', reject);
    if (opts.body !== undefined) {
      req.write(opts.body);
    }
    req.end();
  });
}

interface MockSidecar {
  url: string;
  port: number;
  authToken: string;
  receivedHeaders: http.IncomingHttpHeaders[];
  receivedPaths: string[];
  close(): Promise<void>;
}

async function createMockSidecar(
  options: {
    authToken?: string;
    authHeader?: 'x-api-key' | 'authorization';
    models?: Array<{ id: string; model_family?: string }>;
    label?: string;
  } = {},
): Promise<MockSidecar> {
  const authToken = options.authToken ?? 'studio-sidecar-secret';
  const authHeader = options.authHeader ?? 'x-api-key';
  const models = options.models ?? [
    { id: 'Qwen/Qwen3-32B-4bit', model_family: 'qwen3' },
    { id: 'Gemma-3-27B-4bit', model_family: 'gemma3' },
  ];
  const label = options.label ?? 'mac-studio-sidecar';
  const receivedHeaders: http.IncomingHttpHeaders[] = [];
  const receivedPaths: string[] = [];

  const server = http.createServer((req, res) => {
    const reqUrl = req.url ?? '/';
    receivedHeaders.push({ ...req.headers });
    receivedPaths.push(reqUrl);

    if (reqUrl === '/health' || reqUrl === '/v1/health') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok', label }));
      return;
    }

    if (authToken.length > 0) {
      const valid =
        authHeader === 'x-api-key'
          ? req.headers['x-api-key'] === authToken
          : req.headers.authorization === `Bearer ${authToken}`;
      if (!valid) {
        res.writeHead(401, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Unauthorized sidecar request' } }));
        return;
      }
    }

    if (reqUrl === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: models }));
      return;
    }

    if (reqUrl === '/v1/messages' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      req.on('data', (chunk: Buffer) => chunks.push(chunk));
      req.on('end', () => {
        const raw = Buffer.concat(chunks).toString('utf8');
        let parsed: Record<string, unknown> = {};
        try {
          parsed = JSON.parse(raw) as Record<string, unknown>;
        } catch {
          // ignore
        }
        if (parsed.stream === true) {
          res.writeHead(200, {
            'content-type': 'text/event-stream; charset=utf-8',
            'cache-control': 'no-cache',
          });
          res.write(`data: ${JSON.stringify({ type: 'delta', text: 'hello ', from: label })}\n\n`);
          res.write(`data: ${JSON.stringify({ type: 'delta', text: 'world', from: label })}\n\n`);
          res.end('data: [DONE]\n\n');
          return;
        }
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({
            id: 'msg_test_1',
            model: parsed.model ?? models[0]!.id,
            content: [{ type: 'text', text: `answered-by:${label}` }],
          }),
        );
      });
      return;
    }

    res.writeHead(404, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: { message: `Not found: ${reqUrl}` } }));
  });

  const port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address() as AddressInfo;
      resolve(addr.port);
    });
  });

  const close = (): Promise<void> =>
    new Promise<void>((resolve) => {
      if (!server.listening) {
        resolve();
        return;
      }
      server.close(() => resolve());
      if (typeof server.closeAllConnections === 'function') {
        server.closeAllConnections();
      }
    });
  cleanups.push(close);

  return {
    url: `http://127.0.0.1:${String(port)}`,
    port,
    authToken,
    receivedHeaders,
    receivedPaths,
    close,
  };
}

interface TestPeerHarness {
  manager: RemoteManager;
  remoteDir: string;
  secretBox: SecretBox;
  states: RemoteState[];
  sharingEvents: boolean[];
  engineModeEvents: boolean[];
  publishedEndpoints: DesktopEndpoint[];
  unpublishedCount: () => number;
  attachedRendererPorts: RpcPort[];
  attachedRendererConnectors: ExternalRendererConnector[];
  restoreCount: () => number;
  studioCalls: ApiCall[];
  studioLiveListeners: Set<(event: LiveEvent) => void>;
  setLanAddresses: (next: LocalLanAddresses) => void;
}

async function createPeerHarness(
  name: string,
  bus: MockMdnsBus,
  overrides: Partial<RemoteManagerOptions> & {
    remoteDir?: string;
    secretBox?: SecretBox;
    lanAddresses?: LocalLanAddresses;
    studioCallHandler?: (call: ApiCall) => Promise<ApiResponse>;
  } = {},
): Promise<TestPeerHarness> {
  const remoteDir = overrides.remoteDir ?? (await makeTempDir(`portato-${name.toLowerCase().replace(/\s+/g, '-')}-`));
  const secretBox = overrides.secretBox ?? createTestSecretBox();
  const states: RemoteState[] = [];
  const sharingEvents: boolean[] = [];
  const engineModeEvents: boolean[] = [];
  const publishedEndpoints: DesktopEndpoint[] = [];
  const attachedRendererPorts: RpcPort[] = [];
  const attachedRendererConnectors: ExternalRendererConnector[] = [];
  const studioCalls: ApiCall[] = [];
  const studioLiveListeners = new Set<(event: LiveEvent) => void>();

  let unpublishCount = 0;
  let currentPublishedEndpoint: DesktopEndpoint | null = null;
  let restoreCalls = 0;
  let activeRendererDetach: (() => void) | null = null;
  let lanAddresses: LocalLanAddresses = overrides.lanAddresses ?? { ipv4: ['127.0.0.1'], ipv6: [] };

  const runtime: RpcRuntime = {
    async call(call: ApiCall): Promise<ApiResponse> {
      // The gateway asks this at a time of its own, so it is not one of the calls that a test counts.
      const isUiQuestion = call.path === '/api/chat/ui';
      if (!isUiQuestion) studioCalls.push(call);
      if (overrides.studioCallHandler !== undefined) {
        return await overrides.studioCallHandler(call);
      }
      if (isUiQuestion) return { ok: true, status: 200, body: { available: false } };
      if (call.path.startsWith('/api/remote/fs')) {
        return {
          ok: true,
          status: 200,
          body: {
            path: '/Users/studio/projects',
            parent: '/Users/studio',
            home: '/Users/studio',
            entries: [
              { name: 'mlx-node', path: '/Users/studio/projects/mlx-node', isDirectory: true, isGitRepo: true },
            ],
          },
        };
      }
      return {
        ok: true,
        status: 200,
        body: { host: name, method: call.method, path: call.path },
      };
    },
    subscribe(): () => void {
      return () => {};
    },
    watchLive(listener: (event: LiveEvent) => void): () => void {
      studioLiveListeners.add(listener);
      return () => {
        studioLiveListeners.delete(listener);
      };
    },
  };

  const manager = createRemoteManager({
    remoteDir,
    secretBox,
    bindHost: '127.0.0.1',
    gatewayPortOverride: 0,
    deviceName: name,
    deviceKind: 'mac',
    mdnsSocketFactory: bus.createSocketFactory(),
    getLanAddresses: () => lanAddresses,
    mdnsGoodbyeDelayMs: 0,
    mdnsQueryIntervalMs: 0,
    mdnsSweepIntervalMs: 0,
    healthIntervalMs: 0,
    reconnectBaseMs: 40,
    reconnectMaxMs: 120,
    wsOptions: NO_KEEPALIVE,
    getInferenceTarget: () => null,
    openHostControlPort: async () => {
      const [gatewayEnd, runtimeEnd] = createPairedRpcPorts();
      const disposeRuntime = serveRuntimeOverPort(runtime, runtimeEnd);
      cleanups.push(() => {
        disposeRuntime();
        runtimeEnd.close();
        gatewayEnd.close();
      });
      return gatewayEnd;
    },
    attachRemoteControlRenderer: (connector) => {
      attachedRendererConnectors.push(connector);
      activeRendererDetach?.();
      const [bridgeEnd, clientEnd] = createPairedRpcPorts();
      const detach = connector.attachPort(bridgeEnd);
      activeRendererDetach = detach;
      attachedRendererPorts.push(clientEnd);
      cleanups.push(() => {
        detach();
        clientEnd.close();
        bridgeEnd.close();
      });
    },
    restoreLocalRenderer: () => {
      activeRendererDetach?.();
      activeRendererDetach = null;
      restoreCalls += 1;
    },
    onRemoteEngineModeChange: (active) => {
      engineModeEvents.push(active);
    },
    onHostSharingChange: (running) => {
      sharingEvents.push(running);
    },
    onStateChange: (state) => {
      states.push(state);
    },
    publishEndpoint: async (ep) => {
      publishedEndpoints.push(ep);
      currentPublishedEndpoint = ep;
      return async () => {
        if (
          currentPublishedEndpoint !== null &&
          currentPublishedEndpoint.token === ep.token &&
          currentPublishedEndpoint.pid === ep.pid
        ) {
          currentPublishedEndpoint = null;
          unpublishCount += 1;
        }
      };
    },
    ...overrides,
  });

  cleanups.push(() => manager.dispose());
  await manager.init();

  return {
    manager,
    remoteDir,
    secretBox,
    states,
    sharingEvents,
    engineModeEvents,
    publishedEndpoints,
    unpublishedCount: () => unpublishCount,
    attachedRendererPorts,
    attachedRendererConnectors,
    restoreCount: () => restoreCalls,
    studioCalls,
    studioLiveListeners,
    setLanAddresses: (next) => {
      lanAddresses = next;
    },
  };
}

/**
 * Block atomic `rename(tmp, config.json)` with `EISDIR` by swapping `config.json`
 * with a directory; returns a restore function that puts the original file back.
 */
async function blockConfigWrites(remoteDir: string): Promise<() => Promise<void>> {
  const configPath = join(remoteDir, 'config.json');
  const backupPath = join(remoteDir, 'config.json.bak');
  let hadConfig = false;
  try {
    await rename(configPath, backupPath);
    hadConfig = true;
  } catch {
    hadConfig = false;
  }
  await mkdir(configPath);
  let restored = false;
  return async () => {
    if (restored) return;
    restored = true;
    await rm(configPath, { recursive: true, force: true });
    if (hadConfig) {
      await rename(backupPath, configPath).catch(() => {});
    }
  };
}

// ===========================================================================
// 1. Discovery, Pairing (PIN + Pairing Code), and Host Sharing Lifecycle
// ===========================================================================

describe('RemoteManager: Mac Studio (Host) <-> MacBook Air (Client)', () => {
  it('discovers Mac Studio over mDNS and pairs via discovered host + 6-digit PIN and via pairingCode', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);

    expect(isRemoteState(studio.manager.getState())).toBe(true);
    expect(isRemoteState(air.manager.getState())).toBe(true);
    expect(studio.manager.getState().host.running).toBe(false);
    expect(air.manager.getState().discovering).toBe(true);

    // 1. Mac Studio enables Host Mode ('control')
    const enableRes = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control', advertiseMdns: true },
    });
    expect(enableRes.ok).toBe(true);
    expect(studio.sharingEvents).toEqual([true]);

    const studioState = studio.manager.getState();
    expect(isRemoteState(studioState)).toBe(true);
    expect(studioState.host.running).toBe(true);
    expect(studioState.host.mode).toBe('control');
    expect(studioState.host.boundPort).toBeGreaterThan(0);
    expect(studioState.host.pqGroup).toBe(PQ_TLS_GROUP);
    expect(studioState.host.identityAlgorithm).toBe('ML-DSA-65');

    // 2. MacBook Air discovers Mac Studio automatically over mDNS
    await waitFor(
      () => air.manager.getState().discovered.some((p) => p.hostId === studioState.host.hostId),
      3_000,
      'mDNS discovery of Mac Studio',
    );
    const discovered = air.manager.getState().discovered.find((p) => p.hostId === studioState.host.hostId)!;
    expect(discovered.name).toBe('Mac Studio');
    expect(discovered.port).toBe(studioState.host.boundPort);
    expect(discovered.addresses).toEqual(['127.0.0.1']);
    expect(discovered.capabilities).toEqual(['inference', 'control']);
    expect(discovered.deviceKind).toBe('mac');
    expect(discovered.pairingOpen).toBe(false);

    // 3. Mac Studio starts pairing ('control') -> mDNS updates pairingOpen: true
    const startPairRes = await studio.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'control' },
    });
    expect(startPairRes.ok).toBe(true);
    const pairing = (startPairRes as { ok: true; body: PairingSessionInfo }).body;
    expect(pairing.pin).toMatch(/^\d{6}$/);
    expect(pairing.shortCode).toBe(studioState.host.shortCode);
    expect(pairing.pairingCode.startsWith('portato-pair-v1:')).toBe(true);

    await waitFor(
      () => air.manager.getState().discovered.find((p) => p.hostId === studioState.host.hostId)?.pairingOpen === true,
      3_000,
      'mDNS pairingOpen=true update',
    );

    // 4. MacBook Air pairs using discovered host + PIN + shortCode
    const pairRes = await air.manager.handleAction({
      action: 'pair-host',
      payload: {
        host: discovered.addresses[0]!,
        port: discovered.port,
        pin: pairing.pin,
        expectedShortCode: pairing.shortCode,
      },
    });
    expect(pairRes.ok).toBe(true);
    const savedHost = (pairRes as { ok: true; body: SavedRemoteHost }).body;
    expect(savedHost.hostId).toBe(studioState.host.hostId);
    expect(savedHost.name).toBe('Mac Studio');
    expect(savedHost.kind).toBe('portato');
    expect(savedHost.pqVerified).toBe(true);
    expect(savedHost.scope).toBe('control');
    expect(savedHost.certFingerprint256).toBe(studioState.host.certFingerprint256);
    expect(savedHost.shortCode).toBe(studioState.host.shortCode);

    // Mac Studio immediately clears the consumed PIN and lists MacBook Air in devices
    expect(studio.manager.getState().host.activePairing).toBeNull();
    expect(studio.manager.getState().host.devices).toHaveLength(1);
    expect(studio.manager.getState().host.devices[0]!.name).toBe('MacBook Air');
    expect(studio.manager.getState().host.devices[0]!.scope).toBe('control');

    await waitFor(
      () => air.manager.getState().discovered.find((p) => p.hostId === studioState.host.hostId)?.pairingOpen === false,
      3_000,
      'mDNS pairingOpen=false after PIN consumed',
    );

    // 5. Pair a second client (iPad/MacBook Pro) using the copyable `pairingCode` string
    const startPair2 = await studio.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'inference' },
    });
    expect(startPair2.ok).toBe(true);
    const pairing2 = (startPair2 as { ok: true; body: PairingSessionInfo }).body;

    const pro = await createPeerHarness('MacBook Pro', bus);
    const codePairRes = await pro.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: pairing2.pairingCode },
    });
    expect(codePairRes.ok).toBe(true);
    const savedByCode = (codePairRes as { ok: true; body: SavedRemoteHost }).body;
    expect(savedByCode.hostId).toBe(studioState.host.hostId);
    expect(savedByCode.scope).toBe('inference');
    expect(savedByCode.pqVerified).toBe(true);
    expect(studio.manager.getState().host.devices).toHaveLength(2);

    // 6. Inference-only host mode rejects 'control' pairing scope with 400 E_BAD_REQUEST
    await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'inference' },
    });
    const forbiddenScope = await studio.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'control' },
    });
    expect(forbiddenScope.ok).toBe(false);
    if (!forbiddenScope.ok) {
      expect(forbiddenScope.code).toBe('E_BAD_REQUEST');
      expect(forbiddenScope.status).toBe(400);
    }

    // 7. Turning host sharing off notifies onHostSharingChange(false)
    await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'off' },
    });
    expect(studio.manager.getState().host.running).toBe(false);
    expect(studio.sharingEvents).toEqual([true, false]);
  });

  it("names the host's device kind: over mDNS, in the pair reply, and from a ping when the saved host has none", async () => {
    const bus = createMockMdnsBus();
    const spark = await createPeerHarness('Spark', bus, { deviceKind: 'rtx-spark' });
    const air = await createPeerHarness('MacBook Air', bus);
    expect(spark.manager.getState().deviceKind).toBe('rtx-spark');
    expect(air.manager.getState().deviceKind).toBe('mac');

    await spark.manager.handleAction({ action: 'update-host', payload: { mode: 'control', advertiseMdns: true } });
    const sparkHostId = spark.manager.getState().host.hostId;
    await waitFor(
      () => air.manager.getState().discovered.some((p) => p.hostId === sparkHostId),
      3_000,
      'mDNS discovery of the RTX Spark',
    );
    expect(air.manager.getState().discovered.find((p) => p.hostId === sparkHostId)?.deviceKind).toBe('rtx-spark');

    const started = await spark.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (started as { ok: true; body: PairingSessionInfo }).body;
    const paired = await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    expect(paired.ok).toBe(true);
    expect((paired as { ok: true; body: SavedRemoteHost }).body.deviceKind).toBe('rtx-spark');
    expect(air.manager.getState().savedHosts.find((h) => h.hostId === sparkHostId)?.deviceKind).toBe('rtx-spark');

    // A host saved before it sent its kind: the next time it is nearby, the pinned ping fills the kind in.
    await air.manager.dispose();
    const configPath = join(air.remoteDir, 'config.json');
    const config = JSON.parse(await readFile(configPath, 'utf8')) as { savedHosts: Array<Record<string, unknown>> };
    for (const host of config.savedHosts) delete host.deviceKind;
    await writeFile(configPath, JSON.stringify(config));
    const airRestarted = await createPeerHarness('MacBook Air', bus, {
      remoteDir: air.remoteDir,
      secretBox: air.secretBox,
    });
    await waitFor(
      () =>
        airRestarted.manager.getState().savedHosts.find((h) => h.hostId === sparkHostId)?.deviceKind === 'rtx-spark',
      3_000,
      'saved host kind from the ping reply',
    );
  });

  // =========================================================================
  // 2. Mode 2 (Remote Engine) End-to-End over PQ TLS X25519MLKEM768
  // =========================================================================

  it('runs Mode 2 (Remote Engine) end-to-end over PQ TLS and auto-resumes on restart', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ authToken: 'studio-secret-xyz' });

    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
    });
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'inference', advertiseMdns: true } });
    const studioHostId = studio.manager.getState().host.hostId;
    const studioPort = studio.manager.getState().host.boundPort!;

    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    expect(pairStart.ok).toBe(true);
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;

    const paired = await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    expect(paired.ok).toBe(true);

    // Connect MacBook Air in Mode 2 (remote-engine)
    const eventOrder: string[] = [];
    const airStateBefore = air.manager.getState();
    expect(airStateBefore.active.mode).toBe('local');
    expect(air.manager.getRemoteEngineSnapshot()).toBeNull();

    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);
    expect(air.engineModeEvents).toEqual([true]);

    const airState = air.manager.getState();
    expect(isRemoteState(airState)).toBe(true);
    expect(airState.isRemoteSession).toBe(false);
    expect(airState.active.mode).toBe('remote-engine');
    expect(airState.active.status).toBe('connected');
    expect(airState.active.hostId).toBe(studioHostId);
    expect(airState.active.hostName).toBe('Mac Studio');
    expect(airState.active.hostAddress).toBe(`127.0.0.1:${String(studioPort)}`);
    expect(airState.active.pqGroup).toBe(PQ_TLS_GROUP);
    expect(airState.active.localProxyUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);

    const engineSnap = air.manager.getRemoteEngineSnapshot();
    expect(engineSnap).not.toBeNull();
    expect(engineSnap!.active).toBe(true);
    expect(engineSnap!.status).toBe('connected');
    expect(engineSnap!.pqGroup).toBe(PQ_TLS_GROUP);
    expect(engineSnap!.modelsCount).toBe(2);
    expect(engineSnap!.localUrl).toBe(airState.active.localProxyUrl);
    expect(engineSnap!.localToken).toBeTruthy();
    expect(air.publishedEndpoints).toHaveLength(2);
    expect(air.publishedEndpoints.at(-1)!.models.map((m) => m.name)).toEqual([
      'Qwen/Qwen3-32B-4bit',
      'Gemma-3-27B-4bit',
    ]);

    // Call MacBook Air's loopback proxy -> /v1/models
    const modelsRes = await httpRequest(`${engineSnap!.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${engineSnap!.localToken!}` },
    });
    expect(modelsRes.status).toBe(200);
    const modelsJson = JSON.parse(modelsRes.body) as { data: Array<{ id: string }> };
    expect(modelsJson.data.map((m) => m.id)).toEqual(['Qwen/Qwen3-32B-4bit', 'Gemma-3-27B-4bit']);

    // Call MacBook Air's loopback proxy -> /v1/messages (streaming SSE)
    const streamRes = await httpRequest(`${engineSnap!.localUrl!}/v1/messages`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${engineSnap!.localToken!}`,
        'content-type': 'application/json',
      },
      body: JSON.stringify({ model: 'Qwen/Qwen3-32B-4bit', stream: true, messages: [] }),
    });
    expect(streamRes.status).toBe(200);
    expect(streamRes.body).toContain('hello ');
    expect(streamRes.body).toContain('world');
    expect(streamRes.body).toContain('[DONE]');

    // Verify sidecar received swapped x-api-key and NEVER MacBook Air's local proxy token
    const lastHeaders = sidecar.receivedHeaders.at(-1)!;
    expect(lastHeaders['x-api-key']).toBe('studio-secret-xyz');
    expect(lastHeaders.authorization).toBeUndefined();
    expect(JSON.stringify(lastHeaders)).not.toContain(engineSnap!.localToken!);

    // Verify boot auto-resume of Mode 2 (remote-engine) after restart
    await air.manager.dispose();
    const airRestarted = await createPeerHarness('MacBook Air', bus, {
      remoteDir: air.remoteDir,
      secretBox: air.secretBox,
      onRemoteEngineModeChange: (active) => {
        eventOrder.push(`engine-mode:${String(active)}`);
      },
      publishEndpoint: async () => {
        eventOrder.push('publish-endpoint');
        return async () => {};
      },
    });
    expect(airRestarted.manager.getState().active.mode).toBe('remote-engine');
    expect(airRestarted.manager.getState().active.status).toBe('connected');
    expect(airRestarted.manager.getState().active.pqGroup).toBe(PQ_TLS_GROUP);
    // Remote proxy must atomically publish inference.json BEFORE stopping local sidecar so a
    // publication failure never tears down a working engine, and then republish AFTER stopping
    // the local sidecar so a late starting sidecar can never leave inference.json missing or stale.
    expect(eventOrder).toEqual(['publish-endpoint', 'engine-mode:true', 'publish-endpoint']);

    // Disconnect back to local
    const backLocal = await airRestarted.manager.handleAction({
      action: 'connect',
      payload: { mode: 'local' },
    });
    expect(backLocal.ok).toBe(true);
    expect(airRestarted.manager.getState().active.mode).toBe('local');
    expect(airRestarted.manager.getRemoteEngineSnapshot()).toBeNull();
    expect(eventOrder.at(-1)).toBe('engine-mode:false');
  });

  it('boots cleanly with active.status=error when saved Mode 2 remote host is offline', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar();
    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
    });
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'inference' } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    const conn = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: studioHostId },
    });
    expect(conn.ok).toBe(true);

    // Shut down both MacBook Air and Mac Studio, then restart MacBook Air while Mac Studio is offline
    await air.manager.dispose();
    await studio.manager.dispose();

    const airOfflineBoot = await createPeerHarness('MacBook Air', bus, {
      remoteDir: air.remoteDir,
      secretBox: air.secretBox,
      probeTimeoutMs: 500,
    });
    const state = airOfflineBoot.manager.getState();
    expect(state.active.mode).toBe('remote-engine');
    expect(state.active.status).toBe('error');
    expect(state.active.error).toBeTruthy();
  });

  // =========================================================================
  // 3. Mode 1 (Remote Control) End-to-End + Local Interception + Back to Local
  // =========================================================================

  it('runs Mode 1 (Remote Control) end-to-end: forwards normal + /api/remote/fs calls, intercepts /api/remote/* locally', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control', advertiseMdns: true } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    // Connect MacBook Air in Mode 1 (remote-control)
    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);
    expect(air.attachedRendererPorts).toHaveLength(1);
    expect(air.manager.getState().isRemoteSession).toBe(true);
    expect(air.manager.getState().active.mode).toBe('remote-control');
    expect(air.manager.getState().active.status).toBe('connected');
    expect(air.manager.getState().active.pqGroup).toBe(PQ_TLS_GROUP);

    await waitFor(() => studio.manager.getState().host.activeConnections === 1, 3_000, 'studio activeConnections=1');
    expect(studio.manager.getState().host.devices[0]!.connected).toBe(true);

    const bridgePort = air.attachedRendererPorts[0]!;
    const rpc = createRpcClient(bridgePort, { timeoutMs: 5_000 });
    cleanups.push(() => rpc.close());

    // Live stream receives local `remote` LiveEvent (NOT Mac Studio's) and receives Mac Studio's `data` events
    const receivedLive: unknown[] = [];
    const unsubLive = rpc.watchLive((ev) => {
      receivedLive.push(ev);
    });
    cleanups.push(unsubLive);

    await waitFor(
      () => receivedLive.some((e) => (e as { type?: string }).type === 'remote'),
      3_000,
      'initial local remote live event',
    );
    const initialRemoteEvent = receivedLive.find((e) => (e as { type?: string }).type === 'remote') as {
      type: 'remote';
      state: RemoteState;
    };
    expect(initialRemoteEvent.state.isRemoteSession).toBe(true);
    expect(initialRemoteEvent.state.active.hostId).toBe(studioHostId);

    // 1. Normal call -> answered by Mac Studio's runtime
    const hostRes = await rpc.call({ method: 'GET', path: '/api/host' });
    expect(hostRes.ok).toBe(true);
    if (hostRes.ok) {
      expect(hostRes.body).toEqual({ host: 'Mac Studio', method: 'GET', path: '/api/host' });
    }

    // 2. `/api/remote/fs` -> forwarded to Mac Studio's runtime
    const fsRes = await rpc.call({ method: 'GET', path: '/api/remote/fs?path=/Users/studio/projects' });
    expect(fsRes.ok).toBe(true);
    if (fsRes.ok) {
      expect((fsRes.body as { path: string }).path).toBe('/Users/studio/projects');
    }
    expect(studio.studioCalls.some((c) => c.path.startsWith('/api/remote/fs'))).toBe(true);

    // 3. `/api/remote/state` -> intercepted LOCALLY by MacBook Air (NEVER reaches Mac Studio)
    const studioCallsBefore = studio.studioCalls.length;
    const localStateRes = await rpc.call({ method: 'GET', path: '/api/remote/state' });
    expect(localStateRes.ok).toBe(true);
    if (localStateRes.ok) {
      const stateBody = localStateRes.body as RemoteState;
      expect(isRemoteState(stateBody)).toBe(true);
      expect(stateBody.host.hostName).toBe('MacBook Air');
      expect(stateBody.isRemoteSession).toBe(true);
    }
    expect(studio.studioCalls.length).toBe(studioCallsBefore);

    // Verify boot does NOT auto-enter Mode 1 (remote-control) if restarted while in Mode 1
    const airBootCheck = await createPeerHarness('MacBook Air BootCheck', bus, {
      remoteDir: air.remoteDir,
      secretBox: air.secretBox,
    });
    expect(airBootCheck.manager.getState().active.mode).toBe('local');
    expect(airBootCheck.manager.getState().isRemoteSession).toBe(false);
    expect(airBootCheck.attachedRendererPorts).toHaveLength(0);
    await airBootCheck.manager.dispose();

    // 4. `POST /api/remote/connect { mode: 'local' }` -> intercepted LOCALLY and returns to local mode!
    const disconnectRes = await rpc.call({
      method: 'POST',
      path: '/api/remote/connect',
      body: { mode: 'local' },
    });
    expect(disconnectRes.ok).toBe(true);
    if (disconnectRes.ok) {
      const stateBody = disconnectRes.body as RemoteState;
      expect(stateBody.isRemoteSession).toBe(false);
      expect(stateBody.active.mode).toBe('local');
    }
    expect(air.restoreCount()).toBe(1);
    expect(air.engineModeEvents).toEqual([false]);
    expect(studio.studioCalls.length).toBe(studioCallsBefore);

    await waitFor(() => studio.manager.getState().host.activeConnections === 0, 3_000, 'studio activeConnections=0');
  });

  // =========================================================================
  // 4. Revocation
  // =========================================================================

  it('drops Remote Control WebSocket immediately on device revocation and rejects reconnects cleanly', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus, {
      reconnectBaseMs: 30,
      reconnectMaxMs: 60,
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);

    const deviceId = studio.manager.getState().host.devices[0]!.id;
    await waitFor(() => studio.manager.getState().host.activeConnections === 1, 3_000, 'studio activeConnections=1');

    const rpc = createRpcClient(air.attachedRendererPorts[0]!, { timeoutMs: 3_000 });
    cleanups.push(() => rpc.close());

    // Revoke MacBook Air on Mac Studio
    const revokeRes = await studio.manager.handleAction({ action: 'revoke-device', deviceId });
    expect(revokeRes.ok).toBe(true);
    expect(studio.manager.getState().host.devices).toHaveLength(0);
    expect(studio.manager.getState().host.activeConnections).toBe(0);

    // MacBook Air drops immediately and reconnect attempts fail with HTTP 401
    await fireReconnectBackoff(air, 60);
    await waitFor(
      () =>
        air.manager.getState().active.status === 'reconnecting' &&
        (air.manager.getState().active.error?.includes('401') ?? false),
      3_000,
      'revoked reconnect 401 failure',
    );
    expect(air.manager.getState().active.pqGroup).toBeNull();

    // Remote calls fail fast with 503 while local `/api/remote/state` STILL works
    const remoteCall = await rpc.call({ method: 'GET', path: '/api/host' });
    expect(remoteCall.ok).toBe(false);
    if (!remoteCall.ok) {
      expect(remoteCall.code).toBe('E_UNAVAILABLE');
      expect(remoteCall.status).toBe(503);
    }

    const localStateCall = await rpc.call({ method: 'GET', path: '/api/remote/state' });
    expect(localStateCall.ok).toBe(true);

    // Return to local and verify an explicit fresh connect attempt fails cleanly with 403 E_FORBIDDEN
    const backLocal = await rpc.call({ method: 'POST', path: '/api/remote/connect', body: { mode: 'local' } });
    expect(backLocal.ok).toBe(true);

    const reconnectAttempt = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(reconnectAttempt.ok).toBe(false);
    if (!reconnectAttempt.ok) {
      expect(reconnectAttempt.code).toBe('E_FORBIDDEN');
      expect(reconnectAttempt.status).toBe(403);
      expect(reconnectAttempt.message).toContain('401');
    }
    // Failed remote-control connect leaves client safely in local mode
    expect(air.manager.getState().active.mode).toBe('local');
  });

  // =========================================================================
  // 5. DHCP IP / Port Update via mDNS
  // =========================================================================

  it('updates saved host address and live Mode 2 engine proxy when Mac Studio announces a new IP/port over mDNS', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ label: 'studio-dhcp-engine' });

    // Do NOT override gatewayPortOverride so we can intentionally move Mac Studio to a new port
    const studio = await createPeerHarness('Mac Studio', bus, {
      gatewayPortOverride: undefined,
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
    });
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'inference', port: 0, advertiseMdns: true },
    });
    const studioHostId = studio.manager.getState().host.hostId;
    const firstPort = studio.manager.getState().host.boundPort!;
    expect(firstPort).toBeGreaterThan(0);

    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    const conn = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: studioHostId },
    });
    expect(conn.ok).toBe(true);
    const snapBefore = air.manager.getRemoteEngineSnapshot()!;
    expect(snapBefore.localUrl).toBeTruthy();

    // Pick a fresh ephemeral TCP port for Mac Studio to move to
    const probeServer = http.createServer();
    const secondPort = await new Promise<number>((resolve, reject) => {
      probeServer.once('error', reject);
      probeServer.listen(0, '127.0.0.1', () => {
        const addr = probeServer.address() as AddressInfo;
        const p = addr.port;
        probeServer.close(() => resolve(p));
      });
    });

    // Move Mac Studio to `secondPort` -> Gateway restarts on `secondPort` and mDNS re-announces!
    const movedRes = await studio.manager.handleAction({
      action: 'update-host',
      payload: { port: secondPort },
    });
    expect(movedRes.ok).toBe(true);
    expect(studio.manager.getState().host.boundPort).toBe(secondPort);

    await waitFor(
      () => air.manager.getState().savedHosts.find((h) => h.hostId === studioHostId)?.port === secondPort,
      3_000,
      'mDNS savedHost port update',
    );
    expect(air.manager.getState().active.hostAddress).toBe(`127.0.0.1:${String(secondPort)}`);

    // Existing loopback proxy still works seamlessly without changing localUrl/localToken!
    const snapAfter = air.manager.getRemoteEngineSnapshot()!;
    expect(snapAfter.localUrl).toBe(snapBefore.localUrl);
    expect(snapAfter.localToken).toBe(snapBefore.localToken);

    const resAfterMove = await httpRequest(`${snapAfter.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snapAfter.localToken!}` },
    });
    expect(resAfterMove.status).toBe(200);
    expect(JSON.parse(resAfterMove.body)).toMatchObject({ object: 'list' });

    // Also test a pure IP address announcement change (e.g. DHCP lease change)
    studio.setLanAddresses({ ipv4: ['10.20.30.40'], ipv6: [] });
    studio.manager.refreshNetwork();

    await waitFor(
      () => air.manager.getState().savedHosts.find((h) => h.hostId === studioHostId)?.host === '10.20.30.40',
      3_000,
      'mDNS DHCP IP update',
    );
    const updatedSaved = air.manager.getState().savedHosts.find((h) => h.hostId === studioHostId)!;
    expect(updatedSaved.addresses).toEqual(['10.20.30.40']);
    expect(air.manager.getState().active.hostAddress).toBe(`10.20.30.40:${String(secondPort)}`);
  });

  // =========================================================================
  // 6. Manual `mlx-serve` Host: Add, Connect Mode 2, Reject Mode 1, Forget
  // =========================================================================

  it('adds a manual mlx-serve server, connects in Mode 2, rejects Mode 1, and forgets cleanly', async () => {
    const bus = createMockMdnsBus();
    const mlxServe = await createMockSidecar({
      authToken: 'manual-bearer-token',
      authHeader: 'authorization',
      label: 'standalone-mlx-serve',
      models: [{ id: 'Llama-3.3-70B-4bit', model_family: 'llama' }],
    });
    const air = await createPeerHarness('MacBook Air', bus);

    // Reject invalid URL
    const badUrl = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Bad', url: 'ftp://127.0.0.1:8080' },
    });
    expect(badUrl.ok).toBe(false);
    if (!badUrl.ok) {
      expect(badUrl.code).toBe('E_BAD_REQUEST');
    }

    // Add valid manual mlx-serve host
    const addRes = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: {
        name: 'Lab MLX Serve',
        url: `${mlxServe.url}/`,
        token: 'manual-bearer-token',
      },
    });
    expect(addRes.ok).toBe(true);
    const manualHost = (addRes as { ok: true; body: SavedRemoteHost }).body;
    expect(manualHost.kind).toBe('mlx-serve');
    expect(manualHost.pqVerified).toBe(false);
    expect(manualHost.scope).toBe('inference');
    expect(manualHost.baseUrl).toBe(mlxServe.url);

    // Mode 1 (remote-control) is forbidden for mlx-serve hosts
    const rcDenied = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: manualHost.hostId },
    });
    expect(rcDenied.ok).toBe(false);
    if (!rcDenied.ok) {
      expect(rcDenied.code).toBe('E_FORBIDDEN');
      expect(rcDenied.status).toBe(403);
    }

    // Mode 2 (remote-engine) connects cleanly
    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: manualHost.hostId },
    });
    expect(connectRes.ok).toBe(true);

    const snap = air.manager.getRemoteEngineSnapshot()!;
    expect(snap.active).toBe(true);
    expect(snap.status).toBe('connected');
    expect(snap.pqGroup).toBeNull();
    expect(snap.modelsCount).toBe(1);

    const msgRes = await httpRequest(`${snap.localUrl!}/v1/messages`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${snap.localToken!}`,
        'content-type': 'application/json',
      },
      body: JSON.stringify({ model: 'Llama-3.3-70B-4bit', messages: [] }),
    });
    expect(msgRes.status).toBe(200);
    expect(JSON.parse(msgRes.body)).toMatchObject({
      content: [{ type: 'text', text: 'answered-by:standalone-mlx-serve' }],
    });

    // Forget host while connected -> disconnects back to local & removes from store
    const forgetRes = await air.manager.handleAction({
      action: 'forget-host',
      hostId: manualHost.hostId,
    });
    expect(forgetRes.ok).toBe(true);
    expect(air.manager.getState().active.mode).toBe('local');
    expect(air.manager.getState().savedHosts).toHaveLength(0);
    expect(air.manager.getRemoteEngineSnapshot()).toBeNull();
    expect(air.unpublishedCount()).toBe(1);
    expect(air.engineModeEvents).toEqual([true, false]);
  });

  // =========================================================================
  // 7. Resilience, Port Conflict, and Pure `/api/remote/*` Route Dispatch
  // =========================================================================

  it('handles mDNS bind failure gracefully and reports 409 E_CONFLICT on gateway port collision', async () => {
    const bus = createMockMdnsBus();

    // Occupy a loopback TCP port
    const occupied = http.createServer();
    const occupiedPort = await new Promise<number>((resolve, reject) => {
      occupied.once('error', reject);
      occupied.listen(0, '127.0.0.1', () => {
        resolve((occupied.address() as AddressInfo).port);
      });
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          occupied.close(() => resolve());
        }),
    );

    const restricted = await createPeerHarness('Restricted Mac', bus, {
      gatewayPortOverride: undefined,
      mdnsSocketFactory: () => Promise.reject(new Error('EPERM: UDP 5353 blocked')),
    });
    expect(restricted.manager.getState().available).toBe(true);
    expect(restricted.manager.getState().discovering).toBe(false);

    // Attempting to bind occupied port returns 409 E_CONFLICT and records host.error
    const conflictRes = await restricted.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control', port: occupiedPort, advertiseMdns: false },
    });
    expect(conflictRes.ok).toBe(false);
    if (!conflictRes.ok) {
      expect(conflictRes.code).toBe('E_CONFLICT');
      expect(conflictRes.status).toBe(409);
    }
    expect(restricted.manager.getState().host.running).toBe(false);
    expect(restricted.manager.getState().host.error).toBeTruthy();
  });

  it('dispatches every local /api/remote/* route accurately via dispatchLocalRemoteCall', async () => {
    const seen: unknown[] = [];
    const fakeHandle = async (req: unknown): Promise<ApiResponse> => {
      seen.push(req);
      return { ok: true, status: 200, body: req };
    };

    const calls: ApiCall[] = [
      { method: 'GET', path: '/api/remote/state' },
      { method: 'PUT', path: '/api/remote/host', body: { mode: 'control', port: 8443 } },
      { method: 'POST', path: '/api/remote/host/pair/start', body: { scope: 'control' } },
      { method: 'POST', path: '/api/remote/host/pair/cancel' },
      {
        method: 'POST',
        path: '/api/remote/host/pair/requests/req%201/approve',
        body: { scope: 'inference' },
      },
      { method: 'POST', path: '/api/remote/host/pair/requests/req%201/deny' },
      { method: 'DELETE', path: '/api/remote/host/devices/dev%201' },
      { method: 'POST', path: '/api/remote/discover' },
      { method: 'POST', path: '/api/remote/pair', body: { host: '127.0.0.1', port: 8443, pin: '123456' } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', host: '192.168.1.10', port: 8443 } },
      { method: 'POST', path: '/api/remote/pair/request/cancel', body: { id: 'out-1' } },
      { method: 'POST', path: '/api/remote/pair/request/clear', body: { id: 'out-1' } },
      { method: 'POST', path: '/api/remote/hosts/manual', body: { name: 'Lab', url: 'http://127.0.0.1:8080' } },
      { method: 'DELETE', path: '/api/remote/hosts/host%2F1' },
      { method: 'POST', path: '/api/remote/connect', body: { mode: 'local' } },
      {
        method: 'POST',
        path: '/api/remote/connect',
        body: { mode: 'remote-engine', hostId: 'host-1', startEngine: true },
      },
      { method: 'GET', path: '/api/remote/hosts/host%2F1/host' },
      { method: 'GET', path: '/api/remote/hosts/host-1/models' },
      { method: 'GET', path: '/api/remote/hosts/host-1/catalog' },
      { method: 'GET', path: '/api/remote/hosts/host-1/catalog/updates' },
      { method: 'GET', path: '/api/remote/hosts/host-1/downloads' },
      { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'qwen' } },
      { method: 'DELETE', path: '/api/remote/hosts/host-1/downloads/job-1' },
      { method: 'POST', path: '/api/remote/hosts/host-1/engine/start' },
      { method: 'POST', path: '/api/remote/hosts/host-1/engine/stop', body: {} },
      { method: 'POST', path: '/api/remote/host/cloudflare/set-up' },
      { method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: 'cf-token' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/sign-in' },
      { method: 'POST', path: '/api/remote/host/cloudflare/retry' },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 'acc-2' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/cancel' },
      { method: 'DELETE', path: '/api/remote/host/cloudflare' },
      { method: 'GET', path: '/api/remote/host/cloudflare/address' },
    ];

    for (const call of calls) {
      const res = await dispatchLocalRemoteCall(call, fakeHandle);
      expect(res.ok).toBe(true);
    }

    expect(seen).toEqual([
      { action: 'get-state' },
      { action: 'update-host', payload: { mode: 'control', port: 8443 } },
      { action: 'start-pairing', payload: { scope: 'control' } },
      { action: 'cancel-pairing' },
      { action: 'approve-pair-request', id: 'req 1', scope: 'inference' },
      { action: 'deny-pair-request', id: 'req 1' },
      { action: 'revoke-device', deviceId: 'dev 1' },
      { action: 'discover' },
      { action: 'pair-host', payload: { host: '127.0.0.1', port: 8443, pin: '123456' } },
      { action: 'request-pair', payload: { id: 'out-1', host: '192.168.1.10', port: 8443 } },
      { action: 'cancel-pair-request', id: 'out-1' },
      { action: 'clear-pair-request', id: 'out-1' },
      { action: 'add-manual-host', payload: { name: 'Lab', url: 'http://127.0.0.1:8080' } },
      { action: 'forget-host', hostId: 'host/1' },
      { action: 'connect', payload: { mode: 'local' } },
      { action: 'connect', payload: { mode: 'remote-engine', hostId: 'host-1', startEngine: true } },
      { action: 'host-api', hostId: 'host/1', method: 'GET', path: 'host' },
      { action: 'host-api', hostId: 'host-1', method: 'GET', path: 'models' },
      { action: 'host-api', hostId: 'host-1', method: 'GET', path: 'catalog' },
      { action: 'host-api', hostId: 'host-1', method: 'GET', path: 'catalog/updates' },
      { action: 'host-api', hostId: 'host-1', method: 'GET', path: 'downloads' },
      { action: 'host-api', hostId: 'host-1', method: 'POST', path: 'downloads', body: { slug: 'qwen' } },
      { action: 'host-api', hostId: 'host-1', method: 'DELETE', path: 'downloads/job-1' },
      { action: 'host-api', hostId: 'host-1', method: 'POST', path: 'engine/start' },
      { action: 'host-api', hostId: 'host-1', method: 'POST', path: 'engine/stop' },
      { action: 'cloudflare-set-up' },
      { action: 'cloudflare-set-up-token', token: 'cf-token' },
      { action: 'cloudflare-sign-in' },
      { action: 'cloudflare-retry' },
      { action: 'cloudflare-pick-account', accountId: 'acc-2' },
      { action: 'cloudflare-cancel' },
      { action: 'cloudflare-turn-off' },
      { action: 'cloudflare-address' },
    ]);

    // Wrong method -> 405
    const wrongMethod = await dispatchLocalRemoteCall({ method: 'POST', path: '/api/remote/state' }, fakeHandle);
    expect(wrongMethod).toEqual({
      ok: false,
      code: 'E_METHOD_NOT_ALLOWED',
      status: 405,
      message: 'Method POST not allowed for /api/remote/state',
    });

    // Unknown route (including /api/remote/fs) -> 404
    const unknown = await dispatchLocalRemoteCall({ method: 'GET', path: '/api/remote/fs' }, fakeHandle);
    expect(unknown.ok).toBe(false);
    if (!unknown.ok) {
      expect(unknown.code).toBe('E_NOT_FOUND');
      expect(unknown.status).toBe(404);
    }

    // Malformed percent encoding -> 400
    const badEscape = await dispatchLocalRemoteCall(
      { method: 'DELETE', path: '/api/remote/hosts/%E0%A4%A' },
      fakeHandle,
    );
    expect(badEscape.ok).toBe(false);
    if (!badEscape.ok) {
      expect(badEscape.code).toBe('E_BAD_REQUEST');
      expect(badEscape.status).toBe(400);
    }

    const badPairRequests: ApiCall[] = [
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/approve', body: { scope: 'admin' } },
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/approve' },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', port: 8443 } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', hostId: 7 } },
      { method: 'POST', path: '/api/remote/pair/request', body: { host: '192.168.1.10' } },
      { method: 'POST', path: '/api/remote/pair/request/cancel' },
      { method: 'POST', path: '/api/remote/pair/request/clear', body: { id: '' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account' },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: '' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 7 } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 'a'.repeat(257) } },
    ];
    for (const call of badPairRequests) {
      const res = await dispatchLocalRemoteCall(call, fakeHandle);
      expect(res).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
    }

    const beforeBadHostCalls = seen.length;
    for (const [status, call] of [
      [404, { method: 'GET', path: '/api/remote/hosts/host-1/sessions' }],
      [404, { method: 'GET', path: '/api/remote/hosts/host-1/models?x=1' }],
      [404, { method: 'GET', path: '/api/remote/hosts/host-1/x/../models' }],
      [404, { method: 'DELETE', path: '/api/remote/hosts/host-1/downloads/a%2Fb' }],
      [405, { method: 'DELETE', path: '/api/remote/hosts/host-1/models' }],
      [405, { method: 'GET', path: '/api/remote/hosts/host-1/engine/start' }],
      [400, { method: 'POST', path: '/api/remote/hosts/host-1/engine/start', body: { force: true } }],
      [400, { method: 'POST', path: '/api/remote/hosts/host-1/downloads' }],
      [400, { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'q', adopt: 'x' } }],
      [400, { method: 'POST', path: '/api/remote/hosts/host-1/downloads', bodyError: 'Bad JSON' }],
      [400, { method: 'POST', path: '/api/remote/connect', body: { mode: 'remote-engine', startEngine: false } }],
    ] as Array<[number, ApiCall]>) {
      expect(await dispatchLocalRemoteCall(call, fakeHandle), `${call.method} ${call.path}`).toMatchObject({
        ok: false,
        status,
      });
    }
    expect(seen).toHaveLength(beforeBadHostCalls);
    const getPairRequest = await dispatchLocalRemoteCall(
      { method: 'GET', path: '/api/remote/pair/request' },
      fakeHandle,
    );
    expect(getPairRequest).toMatchObject({ ok: false, status: 405 });
    expect(
      await dispatchLocalRemoteCall({ method: 'GET', path: '/api/remote/host/cloudflare/pick-account' }, fakeHandle),
    ).toMatchObject({ ok: false, status: 405 });

    // Parse error carried in bodyError -> 400
    const badBody = await dispatchLocalRemoteCall(
      { method: 'PUT', path: '/api/remote/host', bodyError: 'Unexpected end of JSON input' },
      fakeHandle,
    );
    expect(badBody.ok).toBe(false);
    if (!badBody.ok) {
      expect(badBody.code).toBe('E_BAD_REQUEST');
      expect(badBody.status).toBe(400);
    }
  });

  it('expires pairing sessions automatically on timer and supports cancel-pairing', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus, { pairingTtlMs: 90 });
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control', advertiseMdns: true } });
    const studioHostId = studio.manager.getState().host.hostId;

    await waitFor(
      () => air.manager.getState().discovered.some((p) => p.hostId === studioHostId),
      3_000,
      'initial discovery',
    );

    // Start pairing -> pairingOpen=true, then auto-expires -> pairingOpen=false
    const started = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    expect(started.ok).toBe(true);
    await waitFor(
      () => air.manager.getState().discovered.find((p) => p.hostId === studioHostId)?.pairingOpen === true,
      3_000,
      'pairingOpen=true before expiry',
    );
    await vi.advanceTimersByTimeAsync(89);
    expect(studio.manager.getState().host.activePairing).not.toBeNull();
    expect(air.manager.getState().discovered.find((p) => p.hostId === studioHostId)?.pairingOpen).toBe(true);
    await vi.advanceTimersByTimeAsync(1);
    await waitFor(
      () =>
        studio.manager.getState().host.activePairing === null &&
        air.manager.getState().discovered.find((p) => p.hostId === studioHostId)?.pairingOpen === false,
      3_000,
      'pairing auto-expiry',
    );

    // Cancel pairing explicitly flips pairingOpen back to false immediately
    const started2 = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    expect(started2.ok).toBe(true);
    await waitFor(
      () => air.manager.getState().discovered.find((p) => p.hostId === studioHostId)?.pairingOpen === true,
      3_000,
      'pairingOpen=true before cancel',
    );
    const cancelled = await studio.manager.handleAction({ action: 'cancel-pairing' });
    expect(cancelled.ok).toBe(true);
    expect(studio.manager.getState().host.activePairing).toBeNull();
    await waitFor(
      () => air.manager.getState().discovered.find((p) => p.hostId === studioHostId)?.pairingOpen === false,
      3_000,
      'pairingOpen=false after cancel',
    );
  });

  it('disconnects active Mode 1 sessions when host downgrades from control to inference and updates Mode 1 bridge address on mDNS port move', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus, { gatewayPortOverride: undefined });
    const air = await createPeerHarness('MacBook Air', bus, {
      reconnectBaseMs: 30,
      reconnectMaxMs: 80,
    });

    await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control', port: 0, advertiseMdns: true },
    });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);
    const rpc = createRpcClient(air.attachedRendererPorts[0]!, { timeoutMs: 3_000 });
    cleanups.push(() => rpc.close());

    // Move Mac Studio to a new port while MacBook Air is connected in Mode 1 -> bridge updates address and reconnects!
    const probe = http.createServer();
    const newPort = await new Promise<number>((resolve, reject) => {
      probe.once('error', reject);
      probe.listen(0, '127.0.0.1', () => {
        const p = (probe.address() as AddressInfo).port;
        probe.close(() => resolve(p));
      });
    });

    await studio.manager.handleAction({ action: 'update-host', payload: { port: newPort } });
    await waitFor(
      () =>
        studio.manager.getState().host.activeConnections === 1 &&
        air.manager.getState().active.hostAddress === `127.0.0.1:${String(newPort)}` &&
        air.manager.getState().active.status === 'connected' &&
        air.attachedRendererPorts.length >= 2,
      3_000,
      'Mode 1 reconnect after mDNS port move',
    );

    const reconnectedRpc = createRpcClient(air.attachedRendererPorts.at(-1)!, { timeoutMs: 3_000 });
    cleanups.push(() => reconnectedRpc.close());
    const afterMoveCall = await reconnectedRpc.call({ method: 'GET', path: '/api/host' });
    expect(afterMoveCall.ok).toBe(true);

    // Downgrade Mac Studio from 'control' -> 'inference' -> active Mode 1 session is dropped & reconnect gets 403
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'inference' } });
    await fireReconnectBackoff(air, 80);
    await waitFor(
      () =>
        studio.manager.getState().host.activeConnections === 0 &&
        air.manager.getState().active.status === 'reconnecting' &&
        (air.manager.getState().active.error?.includes('403') ?? false),
      3_000,
      'Mode 1 drop on downgrade to inference',
    );
  });

  // =========================================================================
  // 8. Adversarial Review Regressions (#1, #2, #3, #6, Revocation Persist Fail)
  // =========================================================================

  it('Fix #1: rejects Host & PIN pairing without a valid expectedShortCode with 400 E_BAD_REQUEST', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioPort = studio.manager.getState().host.boundPort!;
    const startRes = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const pairing = (startRes as { ok: true; body: PairingSessionInfo }).body;

    // Missing expectedShortCode -> 400 E_BAD_REQUEST without consuming the host's PIN
    const missingCode = await air.manager.handleAction({
      action: 'pair-host',
      payload: { host: '127.0.0.1', port: studioPort, pin: pairing.pin },
    });
    expect(missingCode.ok).toBe(false);
    if (!missingCode.ok) {
      expect(missingCode.code).toBe('E_BAD_REQUEST');
      expect(missingCode.status).toBe(400);
      expect(missingCode.message).toContain('Verification code (XXXX-XXXX)');
    }
    expect(studio.manager.getState().host.activePairing?.pin).toBe(pairing.pin);

    // Malformed expectedShortCode -> 400 E_BAD_REQUEST
    const malformedCode = await air.manager.handleAction({
      action: 'pair-host',
      payload: { host: '127.0.0.1', port: studioPort, pin: pairing.pin, expectedShortCode: 'NOT-HEX!' },
    });
    expect(malformedCode.ok).toBe(false);
    if (!malformedCode.ok) {
      expect(malformedCode.code).toBe('E_BAD_REQUEST');
      expect(malformedCode.status).toBe(400);
    }

    // Valid unhyphenated 8-hex code normalizes and pairs cleanly
    const okPair = await air.manager.handleAction({
      action: 'pair-host',
      payload: {
        host: '127.0.0.1',
        port: studioPort,
        pin: pairing.pin,
        expectedShortCode: pairing.shortCode.replace('-', '').toLowerCase(),
      },
    });
    expect(okPair.ok).toBe(true);
  });

  it('Fix #2: drops active control session immediately when config.json write fails during control->inference downgrade and enforces on retry', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus, {
      reconnectBaseMs: 30,
      reconnectMaxMs: 60,
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);
    await waitFor(() => studio.manager.getState().host.activeConnections === 1, 3_000, 'active control connection');

    // Open a control-scoped pairing session too — downgrade must cancel it even if disk write fails.
    await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    expect(studio.manager.getState().host.activePairing?.scope).toBe('control');

    const unblock = await blockConfigWrites(studio.remoteDir);
    cleanups.push(unblock);

    try {
      const failedDowngrade = await studio.manager.handleAction({
        action: 'update-host',
        payload: { mode: 'inference' },
      });
      expect(failedDowngrade.ok).toBe(false);
      if (!failedDowngrade.ok) {
        expect(failedDowngrade.code).toBe('E_INTERNAL');
      }

      // Live controls MUST be enforced immediately despite disk write failure:
      // control session dropped, control pairing cancelled, in-memory mode rolled back to match disk,
      // and reconnects blocked with 403.
      expect(studio.manager.getState().host.activeConnections).toBe(0);
      expect(studio.manager.getState().host.activePairing).toBeNull();
      expect(studio.manager.getState().host.mode).toBe('control');

      await fireReconnectBackoff(air, 60);
      await waitFor(
        () =>
          air.manager.getState().active.status === 'reconnecting' &&
          (air.manager.getState().active.error?.includes('403') ?? false),
        3_000,
        'client blocked from reconnecting during failed downgrade',
      );
      expect(studio.manager.getState().host.activeConnections).toBe(0);
    } finally {
      await unblock();
    }

    // Retry after disk recovers succeeds and unconditionally enforces 'inference'.
    const retryDowngrade = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'inference' },
    });
    expect(retryDowngrade.ok).toBe(true);
    expect(studio.manager.getState().host.mode).toBe('inference');
    expect(studio.manager.getState().host.activeConnections).toBe(0);
  });

  it('Fix #3: restores local renderer even when config.json write fails during connect { mode: "local" }', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);
    expect(air.restoreCount()).toBe(0);

    const unblock = await blockConfigWrites(air.remoteDir);
    cleanups.push(unblock);

    try {
      const backLocal = await air.manager.handleAction({
        action: 'connect',
        payload: { mode: 'local' },
      });
      expect(backLocal.ok).toBe(false);
      if (!backLocal.ok) {
        expect(backLocal.code).toBe('E_INTERNAL');
      }

      // Local renderer AND local engine mode MUST still have been restored!
      expect(air.restoreCount()).toBe(1);
      expect(air.engineModeEvents).toContain(false);
      expect(air.manager.getState().active.mode).toBe('local');
      expect(air.manager.getState().isRemoteSession).toBe(false);

      // Stale connector from the stopped bridge must close any port passed to it and be a safe no-op.
      const staleConnector = air.attachedRendererConnectors[0]!;
      const [staleBridgeEnd, staleClientEnd] = createPairedRpcPorts();
      let clientClosed = false;
      staleClientEnd.listen({
        onMessage: () => {},
        onClose: () => {
          clientClosed = true;
        },
      });
      const noopDetach = staleConnector.attachPort(staleBridgeEnd);
      noopDetach();
      await waitFor(() => clientClosed, 1_000, 'stale connector closes port');
    } finally {
      await unblock();
    }
  });

  it('Fix #6: failed remote-engine connect to an unreachable host leaves the currently working engine untouched', async () => {
    const bus = createMockMdnsBus();
    const workingSidecar = await createMockSidecar({
      authToken: 'working-token',
      authHeader: 'authorization',
      label: 'working-engine',
    });
    const air = await createPeerHarness('MacBook Air', bus, { probeTimeoutMs: 400 });

    // Pick a closed loopback port for an unreachable host.
    const tmpServer = http.createServer();
    const deadPort = await new Promise<number>((resolve, reject) => {
      tmpServer.once('error', reject);
      tmpServer.listen(0, '127.0.0.1', () => {
        const p = (tmpServer.address() as AddressInfo).port;
        tmpServer.close(() => resolve(p));
      });
    });

    const addWorking = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Working Server', url: workingSidecar.url, token: 'working-token' },
    });
    const workingHost = (addWorking as { ok: true; body: SavedRemoteHost }).body;

    const addDead = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Offline Server', url: `http://127.0.0.1:${String(deadPort)}` },
    });
    const deadHost = (addDead as { ok: true; body: SavedRemoteHost }).body;

    // 1. From local mode: failing to connect to unreachable host NEVER stops local sidecar or publishes!
    const failFromLocal = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: deadHost.hostId },
    });
    expect(failFromLocal.ok).toBe(false);
    if (!failFromLocal.ok) {
      expect(failFromLocal.code).toBe('E_UNAVAILABLE');
    }
    expect(air.manager.getState().active.mode).toBe('local');
    expect(air.manager.getState().active.status).toBe('disconnected');
    expect(air.engineModeEvents).toEqual([]);
    expect(air.publishedEndpoints).toHaveLength(0);

    // 2. Connect to working remote engine first
    const okConnect = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: workingHost.hostId },
    });
    expect(okConnect.ok).toBe(true);
    const snapBefore = air.manager.getRemoteEngineSnapshot()!;
    expect(snapBefore.status).toBe('connected');
    expect(air.publishedEndpoints).toHaveLength(2);
    expect(air.unpublishedCount()).toBe(0);

    // 3. Attempt switching to unreachable host -> fails, leaving working remote engine 100% live and untouched!
    const failSwitch = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: deadHost.hostId },
    });
    expect(failSwitch.ok).toBe(false);
    if (!failSwitch.ok) {
      expect(failSwitch.code).toBe('E_UNAVAILABLE');
    }
    expect(air.manager.getState().active.mode).toBe('remote-engine');
    expect(air.manager.getState().active.hostId).toBe(workingHost.hostId);
    expect(air.manager.getState().active.status).toBe('connected');
    expect(air.unpublishedCount()).toBe(0);
    expect(air.publishedEndpoints).toHaveLength(2);

    const stillWorks = await httpRequest(`${snapBefore.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snapBefore.localToken!}` },
    });
    expect(stillWorks.status).toBe(200);
  });

  it('Round-2 Fix 1: keeps failed device revocation visible and retryable until durably persisted, and persists across restart', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus, {
      reconnectBaseMs: 30,
      reconnectMaxMs: 60,
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    const connectRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectRes.ok).toBe(true);
    const deviceId = studio.manager.getState().host.devices[0]!.id;
    await waitFor(() => studio.manager.getState().host.activeConnections === 1, 3_000, 'active control session');

    const unblock = await blockConfigWrites(studio.remoteDir);
    cleanups.push(unblock);

    try {
      const revokeRes = await studio.manager.handleAction({ action: 'revoke-device', deviceId });
      expect(revokeRes.ok).toBe(false);
      if (!revokeRes.ok) {
        expect(revokeRes.code).toBe('E_INTERNAL');
      }

      // Session MUST be disconnected immediately and reconnect rejected with 401!
      expect(studio.manager.getState().host.activeConnections).toBe(0);
      // Device MUST remain listed (with connected: false) until revocation is durably saved on disk!
      expect(studio.manager.getState().host.devices).toHaveLength(1);
      expect(studio.manager.getState().host.devices[0]!.id).toBe(deviceId);
      expect(studio.manager.getState().host.devices[0]!.connected).toBe(false);

      await fireReconnectBackoff(air, 60);
      await waitFor(
        () =>
          air.manager.getState().active.status === 'reconnecting' &&
          (air.manager.getState().active.error?.includes('401') ?? false),
        3_000,
        'revoked client rejected with 401 after persist failure',
      );
    } finally {
      await unblock();
    }

    // Retrying revoke-device after disk recovers MUST succeed (NOT 404) and clear the device.
    const retryRes = await studio.manager.handleAction({ action: 'revoke-device', deviceId });
    expect(retryRes.ok).toBe(true);
    expect(studio.manager.getState().host.devices).toHaveLength(0);

    // Once durably saved, a further revoke returns 404 E_NOT_FOUND.
    const alreadyGone = await studio.manager.handleAction({ action: 'revoke-device', deviceId });
    expect(alreadyGone.ok).toBe(false);
    if (!alreadyGone.ok) {
      expect(alreadyGone.code).toBe('E_NOT_FOUND');
      expect(alreadyGone.status).toBe(404);
    }

    // Reloading a fresh RemoteManager from the same remoteDir MUST keep the device revoked!
    await studio.manager.dispose();
    const studioReloaded = await createPeerHarness('Mac Studio', bus, {
      remoteDir: studio.remoteDir,
      secretBox: studio.secretBox,
    });
    expect(studioReloaded.manager.getState().host.devices).toHaveLength(0);

    // Also verify any subsequent successful config persist clears pending revocations automatically.
    const pair2Start = await studioReloaded.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'inference' },
    });
    const { pairingCode: code2 } = (pair2Start as { ok: true; body: PairingSessionInfo }).body;
    const air2 = await createPeerHarness('MacBook Pro', bus);
    expect((await air2.manager.handleAction({ action: 'pair-host', payload: { pairingCode: code2 } })).ok).toBe(true);
    const device2Id = studioReloaded.manager.getState().host.devices[0]!.id;

    const unblock2 = await blockConfigWrites(studio.remoteDir);
    cleanups.push(unblock2);
    try {
      const failRevoke2 = await studioReloaded.manager.handleAction({
        action: 'revoke-device',
        deviceId: device2Id,
      });
      expect(failRevoke2.ok).toBe(false);
      expect(studioReloaded.manager.getState().host.devices).toHaveLength(1);
    } finally {
      await unblock2();
    }

    // Subsequent unrelated config save succeeds -> pending revocation is durably saved and cleared!
    const hostRename = await studioReloaded.manager.handleAction({
      action: 'update-host',
      payload: { hostName: 'Mac Studio Renamed' },
    });
    expect(hostRename.ok).toBe(true);
    expect(studioReloaded.manager.getState().host.devices).toHaveLength(0);
    const persistedStore = await openRemoteStore({ dir: studio.remoteDir, secretBox: studio.secretBox });
    expect(persistedStore.listDevices()).toHaveLength(0);
  });

  it('Round-2 Fix 2: publication failure preserves working remote proxy and local engine, using real publishDesktopEndpoint ownership', async () => {
    const bus = createMockMdnsBus();
    const endpointDir = await makeTempDir('portato-endpoint-');
    const endpointPath = join(endpointDir, 'inference.json');

    const sidecar1 = await createMockSidecar({
      authToken: 'token-1',
      authHeader: 'authorization',
      label: 'engine-1',
      models: [{ id: 'Model-One', model_family: 'qwen3' }],
    });
    const sidecar2 = await createMockSidecar({
      authToken: 'token-2',
      authHeader: 'authorization',
      label: 'engine-2',
      models: [{ id: 'Model-Two', model_family: 'llama' }],
    });

    // (a) Running local engine + switch to remote host whose publishEndpoint throws
    let failNextPublish = true;
    const localSidecarEndpoint: DesktopEndpoint = {
      version: 1,
      pid: process.pid,
      url: 'http://127.0.0.1:19999',
      token: 'local-sidecar-token-abc',
      models: [{ name: 'Local-Model', path: '/local/model', base: 'Local-Model', variant: '4bit', format: 'mlx' }],
    };
    let unpublishLocalSidecar: (() => Promise<void>) | null = await publishDesktopEndpoint(
      localSidecarEndpoint,
      endpointPath,
    );
    const localEngineEvents: boolean[] = [];

    const air = await createPeerHarness('MacBook Air', bus, {
      onRemoteEngineModeChange: async (active) => {
        localEngineEvents.push(active);
        if (active && unpublishLocalSidecar !== null) {
          const fn = unpublishLocalSidecar;
          unpublishLocalSidecar = null;
          // Real sidecar cleanup runs AFTER new proxy published; must NOT delete new inference.json!
          await fn();
        }
      },
      publishEndpoint: async (ep) => {
        if (failNextPublish) {
          throw new Error('ENOSPC: failed to write inference.json');
        }
        return await publishDesktopEndpoint(ep, endpointPath);
      },
    });

    const add1 = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Server One', url: sidecar1.url, token: 'token-1' },
    });
    const host1 = (add1 as { ok: true; body: SavedRemoteHost }).body;

    const add2 = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Server Two', url: sidecar2.url, token: 'token-2' },
    });
    const host2 = (add2 as { ok: true; body: SavedRemoteHost }).body;

    // Switching from local mode when publishEndpoint throws MUST NEVER stop the local sidecar!
    const failFromLocal = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host1.hostId },
    });
    expect(failFromLocal.ok).toBe(false);
    if (!failFromLocal.ok) {
      expect(failFromLocal.code).toBe('E_UNAVAILABLE');
      expect(failFromLocal.message).toContain('ENOSPC');
    }
    expect(localEngineEvents).toEqual([]);
    expect(air.manager.getState().active.mode).toBe('local');
    expect(air.manager.getState().active.status).toBe('disconnected');
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe('local-sidecar-token-abc');

    // Allow publication to succeed -> connects to Server One; local sidecar cleanup runs AFTER
    // Server One published and MUST leave Server One's inference.json intact on disk!
    failNextPublish = false;
    const okHost1 = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host1.hostId },
    });
    expect(okHost1.ok).toBe(true);
    expect(localEngineEvents).toEqual([true]);

    const snap1 = air.manager.getRemoteEngineSnapshot()!;
    expect(snap1.status).toBe('connected');
    expect(snap1.localUrl).toBeTruthy();
    expect(snap1.localToken).toBeTruthy();
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe(snap1.localToken);

    // (b) Active working remote proxy (Server One) + switch to Server Two whose publishEndpoint throws
    failNextPublish = true;
    const failSwitch = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host2.hostId },
    });
    expect(failSwitch.ok).toBe(false);
    if (!failSwitch.ok) {
      expect(failSwitch.code).toBe('E_UNAVAILABLE');
    }

    // Server One MUST stay connected, active, published on disk, and serving /v1/models!
    expect(air.manager.getState().active.mode).toBe('remote-engine');
    expect(air.manager.getState().active.hostId).toBe(host1.hostId);
    expect(air.manager.getState().active.status).toBe('connected');
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe(snap1.localToken);
    const models1 = await httpRequest(`${snap1.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snap1.localToken!}` },
    });
    expect(models1.status).toBe(200);
    expect(JSON.parse(models1.body)).toMatchObject({ data: [{ id: 'Model-One' }] });

    // Recover publication and switch to Server Two -> Server One's real unpublish sees token
    // mismatch and MUST leave Server Two's inference.json intact on disk!
    failNextPublish = false;
    const okSwitch = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host2.hostId },
    });
    expect(okSwitch.ok).toBe(true);
    const snap2 = air.manager.getRemoteEngineSnapshot()!;
    expect(snap2.localToken).not.toBe(snap1.localToken);
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe(snap2.localToken);
    const models2 = await httpRequest(`${snap2.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snap2.localToken!}` },
    });
    expect(models2.status).toBe(200);
    expect(JSON.parse(models2.body)).toMatchObject({ data: [{ id: 'Model-Two' }] });
  });

  it('Round-2 Fix 3: switching to remote-control host whose control panel is unavailable fails with 503 without tearing down working session', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ label: 'keep-alive-engine' });
    const studioNoPanel = await createPeerHarness('Mac Studio NoPanel', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
      openHostControlPort: async () => null,
    });
    const air = await createPeerHarness('MacBook Air', bus);

    await studioNoPanel.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioHostId = studioNoPanel.manager.getState().host.hostId;
    const pairStart = await studioNoPanel.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'control' },
    });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });

    // Start in working Mode 2 (remote-engine)
    const okEngine = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: studioHostId },
    });
    expect(okEngine.ok).toBe(true);
    const snapBefore = air.manager.getRemoteEngineSnapshot()!;

    // Attempt switching to Mode 1 (remote-control) while host's control port returns null
    const failControl = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(failControl.ok).toBe(false);
    if (!failControl.ok) {
      expect(failControl.code).toBe('E_UNAVAILABLE');
      expect(failControl.message).toContain('503');
    }

    // Working Mode 2 remote engine stays 100% live and untouched!
    expect(air.manager.getState().active.mode).toBe('remote-engine');
    expect(air.manager.getState().active.status).toBe('connected');
    expect(air.attachedRendererPorts).toHaveLength(0);
    const stillWorking = await httpRequest(`${snapBefore.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snapBefore.localToken!}` },
    });
    expect(stillWorking.status).toBe(200);
  });

  it('Round-2 Fix 4: saving an occupied sharing port keeps the working listener alive and still enforces requested inference downgrade', async () => {
    const bus = createMockMdnsBus();

    // Reserve a free port A, then close probe so studio can bind it explicitly.
    const probeA = http.createServer();
    const portA = await new Promise<number>((resolve, reject) => {
      probeA.once('error', reject);
      probeA.listen(0, '127.0.0.1', () => {
        const p = (probeA.address() as AddressInfo).port;
        probeA.close(() => resolve(p));
      });
    });

    // Keep port B occupied by a blocker TCP server.
    const blockerB = http.createServer();
    const portB = await new Promise<number>((resolve, reject) => {
      blockerB.once('error', reject);
      blockerB.listen(0, '127.0.0.1', () => {
        resolve((blockerB.address() as AddressInfo).port);
      });
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          blockerB.close(() => resolve());
        }),
    );

    const studio = await createPeerHarness('Mac Studio', bus, {
      gatewayPortOverride: undefined,
    });
    const air = await createPeerHarness('MacBook Air', bus, {
      reconnectBaseMs: 30,
      reconnectMaxMs: 60,
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    const startRes = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control', port: portA, advertiseMdns: true },
    });
    expect(startRes.ok).toBe(true);
    expect(studio.manager.getState().host.running).toBe(true);
    expect(studio.manager.getState().host.port).toBe(portA);
    expect(studio.manager.getState().host.boundPort).toBe(portA);

    // Pair and connect Air in Mode 1 to prove live connections stay up on port conflict and drop on downgrade.
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    const connRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connRes.ok).toBe(true);
    await waitFor(() => studio.manager.getState().host.activeConnections === 1, 3_000, 'active control session');

    // 1. Call update-host { port: B } -> 409 E_CONFLICT, port A stays alive & stored port stays A!
    const conflictPortOnly = await studio.manager.handleAction({
      action: 'update-host',
      payload: { port: portB },
    });
    expect(conflictPortOnly.ok).toBe(false);
    if (!conflictPortOnly.ok) {
      expect(conflictPortOnly.code).toBe('E_CONFLICT');
      expect(conflictPortOnly.status).toBe(409);
    }
    expect(studio.manager.getState().host.running).toBe(true);
    expect(studio.manager.getState().host.port).toBe(portA);
    expect(studio.manager.getState().host.boundPort).toBe(portA);
    expect(studio.manager.getState().host.mode).toBe('control');
    expect(studio.manager.getState().host.activeConnections).toBe(1);

    const infoAfterPortConflict = await fetchRemoteHostInfo({ host: '127.0.0.1', port: portA });
    expect(infoAfterPortConflict.hostId).toBe(studioHostId);
    expect(infoAfterPortConflict.capabilities).toEqual(['inference', 'control']);

    const storeAfterPortOnly = await openRemoteStore({ dir: studio.remoteDir, secretBox: studio.secretBox });
    expect(storeAfterPortOnly.getHostConfig().port).toBe(portA);
    expect(storeAfterPortOnly.getHostConfig().mode).toBe('control');

    // 2. Open a control pairing session, then call update-host { mode: 'inference', port: B }
    //    -> 409 E_CONFLICT, port A stays alive & stored port stays A, BUT 'inference' downgrade IS enforced & persisted!
    await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    expect(studio.manager.getState().host.activePairing?.scope).toBe('control');

    const conflictWithDowngrade = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'inference', port: portB },
    });
    expect(conflictWithDowngrade.ok).toBe(false);
    if (!conflictWithDowngrade.ok) {
      expect(conflictWithDowngrade.code).toBe('E_CONFLICT');
      expect(conflictWithDowngrade.status).toBe(409);
    }

    expect(studio.manager.getState().host.running).toBe(true);
    expect(studio.manager.getState().host.port).toBe(portA);
    expect(studio.manager.getState().host.boundPort).toBe(portA);
    expect(studio.manager.getState().host.mode).toBe('inference');
    expect(studio.manager.getState().host.activePairing).toBeNull();
    expect(studio.manager.getState().host.activeConnections).toBe(0);

    // Port A gateway STILL responds to /remote/info and now advertises ONLY ['inference']!
    const infoAfterDowngradeConflict = await fetchRemoteHostInfo({ host: '127.0.0.1', port: portA });
    expect(infoAfterDowngradeConflict.hostId).toBe(studioHostId);
    expect(infoAfterDowngradeConflict.capabilities).toEqual(['inference']);

    // Persisted config on disk keeps port A AND persists the 'inference' downgrade!
    const storeAfterDowngrade = await openRemoteStore({ dir: studio.remoteDir, secretBox: studio.secretBox });
    expect(storeAfterDowngrade.getHostConfig().port).toBe(portA);
    expect(storeAfterDowngrade.getHostConfig().mode).toBe('inference');

    // Disconnected Mode 1 client is blocked from reconnecting with HTTP 403!
    await fireReconnectBackoff(air, 60);
    await waitFor(
      () =>
        air.manager.getState().active.status === 'reconnecting' &&
        (air.manager.getState().active.error?.includes('403') ?? false),
      3_000,
      'client blocked with 403 after downgrade + occupied port',
    );
  });

  it('Round-3 Fix 1: never exposes uncommitted inference->control upgrade while config.json write is pending or after it rejects', async () => {
    const bus = createMockMdnsBus();
    let pauseNextConfigWrite = false;
    let resolveWriteStarted!: () => void;
    let writeStartedPromise = new Promise<void>((resolve) => {
      resolveWriteStarted = resolve;
    });
    let releasePausedWrite!: (err?: Error) => void;

    const studio = await createPeerHarness('Mac Studio', bus, {
      writePrivateFile: async (filePath, content) => {
        if (pauseNextConfigWrite && filePath.endsWith('config.json')) {
          pauseNextConfigWrite = false;
          resolveWriteStarted();
          await new Promise<void>((resolve, reject) => {
            releasePausedWrite = (err?: Error) => {
              if (err !== undefined) {
                reject(err);
              } else {
                resolve();
              }
            };
          });
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });
    const air = await createPeerHarness('MacBook Air', bus);

    // Pair Air with control scope while studio is in control mode, then downgrade studio to inference.
    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'control' } });
    const studioHostId = studio.manager.getState().host.hostId;
    const studioPort = studio.manager.getState().host.boundPort!;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    expect((await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);

    const downgradeRes = await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'inference' } });
    expect(downgradeRes.ok).toBe(true);
    expect(studio.manager.getState().host.mode).toBe('inference');

    // Pause the upcoming inference -> control config.json write with a deferred promise.
    pauseNextConfigWrite = true;
    writeStartedPromise = new Promise<void>((resolve) => {
      resolveWriteStarted = resolve;
    });

    const upgradePromise = studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control' },
    });
    await writeStartedPromise;

    // While config.json write is pending: host mode MUST remain 'inference' and /remote/rpc MUST reject with 403!
    expect(studio.manager.getState().host.mode).toBe('inference');
    const infoWhilePending = await fetchRemoteHostInfo({ host: '127.0.0.1', port: studioPort });
    expect(infoWhilePending.capabilities).toEqual(['inference']);

    const connectWhilePending = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectWhilePending.ok).toBe(false);
    if (!connectWhilePending.ok) {
      expect(connectWhilePending.code).toBe('E_FORBIDDEN');
      expect(connectWhilePending.status).toBe(403);
      expect(connectWhilePending.message).toContain('403');
    }
    expect(studio.manager.getState().host.activeConnections).toBe(0);

    // Reject the pending config.json write -> upgrade fails and /remote/rpc STAYS 403!
    releasePausedWrite(new Error('EIO: simulated config write failure'));
    const failedUpgrade = await upgradePromise;
    expect(failedUpgrade.ok).toBe(false);
    if (!failedUpgrade.ok) {
      expect(failedUpgrade.code).toBe('E_INTERNAL');
    }
    expect(studio.manager.getState().host.mode).toBe('inference');

    const connectAfterFailure = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectAfterFailure.ok).toBe(false);
    if (!connectAfterFailure.ok) {
      expect(connectAfterFailure.code).toBe('E_FORBIDDEN');
      expect(connectAfterFailure.status).toBe(403);
      expect(connectAfterFailure.message).toContain('403');
    }

    // Once a subsequent write commits cleanly, /remote/rpc is allowed.
    const committedUpgrade = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control' },
    });
    expect(committedUpgrade.ok).toBe(true);
    expect(studio.manager.getState().host.mode).toBe('control');

    const connectAfterCommit = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connectAfterCommit.ok).toBe(true);
  });

  it('Round-3 Fix 2: pauses & drains retiring proxy health publisher before replacement activates, and resumes it if replacement publication fails', async () => {
    const bus = createMockMdnsBus();
    const endpointDir = await makeTempDir('portato-r3-fix2-');
    const endpointPath = join(endpointDir, 'inference.json');

    const modelsA = [{ id: 'Model-A-v1', model_family: 'qwen3' }];
    const modelsB = [{ id: 'Model-B-v1', model_family: 'llama' }];
    const sidecarA = await createMockSidecar({
      authToken: 'token-a',
      authHeader: 'authorization',
      label: 'engine-a',
      models: modelsA,
    });
    const sidecarB = await createMockSidecar({
      authToken: 'token-b',
      authHeader: 'authorization',
      label: 'engine-b',
      models: modelsB,
    });

    const events: string[] = [];
    let pauseNextProxyAPublish = false;
    let resolveProxyAPollPaused!: () => void;
    const proxyAPollPausedPromise = new Promise<void>((resolve) => {
      resolveProxyAPollPaused = resolve;
    });
    let releaseProxyAPoll!: () => void;
    const proxyAPollReleasePromise = new Promise<void>((resolve) => {
      releaseProxyAPoll = resolve;
    });
    let failNextCandidatePublish = false;
    let proxyAPublishCountAfterPause = 0;
    let proxyBPublishStarted = false;
    let proxyAToken: string | null = null;
    let proxyBToken: string | null = null;

    const air = await createPeerHarness('MacBook Air', bus, {
      healthIntervalMs: 30,
      publishEndpoint: async (ep) => {
        const isA = ep.models.some((m) => m.name.startsWith('Model-A'));
        const isB = ep.models.some((m) => m.name.startsWith('Model-B'));
        const label = isA ? 'A' : isB ? 'B' : 'unknown';

        if (isA && pauseNextProxyAPublish) {
          pauseNextProxyAPublish = false;
          events.push('A-poll-publish:start');
          resolveProxyAPollPaused();
          await proxyAPollReleasePromise;
          const unpub = await publishDesktopEndpoint(ep, endpointPath);
          events.push('A-poll-publish:end');
          return unpub;
        }

        if (isA && proxyBPublishStarted && !failNextCandidatePublish) {
          proxyAPublishCountAfterPause += 1;
        }

        if (failNextCandidatePublish && isA) {
          events.push('A-candidate-publish:fail');
          throw new Error('ENOSPC: replacement publish failed');
        }

        if (isB) {
          proxyBPublishStarted = true;
          events.push(`B-publish:start(${String(ep.models.length)})`);
        } else {
          events.push(`${label}-publish:start(${String(ep.models.length)})`);
        }
        const unpub = await publishDesktopEndpoint(ep, endpointPath);
        events.push(`${label}-publish:end(${String(ep.models.length)})`);
        return unpub;
      },
    });

    const addA = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Server A', url: sidecarA.url, token: 'token-a' },
    });
    const hostA = (addA as { ok: true; body: SavedRemoteHost }).body;

    const addB = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Server B', url: sidecarB.url, token: 'token-b' },
    });
    const hostB = (addB as { ok: true; body: SavedRemoteHost }).body;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    // 1. Connect to Proxy A -> initial publish completes.
    expect(
      (await air.manager.handleAction({ action: 'connect', payload: { mode: 'remote-engine', hostId: hostA.hostId } }))
        .ok,
    ).toBe(true);
    const snapA = air.manager.getRemoteEngineSnapshot()!;
    proxyAToken = snapA.localToken!;
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe(proxyAToken);

    // 2. Trigger a slow health-poll publish on Proxy A by mutating Sidecar A's model list.
    pauseNextProxyAPublish = true;
    modelsA.push({ id: 'Model-A-v2', model_family: 'qwen3' });
    await vi.advanceTimersByTimeAsync(30);
    await proxyAPollPausedPromise;

    // 3. While Proxy A's health-poll publishEndpoint is still in flight, start switching to Proxy B!
    const sidecarBPathsBefore = sidecarB.receivedPaths.length;
    const switchToBPromise = air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: hostB.hostId },
    });

    // Let Proxy B finish probing Sidecar B; it MUST wait for Proxy A's publisher to drain before writing!
    // The probe's /v1/models timeout timer is the last fake timer; it clears once the reply is read.
    await waitFor(
      () => sidecarB.receivedPaths.slice(sidecarBPathsBefore).includes('/v1/models') && vi.getTimerCount() === 0,
      3_000,
      'Proxy B to read the /v1/models probe reply',
    );
    expect(proxyBPublishStarted).toBe(false);

    // While paused, Proxy A's local HTTP server MUST remain 100% live and serving!
    const liveWhilePaused = await httpRequest(`${snapA.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${proxyAToken}` },
    });
    expect(liveWhilePaused.status).toBe(200);

    // 4. Release Proxy A's in-flight health-poll publish -> switch to Proxy B completes cleanly!
    releaseProxyAPoll();
    const switchToBRes = await switchToBPromise;
    expect(switchToBRes.ok).toBe(true);

    const snapB = air.manager.getRemoteEngineSnapshot()!;
    proxyBToken = snapB.localToken!;
    expect(proxyBToken).not.toBe(proxyAToken);

    // Proxy A's poll publish MUST have finished strictly BEFORE Proxy B's publish started!
    const aEndIdx = events.indexOf('A-poll-publish:end');
    const bStartIdx = events.indexOf('B-publish:start(1)');
    expect(aEndIdx).toBeGreaterThan(-1);
    expect(bStartIdx).toBeGreaterThan(aEndIdx);

    // Wait several health intervals: Proxy A must NEVER write again, and Proxy B's inference.json stays intact!
    const sidecarBPathsBeforeIntervals = sidecarB.receivedPaths.length;
    await vi.advanceTimersByTimeAsync(120);
    await waitFor(
      () => sidecarB.receivedPaths.slice(sidecarBPathsBeforeIntervals).includes('/v1/models'),
      3_000,
      'a Proxy B health poll inside those intervals',
    );
    expect(proxyAPublishCountAfterPause).toBe(0);
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe(proxyBToken);

    // 5. Attempt switching from Proxy B back to Server A with a failing candidate publishEndpoint:
    //    Proxy B MUST stay live, keep its inference.json, AND resume its periodic health publisher!
    failNextCandidatePublish = true;
    const failedSwitchBack = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: hostA.hostId },
    });
    expect(failedSwitchBack.ok).toBe(false);
    if (!failedSwitchBack.ok) {
      expect(failedSwitchBack.code).toBe('E_UNAVAILABLE');
      expect(failedSwitchBack.message).toContain('ENOSPC');
    }

    expect(air.manager.getState().active.hostId).toBe(hostB.hostId);
    expect(air.manager.getState().active.status).toBe('connected');
    expect((await readDesktopEndpoint(endpointPath))?.token).toBe(proxyBToken);

    // Mutate Sidecar B's model list -> resumed Proxy B health poll detects and publishes the new model!
    modelsB.push({ id: 'Model-B-v2', model_family: 'llama' });
    await vi.advanceTimersByTimeAsync(30);
    await waitFor(
      () => events.includes('B-publish:end(2)'),
      3_000,
      'resumed Proxy B health poll publishes updated model list',
    );
    const updatedEndpoint = await readDesktopEndpoint(endpointPath);
    expect(updatedEndpoint?.token).toBe(proxyBToken);
    expect(updatedEndpoint?.models.map((m) => m.name)).toContain('Model-B-v2');
  });

  it('Round-4 Fix 1: republishNow() restores inference.json when a starting local sidecar overwrites and unlinks it during Remote Engine switch', async () => {
    const bus = createMockMdnsBus();
    const endpointDir = await makeTempDir('portato-r4-fix1-');
    const endpointPath = join(endpointDir, 'inference.json');

    const remoteSidecar = await createMockSidecar({
      authToken: 'remote-r4-token',
      authHeader: 'authorization',
      label: 'remote-r4',
      models: [{ id: 'Remote-Model-R4', model_family: 'qwen3' }],
    });

    let sawInitialRemotePublish = false;
    let simulateUnlinkAfterWrite = true;

    const air = await createPeerHarness('MacBook Air', bus, {
      publishEndpoint: (ep) => publishDesktopEndpoint(ep, endpointPath),
      onRemoteEngineModeChange: async (active) => {
        if (!active) return;
        const beforeSidecarRace = await readDesktopEndpoint(endpointPath);
        sawInitialRemotePublish = beforeSidecarRace?.models.some((m) => m.name === 'Remote-Model-R4') === true;

        // Simulate a starting local sidecar racing to publish its own inference.json and then
        // unlinking it on shutdown while `onRemoteEngineModeChange(true)` waits for exit.
        const lateSidecarEndpoint: DesktopEndpoint = {
          version: 1,
          pid: process.pid,
          url: 'http://127.0.0.1:29999',
          token: 'late-local-sidecar-token',
          models: [
            { name: 'Late-Local-Model', path: '/local/late', base: 'Late-Local-Model', variant: '4bit', format: 'mlx' },
          ],
        };
        const unpublishLateSidecar = await publishDesktopEndpoint(lateSidecarEndpoint, endpointPath);
        if (simulateUnlinkAfterWrite) {
          await unpublishLateSidecar();
          expect(await readDesktopEndpoint(endpointPath)).toBeNull();
        }
      },
    });

    const addRes = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Remote R4', url: remoteSidecar.url, token: 'remote-r4-token' },
    });
    const host = (addRes as { ok: true; body: SavedRemoteHost }).body;

    // 1. Late sidecar writes + unlinks inference.json inside onRemoteEngineModeChange(true)
    const conn1 = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(conn1.ok).toBe(true);
    expect(sawInitialRemotePublish).toBe(true);

    const snap1 = air.manager.getRemoteEngineSnapshot()!;
    const published1 = await readDesktopEndpoint(endpointPath);
    expect(published1).not.toBeNull();
    expect(published1!.url).toBe(snap1.localUrl);
    expect(published1!.token).toBe(snap1.localToken);
    expect(published1!.models.map((m) => m.name)).toEqual(['Remote-Model-R4']);

    const modelsRes = await httpRequest(`${published1!.url}/v1/models`, {
      headers: { Authorization: `Bearer ${published1!.token}` },
    });
    expect(modelsRes.status).toBe(200);
    expect(JSON.parse(modelsRes.body)).toMatchObject({ data: [{ id: 'Remote-Model-R4' }] });

    // Disconnect back to local -> proxy unpublishes cleanly (proving republishNow updated unpublishHandle)
    const backLocal = await air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } });
    expect(backLocal.ok).toBe(true);
    expect(await readDesktopEndpoint(endpointPath)).toBeNull();

    // 2. Late sidecar overwrites inference.json and exits WITHOUT unlinking -> republishNow reclaims it
    simulateUnlinkAfterWrite = false;
    const conn2 = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(conn2.ok).toBe(true);
    const snap2 = air.manager.getRemoteEngineSnapshot()!;
    const published2 = await readDesktopEndpoint(endpointPath);
    expect(published2).not.toBeNull();
    expect(published2!.url).toBe(snap2.localUrl);
    expect(published2!.token).toBe(snap2.localToken);
    expect(published2!.models.map((m) => m.name)).toEqual(['Remote-Model-R4']);
  });

  it('Round-4 Fix 2: failing lastConnectedAt disk write during boot resume never traps init() or leaves manager stuck in 503', async () => {
    const bus = createMockMdnsBus();
    const remoteSidecar = await createMockSidecar({
      authToken: 'boot-r4-token',
      authHeader: 'authorization',
      label: 'boot-r4',
      models: [{ id: 'Boot-Resume-Model', model_family: 'qwen3' }],
    });

    const air = await createPeerHarness('MacBook Air', bus);
    const addRes = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Boot Server', url: remoteSidecar.url, token: 'boot-r4-token' },
    });
    const host = (addRes as { ok: true; body: SavedRemoteHost }).body;

    const connRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(connRes.ok).toBe(true);
    await air.manager.dispose();

    // Simulate config.json disk writes failing during boot resume (`lastConnectedAt` bookkeeping).
    let failConfigWrites = true;
    let failedWriteAttempts = 0;
    const airRestarted = await createPeerHarness('MacBook Air', bus, {
      remoteDir: air.remoteDir,
      secretBox: air.secretBox,
      writePrivateFile: async (filePath, content) => {
        if (failConfigWrites && filePath.endsWith('config.json')) {
          failedWriteAttempts += 1;
          throw new Error('EACCES: simulated read-only config.json during boot resume');
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });

    // init() resolved cleanly despite failed lastConnectedAt write, and remote engine is live!
    expect(failedWriteAttempts).toBeGreaterThanOrEqual(1);
    const bootedState = airRestarted.manager.getState();
    expect(bootedState.available).toBe(true);
    expect(bootedState.active.mode).toBe('remote-engine');
    expect(bootedState.active.status).toBe('connected');

    const getStateRes = await airRestarted.manager.handleAction({ action: 'get-state' });
    expect(getStateRes.ok).toBe(true);

    const snap = airRestarted.manager.getRemoteEngineSnapshot()!;
    const modelsRes = await httpRequest(`${snap.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snap.localToken!}` },
    });
    expect(modelsRes.status).toBe(200);

    // Recover disk writes and switch back to local -> succeeds (never trapped in 503)!
    failConfigWrites = false;
    const backLocal = await airRestarted.manager.handleAction({
      action: 'connect',
      payload: { mode: 'local' },
    });
    expect(backLocal.ok).toBe(true);
    expect(airRestarted.manager.getState().active.mode).toBe('local');

    // Also verify init() clears initPromise on identity/store load failure so a retry can succeed.
    const parentDir = await makeTempDir('portato-r4-retry-init-');
    const blockedRemoteDir = join(parentDir, 'blocked-remote-dir');
    await writeFile(blockedRemoteDir, 'not-a-directory', 'utf8');

    const retryManager = createRemoteManager({
      remoteDir: blockedRemoteDir,
      secretBox: createTestSecretBox(),
      bindHost: '127.0.0.1',
      gatewayPortOverride: 0,
      mdnsSocketFactory: bus.createSocketFactory(),
      mdnsGoodbyeDelayMs: 0,
      mdnsQueryIntervalMs: 0,
      mdnsSweepIntervalMs: 0,
      healthIntervalMs: 0,
      getInferenceTarget: () => null,
      openHostControlPort: async () => null,
      attachRemoteControlRenderer: () => {},
      restoreLocalRenderer: () => {},
    });
    cleanups.push(() => retryManager.dispose());

    await expect(retryManager.init()).rejects.toThrow();

    // Remove blocking file -> retrying init() now succeeds!
    await rm(blockedRemoteDir, { force: true });
    const recoveredState = await retryManager.init();
    expect(recoveredState.available).toBe(true);
    const retryAction = await retryManager.handleAction({ action: 'get-state' });
    expect(retryAction.ok).toBe(true);
  });

  it('Round-4 Fix 4: auto-reconnect in Mode 1 invokes attachRemoteControlRenderer with a fresh connector to bump port generation and invalidate UI queries', async () => {
    const bus = createMockMdnsBus();

    // Reserve an explicit free port so Studio can stop and restart on the exact same port.
    const probe = http.createServer();
    const fixedPort = await new Promise<number>((resolve, reject) => {
      probe.once('error', reject);
      probe.listen(0, '127.0.0.1', () => {
        const p = (probe.address() as AddressInfo).port;
        probe.close(() => resolve(p));
      });
    });

    const studio = await createPeerHarness('Mac Studio', bus, {
      gatewayPortOverride: undefined,
    });
    const air = await createPeerHarness('MacBook Air', bus, {
      reconnectBaseMs: 30,
      reconnectMaxMs: 60,
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    const startRes = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control', port: fixedPort, advertiseMdns: false },
    });
    expect(startRes.ok).toBe(true);
    const studioHostId = studio.manager.getState().host.hostId;

    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    expect((await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);

    const connRes = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: studioHostId },
    });
    expect(connRes.ok).toBe(true);
    expect(air.attachedRendererConnectors).toHaveLength(1);
    expect(air.attachedRendererPorts).toHaveLength(1);

    let gen1Down = false;
    const rpc1 = createRpcClient(air.attachedRendererPorts[0]!, {
      timeoutMs: 3_000,
      onDown: () => {
        gen1Down = true;
      },
    });
    cleanups.push(() => rpc1.close());

    const gen1LiveEvents: unknown[] = [];
    const unsub1 = rpc1.watchLive((ev) => gen1LiveEvents.push(ev));
    cleanups.push(unsub1);
    await waitFor(() => studio.studioLiveListeners.size === 1, 3_000, 'gen-1 watch registered on Studio');

    const initialCall = await rpc1.call({ method: 'GET', path: '/api/host' });
    expect(initialCall.ok).toBe(true);

    // Drop Mac Studio's gateway WS cleanly by stopping host sharing.
    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'off' } });
    await waitFor(
      () => air.manager.getState().active.status === 'reconnecting',
      3_000,
      'Air enters reconnecting after Studio drops WS',
    );
    // While offline, gen-1 renderer port stays alive so user can still switch back to local.
    expect(gen1Down).toBe(false);
    expect(air.attachedRendererConnectors).toHaveLength(1);

    // Restore Mac Studio's gateway on the same port -> Air auto-reconnects and swaps renderer connector!
    const restartRes = await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'control', port: fixedPort, advertiseMdns: false },
    });
    expect(restartRes.ok).toBe(true);

    await fireReconnectBackoff(air, 60);
    await waitFor(
      () =>
        air.manager.getState().active.status === 'connected' &&
        air.attachedRendererConnectors.length === 2 &&
        air.attachedRendererPorts.length === 2,
      3_000,
      'attachRemoteControlRenderer called with fresh connector on auto-reconnect',
    );

    // Fresh connector instance (triggers broker.setExternalRenderer -> generation + 1) and old port retired.
    expect(air.attachedRendererConnectors[1]).not.toBe(air.attachedRendererConnectors[0]);
    await waitFor(() => gen1Down, 3_000, 'gen-1 renderer port retired on reconnect swap');

    // Fresh gen-2 port serves RPC calls and replays fresh connected RemoteState on watchLive!
    const rpc2 = createRpcClient(air.attachedRendererPorts[1]!, { timeoutMs: 3_000 });
    cleanups.push(() => rpc2.close());

    const postReconnectCall = await rpc2.call({ method: 'GET', path: '/api/host' });
    expect(postReconnectCall).toEqual({
      ok: true,
      status: 200,
      body: { host: 'Mac Studio', method: 'GET', path: '/api/host' },
    });
    // Retired gen-1 subscription MUST NOT have been replayed onto the new WebSocket: a replay would reach Studio
    // ahead of the call just answered on that same socket.
    expect(studio.studioLiveListeners.size).toBe(0);

    const gen2LiveEvents: unknown[] = [];
    const unsub2 = rpc2.watchLive((ev) => gen2LiveEvents.push(ev));
    cleanups.push(unsub2);
    await waitFor(
      () =>
        studio.studioLiveListeners.size === 1 &&
        gen2LiveEvents.some(
          (ev) =>
            (ev as { type?: string; state?: RemoteState }).type === 'remote' &&
            (ev as { state?: RemoteState }).state?.active.status === 'connected',
        ),
      3_000,
      'gen-2 watchLive receives connected local RemoteState and subscribes on Studio',
    );
  });

  it('Round-4 Fix 3: handlePairHost enforces bounded total pairing deadline across many candidate addresses and aborts cleanly with E_TIMEOUT', async () => {
    const bus = createMockMdnsBus();

    // Local silent TCP listener that accepts sockets and never completes TLS, guaranteeing deterministic timeouts.
    const hangingSockets = new Set<net.Socket>();
    let attemptedConnections = 0;
    const hangingServer = net.createServer((socket) => {
      attemptedConnections += 1;
      hangingSockets.add(socket);
      socket.once('close', () => {
        hangingSockets.delete(socket);
      });
      socket.on('error', () => {});
    });
    const hangingPort = await new Promise<number>((resolve, reject) => {
      hangingServer.once('error', reject);
      hangingServer.listen({ port: 0, host: '::', ipv6Only: false }, () => {
        resolve((hangingServer.address() as AddressInfo).port);
      });
    });
    cleanups.push(async () => {
      for (const sock of hangingSockets) {
        sock.destroy();
      }
      await new Promise<void>((resolve) => {
        hangingServer.close(() => resolve());
      });
    });

    const tenUnreachableCandidates = [
      '127.0.0.1',
      '::1',
      '0:0:0:0:0:0:0:1',
      '0000::1',
      '::0:1',
      '::0001',
      '0::1',
      '::0000:1',
      '::ffff:127.0.0.1',
      '::ffff:7f00:1',
    ];

    const pairingCode = encodePairingCode({
      version: 1,
      hostId: 'unreachable-studio-id',
      hostName: 'Unreachable Studio',
      addresses: tenUnreachableCandidates,
      port: hangingPort,
      certFingerprint256: 'AA'.repeat(32),
      shortCode: 'ABCD-1234',
      pin: '123456',
      scope: 'inference',
      expiresAt: Date.now() + 60_000,
    });

    // Each attempt's timeout fires only after the hanging listener has taken its connection.
    const pairStepByStep = async (peer: TestPeerHarness): Promise<{ res: ApiResponse; elapsedMs: number }> => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
      const startedAt = Date.now();
      let settled = false;
      const pairing = peer.manager.handleAction({ action: 'pair-host', payload: { pairingCode } }).finally(() => {
        settled = true;
      });
      let taken = attemptedConnections;
      for (;;) {
        await waitFor(() => settled || attemptedConnections > taken, 5_000, 'the next pairing attempt');
        if (settled) break;
        taken = attemptedConnections;
        await vi.advanceTimersToNextTimerAsync();
      }
      const res = await pairing;
      const elapsedMs = Date.now() - startedAt;
      vi.useRealTimers();
      return { res, elapsedMs };
    };

    const air = await createPeerHarness('MacBook Air', bus, {
      pairTimeoutMs: 120,
      maxPairBudgetMs: 260,
    });

    const { res: pairRes, elapsedMs } = await pairStepByStep(air);

    expect(pairRes.ok).toBe(false);
    if (!pairRes.ok) {
      expect(pairRes.code).toBe('E_TIMEOUT');
      expect(pairRes.status).toBe(504);
    }
    // Must abort well below 10 * 120ms = 1200ms and stay bounded near maxPairBudgetMs (260ms).
    expect(elapsedMs).toBeLessThan(850);
    expect(attemptedConnections).toBeGreaterThanOrEqual(1);
    expect(attemptedConnections).toBeLessThan(tenUnreachableCandidates.length);

    // Also verify the 8-candidate cap when per-attempt timeout is short enough to exhaust all candidates within budget.
    attemptedConnections = 0;
    const airCapped = await createPeerHarness('MacBook Air Capped', bus, {
      pairTimeoutMs: 25,
      maxPairBudgetMs: 5_000,
    });
    const { res: cappedRes } = await pairStepByStep(airCapped);
    expect(cappedRes.ok).toBe(false);
    if (!cappedRes.ok) {
      expect(cappedRes.code).toBe('E_TIMEOUT');
      expect(cappedRes.status).toBe(504);
    }
    expect(attemptedConnections).toBeLessThanOrEqual(8);
  });

  // =========================================================================
  // Mode 2 Remote Engine Telemetry (Host RPC Port Reuse + Client Actions)
  // =========================================================================

  it('serves remote-engine-live and remote-engine-series end-to-end for inference-scoped Mode 2 clients, reuses host port, cleans up on stop/dispose, and rejects local mode', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ authToken: 'studio-telemetry-secret' });

    const studioLivePayload = {
      now: 1_700_000_100_000,
      status: 'running',
      supervisor: {
        state: 'running',
        pid: 4242,
        generation: 1,
        streak: 0,
        shortLivedFailures: 0,
        lastExit: null,
        healthStatus: 'ok',
        nativeErrorCount: 0,
        nativeErrorsCapped: false,
        lastNativeErrorContext: null,
        lastNativeErrorAt: null,
        failureReason: null,
        writtenAt: 1_700_000_099_000,
      },
      processes: [
        {
          pid: 4242,
          startedAt: 1_700_000_000_000,
          ts: 1_700_000_099_500,
          intervalMs: 1000,
          host: 'desktop',
          version: '0.1.0',
          port: sidecar.port,
          status: 'running',
          ageMs: 500,
          formFactor: 'desktop',
          persistPagedCache: true,
          coldCapture: null,
          health: 'ok',
          mem: {
            active: 16_000_000_000,
            peak: 18_000_000_000,
            cache: 2_000_000_000,
            wiredLimit: 128_000_000_000,
            rss: 17_000_000_000,
          },
          governor: null,
          work: { ms: { loading: 0, waiting: 0, prepare: 12, prefill: 240, decode: 1200, running: 0 } },
          rates: { windowMs: 10_000, outputTps: 88.4, prefillTps: 2100 },
          loading: [],
          counters: { ok: 10, error: 0, cancelled: 0, outputTokens: 4096, loads: 1, rejected: 0 },
          models: [],
          turns: [
            {
              traceId: 'turn-studio-1',
              model: 'Qwen/Qwen3-32B-4bit',
              startedAt: 1_700_000_099_000,
              stream: true,
              clientSession: 'private-studio-session',
            },
          ],
        },
      ],
    };

    const studioSeriesPayload = {
      range: { from: 1_700_000_000_000, to: 1_700_000_060_000 },
      bucketMs: 5_000,
      points: [
        {
          t: 1_700_000_000_000,
          samples: 5,
          memActiveAvg: 16_000_000_000,
          memActiveMax: 16_000_000_000,
          memPeakMax: 18_000_000_000,
          memCacheAvg: 2_000_000_000,
          rssMax: 17_000_000_000,
          inFlightAvg: 1,
          inFlightMax: 1,
          queuedMax: 0,
          busyMs: 1000,
          okTurns: 1,
          errorTurns: 0,
          cancelledTurns: 0,
          outTokens: 200,
          rejected: 0,
          phaseMs: { loading: 0, waiting: 0, prepare: 12, prefill: 240, decode: 748, running: 0 },
          rateOutTokens: 199,
          rateOutMs: 748,
          ratePrefillTokens: 512,
          ratePrefillMs: 240,
        },
      ],
      procs: [],
      loads: [],
      sched: [],
    };

    let hostControlPortOpens = 0;
    let hostControlPortCloses = 0;
    const hostTelemetryCalls: ApiCall[] = [];

    const hostRuntime: RpcRuntime = {
      async call(call: ApiCall): Promise<ApiResponse> {
        hostTelemetryCalls.push(call);
        if (call.method === 'GET' && call.path === '/api/runtime/live') {
          return { ok: true, status: 200, body: studioLivePayload };
        }
        if (call.method === 'GET' && call.path.startsWith('/api/runtime/series?')) {
          return { ok: true, status: 200, body: studioSeriesPayload };
        }
        return { ok: false, status: 404, code: 'E_NOT_FOUND', message: `Unexpected path: ${call.path}` };
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
    };

    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
      openHostControlPort: async () => {
        hostControlPortOpens += 1;
        const [gatewayEnd, runtimeEnd] = createPairedRpcPorts();
        const disposeRuntime = serveRuntimeOverPort(hostRuntime, runtimeEnd);
        const origClose = gatewayEnd.close.bind(gatewayEnd);
        let closed = false;
        const wrapped: RpcPort = {
          postMessage: (msg) => gatewayEnd.postMessage(msg),
          listen: (events) => gatewayEnd.listen(events),
          close: () => {
            if (!closed) {
              closed = true;
              hostControlPortCloses += 1;
            }
            origClose();
          },
        };
        cleanups.push(() => {
          disposeRuntime();
          runtimeEnd.close();
          gatewayEnd.close();
        });
        return wrapped;
      },
    });
    const air = await createPeerHarness('MacBook Air', bus);

    // 1. In local mode, remote-engine-live & remote-engine-series return 409 E_CONFLICT.
    const localLive = await air.manager.handleAction({ action: 'remote-engine-live' });
    expect(localLive).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Remote engine is not active.',
    });
    const localSeries = await air.manager.handleAction({
      action: 'remote-engine-series',
      from: 1_700_000_000_000,
      to: 1_700_000_060_000,
      bucketMs: 5_000,
    });
    expect(localSeries).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Remote engine is not active.',
    });

    // Neither action is exposed via /api/remote/* (dispatchLocalRemoteCall).
    const hiddenLive = await dispatchLocalRemoteCall({ method: 'GET', path: '/api/remote/engine/live' }, (req) =>
      air.manager.handleAction(req),
    );
    expect(hiddenLive.ok).toBe(false);
    if (!hiddenLive.ok) expect(hiddenLive.code).toBe('E_NOT_FOUND');

    // 2. Mac Studio shares inference-only; MacBook Air pairs with inference-only scope and connects in Mode 2.
    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'inference', advertiseMdns: false } });
    const studioHostId = studio.manager.getState().host.hostId;
    const pairStart = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    expect(pairStart.ok).toBe(true);
    const { pairingCode } = (pairStart as { ok: true; body: PairingSessionInfo }).body;
    const paired = await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    expect(paired.ok).toBe(true);

    const conn = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: studioHostId },
    });
    expect(conn.ok).toBe(true);
    // Telemetry port must NOT have been opened eagerly before any telemetry call arrives.
    expect(hostControlPortOpens).toBe(0);

    // 3. Fire concurrent live + series calls from MacBook Air -> host opens ONE RpcPort and reuses it!
    const [liveRes1, seriesRes1, liveRes2] = await Promise.all([
      air.manager.handleAction({ action: 'remote-engine-live' }),
      air.manager.handleAction({
        action: 'remote-engine-series',
        from: 1_700_000_000_000,
        to: 1_700_000_060_000,
        bucketMs: 5_000,
      }),
      air.manager.handleAction({ action: 'remote-engine-live' }),
    ]);

    expect(liveRes1.ok).toBe(true);
    if (liveRes1.ok) {
      const body = liveRes1.body as {
        status: string;
        supervisor: unknown;
        processes: Array<{ pid: number; turns: Array<{ clientSession: unknown }> }>;
      };
      expect(body.status).toBe('running');
      expect(body.supervisor).toBeNull();
      expect(body.processes[0]?.pid).toBe(4242);
      expect(body.processes[0]?.turns[0]?.clientSession).toBeNull();
    }
    expect(liveRes2.ok).toBe(true);
    expect(seriesRes1).toEqual({ ok: true, status: 200, body: studioSeriesPayload });
    expect(hostControlPortOpens).toBe(1);
    expect(hostControlPortCloses).toBe(0);
    // The gateway asks once at start whether this Mac draws views, for the ping replies.
    expect(hostTelemetryCalls.map((c) => `${c.method} ${c.path}`).sort()).toEqual([
      'GET /api/chat/ui',
      'GET /api/runtime/live',
      'GET /api/runtime/live',
      'GET /api/runtime/series?from=1700000000000&to=1700000060000&bucketMs=5000',
    ]);

    // 4. Invalid series params on client -> 400 E_BAD_REQUEST before hitting host.
    const badSeries = await air.manager.handleAction({
      action: 'remote-engine-series',
      from: 0,
      to: 2001 * 5_000,
      bucketMs: 5_000,
    });
    expect(badSeries.ok).toBe(false);
    if (!badSeries.ok) {
      expect(badSeries.code).toBe('E_BAD_REQUEST');
      expect(badSeries.status).toBe(400);
    }

    // 5. Stopping host sharing closes the host telemetry port cleanly.
    await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'off' } });
    expect(hostControlPortCloses).toBe(1);

    // 6. Re-enabling host sharing lazily opens a fresh port on next request, and dispose() closes it.
    const fixedPort = studio.manager.getState().host.port;
    await studio.manager.handleAction({
      action: 'update-host',
      payload: { mode: 'inference', port: fixedPort, advertiseMdns: false },
    });
    const newPort = studio.manager.getState().host.boundPort!;
    // Reconnect Air to new ephemeral port (since gatewayPortOverride: 0 binds a fresh port).
    const pairStart2 = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    const { pairingCode: code2 } = (pairStart2 as { ok: true; body: PairingSessionInfo }).body;
    await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode: code2 } });
    const conn2 = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: studioHostId },
    });
    expect(conn2.ok).toBe(true);
    expect(air.manager.getState().active.hostAddress).toBe(`127.0.0.1:${String(newPort)}`);

    const liveAfterRestart = await air.manager.handleAction({ action: 'remote-engine-live' });
    expect(liveAfterRestart.ok).toBe(true);
    expect(hostControlPortOpens).toBe(2);
    expect(hostControlPortCloses).toBe(1);

    await studio.manager.dispose();
    expect(hostControlPortCloses).toBe(2);

    // 7. Offline boot resume (activeMode === 'remote-engine', engineProxy === null):
    // remote-engine-live returns unresponsive snapshot, remote-engine-series returns empty series.
    await air.manager.dispose();
    const airOffline = await createPeerHarness('MacBook Air', bus, {
      remoteDir: air.remoteDir,
      secretBox: air.secretBox,
      probeTimeoutMs: 300,
    });
    expect(airOffline.manager.getState().active.mode).toBe('remote-engine');
    expect(airOffline.manager.getState().active.status).toBe('error');

    const offlineLive = await airOffline.manager.handleAction({ action: 'remote-engine-live' });
    expect(offlineLive.ok).toBe(true);
    if (offlineLive.ok) {
      expect(offlineLive.body).toEqual({
        now: expect.any(Number),
        status: 'unresponsive',
        supervisor: null,
        processes: [],
      });
    }
    const offlineSeries = await airOffline.manager.handleAction({
      action: 'remote-engine-series',
      from: 1_000,
      to: 61_000,
      bucketMs: 5_000,
    });
    expect(offlineSeries).toEqual({
      ok: true,
      status: 200,
      body: {
        range: { from: 1_000, to: 61_000 },
        bucketMs: 5_000,
        points: [],
        procs: [],
        loads: [],
        sched: [],
      },
    });
  });

  it('3-device isolation: Mac A paired only to Mac B receives ONLY Mac B local telemetry even while Mac B is in Mode 2 connected to Mac C', async () => {
    const bus = createMockMdnsBus();
    const nowMs = Date.now();
    const seriesFrom = Math.floor((nowMs - 60_000) / 5_000) * 5_000;
    const seriesTo = seriesFrom + 60_000;
    const sampleTs = seriesFrom + 10_000;

    // Mac C: third-party host with its own private telemetry (Mac A is NEVER paired with Mac C).
    const sidecarC = await createMockSidecar({
      authToken: 'mac-c-secret',
      models: [{ id: 'mac-c-private-model', model_family: 'qwen3' }],
      label: 'mac-c-sidecar',
    });

    const macCLivePayload: RuntimeLive = {
      now: nowMs,
      status: 'running',
      supervisor: null,
      processes: [
        {
          pid: 9903,
          startedAt: nowMs - 120_000,
          ts: nowMs,
          intervalMs: 1000,
          host: 'desktop',
          version: 'mac-c-secret',
          port: sidecarC.port,
          status: 'running',
          ageMs: 0,
          formFactor: 'desktop',
          persistPagedCache: true,
          coldCapture: null,
          health: 'ok',
          mem: {
            active: 40_000_000_000,
            peak: 42_000_000_000,
            cache: 2_000_000_000,
            wiredLimit: 192_000_000_000,
            rss: 41_000_000_000,
          },
          governor: null,
          work: { ms: { loading: 0, waiting: 0, prepare: 1, prefill: 20, decode: 200, running: 0 } },
          rates: { windowMs: 10_000, outputTps: 111, prefillTps: 2222 },
          loading: [],
          counters: { ok: 7, error: 0, cancelled: 0, outputTokens: 700, loads: 1, rejected: 0 },
          models: [],
          turns: [],
        },
      ],
    };

    const macCSeriesPayload: RuntimeSeries = {
      range: { from: seriesFrom, to: seriesTo },
      bucketMs: 5_000,
      points: [],
      procs: [
        {
          procKey: 'mac-c-proc-9903',
          pid: 9903,
          startedAt: nowMs - 120_000,
          host: 'desktop',
          version: 'mac-c-secret',
          port: sidecarC.port,
          chip: 'Mac C Ultra Secret',
          wiredLimitBytes: 192_000_000_000,
          totalMemBytes: 256_000_000_000,
          firstTs: seriesFrom,
          lastTs: seriesTo,
          exitTs: null,
        },
      ],
      loads: [],
      sched: [],
    };

    let macCTelemetryCalls = 0;
    const macC = await createPeerHarness('Mac C', bus, {
      getInferenceTarget: () => ({ url: sidecarC.url, authToken: sidecarC.authToken }),
      studioCallHandler: async (call) => {
        if (call.method === 'GET' && call.path === '/api/runtime/live') {
          macCTelemetryCalls += 1;
          return { ok: true, status: 200, body: macCLivePayload };
        }
        if (call.method === 'GET' && call.path.startsWith('/api/runtime/series?')) {
          macCTelemetryCalls += 1;
          return { ok: true, status: 200, body: macCSeriesPayload };
        }
        return { ok: false, status: 404, code: 'E_NOT_FOUND', message: `Unexpected path: ${call.path}` };
      },
    });
    await macC.manager.handleAction({ action: 'update-host', payload: { mode: 'inference', advertiseMdns: false } });
    const macCHostId = macC.manager.getState().host.hostId;
    const macCPairStart = await macC.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'inference' },
    });
    expect(macCPairStart.ok).toBe(true);
    const { pairingCode: macCPairCode } = (macCPairStart as { ok: true; body: PairingSessionInfo }).body;

    // Mac B: real DashboardRuntime with its own local heartbeat + local SQLite series,
    // wired to Mac B's RemoteManager AND scoped via createRemoteScopedRuntime for incoming remote ports.
    const sidecarB = await createMockSidecar({
      authToken: 'mac-b-secret',
      models: [{ id: 'mac-b-local-model', model_family: 'qwen3' }],
      label: 'mac-b-sidecar',
    });
    const macBDashDir = await makeTempDir('portato-mac-b-dash-');
    const macBRuntimeDir = join(macBDashDir, 'runtime');
    await mkdir(join(macBDashDir, 'models'), { recursive: true });
    await mkdir(join(macBDashDir, 'traces'), { recursive: true });
    await mkdir(macBRuntimeDir, { recursive: true });

    const macBStartedAt = nowMs - 60_000;
    await writeFile(
      join(macBRuntimeDir, `live-${String(process.pid)}.json`),
      JSON.stringify({
        v: 3,
        pid: process.pid,
        startedAt: macBStartedAt,
        ts: nowMs,
        intervalMs: 1000,
        host: 'desktop',
        version: 'mac-b-local',
        port: sidecarB.port,
        formFactor: 'desktop',
        persistPagedCache: true,
        coldCapture: null,
        health: 'ok',
        mem: {
          active: 12_000_000_000,
          peak: 13_000_000_000,
          cache: 1_000_000_000,
          wiredLimit: 64_000_000_000,
          rss: 12_500_000_000,
        },
        governor: null,
        work: { ms: { loading: 0, waiting: 0, prepare: 2, prefill: 30, decode: 150, running: 0 } },
        rates: { windowMs: 10_000, outputTps: 44, prefillTps: 888 },
        loading: [],
        counters: { ok: 3, error: 0, cancelled: 0, outputTokens: 300, loads: 1, rejected: 0 },
        models: [],
        turns: [],
      }),
    );

    const dayPrefix = new Date(sampleTs).toISOString().slice(0, 10);
    await writeFile(
      join(macBRuntimeDir, `${dayPrefix}-${String(process.pid)}.jsonl`),
      `${[
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: sampleTs,
          pid: process.pid,
          startedAt: macBStartedAt,
          host: 'desktop',
          version: 'mac-b-local',
          port: sidecarB.port,
          wiredLimitBytes: 64_000_000_000,
          totalMemBytes: 96_000_000_000,
          chip: 'Mac B Local Chip',
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: sampleTs,
          pid: process.pid,
          startedAt: macBStartedAt,
          dtMs: 5000,
          busy: true,
          busyMs: 1200,
          health: 'ok',
          memActive: 12_000_000_000,
          memPeak: 13_000_000_000,
          memCache: 1_000_000_000,
          rss: 12_500_000_000,
          inFlight: 1,
          queued: 0,
          resident: 1,
          dOk: 1,
          dError: 0,
          dCancelled: 0,
          dOutTokens: 120,
          dRejected: 0,
        }),
      ].join('\n')}\n`,
    );

    let macBManagerRef: RemoteManager | null = null;
    const macBRuntime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir: join(macBDashDir, 'models'),
      tracesDir: join(macBDashDir, 'traces'),
      runtimeDir: macBRuntimeDir,
      supervisorPath: join(macBDashDir, 'supervisor.json'),
      agentHome: join(macBDashDir, 'agent-home'),
      chat: { tempRoots: [], root: join(macBDashDir, 'chat'), homeDir: join(macBDashDir, 'home') },
      probeHostGpu: async () => undefined,
      remoteControl: async (req) => {
        if (macBManagerRef === null) {
          return { ok: false, status: 503, code: 'E_UNAVAILABLE', message: 'Not initialized' };
        }
        return await macBManagerRef.handleAction(req);
      },
    });
    cleanups.push(() => macBRuntime.close());
    await macBRuntime.ingestNow();

    const macB = await createPeerHarness('Mac B', bus, {
      getInferenceTarget: () => ({ url: sidecarB.url, authToken: sidecarB.authToken }),
      onStateChange: (state) => {
        macBRuntime.setRemoteState(state);
      },
      openHostControlPort: async () => {
        const [gatewayEnd, runtimeEnd] = createPairedRpcPorts();
        const disposeRuntime = serveRuntimeOverPort(createRemoteScopedRuntime(macBRuntime), runtimeEnd);
        cleanups.push(() => {
          disposeRuntime();
          runtimeEnd.close();
          gatewayEnd.close();
        });
        return gatewayEnd;
      },
    });
    macBManagerRef = macB.manager;
    macBRuntime.setRemoteState(macB.manager.getState());

    // Mac B pairs with Mac C and connects to Mac C in Mode 2 (remote-engine).
    const bPairedC = await macB.manager.handleAction({ action: 'pair-host', payload: { pairingCode: macCPairCode } });
    expect(bPairedC.ok).toBe(true);
    const bConnC = await macB.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: macCHostId },
    });
    expect(bConnC.ok).toBe(true);

    // Sanity check: Mac B's OWN local dashboard sees Mac C's telemetry because Mac B is in Mode 2 connected to Mac C!
    const bOwnLive = await macBRuntime.call({ method: 'GET', path: '/api/runtime/live' });
    expect(bOwnLive.ok).toBe(true);
    expect(bOwnLive.ok ? (bOwnLive.body as RuntimeLive).processes[0]?.pid : null).toBe(9903);
    const bOwnSeries = await macBRuntime.call({
      method: 'GET',
      path: `/api/runtime/series?from=${String(seriesFrom)}&to=${String(seriesTo)}&bucketMs=5000`,
    });
    expect(bOwnSeries.ok).toBe(true);
    expect(bOwnSeries.ok ? (bOwnSeries.body as RuntimeSeries).procs[0]?.chip : null).toBe('Mac C Ultra Secret');

    // Now Mac B shares inference; Mac A pairs ONLY with Mac B and connects to Mac B in Mode 2.
    await macB.manager.handleAction({ action: 'update-host', payload: { mode: 'inference', advertiseMdns: false } });
    const macBHostId = macB.manager.getState().host.hostId;
    const macBPairStart = await macB.manager.handleAction({
      action: 'start-pairing',
      payload: { scope: 'inference' },
    });
    expect(macBPairStart.ok).toBe(true);
    const { pairingCode: macBPairCode } = (macBPairStart as { ok: true; body: PairingSessionInfo }).body;

    const macA = await createPeerHarness('Mac A', bus);
    const aPairedB = await macA.manager.handleAction({ action: 'pair-host', payload: { pairingCode: macBPairCode } });
    expect(aPairedB.ok).toBe(true);
    const aConnB = await macA.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: macBHostId },
    });
    expect(aConnB.ok).toBe(true);

    // Record Mac C call count before Mac A queries Mac B.
    const macCCallsBefore = macCTelemetryCalls;

    // Mac A queries live & series through Mac B -> MUST receive ONLY Mac B's local telemetry, NEVER Mac C's!
    const aLiveRes = await macA.manager.handleAction({ action: 'remote-engine-live' });
    expect(aLiveRes.ok).toBe(true);
    if (aLiveRes.ok) {
      const live = aLiveRes.body as RuntimeLive;
      expect(live.status).toBe('running');
      expect(live.supervisor).toBeNull();
      expect(live.processes).toHaveLength(1);
      expect(live.processes[0]?.pid).toBe(process.pid);
      expect(live.processes[0]?.version).toBe('mac-b-local');
    }

    const aSeriesRes = await macA.manager.handleAction({
      action: 'remote-engine-series',
      from: seriesFrom,
      to: seriesTo,
      bucketMs: 5_000,
    });
    expect(aSeriesRes.ok).toBe(true);
    if (aSeriesRes.ok) {
      const series = aSeriesRes.body as RuntimeSeries;
      expect(series.range).toEqual({ from: seriesFrom, to: seriesTo });
      expect(series.bucketMs).toBe(5_000);
      expect(series.procs).toHaveLength(1);
      expect(series.procs[0]?.chip).toBe('Mac B Local Chip');
      expect(series.procs[0]?.pid).toBe(process.pid);
      expect(series.points.length).toBeGreaterThanOrEqual(1);
    }

    // Mac C's telemetry endpoint must NEVER have been queried by Mac A's requests to Mac B.
    expect(macCTelemetryCalls).toBe(macCCallsBefore);
  });

  it('rejects remote-engine-live and remote-engine-series with E_CONFLICT on mismatched hostId (pre-call and across A->B switch)', async () => {
    const bus = createMockMdnsBus();
    const sidecarA = await createMockSidecar({ authToken: 'host-a-tok', label: 'host-a' });
    const sidecarB = await createMockSidecar({ authToken: 'host-b-tok', label: 'host-b' });

    const nowMs = 1_700_000_100_000;
    const from = 1_700_000_000_000;
    const to = 1_700_000_060_000;
    const makeLive = (pid: number, version: string): RuntimeLive => ({
      now: nowMs,
      status: 'running',
      supervisor: null,
      processes: [
        {
          pid,
          startedAt: nowMs - 60_000,
          ts: nowMs,
          intervalMs: 1000,
          host: 'desktop',
          version,
          port: 8080,
          status: 'running',
          ageMs: 0,
          formFactor: 'desktop',
          persistPagedCache: true,
          coldCapture: null,
          health: 'ok',
          mem: { active: 1000, peak: 2000, cache: 0, wiredLimit: 8000, rss: 1500 },
          governor: null,
          work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 10, decode: 50, running: 0 } },
          rates: { windowMs: 10_000, outputTps: 40, prefillTps: 400 },
          loading: [],
          counters: { ok: 1, error: 0, cancelled: 0, rejected: 0, outputTokens: 100, loads: 1 },
          models: [],
          turns: [],
        },
      ],
    });
    const makeSeries = (procKey: string, pid: number): RuntimeSeries => ({
      range: { from, to },
      bucketMs: 5_000,
      points: [],
      procs: [
        {
          procKey,
          pid,
          startedAt: nowMs - 60_000,
          host: 'desktop',
          version: procKey,
          port: 8080,
          chip: procKey,
          wiredLimitBytes: null,
          totalMemBytes: null,
          firstTs: from,
          lastTs: to,
          exitTs: null,
        },
      ],
      loads: [],
      sched: [],
    });

    let gateHostA = false;
    const hostAWaiters: Array<() => void> = [];
    let hostACalls = 0;

    const hostA = await createPeerHarness('Host A', bus, {
      getInferenceTarget: () => ({ url: sidecarA.url, authToken: sidecarA.authToken }),
      studioCallHandler: async (call) => {
        hostACalls += 1;
        if (gateHostA) {
          await new Promise<void>((resolve) => {
            hostAWaiters.push(resolve);
          });
        }
        if (call.path === '/api/runtime/live') return { ok: true, status: 200, body: makeLive(1111, 'host-a') };
        if (call.path.startsWith('/api/runtime/series?')) {
          return { ok: true, status: 200, body: makeSeries('host-a-proc', 1111) };
        }
        return { ok: false, status: 404, code: 'E_NOT_FOUND', message: 'not found' };
      },
    });
    const hostB = await createPeerHarness('Host B', bus, {
      getInferenceTarget: () => ({ url: sidecarB.url, authToken: sidecarB.authToken }),
      studioCallHandler: async (call) => {
        if (call.path === '/api/runtime/live') return { ok: true, status: 200, body: makeLive(2222, 'host-b') };
        if (call.path.startsWith('/api/runtime/series?')) {
          return { ok: true, status: 200, body: makeSeries('host-b-proc', 2222) };
        }
        return { ok: false, status: 404, code: 'E_NOT_FOUND', message: 'not found' };
      },
    });
    const air = await createPeerHarness('MacBook Air', bus);

    await hostA.manager.handleAction({ action: 'update-host', payload: { mode: 'inference', advertiseMdns: false } });
    await hostB.manager.handleAction({ action: 'update-host', payload: { mode: 'inference', advertiseMdns: false } });
    const hostAId = hostA.manager.getState().host.hostId;
    const hostBId = hostB.manager.getState().host.hostId;

    const pairA = await hostA.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    const pairB = await hostB.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    await air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: (pairA as { ok: true; body: PairingSessionInfo }).body.pairingCode },
    });
    await air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: (pairB as { ok: true; body: PairingSessionInfo }).body.pairingCode },
    });

    // Connect MacBook Air to Host A.
    const connA = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: hostAId },
    });
    expect(connA.ok).toBe(true);

    // 1. Matching hostId succeeds.
    const okLive = await air.manager.handleAction({ action: 'remote-engine-live', hostId: hostAId });
    expect(okLive.ok).toBe(true);
    expect(okLive.ok ? (okLive.body as RuntimeLive).processes[0]?.pid : null).toBe(1111);

    const okSeries = await air.manager.handleAction({
      action: 'remote-engine-series',
      from,
      to,
      bucketMs: 5_000,
      hostId: hostAId,
    });
    expect(okSeries.ok).toBe(true);
    expect(okSeries.ok ? (okSeries.body as RuntimeSeries).procs[0]?.procKey : null).toBe('host-a-proc');

    // 2. Pre-call mismatched hostId returns 409 E_CONFLICT immediately without contacting Host A.
    const callsBeforeMismatch = hostACalls;
    const mismatchLive = await air.manager.handleAction({ action: 'remote-engine-live', hostId: hostBId });
    expect(mismatchLive).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Active remote host changed.',
    });
    const mismatchSeries = await air.manager.handleAction({
      action: 'remote-engine-series',
      from,
      to,
      bucketMs: 5_000,
      hostId: hostBId,
    });
    expect(mismatchSeries).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Active remote host changed.',
    });
    expect(hostACalls).toBe(callsBeforeMismatch);

    // 3. In-flight A->B switch: gate Host A responses, start live + series for Host A,
    // then switch Air to Host B before Host A responds -> Host A's in-flight calls MUST return E_CONFLICT!
    gateHostA = true;
    const inFlightLiveA = air.manager.handleAction({ action: 'remote-engine-live', hostId: hostAId });
    const inFlightSeriesA = air.manager.handleAction({
      action: 'remote-engine-series',
      from,
      to,
      bucketMs: 5_000,
      hostId: hostAId,
    });
    await waitFor(() => hostAWaiters.length === 2, 3_000, 'Host A live + series calls in flight');

    const connB = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: hostBId },
    });
    expect(connB.ok).toBe(true);

    // Release Host A waiters (if still open) and verify both stale in-flight calls fail with 409 E_CONFLICT.
    for (const release of hostAWaiters.splice(0)) release();
    const [staleLiveRes, staleSeriesRes] = await Promise.all([inFlightLiveA, inFlightSeriesA]);
    expect(staleLiveRes).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Active remote host changed.',
    });
    expect(staleSeriesRes).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Active remote host changed.',
    });

    // Queries bound to Host B now succeed cleanly and return Host B telemetry!
    const liveB = await air.manager.handleAction({ action: 'remote-engine-live', hostId: hostBId });
    expect(liveB.ok).toBe(true);
    expect(liveB.ok ? (liveB.body as RuntimeLive).processes[0]?.pid : null).toBe(2222);

    const seriesB = await air.manager.handleAction({
      action: 'remote-engine-series',
      from,
      to,
      bucketMs: 5_000,
      hostId: hostBId,
    });
    expect(seriesB.ok).toBe(true);
    expect(seriesB.ok ? (seriesB.body as RuntimeSeries).procs[0]?.procKey : null).toBe('host-b-proc');
  });
});

// ===========================================================================
// Request to pair: MacBook Air asks, Mac Studio approves with a bound PIN
// ===========================================================================

function outgoingOf(peer: TestPeerHarness): OutgoingPairRequest | null {
  return peer.manager.getState().outgoingPair;
}

async function startHostSharing(
  peer: TestPeerHarness,
  mode: 'control' | 'inference',
  advertiseMdns = true,
): Promise<{ hostId: string; shortCode: string; boundPort: number }> {
  const res = await peer.manager.handleAction({ action: 'update-host', payload: { mode, advertiseMdns } });
  expect(res.ok).toBe(true);
  const host = peer.manager.getState().host;
  expect(host.boundPort).not.toBeNull();
  return { hostId: host.hostId, shortCode: host.shortCode, boundPort: host.boundPort! };
}

type ProxyPlan = 'forward' | 'drop-answer' | { status: number; message: string };

/** A host with Mac Studio's own identity in front of it, so the client's checks pass; `plan` decides each answer. */
async function startPairProxy(
  studio: TestPeerHarness,
  upstreamPort: number,
  plan: (method: string, url: string, secret: string | null) => ProxyPlan,
): Promise<number> {
  const identity = await loadOrCreateHostIdentity(studio.remoteDir);
  const proxy = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      const body = Buffer.concat(chunks).toString('utf8');
      const header = req.headers[PAIR_REQUEST_SECRET_HEADER];
      const bodySecret = body.length > 0 ? (JSON.parse(body) as { requestSecret?: string }).requestSecret : undefined;
      const answer = plan(req.method ?? '', req.url ?? '', typeof header === 'string' ? header : (bodySecret ?? null));
      if (typeof answer === 'object') {
        res.writeHead(answer.status, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { type: 'rate_limited', message: answer.message } }));
        return;
      }
      const headers: Record<string, string> = {};
      for (const name of ['content-type', PAIR_REQUEST_SECRET_HEADER]) {
        const value = req.headers[name];
        if (typeof value === 'string') headers[name] = value;
      }
      requestOverPqTls({
        host: '127.0.0.1',
        port: upstreamPort,
        method: req.method ?? 'GET',
        path: req.url ?? '/',
        headers,
        ...(body.length > 0 ? { body } : {}),
        expectedFingerprint256: identity.certFingerprint256,
        timeoutMs: 40_000,
      }).then(
        (upstream) => {
          if (res.destroyed) return;
          if (answer === 'drop-answer') {
            res.socket?.destroy();
            return;
          }
          res.writeHead(upstream.statusCode, { 'content-type': 'application/json' });
          res.end(upstream.body);
        },
        () => {
          if (res.destroyed) return;
          res.writeHead(502);
          res.end();
        },
      );
    });
  });
  const port = await new Promise<number>((resolve, reject) => {
    proxy.once('error', reject);
    proxy.listen(0, '127.0.0.1', () => {
      proxy.off('error', reject);
      resolve((proxy.address() as AddressInfo).port);
    });
  });
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        proxy.closeAllConnections();
        proxy.close(() => resolve());
      }),
  );
  return port;
}

describe('RemoteManager: request to pair', () => {
  it('pairs end to end: request, host approval with a bound PIN, then the typed code and PIN', async () => {
    const bus = createMockMdnsBus();
    const incoming: IncomingPairRequest[] = [];
    const studio = await createPeerHarness('Mac Studio', bus, { onPairRequest: (request) => incoming.push(request) });
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    await waitFor(
      () => air.manager.getState().discovered.some((peer) => peer.hostId === host.hostId),
      3_000,
      'mDNS discovery of Mac Studio',
    );

    const requested = await air.manager.handleAction({
      action: 'request-pair',
      payload: { id: 'out-1', hostId: host.hostId },
    });
    expect(requested.ok).toBe(true);
    expect(outgoingOf(air)).toEqual({
      id: 'out-1',
      hostId: host.hostId,
      hostName: 'Mac Studio',
      address: `127.0.0.1:${String(host.boundPort)}`,
      status: 'waiting',
      pinExpiresAt: null,
      error: null,
      savedHostId: null,
    });
    expect(
      await air.manager.handleAction({ action: 'request-pair', payload: { id: 'out-2', hostId: host.hostId } }),
    ).toMatchObject({
      ok: false,
      status: 409,
    });

    expect(incoming).toHaveLength(1);
    expect(incoming[0]).toMatchObject({ deviceName: 'MacBook Air', address: '127.0.0.1', status: 'pending' });
    const requestId = incoming[0]!.id;
    expect(studio.manager.getState().host.pairRequests).toEqual([incoming[0]]);
    expect(isRemoteState(studio.manager.getState())).toBe(true);
    expect(isRemoteState(air.manager.getState())).toBe(true);

    const approved = await studio.manager.handleAction({
      action: 'approve-pair-request',
      id: requestId,
      scope: 'control',
    });
    expect(approved.ok).toBe(true);
    const session = (approved as { ok: true; body: PairingSessionInfo }).body;
    expect(session).toMatchObject({
      requestId,
      deviceName: 'MacBook Air',
      scope: 'control',
      shortCode: host.shortCode,
    });
    expect(studio.manager.getState().host.activePairing).toEqual(session);
    await waitFor(() => outgoingOf(air)?.status === 'approved', 3_000, 'client sees the approval');
    expect(outgoingOf(air)?.pinExpiresAt).toBe(session.expiresAt);
    // A PIN bound to one request is not advertised as open pairing.
    await new Promise((resolve) => setImmediate(resolve));
    expect(air.manager.getState().discovered.find((peer) => peer.hostId === host.hostId)?.pairingOpen).toBe(false);

    // A typed code that does not match stops the client before any PIN-derived data is sent.
    const wrongCode = await air.manager.handleAction({
      action: 'pair-host',
      payload: { pin: session.pin, expectedShortCode: air.manager.getState().host.shortCode },
    });
    expect(wrongCode.ok).toBe(false);
    expect(studio.manager.getState().host.activePairing?.pin).toBe(session.pin);

    const paired = await air.manager.handleAction({
      action: 'pair-host',
      payload: { pin: session.pin, expectedShortCode: host.shortCode },
    });
    expect(paired.ok).toBe(true);
    expect((paired as { ok: true; body: SavedRemoteHost }).body).toMatchObject({
      hostId: host.hostId,
      scope: 'control',
    });
    expect(outgoingOf(air)).toMatchObject({ status: 'paired', savedHostId: host.hostId, error: null });
    expect(studio.manager.getState().host.activePairing).toBeNull();
    expect(studio.manager.getState().host.pairRequests[0]).toMatchObject({
      id: requestId,
      status: 'paired',
      scope: 'control',
    });
    expect(studio.manager.getState().host.devices.map((device) => device.name)).toEqual(['MacBook Air']);
    expect(incoming).toHaveLength(1);

    // Clear acts only on the request it names.
    expect((await air.manager.handleAction({ action: 'clear-pair-request', id: 'out-2' })).ok).toBe(true);
    expect(outgoingOf(air)?.id).toBe('out-1');
    expect((await air.manager.handleAction({ action: 'clear-pair-request', id: 'out-1' })).ok).toBe(true);
    expect(outgoingOf(air)).toBeNull();
  });

  it('caps approval at the inference ceiling, and Deny ends the request with a cooldown for that address', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'inference');

    const requested = await air.manager.handleAction({
      action: 'request-pair',
      payload: { id: 'out-1', host: '127.0.0.1', port: host.boundPort },
    });
    expect(requested.ok).toBe(true);
    expect(outgoingOf(air)).toMatchObject({ hostId: host.hostId, hostName: 'Mac Studio', status: 'waiting' });
    const requestId = studio.manager.getState().host.pairRequests[0]!.id;

    const approved = await studio.manager.handleAction({
      action: 'approve-pair-request',
      id: requestId,
      scope: 'control',
    });
    expect(approved.ok).toBe(true);
    expect((approved as { ok: true; body: PairingSessionInfo }).body.scope).toBe('inference');
    expect(studio.manager.getState().host.pairRequests[0]).toMatchObject({ status: 'approved', scope: 'inference' });
    await waitFor(() => outgoingOf(air)?.status === 'approved', 3_000, 'client sees the approval');

    const denied = await studio.manager.handleAction({ action: 'deny-pair-request', id: requestId });
    expect(denied.ok).toBe(true);
    expect(studio.manager.getState().host.activePairing).toBeNull();
    expect(studio.manager.getState().host.pairRequests[0]?.status).toBe('denied');
    await waitFor(() => outgoingOf(air)?.status === 'denied', 3_000, 'client sees the denial');

    expect(await studio.manager.handleAction({ action: 'deny-pair-request', id: requestId })).toMatchObject({
      ok: false,
      status: 409,
    });
    expect(
      await studio.manager.handleAction({ action: 'approve-pair-request', id: requestId, scope: 'inference' }),
    ).toMatchObject({ ok: false, status: 409 });
    expect(
      await studio.manager.handleAction({ action: 'approve-pair-request', id: 'missing', scope: 'inference' }),
    ).toMatchObject({ ok: false, status: 404 });

    const again = await air.manager.handleAction({
      action: 'request-pair',
      payload: { id: 'out-2', host: '127.0.0.1', port: host.boundPort },
    });
    // The host's own words are not shown: it is not verified by the typed code yet.
    const refused = '127.0.0.1 cannot take a pair request right now. Try again in a minute.';
    expect(again).toMatchObject({ ok: false, message: refused });
    expect(outgoingOf(air)).toMatchObject({ id: 'out-2', status: 'error', error: refused });

    // Turning sharing off drops every request and refuses approval.
    expect((await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'off' } })).ok).toBe(true);
    expect(studio.manager.getState().host.pairRequests).toEqual([]);
  });

  it('ends a computer request for Full control when sharing goes down to Engine only, and not one of a phone', async () => {
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus());
    const host = await startHostSharing(studio, 'control');
    const info = await fetchRemoteHostInfo({ host: '127.0.0.1', port: host.boundPort });
    const ask = async (secret: string, deviceKind?: string): Promise<number> => {
      const res = await requestOverPqTls({
        host: '127.0.0.1',
        port: host.boundPort,
        method: 'POST',
        path: '/remote/pair/request',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ requestSecret: secret.repeat(32), deviceName: 'Asker', scope: 'control', deviceKind }),
        expectedFingerprint256: info.certFingerprint256,
      });
      return res.statusCode;
    };
    const setMode = async (mode: HostSharingMode): Promise<void> => {
      expect((await studio.manager.handleAction({ action: 'update-host', payload: { mode } })).ok).toBe(true);
    };
    const requests = () => studio.manager.getState().host.pairRequests;

    expect(await ask('a')).toBe(202);
    expect(isRemoteState(studio.manager.getState())).toBe(true);
    expect(requests()[0]).toMatchObject({ status: 'pending', requestedScope: 'control' });
    await setMode('inference');
    expect(requests()[0]?.status).toBe('denied');

    expect(await ask('b', 'mobile')).toBe(202);
    expect(isRemoteState(studio.manager.getState())).toBe(true);
    const phone = requests().find((request) => request.mobile === true)!;
    await setMode('inference');
    expect(requests().find((request) => request.id === phone.id)?.status).toBe('pending');
    const approved = await studio.manager.handleAction({
      action: 'approve-pair-request',
      id: phone.id,
      scope: 'control',
    });
    expect(approved.ok).toBe(true);
    await setMode('inference');
    expect(studio.manager.getState().host.activePairing).toMatchObject({ scope: 'control', requestId: phone.id });
  });

  it('closes the host request when the client cancels, before or after approval, and expires an unanswered one', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus, { pairRequestTtlMs: 1_500 });
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    const target = { host: '127.0.0.1', port: host.boundPort };

    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'a', ...target } })).ok).toBe(true);
    expect((await air.manager.handleAction({ action: 'cancel-pair-request', id: 'a' })).ok).toBe(true);
    expect(outgoingOf(air)?.status).toBe('cancelled');
    expect(studio.manager.getState().host.pairRequests[0]?.status).toBe('cancelled');
    expect((await air.manager.handleAction({ action: 'clear-pair-request', id: 'a' })).ok).toBe(true);
    expect(outgoingOf(air)).toBeNull();

    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'b', ...target } })).ok).toBe(true);
    const pending = studio.manager.getState().host.pairRequests.find((request) => request.status === 'pending')!;
    expect(
      (await studio.manager.handleAction({ action: 'approve-pair-request', id: pending.id, scope: 'control' })).ok,
    ).toBe(true);
    await waitFor(() => outgoingOf(air)?.status === 'approved', 3_000, 'client sees the approval');
    // A cancel that names an older request leaves this one alone.
    expect((await air.manager.handleAction({ action: 'cancel-pair-request', id: 'a' })).ok).toBe(true);
    expect(outgoingOf(air)).toMatchObject({ id: 'b', status: 'approved' });
    expect(studio.manager.getState().host.activePairing).not.toBeNull();
    expect((await air.manager.handleAction({ action: 'cancel-pair-request', id: 'b' })).ok).toBe(true);
    expect(studio.manager.getState().host.activePairing).toBeNull();
    expect(studio.manager.getState().host.pairRequests.find((request) => request.id === pending.id)?.status).toBe(
      'cancelled',
    );
    expect((await air.manager.handleAction({ action: 'clear-pair-request', id: 'b' })).ok).toBe(true);

    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'c', ...target } })).ok).toBe(true);
    await vi.advanceTimersByTimeAsync(1_499);
    expect(outgoingOf(air)?.status).toBe('waiting');
    expect(studio.manager.getState().host.pairRequests.find((request) => request.status === 'pending')).toBeDefined();
    await vi.advanceTimersByTimeAsync(1);
    await waitFor(() => outgoingOf(air)?.status === 'expired', 5_000, 'client sees the expiry');
    expect(studio.manager.getState().host.pairRequests.some((request) => request.status === 'expired')).toBe(true);
  });

  it('sends the request secret only in a request body or header, never in a URL, and never in UI state', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    const identity = await loadOrCreateHostIdentity(studio.remoteDir);
    expect(identity.hostId).toBe(host.hostId);

    // Same identity as Mac Studio, so the client's checks pass; it records each request and forwards it.
    const seen: Array<{ method: string; url: string; secretHeader: string | null; body: string }> = [];
    const proxy = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (chunk: Buffer) => chunks.push(chunk));
      req.on('end', () => {
        const body = Buffer.concat(chunks).toString('utf8');
        const secretHeader = req.headers[PAIR_REQUEST_SECRET_HEADER];
        seen.push({
          method: req.method ?? '',
          url: req.url ?? '',
          secretHeader: typeof secretHeader === 'string' ? secretHeader : null,
          body,
        });
        const headers: Record<string, string> = {};
        for (const name of ['content-type', PAIR_REQUEST_SECRET_HEADER]) {
          const value = req.headers[name];
          if (typeof value === 'string') headers[name] = value;
        }
        requestOverPqTls({
          host: '127.0.0.1',
          port: host.boundPort,
          method: req.method ?? 'GET',
          path: req.url ?? '/',
          headers,
          ...(body.length > 0 ? { body } : {}),
          expectedFingerprint256: identity.certFingerprint256,
          timeoutMs: 40_000,
        }).then(
          (upstream) => {
            if (res.destroyed) return;
            res.writeHead(upstream.statusCode, { 'content-type': 'application/json' });
            res.end(upstream.body);
          },
          () => {
            if (res.destroyed) return;
            res.writeHead(502);
            res.end();
          },
        );
      });
    });
    const proxyPort = await new Promise<number>((resolve, reject) => {
      proxy.once('error', reject);
      proxy.listen(0, '127.0.0.1', () => {
        proxy.off('error', reject);
        resolve((proxy.address() as AddressInfo).port);
      });
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          proxy.closeAllConnections();
          proxy.close(() => resolve());
        }),
    );
    const target = { host: '127.0.0.1', port: proxyPort };

    const requested = await air.manager.handleAction({ action: 'request-pair', payload: { id: 'a', ...target } });
    expect(requested.ok).toBe(true);
    const requestId = studio.manager.getState().host.pairRequests[0]!.id;
    const approved = await studio.manager.handleAction({
      action: 'approve-pair-request',
      id: requestId,
      scope: 'control',
    });
    const session = (approved as { ok: true; body: PairingSessionInfo }).body;
    await waitFor(() => outgoingOf(air)?.status === 'approved', 3_000, 'client sees the approval');
    const paired = await air.manager.handleAction({
      action: 'pair-host',
      payload: { pin: session.pin, expectedShortCode: host.shortCode },
    });
    expect(paired.ok).toBe(true);
    expect((await air.manager.handleAction({ action: 'clear-pair-request', id: 'a' })).ok).toBe(true);

    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'b', ...target } })).ok).toBe(true);
    const cancelled = await air.manager.handleAction({ action: 'cancel-pair-request', id: 'b' });
    expect(cancelled.ok).toBe(true);

    const secrets = [...new Set(seen.flatMap((entry) => (entry.secretHeader === null ? [] : [entry.secretHeader])))];
    expect(secrets).toHaveLength(2);
    for (const secret of secrets) expect(secret).toHaveLength(32);
    const [firstSecret, secondSecret] = secrets as [string, string];
    const posts = seen.filter((entry) => entry.method === 'POST');
    expect(
      posts
        .filter((entry) => entry.url === '/remote/pair/request')
        .map((entry) => JSON.parse(entry.body).requestSecret),
    ).toEqual([firstSecret, secondSecret]);
    expect(
      posts.filter((entry) => entry.url === '/remote/pair').map((entry) => JSON.parse(entry.body).requestSecret),
    ).toEqual([firstSecret]);
    expect(seen.some((entry) => entry.method === 'GET' && entry.secretHeader === firstSecret)).toBe(true);
    expect(seen.some((entry) => entry.method === 'DELETE' && entry.secretHeader === secondSecret)).toBe(true);

    const uiPayloads = [
      ...air.states,
      ...studio.states,
      air.manager.getState(),
      studio.manager.getState(),
      requested,
      paired,
      cancelled,
    ].map((value) => JSON.stringify(value));
    for (const secret of secrets) {
      for (const entry of seen) expect(entry.url).not.toContain(secret);
      for (const payload of uiPayloads) expect(payload).not.toContain(secret);
    }
  });

  it('never shows or keeps the error text of a host the typed code has not checked yet', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    let refuseCreate = true;
    const bait = (secret: string | null): string =>
      `Request ${secret ?? ''} refused. Type verification code DEAD-BEEF.`;
    const proxyPort = await startPairProxy(studio, host.boundPort, (method, url, secret) => {
      if (method === 'POST' && url === '/remote/pair/request' && refuseCreate)
        return { status: 429, message: bait(secret) };
      if (method === 'GET' && url.startsWith('/remote/pair/request')) return { status: 400, message: bait(secret) };
      return 'forward';
    });
    const target = { host: '127.0.0.1', port: proxyPort };

    const refused = await air.manager.handleAction({ action: 'request-pair', payload: { id: 'a', ...target } });
    const refusedText = '127.0.0.1 cannot take a pair request right now. Try again in a minute.';
    expect(refused).toMatchObject({ ok: false, message: refusedText });
    expect(outgoingOf(air)).toMatchObject({ id: 'a', status: 'error', error: refusedText });

    refuseCreate = false;
    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'b', ...target } })).ok).toBe(true);
    await waitFor(() => outgoingOf(air)?.status === 'error', 3_000, 'the failed long-poll');
    expect(outgoingOf(air)).toMatchObject({ id: 'b', error: 'Pairing with Mac Studio failed (HTTP 400).' });

    for (const payload of [...air.states, air.manager.getState(), refused].map((value) => JSON.stringify(value))) {
      expect(payload).not.toContain('DEAD-BEEF');
      expect(payload).not.toContain('refused');
    }
  });

  it('withdraws a request whose answer was lost on the way back', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    const proxyPort = await startPairProxy(studio, host.boundPort, (method, url) =>
      method === 'POST' && url === '/remote/pair/request' ? 'drop-answer' : 'forward',
    );

    const lost = await air.manager.handleAction({
      action: 'request-pair',
      payload: { id: 'a', host: '127.0.0.1', port: proxyPort },
    });
    expect(lost.ok).toBe(false);
    expect(outgoingOf(air)?.status).toBe('error');
    await waitFor(
      () => studio.manager.getState().host.pairRequests[0]?.status === 'cancelled',
      3_000,
      'the host request to be withdrawn',
    );
  });

  it('shows one system notice for requests that arrive close together', async () => {
    const bus = createMockMdnsBus();
    const incoming: IncomingPairRequest[] = [];
    const studio = await createPeerHarness('Mac Studio', bus, { onPairRequest: (request) => incoming.push(request) });
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    const target = { host: '127.0.0.1', port: host.boundPort };

    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'a', ...target } })).ok).toBe(true);
    expect((await air.manager.handleAction({ action: 'clear-pair-request', id: 'a' })).ok).toBe(true);
    expect((await air.manager.handleAction({ action: 'request-pair', payload: { id: 'b', ...target } })).ok).toBe(true);
    expect(studio.manager.getState().host.pairRequests.map((request) => request.status)).toEqual([
      'cancelled',
      'pending',
    ]);
    expect(incoming).toHaveLength(1);
  });
});

describe('RemoteManager: one row per device on the host', () => {
  it('replaces the row when a Mac pairs again, keeps its running engine, and Forget removes the row on the host', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ authToken: 'studio-secret-xyz' });
    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
    });
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    const airHostId = air.manager.getState().host.hostId;
    const rows = () =>
      studio.manager
        .getState()
        .host.devices.map((device) => ({ id: device.id, scope: device.scope, peer: device.peerHostId }));

    await pairWithCode(studio, air, 'inference');
    const [before] = rows();
    expect(before).toMatchObject({ scope: 'inference', peer: airHostId });
    const connected = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(connected.ok).toBe(true);
    const engine = air.manager.getRemoteEngineSnapshot()!;
    const ask = () =>
      httpRequest(`${engine.localUrl!}/v1/messages`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${engine.localToken!}`, 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'Qwen/Qwen3-32B-4bit', messages: [] }),
      });
    expect((await ask()).status).toBe(200);

    await pairWithCode(studio, air, 'control');
    expect(rows()).toEqual([{ id: expect.not.stringMatching(before!.id), scope: 'control', peer: airHostId }]);
    // The engine that was up sends the new token from now on.
    expect((await ask()).status).toBe(200);
    expect(air.manager.getState().active).toMatchObject({ mode: 'remote-engine', status: 'connected' });

    expect((await air.manager.handleAction({ action: 'forget-host', hostId: host.hostId })).ok).toBe(true);
    await waitFor(() => rows().length === 0, 3_000, 'the host to drop the row of the forgotten Mac');
  });

  it('connects Remote control again with the new token when a Mac pairs again', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    const rows = () => studio.manager.getState().host.devices;

    await pairWithCode(studio, air, 'control');
    const connected = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: host.hostId },
    });
    expect(connected.ok).toBe(true);
    const before = rows()[0]!;
    expect(before.connected).toBe(true);

    await pairWithCode(studio, air, 'control');
    expect(rows().map((device) => device.id)).toEqual([expect.not.stringMatching(before.id)]);
    await waitFor(
      () => rows()[0]?.connected === true && air.manager.getState().active.status === 'connected',
      5_000,
      'Remote control with the new token',
    );
    expect(air.manager.getState().active.mode).toBe('remote-control');
  });
});

describe('RemoteManager: the Name other Macs see', () => {
  it('pairs with the current Name and host id after a rename, and a rename reaches a connected host at once', async () => {
    const bus = createMockMdnsBus();
    const incoming: IncomingPairRequest[] = [];
    const studio = await createPeerHarness('Mac Studio', bus, { onPairRequest: (request) => incoming.push(request) });
    const air = await createPeerHarness('JYTVH93H6Y', bus);
    const pro = await createPeerHarness('MacBook Pro', bus);
    const host = await startHostSharing(studio, 'control');
    const airHostId = air.manager.getState().host.hostId;
    const proHostId = pro.manager.getState().host.hostId;
    const deviceNamed = (name: string) => studio.manager.getState().host.devices.find((device) => device.name === name);

    expect((await air.manager.handleAction({ action: 'update-host', payload: { hostName: 'Ylong' } })).ok).toBe(true);
    expect(
      (
        await air.manager.handleAction({
          action: 'request-pair',
          payload: { id: 'a', host: '127.0.0.1', port: host.boundPort },
        })
      ).ok,
    ).toBe(true);
    expect(incoming[0]?.deviceName).toBe('Ylong');
    const approved = await studio.manager.handleAction({
      action: 'approve-pair-request',
      id: incoming[0]!.id,
      scope: 'control',
    });
    const session = (approved as { ok: true; body: PairingSessionInfo }).body;
    await waitFor(() => outgoingOf(air)?.status === 'approved', 3_000, 'client sees the approval');
    expect(
      (
        await air.manager.handleAction({
          action: 'pair-host',
          payload: { pin: session.pin, expectedShortCode: host.shortCode },
        })
      ).ok,
    ).toBe(true);
    expect(deviceNamed('Ylong')?.peerHostId).toBe(airHostId);

    expect((await pro.manager.handleAction({ action: 'update-host', payload: { hostName: 'Pro 2' } })).ok).toBe(true);
    const pinRes = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    const { pairingCode } = (pinRes as { ok: true; body: PairingSessionInfo }).body;
    expect((await pro.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);
    expect(deviceNamed('Pro 2')?.peerHostId).toBe(proHostId);

    // Renamed while not connected: the control session's handshake carries the new Name.
    expect((await air.manager.handleAction({ action: 'update-host', payload: { hostName: 'Ylong 1' } })).ok).toBe(true);
    expect(deviceNamed('Ylong')).toBeDefined();
    const connected = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: host.hostId },
    });
    expect(connected.ok).toBe(true);
    await waitFor(() => deviceNamed('Ylong 1')?.connected === true, 3_000, 'studio sees the control session');

    const emittedBefore = studio.states.length;
    expect((await air.manager.handleAction({ action: 'update-host', payload: { hostName: 'Ylong 2' } })).ok).toBe(true);
    await waitFor(() => deviceNamed('Ylong 2') !== undefined, 3_000, 'studio to take the new Name');
    expect(deviceNamed('Ylong 2')).toMatchObject({ peerHostId: airHostId, scope: 'control' });
    expect(
      studio.states
        .slice(emittedBefore)
        .some((state) => state.host.devices.some((device) => device.name === 'Ylong 2')),
    ).toBe(true);
    expect(isRemoteState(studio.manager.getState())).toBe(true);
  });

  it('sends the current Name on Remote Engine calls, where a local tool cannot set it, and the engine never sees it', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ authToken: 'studio-secret-xyz' });
    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
    });
    const air = await createPeerHarness('JYTVH93H6Y', bus);
    const host = await startHostSharing(studio, 'inference');
    const airHostId = air.manager.getState().host.hostId;
    const pinRes = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    const { pairingCode } = (pinRes as { ok: true; body: PairingSessionInfo }).body;
    expect((await air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);
    expect(studio.manager.getState().host.devices[0]?.name).toBe('JYTVH93H6Y');

    expect((await air.manager.handleAction({ action: 'update-host', payload: { hostName: 'Ylong' } })).ok).toBe(true);
    const connected = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(connected.ok).toBe(true);
    expect(studio.manager.getState().host.devices[0]).toMatchObject({ name: 'Ylong', peerHostId: airHostId });

    const engine = air.manager.getRemoteEngineSnapshot()!;
    const res = await httpRequest(`${engine.localUrl!}/v1/models`, {
      headers: {
        Authorization: `Bearer ${engine.localToken!}`,
        'X-Portato-Device-Name': 'Evil',
        'X-Portato-Device-Host-Id': 'b'.repeat(32),
      },
    });
    expect(res.status).toBe(200);
    expect(studio.manager.getState().host.devices[0]).toMatchObject({ name: 'Ylong', peerHostId: airHostId });
    for (const headers of sidecar.receivedHeaders) {
      expect(headers['x-portato-device-name']).toBeUndefined();
      expect(headers['x-portato-device-host-id']).toBeUndefined();
    }
  });
});

// ===========================================================================
// A saved host follows the Name its host reports over the pinned ping
// ===========================================================================

function savedNameOf(peer: TestPeerHarness, hostId: string): string | undefined {
  return peer.manager.getState().savedHosts.find((saved) => saved.hostId === hostId)?.name;
}

function discoveredNameOf(peer: TestPeerHarness, hostId: string): string | undefined {
  return peer.manager.getState().discovered.find((found) => found.hostId === hostId)?.name;
}

async function renameHost(peer: TestPeerHarness, hostName: string): Promise<void> {
  expect((await peer.manager.handleAction({ action: 'update-host', payload: { hostName } })).ok).toBe(true);
}

async function pairWithCode(
  host: TestPeerHarness,
  client: TestPeerHarness,
  scope: 'control' | 'inference',
): Promise<void> {
  const started = await host.manager.handleAction({ action: 'start-pairing', payload: { scope } });
  const { pairingCode } = (started as { ok: true; body: PairingSessionInfo }).body;
  expect((await client.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);
}

/** Lets every ping sent so far come back and its reply be handled. */
async function settlePings(): Promise<void> {
  await Promise.all(pings.calls.map((call) => call.settled));
  await new Promise((resolve) => setImmediate(resolve));
}

/** Any LAN device can announce any id and name over Bonjour. */
async function announceOverBonjour(
  bus: MockMdnsBus,
  hostId: string,
  instanceName: string,
  port: number,
): Promise<MdnsAdvertiser> {
  const advertiser = new MdnsAdvertiser({
    hostId,
    instanceName,
    port,
    certFpPrefix: '00'.repeat(8),
    capabilities: ['control'],
    socketFactory: bus.createSocketFactory(),
    getAddresses: () => ({ ipv4: ['127.0.0.1'], ipv6: [] }),
    goodbyeDelayMs: 0,
  });
  cleanups.push(() => advertiser.stop());
  await advertiser.start();
  return advertiser;
}

interface PingForger {
  port: number;
  reply: { hostId: string; name: string };
  hold: boolean;
  held: Array<() => void>;
}

/** Answers `/remote/ping` with Mac Studio's own certificate and whatever `reply` says. */
async function startPingForger(studio: TestPeerHarness, reply: PingForger['reply']): Promise<PingForger> {
  const identity = await loadOrCreateHostIdentity(studio.remoteDir);
  const forger: PingForger = { port: 0, reply, hold: false, held: [] };
  const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
    if (req.url !== '/remote/ping') {
      res.writeHead(404);
      res.end();
      return;
    }
    const answer = (): void => {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({ ok: true, ...forger.reply, scope: 'control', pqGroup: PQ_TLS_GROUP, engineRunning: false }),
      );
    };
    if (forger.hold) forger.held.push(answer);
    else answer();
  });
  forger.port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve((server.address() as AddressInfo).port);
    });
  });
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  );
  return forger;
}

describe("RemoteManager: a saved host follows its host's Name", () => {
  beforeEach(() => {
    pings.calls.length = 0;
  });

  it('takes the new Name from the ping after a connect in either mode, for the title bar and on disk', async () => {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar();
    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
    });
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control', false);
    await pairWithCode(studio, air, 'control');
    expect(savedNameOf(air, host.hostId)).toBe('Mac Studio');

    await renameHost(studio, 'Studio 2');
    const control = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: host.hostId },
    });
    expect(control.ok).toBe(true);
    await waitFor(() => air.manager.getState().active.hostName === 'Studio 2', 3_000, 'the control title to follow');
    expect(savedNameOf(air, host.hostId)).toBe('Studio 2');
    const onDisk = JSON.parse(await readFile(join(air.remoteDir, 'config.json'), 'utf8')) as {
      savedHosts: Array<{ hostId: string; name: string }>;
    };
    expect(onDisk.savedHosts.find((saved) => saved.hostId === host.hostId)?.name).toBe('Studio 2');

    await renameHost(studio, 'Studio 3');
    const engine = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(engine.ok).toBe(true);
    await waitFor(() => air.manager.getState().active.hostName === 'Studio 3', 3_000, 'the engine title to follow');
    expect(savedNameOf(air, host.hostId)).toBe('Studio 3');
    expect(air.manager.getRemoteEngineSnapshot()?.hostName).toBe('Studio 3');
    expect(pings.calls.map((call) => call.port)).toEqual([host.boundPort, host.boundPort]);
  });

  it('asks the host when its Bonjour name changes, and renames from the reply', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control');
    await pairWithCode(studio, air, 'control');
    const pairingOpen = () =>
      air.manager.getState().discovered.find((peer) => peer.hostId === host.hostId)?.pairingOpen;
    await waitFor(() => pairingOpen() === false, 3_000, 'Air to see pairing closed');

    await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'inference' } });
    await waitFor(() => pairingOpen() === true, 3_000, 'Air to see the same name announced again');
    expect(pings.calls).toEqual([]);

    await renameHost(studio, 'Studio 2');
    await waitFor(
      () => air.states.some((state) => state.savedHosts.some((saved) => saved.name === 'Studio 2')),
      3_000,
      'Air to follow the new Name',
    );
    expect(pings.calls.map((call) => call.port)).toEqual([host.boundPort]);
    expect(air.manager.getState().active.hostName).toBeNull();
  });

  it('keeps the name when the pinned reply does not confirm the Bonjour name', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control', false);
    await pairWithCode(studio, air, 'control');

    await announceOverBonjour(bus, host.hostId, 'Evil Studio', host.boundPort);
    await waitFor(() => pings.calls.length > 0, 3_000, 'Air to ask the host');
    const emitted = air.states.length;
    await settlePings();
    expect(air.states).toHaveLength(emitted);
    expect(discoveredNameOf(air, host.hostId)).toBe('Evil Studio');
    expect(savedNameOf(air, host.hostId)).toBe('Mac Studio');
    expect(air.states.some((state) => state.savedHosts.some((saved) => saved.name === 'Evil Studio'))).toBe(false);
  });

  it('ignores a reply that names another host id, and keeps one ping in flight per host', async () => {
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus);
    const air = await createPeerHarness('MacBook Air', bus);
    const host = await startHostSharing(studio, 'control', false);
    await pairWithCode(studio, air, 'control');
    const forger = await startPingForger(studio, { hostId: 'b'.repeat(32), name: 'Studio 2' });

    const spoof = await announceOverBonjour(bus, host.hostId, 'Studio 2', forger.port);
    await waitFor(() => pings.calls.length > 0, 3_000, 'Air to ask the moved host');
    await settlePings();
    expect(pings.calls.every((call) => call.port === forger.port)).toBe(true);
    expect(savedNameOf(air, host.hostId)).toBe('Mac Studio');

    const sent = pings.calls.length;
    forger.reply = { hostId: host.hostId, name: 'Studio 2' };
    forger.hold = true;
    spoof.update({ instanceName: 'Studio 3' });
    await waitFor(() => forger.held.length === 1, 3_000, 'the held ping');
    spoof.update({ instanceName: 'Studio 4' });
    await waitFor(() => discoveredNameOf(air, host.hostId) === 'Studio 4', 3_000, 'Air to see the next name');
    expect(pings.calls).toHaveLength(sent + 1);

    forger.hold = false;
    for (const answer of forger.held.splice(0)) answer();
    await waitFor(() => savedNameOf(air, host.hostId) === 'Studio 2', 3_000, 'Air to take the confirmed Name');
  });

  it('never pings an mlx-serve server', async () => {
    const bus = createMockMdnsBus();
    const mlxServe = await createMockSidecar({ authToken: 'manual-token', authHeader: 'authorization' });
    const air = await createPeerHarness('MacBook Air', bus);
    const added = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Lab MLX Serve', url: mlxServe.url, token: 'manual-token' },
    });
    const manual = (added as { ok: true; body: SavedRemoteHost }).body;

    const connected = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: manual.hostId },
    });
    expect(connected.ok).toBe(true);
    expect(pings.calls).toEqual([]);
    expect(savedNameOf(air, manual.hostId)).toBe('Lab MLX Serve');
  });
});

describe('RemoteManager: through Cloudflare', () => {
  it('reconnects the relay when sharing is turned off and on again', async () => {
    const api = createFakeCloudflare();
    const relay = await startFakeRelay({ hostKey: newRelayKey(), accessKey: newRelayKey() });
    cleanups.push(() => relay.close());
    api.onUpload = (upload) => relay.setKeyHashes(upload);
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {} },
      relayConnectSocket: (o) =>
        connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE }),
    });
    await startHostSharing(studio, 'control', false);
    expect((await studio.manager.handleAction({ action: 'cloudflare-set-up-token', token: 'cf-api-token' })).ok).toBe(
      true,
    );
    await waitFor(() => studio.manager.getState().cloudflare.status === 'ready', 5_000, 'the relay to connect');

    expect((await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'off' } })).ok).toBe(true);
    expect(studio.manager.getState().cloudflare.status).toBe('sharing-off');
    await waitFor(() => relay.socketCount('host') === 0, 3_000, 'the relay connection to close');

    await startHostSharing(studio, 'inference', false);
    await waitFor(() => studio.manager.getState().cloudflare.status === 'ready', 3_000, 'the relay to reconnect');
    expect(relay.socketCount('host')).toBe(1);
    expect(api.uploads).toHaveLength(1);
  });

  it('asks which account when the sign-in reaches two, and deploys into the one picked', async () => {
    const api = createFakeCloudflare();
    api.moreAccounts = [{ id: 'acc-other', name: 'Other team' }];
    const relay = await startFakeRelay({ hostKey: newRelayKey(), accessKey: newRelayKey() });
    cleanups.push(() => relay.close());
    api.onUpload = (upload) => relay.setKeyHashes(upload);
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {} },
      relayConnectSocket: (o) =>
        connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE }),
    });
    await startHostSharing(studio, 'control', false);
    expect((await studio.manager.handleAction({ action: 'cloudflare-set-up-token', token: 'cf-api-token' })).ok).toBe(
      true,
    );
    expect(studio.manager.getState().cloudflare).toMatchObject({
      status: 'pick-account',
      accounts: [{ id: 'acc-other', name: 'Other team' }, FAKE_ACCOUNT],
    });

    const unknown = await studio.manager.handleAction({ action: 'cloudflare-pick-account', accountId: 'acc-unknown' });
    expect(unknown).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
    expect(studio.manager.getState().cloudflare.status).toBe('pick-account');

    const picked = await studio.manager.handleAction({ action: 'cloudflare-pick-account', accountId: FAKE_ACCOUNT.id });
    expect(picked.ok).toBe(true);
    expect(api.uploads).toHaveLength(1);
    await waitFor(() => studio.manager.getState().cloudflare.status === 'ready', 5_000, 'the relay to connect');
    expect(studio.manager.getState().cloudflare).toMatchObject({ accountName: FAKE_ACCOUNT.name, accounts: [] });
  });

  it('quits only once the revoke of a sign-in it never saved is answered', async () => {
    const api = createFakeCloudflare();
    api.moreAccounts = [{ id: 'acc-other', name: 'Other team' }];
    const opened: string[] = [];
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {}, loopbackPort: 0 },
      cloudflareClientId: 'portato-client',
      openExternal: async (url) => {
        opened.push(url);
      },
    });
    await startHostSharing(studio, 'control', false);
    expect((await studio.manager.handleAction({ action: 'cloudflare-set-up' })).ok).toBe(true);
    const auth = new URL(opened[0]!);
    const state = auth.searchParams.get('state')!;
    await (await fetch(`${auth.searchParams.get('redirect_uri')!}?code=the-code&state=${state}`)).text();
    await waitFor(() => studio.manager.getState().cloudflare.status === 'pick-account', 3_000, 'the account picker');

    const revoke = api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
    let done = false;
    const disposed = studio.manager.dispose().then(() => {
      done = true;
    });
    await revoke.reached;
    await waitFor(() => studio.sharingEvents.at(-1) === false, 3_000, 'sharing to stop');
    for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
    expect(done).toBe(false);
    revoke.release();
    await disposed;
    const revoked = api.calls.filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT);
    expect(revoked.map((call) => call.form?.get('token'))).toEqual(['oauth-refresh-1']);
  });

  interface LanPair {
    air: TestPeerHarness;
    hostId: string;
    connect: (mode: 'remote-control' | 'remote-engine') => Promise<void>;
    /** Sets up Cloudflare on Mac Studio; resolves to the relay URL. */
    turnOnCloudflare: () => Promise<string>;
    turnOffCloudflare: () => Promise<void>;
    /** Mac Studio stops sharing until the Air notices, then shares again on the same port. */
    dropOffLanOnce: () => Promise<void>;
    relayOfSaved: () => string | undefined;
    /** A Control pairing code Mac Studio shows now. */
    pairingCode: () => Promise<string>;
    /** Pairs the Air with Mac Studio again: with a pairing code, or by a request Mac Studio approves, on the LAN or through its Cloudflare address. */
    repair: (flow: 'code' | 'request' | 'relay') => Promise<ApiResponse>;
    /** The relay the Air dials, as its files hold it. */
    savedRoute: () => Promise<RelayEndpoint | null>;
  }

  /** Mac Studio shares Control on a fixed LAN port, without Cloudflare yet, and the Air pairs with it. */
  async function pairOnLan(air: Partial<RemoteManagerOptions>, studioBox?: SecretBox): Promise<LanPair> {
    const api = createFakeCloudflare();
    const relay = await startFakeRelay({ hostKey: newRelayKey(), accessKey: newRelayKey() });
    cleanups.push(() => relay.close());
    api.onUpload = (upload) => relay.setKeyHashes(upload);
    const viaRelay: RelaySocketConnector = (o) =>
      connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE });
    const probe = http.createServer();
    const port = await new Promise<number>((resolve, reject) => {
      probe.once('error', reject);
      probe.listen(0, '127.0.0.1', () => {
        const p = (probe.address() as AddressInfo).port;
        probe.close(() => resolve(p));
      });
    });
    const sidecar = await createMockSidecar();
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus, {
      gatewayPortOverride: undefined,
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {} },
      relayConnectSocket: viaRelay,
      ...(studioBox !== undefined ? { secretBox: studioBox } : {}),
    });
    const client = await createPeerHarness('MacBook Air', bus, {
      cloudflare: { env: {} },
      relayConnectSocket: viaRelay,
      ...air,
    });
    const on = { action: 'update-host', payload: { mode: 'control', port, advertiseMdns: false } } as const;
    expect((await studio.manager.handleAction(on)).ok).toBe(true);
    const hostId = studio.manager.getState().host.hostId;
    await pairWithCode(studio, client, 'control');
    let requests = 0;
    const pairingCode = async (): Promise<string> => {
      const started = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
      return (started as { ok: true; body: PairingSessionInfo }).body.pairingCode;
    };
    return {
      air: client,
      hostId,
      connect: async (mode) => {
        expect((await client.manager.handleAction({ action: 'connect', payload: { mode, hostId } })).ok).toBe(true);
      },
      turnOnCloudflare: async () => {
        const res = await studio.manager.handleAction({ action: 'cloudflare-set-up-token', token: 'cf-api-token' });
        expect(res.ok).toBe(true);
        await waitFor(() => studio.manager.getState().cloudflare.status === 'ready', 5_000, 'the relay to connect');
        return `https://${studio.manager.getState().cloudflare.hostName!}`;
      },
      turnOffCloudflare: async () => {
        expect((await studio.manager.handleAction({ action: 'cloudflare-turn-off' })).ok).toBe(true);
        expect(studio.manager.getState().cloudflare).toMatchObject({ status: 'not-set-up', setUp: false });
      },
      dropOffLanOnce: async () => {
        const sent = pings.calls.length;
        expect((await studio.manager.handleAction({ action: 'update-host', payload: { mode: 'off' } })).ok).toBe(true);
        await waitFor(() => client.manager.getState().active.status === 'reconnecting', 3_000, 'the client to lose it');
        expect((await studio.manager.handleAction(on)).ok).toBe(true);
        expect(pings.calls).toHaveLength(sent);
      },
      relayOfSaved: () => client.manager.getState().savedHosts.find((saved) => saved.hostId === hostId)?.relay?.url,
      pairingCode,
      repair: async (flow) => {
        if (flow === 'code') {
          return await client.manager.handleAction({
            action: 'pair-host',
            payload: { pairingCode: await pairingCode() },
          });
        }
        requests += 1;
        const id = `again-${String(requests)}`;
        const address =
          flow === 'relay'
            ? (
                (await studio.manager.handleAction({ action: 'cloudflare-address' })) as {
                  ok: true;
                  body: CloudflareAddressResponse;
                }
              ).body.address
            : null;
        const requested = await client.manager.handleAction({
          action: 'request-pair',
          payload: address !== null ? { id, host: address } : { id, host: '127.0.0.1', port },
        });
        expect(requested.ok).toBe(true);
        const pending = studio.manager.getState().host.pairRequests.find((request) => request.status === 'pending');
        const approved = await studio.manager.handleAction({
          action: 'approve-pair-request',
          id: pending!.id,
          scope: 'control',
        });
        const { pin } = (approved as { ok: true; body: PairingSessionInfo }).body;
        await waitFor(() => outgoingOf(client)?.status === 'approved', 3_000, 'the approval');
        const paired = await client.manager.handleAction({
          action: 'pair-host',
          payload: { pin, expectedShortCode: studio.manager.getState().host.shortCode },
        });
        expect((await client.manager.handleAction({ action: 'clear-pair-request', id })).ok).toBe(true);
        return paired;
      },
      savedRoute: async () =>
        (await openRemoteStore({ dir: client.remoteDir, secretBox: client.secretBox })).getHostRelay(hostId),
    };
  }

  it('learns a relay the host set up after pairing from the ping after Remote Control reconnects on its own', async () => {
    const lan = await pairOnLan({ reconnectBaseMs: 30, reconnectMaxMs: 60 });
    await lan.connect('remote-control');
    await settlePings();
    expect(lan.relayOfSaved()).toBeUndefined();
    const relayUrl = await lan.turnOnCloudflare();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await lan.dropOffLanOnce();
    await vi.advanceTimersByTimeAsync(60);
    await waitFor(() => lan.air.manager.getState().active.status === 'connected', 3_000, 'the automatic reconnect');
    await waitFor(() => lan.relayOfSaved() === relayUrl, 3_000, 'the saved host to hold the relay');
  });

  it('learns a relay the host set up after pairing from the ping after Remote Engine recovers on its own', async () => {
    const lan = await pairOnLan({ healthIntervalMs: 40 });
    await lan.connect('remote-engine');
    await settlePings();
    expect(lan.relayOfSaved()).toBeUndefined();
    const relayUrl = await lan.turnOnCloudflare();
    await lan.dropOffLanOnce();
    await waitFor(() => lan.air.manager.getState().active.status === 'connected', 3_000, 'the health poll to recover');
    await waitFor(() => lan.relayOfSaved() === relayUrl, 3_000, 'the saved host to hold the relay');
  });

  it("keeps the saved relay while the host cannot read the relay's keys, and drops it once the host turned the relay off", async () => {
    let locked = false;
    const keychain = createTestSecretBox();
    const lan = await pairOnLan(
      {},
      {
        ...keychain,
        decrypt: (ciphertext) => {
          if (locked) throw new Error('The keychain is locked.');
          return keychain.decrypt(ciphertext);
        },
      },
    );
    const pingOnConnect = async (): Promise<void> => {
      const sent = pings.calls.length;
      await lan.connect('remote-control');
      await settlePings();
      expect(pings.calls.length).toBeGreaterThan(sent);
      expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    };
    const relayUrl = await lan.turnOnCloudflare();
    await pingOnConnect();
    await waitFor(() => lan.relayOfSaved() === relayUrl, 3_000, 'the saved host to hold the relay');

    locked = true;
    await pingOnConnect();
    expect(lan.relayOfSaved()).toBe(relayUrl);

    locked = false;
    await lan.turnOffCloudflare();
    await pingOnConnect();
    expect(lan.relayOfSaved()).toBeUndefined();
  });

  it('pings once more after a recovery that came while an older ping was in flight and then failed', async () => {
    const lan = await pairOnLan({ healthIntervalMs: 40 });
    const relayUrl = await lan.turnOnCloudflare();
    let cut!: () => void;
    pings.cutNext = new Promise<void>((resolve) => (cut = resolve));
    await lan.connect('remote-engine');
    const sent = pings.calls.length;
    await lan.dropOffLanOnce();
    await waitFor(() => lan.air.manager.getState().active.status === 'connected', 3_000, 'the health poll to recover');
    expect(pings.calls).toHaveLength(sent);

    cut();
    await waitFor(() => lan.relayOfSaved() === relayUrl, 3_000, 'the saved host to hold the relay');
    expect(pings.calls).toHaveLength(sent + 1);
  });

  /** Mac Studio shares Control on the port it binds, without Cloudflare yet; the Air pairs on the LAN and reaches it there until `leaveLan`. */
  async function pairOnLanUntilLeft(air: Partial<RemoteManagerOptions>): Promise<{
    air: TestPeerHarness;
    studio: TestPeerHarness;
    sidecar: MockSidecar;
    connect: (mode: 'remote-control' | 'remote-engine') => Promise<void>;
    turnOnCloudflare: () => Promise<string>;
    relayOfSaved: () => string | undefined;
    pathOfSaved: () => string | null | undefined;
    leaveLan: () => void;
    backOnLan: () => void;
    /** Direct dials the Air made while on the LAN. */
    directDials: () => number;
    /** Ends every relay socket, as if Cloudflare dropped them. */
    dropRelay: () => void;
  }> {
    const api = createFakeCloudflare();
    const relay = await startFakeRelay({ hostKey: newRelayKey(), accessKey: newRelayKey() });
    cleanups.push(() => relay.close());
    api.onUpload = (upload) => relay.setKeyHashes(upload);
    const viaRelay: RelaySocketConnector = (o) =>
      connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE });
    const sidecar = await createMockSidecar();
    const bus = createMockMdnsBus();
    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {} },
      relayConnectSocket: viaRelay,
    });
    let away = false;
    let directDials = 0;
    const client = await createPeerHarness('MacBook Air', bus, {
      cloudflare: { env: {} },
      relayConnectSocket: viaRelay,
      connectDirect: (host, port, timeoutMs, signal) => {
        if (away) return Promise.reject(new Error('No route to host'));
        directDials += 1;
        return connectDirectTcp(host, port, timeoutMs, signal);
      },
      ...air,
    });
    const { hostId } = await startHostSharing(studio, 'control', false);
    await pairWithCode(studio, client, 'control');
    const saved = (): SavedRemoteHost | undefined =>
      client.manager.getState().savedHosts.find((host) => host.hostId === hostId);
    return {
      air: client,
      studio,
      sidecar,
      connect: async (mode) => {
        expect((await client.manager.handleAction({ action: 'connect', payload: { mode, hostId } })).ok).toBe(true);
      },
      turnOnCloudflare: async () => {
        const res = await studio.manager.handleAction({ action: 'cloudflare-set-up-token', token: 'cf-api-token' });
        expect(res.ok).toBe(true);
        await waitFor(() => studio.manager.getState().cloudflare.status === 'ready', 5_000, 'the relay to connect');
        return `https://${studio.manager.getState().cloudflare.hostName!}`;
      },
      relayOfSaved: () => saved()?.relay?.url,
      pathOfSaved: () => saved()?.path,
      leaveLan: () => {
        away = true;
      },
      backOnLan: () => {
        away = false;
      },
      directDials: () => directDials,
      dropRelay: () => relay.dropAll(),
    };
  }

  it('learns a relay the host set up while Remote Engine stays connected from the first health poll a minute after the last ping, and polls through it once the Air leaves the LAN', async () => {
    const lan = await pairOnLanUntilLeft({ healthIntervalMs: 40 });
    await lan.connect('remote-engine');
    await settlePings();
    const relayUrl = await lan.turnOnCloudflare();
    vi.useFakeTimers({ toFake: ['Date'] });
    const polls = (): number => lan.sidecar.receivedPaths.filter((path) => path === '/v1/models').length;
    const sent = pings.calls.length;
    const before = polls();
    await waitFor(() => polls() >= before + 5, 5_000, 'five health polls');
    expect(pings.calls).toHaveLength(sent);
    expect(lan.relayOfSaved()).toBeUndefined();

    vi.setSystemTime(Date.now() + 60_000);
    const at = polls();
    let pollsAtPing = -1;
    await waitFor(
      () => {
        if (pings.calls.length > sent) pollsAtPing = polls();
        return pollsAtPing >= 0;
      },
      5_000,
      'the ping a minute later',
    );
    expect(pollsAtPing - at).toBeLessThanOrEqual(1);
    await waitFor(() => lan.relayOfSaved() === relayUrl, 5_000, 'the saved host to hold the relay');
    const afterPing = polls();
    await waitFor(() => polls() >= afterPing + 5, 5_000, 'five more health polls');
    expect(pings.calls).toHaveLength(sent + 1);
    expect(lan.pathOfSaved()).toBe('direct');

    lan.leaveLan();
    await waitFor(() => lan.pathOfSaved() === 'relay', 5_000, 'a health poll through the relay');
    const throughRelay = polls();
    await waitFor(() => polls() >= throughRelay + 2, 5_000, 'two more health polls through the relay');
    expect(lan.air.manager.getState().active.status).toBe('connected');
  });

  it('pings once when Remote Engine connects again a minute after the last ping, though health polls get through before the connect is done', async () => {
    let hold: (() => Promise<void>) | null = null;
    const lan = await pairOnLanUntilLeft({
      healthIntervalMs: 40,
      onRemoteEngineModeChange: (active) => (active && hold !== null ? hold() : undefined),
    });
    const polls = (): number => lan.sidecar.receivedPaths.filter((path) => path === '/v1/models').length;
    await lan.connect('remote-engine');
    await settlePings();
    expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(Date.now() + 60_000);
    const sent = pings.calls.length;
    const probes = polls() + 1;
    hold = () => waitFor(() => polls() >= probes + 2, 5_000, 'two health polls while the connect is not done');
    await lan.connect('remote-engine');
    await settlePings();
    expect(pings.calls).toHaveLength(sent + 1);
  });

  it.each([
    ['remote-control', 'remote-engine'],
    ['remote-engine', 'remote-control'],
    ['remote-engine', 'remote-engine'],
    ['remote-control', 'remote-control'],
  ] as const)(
    'pings once when the Air connects %s and then %s to the same host a minute after the last ping',
    async (from, to) => {
      const lan = await pairOnLanUntilLeft({});
      await lan.connect(from);
      await settlePings();
      vi.useFakeTimers({ toFake: ['Date'] });
      vi.setSystemTime(Date.now() + 60_000);
      const sent = pings.calls.length;
      await lan.connect(to);
      await settlePings();
      await settlePings();
      expect(lan.air.manager.getState().active).toMatchObject({ mode: to, status: 'connected' });
      expect(pings.calls).toHaveLength(sent + 1);
    },
  );

  it('learns a relay the host set up while Remote Control stays connected from a ping a minute after the last one, and reconnects through it once the Air leaves the LAN', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const lan = await pairOnLanUntilLeft({ reconnectBaseMs: 30, reconnectMaxMs: 60 });
    await lan.connect('remote-control');
    await settlePings();
    const relayUrl = await lan.turnOnCloudflare();
    const sent = pings.calls.length;
    await vi.advanceTimersByTimeAsync(59_999);
    expect(pings.calls).toHaveLength(sent);
    await vi.advanceTimersByTimeAsync(1);
    expect(pings.calls).toHaveLength(sent + 1);
    await waitFor(() => lan.relayOfSaved() === relayUrl, 5_000, 'the saved host to hold the relay');
    await vi.advanceTimersByTimeAsync(59_999);
    expect(pings.calls).toHaveLength(sent + 1);

    vi.useRealTimers();
    lan.leaveLan();
    expect((await lan.studio.manager.handleAction({ action: 'update-host', payload: { mode: 'off' } })).ok).toBe(true);
    await waitFor(() => lan.air.manager.getState().active.status === 'reconnecting', 3_000, 'the Air to lose it');
    await startHostSharing(lan.studio, 'control', false);
    await waitFor(() => lan.air.manager.getState().active.status === 'connected', 5_000, 'the reconnect');
    expect(lan.pathOfSaved()).toBe('relay');
  });

  it('shows the path Remote Control connected through while it stays up, though a ping a minute later goes direct, and the new path once it reconnects', async () => {
    // Relay frames go out on a short timer, so time runs on its own besides the jump to the ping.
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], shouldAdvanceTime: true });
    const lan = await pairOnLanUntilLeft({ reconnectBaseMs: 30, reconnectMaxMs: 60 });
    const relayUrl = await lan.turnOnCloudflare();
    await lan.connect('remote-control');
    await settlePings();
    await waitFor(() => lan.relayOfSaved() === relayUrl, 5_000, 'the saved host to hold the relay');
    expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);

    lan.leaveLan();
    await lan.connect('remote-control');
    await settlePings();
    expect(lan.pathOfSaved()).toBe('relay');

    lan.backOnLan();
    const sent = pings.calls.length;
    const direct = lan.directDials();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(pings.calls).toHaveLength(sent + 1);
    await settlePings();
    expect(lan.directDials()).toBe(direct + 1);
    expect(lan.air.manager.getState().active).toMatchObject({ mode: 'remote-control', status: 'connected' });
    expect(lan.pathOfSaved()).toBe('relay');

    const attached = lan.air.attachedRendererConnectors.length;
    lan.dropRelay();
    await waitFor(
      () =>
        lan.air.attachedRendererConnectors.length > attached &&
        lan.air.manager.getState().active.status === 'connected',
      5_000,
      'the reconnect',
    );
    expect(lan.directDials()).toBeGreaterThan(direct + 1);
    expect(lan.pathOfSaved()).toBe('direct');
  });

  interface RelayStepGate {
    writePrivateFile: NonNullable<RemoteManagerOptions['writePrivateFile']>;
    /** From now on a pair's own two writes (the saved host, then its token) go through and every later one fails. */
    failRelayStep: () => void;
    open: () => void;
    /** Files written since the last {@link RelayStepGate.failRelayStep}, in order. */
    files: string[];
  }

  function createRelayStepGate(): RelayStepGate {
    let armed = false;
    const gate: RelayStepGate = {
      files: [],
      failRelayStep: () => {
        armed = true;
        gate.files.length = 0;
      },
      open: () => {
        armed = false;
      },
      writePrivateFile: async (filePath, content) => {
        if (armed) {
          gate.files.push(basename(filePath));
          if (gate.files.length > 2) throw new Error('disk full');
        }
        await atomicWritePrivateFile(filePath, content);
      },
    };
    return gate;
  }

  const PAIR_FLOWS = ['code', 'request'] as const;

  const relayNotSaved = (message: string): ApiResponse => ({ ok: false, code: 'E_INTERNAL', status: 500, message });
  const RELAY_NOT_UPDATED = 'Portato could not update how to reach this device through Cloudflare.';

  it('keeps the route of a host paired again with the same relay, with nothing for the relay step to write', async () => {
    const gate = createRelayStepGate();
    let directDown = false;
    const lan = await pairOnLan({
      writePrivateFile: gate.writePrivateFile,
      connectDirect: (host, port, timeoutMs, signal) =>
        directDown ? Promise.reject(new Error('No route to host')) : connectDirectTcp(host, port, timeoutMs, signal),
    });
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    const route = await lan.savedRoute();
    expect(route?.url).toBe(relayUrl);

    for (const flow of PAIR_FLOWS) {
      gate.failRelayStep();
      expect([flow, (await lan.repair(flow)).ok]).toEqual([flow, true]);
      expect([flow, gate.files]).toEqual([flow, ['config.json', 'secrets.json']]);
      expect([flow, lan.relayOfSaved()]).toEqual([flow, relayUrl]);
      expect([flow, await lan.savedRoute()]).toEqual([flow, route]);
    }

    gate.open();
    directDown = true;
    await lan.connect('remote-control');
    expect(lan.air.manager.getState().savedHosts.find((saved) => saved.hostId === lan.hostId)?.path).toBe('relay');
  });

  it('keeps the old route of a host paired again with a new relay whose key cannot be written', async () => {
    const gate = createRelayStepGate();
    const lan = await pairOnLan({ writePrivateFile: gate.writePrivateFile });
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    const before = await lan.savedRoute();
    expect(before?.url).toBe(relayUrl);
    await lan.turnOffCloudflare();
    expect(await lan.turnOnCloudflare()).toBe(relayUrl);
    const saved = lan.air.manager.getState().savedHosts.find((host) => host.hostId === lan.hostId);

    for (const flow of [...PAIR_FLOWS, 'relay'] as const) {
      gate.failRelayStep();
      expect([flow, await lan.repair(flow)]).toEqual([flow, relayNotSaved(RELAY_NOT_UPDATED)]);
      expect([flow, gate.files]).toEqual([flow, ['config.json', 'secrets.json', 'secrets.json']]);
      expect([flow, lan.relayOfSaved()]).toEqual([flow, relayUrl]);
      expect([flow, await lan.savedRoute()]).toEqual([flow, before]);
      const now = lan.air.manager.getState().savedHosts.find((host) => host.hostId === lan.hostId);
      expect([flow, now?.host, now?.port]).toEqual([flow, saved?.host, saved?.port]);
    }

    gate.open();
    expect((await lan.repair('code')).ok).toBe(true);
    const after = await lan.savedRoute();
    expect(after?.url).toBe(relayUrl);
    expect(after?.accessKey).not.toBe(before?.accessKey);
  });

  it('drops the route of a host paired again without a relay only once the removal is written', async () => {
    const gate = createRelayStepGate();
    const lan = await pairOnLan({ writePrivateFile: gate.writePrivateFile });
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    const route = await lan.savedRoute();
    expect(route?.url).toBe(relayUrl);
    await lan.turnOffCloudflare();

    for (const flow of PAIR_FLOWS) {
      gate.failRelayStep();
      expect([flow, await lan.repair(flow)]).toEqual([flow, relayNotSaved(RELAY_NOT_UPDATED)]);
      expect([flow, gate.files]).toEqual([flow, ['config.json', 'secrets.json', 'config.json']]);
      expect([flow, lan.relayOfSaved()]).toEqual([flow, relayUrl]);
      expect([flow, await lan.savedRoute()]).toEqual([flow, route]);
    }

    gate.open();
    expect((await lan.repair('request')).ok).toBe(true);
    expect(lan.relayOfSaved()).toBeUndefined();
    expect(await lan.savedRoute()).toBeNull();
  });

  it('tells the user to pair again when a pairing through the relay alone cannot write its relay key or URL, and keeps the saved host', async () => {
    let failAt = 0;
    const files: string[] = [];
    const lan = await pairOnLan({
      writePrivateFile: async (filePath, content) => {
        if (failAt > 0) {
          files.push(basename(filePath));
          if (files.length === failAt) throw new Error('disk full');
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });
    await lan.turnOnCloudflare();
    cleanups.push(() => {
      pairs.edit = null;
    });

    const cases = [
      ['code', 'key', 3],
      ['code', 'url', 4],
      ['relay', 'key', 3],
      ['relay', 'url', 4],
    ] as const;
    for (const [flow, step, at] of cases) {
      const label = [flow, step];
      const forgot = await lan.air.manager.handleAction({ action: 'forget-host', hostId: lan.hostId });
      expect([...label, forgot.ok]).toEqual([...label, true]);
      const pairingCode = flow === 'code' ? await codeWith(lan, [], true) : '';
      const token = editNextPairReply((result) => result);
      files.length = 0;
      failAt = at;
      const res =
        flow === 'code'
          ? await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })
          : await lan.repair('relay');
      failAt = 0;

      const again = flow === 'code' ? 'Pair again with a new code.' : 'Send a new request to pair again.';
      expect([...label, res]).toEqual([
        ...label,
        relayNotSaved(`Portato could not save how to reach this device. ${again}`),
      ]);
      const written = ['config.json', 'secrets.json', 'secrets.json', ...(step === 'url' ? ['config.json'] : [])];
      expect([...label, files]).toEqual([...label, written]);
      const saved = lan.air.manager.getState().savedHosts.find((host) => host.hostId === lan.hostId);
      expect([...label, saved?.host, saved?.port, saved?.relay]).toEqual([...label, '', 0, undefined]);
      expect([...label, await savedOnDisk(lan)]).toEqual([
        ...label,
        { route: null, relay: undefined, token: await token },
      ]);
    }
  });

  it('tells the user to pair again when a code reached the host only through its relay and the relay cannot be written, though the code lists addresses', async () => {
    const gate = createRelayStepGate();
    const dead = ['192.0.2.1', '192.0.2.2'];
    const live = '127.0.0.1';
    const lan = await pairOnLan({
      writePrivateFile: gate.writePrivateFile,
      connectDirect: (host, port, timeoutMs, signal) =>
        dead.includes(host)
          ? Promise.reject(new Error('No route to host'))
          : connectDirectTcp(host, port, timeoutMs, signal),
    });
    await lan.turnOnCloudflare();
    const paths: string[] = [];
    pairs.edit = (result) => {
      paths.push(result.path);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });

    const cases = [
      ['relay', dead, dead[0], 'Portato could not save how to reach this device. Pair again with a new code.'],
      ['direct', [dead[0]!, live], live, RELAY_NOT_UPDATED],
    ] as const;
    for (const [path, addresses, host, message] of cases) {
      const pairingCode = await codeWith(lan, [...addresses], true);
      gate.failRelayStep();
      const res = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
      gate.open();
      expect([path, res]).toEqual([path, relayNotSaved(message)]);
      expect([path, paths.splice(0)]).toEqual([path, [path]]);
      expect([path, gate.files]).toEqual([path, ['config.json', 'secrets.json', 'secrets.json']]);
      const saved = lan.air.manager.getState().savedHosts.find((entry) => entry.hostId === lan.hostId);
      expect([path, saved?.host, saved?.port, saved?.relay]).toEqual([
        path,
        host,
        parsePairingCode(pairingCode)!.port,
        undefined,
      ]);
      expect([path, await lan.savedRoute()]).toEqual([path, null]);
    }
  });

  it("keeps the route of a host paired again while the host cannot read the relay's keys", async () => {
    let locked = false;
    const keychain = createTestSecretBox();
    const lan = await pairOnLan(
      {},
      {
        ...keychain,
        decrypt: (ciphertext) => {
          if (locked) throw new Error('The keychain is locked.');
          return keychain.decrypt(ciphertext);
        },
      },
    );
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    const route = await lan.savedRoute();
    expect(route?.url).toBe(relayUrl);

    locked = true;
    for (const flow of PAIR_FLOWS) {
      expect([flow, (await lan.repair(flow)).ok]).toEqual([flow, true]);
      expect([flow, lan.relayOfSaved()]).toEqual([flow, relayUrl]);
      expect([flow, await lan.savedRoute()]).toEqual([flow, route]);
    }
  });

  it('applies the replies of one host in the order its pings were sent, the Name announcement included', async () => {
    const relayAt = (script: string): RelayEndpoint => ({
      url: `https://${script}.studio.workers.dev`,
      accessKey: newRelayKey(),
    });
    for (const stale of ['an older relay', 'no relay'] as const) {
      const bus = createMockMdnsBus();
      const studio = await createPeerHarness('Mac Studio', bus);
      const air = await createPeerHarness('MacBook Air', bus);
      const host = await startHostSharing(studio, 'control', false);
      await pairWithCode(studio, air, 'control');
      const relayOfSaved = (): string | undefined =>
        air.manager.getState().savedHosts.find((saved) => saved.hostId === host.hostId)?.relay?.url;
      const replyWith = (relay: RelayEndpoint | null): RemotePingResult => ({
        ok: true,
        hostId: host.hostId,
        name: 'Mac Studio',
        scope: 'control',
        pqGroup: PQ_TLS_GROUP,
        engineRunning: false,
        relay,
        path: 'direct',
      });
      const answers: Array<Promise<RemotePingResult>> = [];
      pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
      cleanups.push(() => {
        pings.answer = null;
      });

      const first = relayAt('portato-relay-first');
      answers.push(Promise.resolve(replyWith(first)));
      await air.manager.handleAction({ action: 'connect', payload: { mode: 'remote-control', hostId: host.hostId } });
      await waitFor(() => relayOfSaved() === first.url, 3_000, 'the first relay');

      const older = stale === 'an older relay' ? relayAt('portato-relay-older') : null;
      const newer = relayAt('portato-relay-newer');
      let releaseOlder!: () => void;
      answers.push(new Promise((resolve) => (releaseOlder = () => resolve(replyWith(older)))));
      answers.push(Promise.resolve(replyWith(newer)));
      const sent = pings.calls.length;
      const emitted = air.states.length;

      await renameHost(air, 'Ylong');
      await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the Name announcement');
      const reconnected = await air.manager.handleAction({
        action: 'connect',
        payload: { mode: 'remote-control', hostId: host.hostId },
      });
      expect([stale, reconnected.ok]).toEqual([stale, true]);
      await waitFor(
        () => pings.calls.length === sent + 1 || relayOfSaved() === newer.url,
        3_000,
        'a ping sent after the held one to be applied',
      );
      releaseOlder();

      const relayChanges = (): number => {
        let last: string | undefined = first.url;
        let changes = 0;
        for (const state of air.states.slice(emitted)) {
          const url = state.savedHosts.find((saved) => saved.hostId === host.hostId)?.relay?.url;
          if (url !== last) changes += 1;
          last = url;
        }
        return changes;
      };
      await waitFor(() => relayChanges() === 2, 3_000, 'both replies to be applied');
      expect([stale, relayOfSaved()]).toEqual([stale, newer.url]);
      expect([
        stale,
        (await openRemoteStore({ dir: air.remoteDir, secretBox: air.secretBox })).getHostRelay(host.hostId),
      ]).toEqual([stale, newer]);
    }
  });

  it('keeps the relay a pairing saved when a ping sent before the pairing is answered after it', async () => {
    const lan = await pairOnLan({});
    const relayUrl = await lan.turnOnCloudflare();
    const relayAt = (script: string): RelayEndpoint => ({
      url: `https://${script}.studio.workers.dev`,
      accessKey: newRelayKey(),
    });
    const replyWith = (relay: RelayEndpoint | null): RemotePingResult => ({
      ok: true,
      hostId: lan.hostId,
      name: 'Mac Studio',
      scope: 'control',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay,
      path: 'direct',
    });
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
    });
    /** Connects Remote Control until it pings, then goes back to local; resolves to what answers that ping. */
    const holdPing = async (relay: RelayEndpoint | null): Promise<() => void> => {
      let release!: () => void;
      answers.push(new Promise((resolve) => (release = () => resolve(replyWith(relay)))));
      const sent = pings.calls.length;
      await lan.connect('remote-control');
      await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the ping');
      expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
      return release;
    };

    const older = relayAt('portato-relay-older');
    const cases = [
      ['code', null],
      ['request', older],
      ['request', null],
      ['code', older],
    ] as const;
    for (const [flow, stale] of cases) {
      const releaseStale = await holdPing(stale);
      expect([flow, (await lan.repair(flow)).ok]).toEqual([flow, true]);
      const paired = await lan.savedRoute();
      expect([flow, paired?.url]).toEqual([flow, relayUrl]);

      releaseStale();
      const newer = relayAt(`portato-relay-${flow}`);
      const releaseNewer = await holdPing(newer);
      expect([flow, stale, lan.relayOfSaved()]).toEqual([flow, stale, relayUrl]);
      expect([flow, stale, await lan.savedRoute()]).toEqual([flow, stale, paired]);

      releaseNewer();
      await waitFor(() => lan.relayOfSaved() === newer.url, 3_000, 'the ping sent after the pairing to be applied');
      expect([flow, await lan.savedRoute()]).toEqual([flow, newer]);
    }
  });

  it('keeps the relay a ping sent while a pairing is being saved answers with', async () => {
    let configHold: { reached: () => void; released: Promise<void> } | null = null;
    const lan = await pairOnLan({
      writePrivateFile: async (filePath, content) => {
        const hold = configHold;
        if (hold !== null && basename(filePath) === 'config.json') {
          configHold = null;
          hold.reached();
          await hold.released;
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    expect(lan.relayOfSaved()).toBe(relayUrl);
    const relayAt = (script: string): RelayEndpoint => ({
      url: `https://${script}.studio.workers.dev`,
      accessKey: newRelayKey(),
    });
    const replyWith = (relay: RelayEndpoint | null): RemotePingResult => ({
      ok: true,
      hostId: lan.hostId,
      name: 'Mac Studio',
      scope: 'control',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay,
      path: 'direct',
    });
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });
    const local = async (): Promise<void> => {
      expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    };

    const cases = [
      ['code', relayAt('portato-relay-code')],
      ['request', null],
      ['code', null],
      ['request', relayAt('portato-relay-request')],
    ] as const;
    for (const [flow, newer] of cases) {
      let releaseFirst!: () => void;
      answers.push(new Promise((resolve) => (releaseFirst = () => resolve(replyWith(relayAt('portato-relay-old'))))));
      const sent = pings.calls.length;
      await lan.connect('remote-control');
      await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the first ping');
      await local();
      await lan.connect('remote-control');
      await local();
      expect([flow, pings.calls.length]).toEqual([flow, sent + 1]);

      let reached!: () => void;
      let release!: () => void;
      const saving = new Promise<void>((resolve) => (reached = resolve));
      const released = new Promise<void>((resolve) => (release = resolve));
      pairs.edit = (result) => {
        pairs.edit = null;
        configHold = { reached, released };
        return result;
      };
      const repaired = lan.repair(flow);
      await saving;
      answers.push(Promise.resolve(replyWith(newer)));
      releaseFirst();
      await waitFor(() => pings.calls.length === sent + 2, 3_000, 'the ping asked again');
      await pings.calls.at(-1)!.settled;
      for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
      release();
      expect([flow, (await repaired).ok]).toEqual([flow, true]);

      await waitFor(() => lan.relayOfSaved() === newer?.url, 3_000, 'the relay of the ping sent while saving');
      expect([flow, await lan.savedRoute()]).toEqual([flow, newer]);
    }
  });

  it('gives a host forgotten and paired again on the LAN no relay from a ping answered before, and the relay of a ping sent after', async () => {
    let secretsHold: { reached: () => void; released: Promise<void> } | null = null;
    const lan = await pairOnLan({
      writePrivateFile: async (filePath, content) => {
        const hold = secretsHold;
        if (hold !== null && basename(filePath) === 'secrets.json') {
          secretsHold = null;
          hold.reached();
          await hold.released;
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });
    const relayAt = (script: string): RelayEndpoint => ({
      url: `https://${script}.studio.workers.dev`,
      accessKey: newRelayKey(),
    });
    const replyWith = (relay: RelayEndpoint | null): RemotePingResult => ({
      ok: true,
      hostId: lan.hostId,
      name: 'Mac Studio',
      scope: 'control',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay,
      path: 'direct',
    });
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });
    const local = async (): Promise<void> => {
      expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    };
    const isSaved = (): boolean => lan.air.manager.getState().savedHosts.some((saved) => saved.hostId === lan.hostId);

    let releaseStale!: () => void;
    answers.push(new Promise((resolve) => (releaseStale = () => resolve(replyWith(relayAt('portato-relay-old'))))));
    const newer = relayAt('portato-relay-newer');
    let releaseNewer!: () => void;
    answers.push(new Promise((resolve) => (releaseNewer = () => resolve(replyWith(newer)))));
    const sent = pings.calls.length;
    await lan.connect('remote-control');
    await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the ping');
    await local();
    await lan.connect('remote-control');
    await local();
    expect(pings.calls).toHaveLength(sent + 1);

    let release!: () => void;
    const keyWrite = new Promise<void>((reached) => {
      secretsHold = { reached, released: new Promise<void>((resolve) => (release = resolve)) };
    });
    releaseStale();
    await keyWrite;
    const forgotten = lan.air.manager.handleAction({ action: 'forget-host', hostId: lan.hostId });
    await waitFor(() => !isSaved(), 3_000, 'the host to be forgotten');
    pairs.edit = ({ relay: _left, ...result }) => result;
    const pairingCode = await lan.pairingCode();
    expect(parsePairingCode(pairingCode)?.relay).toBeUndefined();
    const repaired = lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    await waitFor(isSaved, 3_000, 'the host to be saved again');
    release();
    expect((await forgotten).ok).toBe(true);
    expect((await repaired).ok).toBe(true);
    await waitFor(() => pings.calls.length === sent + 2, 3_000, 'the reply of the stale ping to be handled');
    expect(lan.relayOfSaved()).toBeUndefined();
    expect(await lan.savedRoute()).toBeNull();

    releaseNewer();
    await waitFor(() => lan.relayOfSaved() === newer.url, 3_000, 'the relay of the ping sent after the pairing');
    expect(await lan.savedRoute()).toEqual(newer);
  });

  it('gives a host forgotten and paired again on the LAN no relay from an older pairing whose relay write was still on the way to disk', async () => {
    let hold: { at: number; reached: (files: string[]) => void; released: Promise<void> } | null = null;
    const written: string[] = [];
    const lan = await pairOnLan({
      writePrivateFile: async (filePath, content) => {
        const held = hold;
        written.push(basename(filePath));
        if (held !== null && written.length === held.at) {
          hold = null;
          held.reached([...written]);
          await held.released;
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });
    const relayUrl = await lan.turnOnCloudflare();
    cleanups.push(() => {
      pairs.edit = null;
    });
    const isSaved = (): boolean => lan.air.manager.getState().savedHosts.some((saved) => saved.hostId === lan.hostId);
    const onDisk = async (): Promise<{ relay: string | undefined; route: RelayEndpoint | null }> => {
      const reopened = await openRemoteStore({ dir: lan.air.remoteDir, secretBox: lan.air.secretBox });
      return { relay: reopened.getSavedHost(lan.hostId)?.relay?.url, route: reopened.getHostRelay(lan.hostId) };
    };

    const pairingWrites = ['config.json', 'secrets.json', 'secrets.json', 'config.json'];
    const cases = [
      ['code', 'key'],
      ['request', 'key'],
      ['code', 'url'],
      ['request', 'url'],
    ] as const;
    for (const [flow, step] of cases) {
      let release!: () => void;
      written.length = 0;
      const at = step === 'key' ? 3 : 4;
      const reached = new Promise<string[]>((resolve) => {
        hold = { at, reached: resolve, released: new Promise<void>((done) => (release = done)) };
      });
      const first = lan.repair(flow);
      expect([flow, step, await reached]).toEqual([flow, step, pairingWrites.slice(0, at)]);
      const forgotten = lan.air.manager.handleAction({ action: 'forget-host', hostId: lan.hostId });
      await waitFor(() => !isSaved(), 3_000, 'the host to be forgotten');
      const replied = editNextPairReply(({ relay: _left, ...result }) => result);
      const again = lan.air.manager.handleAction({
        action: 'pair-host',
        payload: { pairingCode: await codeWith(lan, ['127.0.0.1'], false) },
      });
      await replied;
      await settleTurns();
      release();
      expect([flow, step, (await first).ok, (await forgotten).ok, (await again).ok]).toEqual([
        flow,
        step,
        true,
        true,
        true,
      ]);
      pairs.edit = null;
      expect([flow, step, lan.relayOfSaved()]).toEqual([flow, step, undefined]);
      expect([flow, step, await onDisk()]).toEqual([flow, step, { relay: undefined, route: null }]);
    }

    for (const flow of PAIR_FLOWS) {
      expect((await lan.air.manager.handleAction({ action: 'forget-host', hostId: lan.hostId })).ok).toBe(true);
      expect([flow, (await lan.repair(flow)).ok]).toEqual([flow, true]);
      expect([flow, lan.relayOfSaved()]).toEqual([flow, relayUrl]);
      const saved = await onDisk();
      expect([flow, saved.relay, saved.route?.url]).toEqual([flow, relayUrl, relayUrl]);
    }
  });

  it('keeps the relay an older pairing brought while its write was on the way to disk when the host is paired again with no word on a relay', async () => {
    let hold: { at: number; reached: (files: string[]) => void; released: Promise<void> } | null = null;
    const written: string[] = [];
    const lan = await pairOnLan({
      writePrivateFile: async (filePath, content) => {
        const held = hold;
        written.push(basename(filePath));
        if (held !== null && written.length === held.at) {
          hold = null;
          held.reached([...written]);
          await held.released;
        }
        await atomicWritePrivateFile(filePath, content);
      },
    });
    const relayUrl = await lan.turnOnCloudflare();
    cleanups.push(() => {
      pairs.edit = null;
    });
    const nameOfSaved = (): string | undefined =>
      lan.air.manager.getState().savedHosts.find((saved) => saved.hostId === lan.hostId)?.name;
    const onDisk = async (): Promise<{ relay: string | undefined; route: string | undefined }> => {
      const reopened = await openRemoteStore({ dir: lan.air.remoteDir, secretBox: lan.air.secretBox });
      return { relay: reopened.getSavedHost(lan.hostId)?.relay?.url, route: reopened.getHostRelay(lan.hostId)?.url };
    };

    const pairingWrites = ['config.json', 'secrets.json', 'secrets.json', 'config.json'];
    const cases = [
      ['code', 'code', 'key'],
      ['code', 'code', 'url'],
      ['request', 'code', 'key'],
      ['code', 'request', 'url'],
    ] as const;
    for (const [index, [older, newer, step]] of cases.entries()) {
      const label = [older, newer, step];
      pairs.edit = (result) => ({ ...result, relay: null });
      expect([...label, (await lan.repair('code')).ok, lan.relayOfSaved()]).toEqual([...label, true, undefined]);
      pairs.edit = null;

      let release!: () => void;
      written.length = 0;
      const at = step === 'key' ? 3 : 4;
      const reached = new Promise<string[]>((resolve) => {
        hold = { at, reached: resolve, released: new Promise<void>((done) => (release = done)) };
      });
      const first = lan.repair(older);
      expect([...label, await reached]).toEqual([...label, pairingWrites.slice(0, at)]);
      const name = `Mac Studio ${String(index)}`;
      const replied = editNextPairReply(({ relay: _left, ...result }) => ({ ...result, name }));
      const again =
        newer === 'code'
          ? lan.air.manager.handleAction({
              action: 'pair-host',
              payload: { pairingCode: await codeWith(lan, ['127.0.0.1'], false) },
            })
          : lan.repair('request');
      await replied;
      await settleTurns();
      release();
      expect([...label, (await first).ok, (await again).ok]).toEqual([...label, true, true]);
      pairs.edit = null;
      expect([...label, nameOfSaved(), lan.relayOfSaved()]).toEqual([...label, name, relayUrl]);
      expect([...label, await onDisk()]).toEqual([...label, { relay: relayUrl, route: relayUrl }]);
    }
  });

  interface WriteHolds {
    writePrivateFile: NonNullable<RemoteManagerOptions['writePrivateFile']>;
    /** Holds the next write `matches` picks until `release`; `reached` resolves to its file name once it is held. */
    hold: (matches: (file: string, content: string) => boolean) => { reached: Promise<string>; release: () => void };
  }

  function createWriteHolds(): WriteHolds {
    let held: {
      matches: (file: string, content: string) => boolean;
      reached: (file: string) => void;
      released: Promise<void>;
    } | null = null;
    return {
      writePrivateFile: async (filePath, content) => {
        const current = held;
        if (current !== null && current.matches(basename(filePath), content)) {
          held = null;
          current.reached(basename(filePath));
          await current.released;
        }
        await atomicWritePrivateFile(filePath, content);
      },
      hold: (matches) => {
        let release!: () => void;
        const released = new Promise<void>((resolve) => (release = resolve));
        const reached = new Promise<string>((resolve) => {
          held = { matches, reached: resolve, released };
        });
        cleanups.push(() => release());
        return { reached, release };
      },
    };
  }

  /** The older pairing's write a case holds: its saved host, or the key or URL of its relay. */
  const OLDER_WRITE = {
    host: { at: 1, file: 'config.json' },
    key: { at: 3, file: 'secrets.json' },
    url: { at: 4, file: 'config.json' },
  };

  /** Turns until a pairing past its pair reply has done what it does without waiting on a file write. */
  async function settleTurns(): Promise<void> {
    for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
  }

  /** Pairs Mac Studio again so the saved host has no relay: the next pairing that brings one writes its key and URL. */
  async function dropSavedRelay(lan: LanPair, label: readonly string[]): Promise<void> {
    pairs.edit = (result) => ({ ...result, relay: null });
    expect([...label, (await lan.repair('code')).ok, lan.relayOfSaved()]).toEqual([...label, true, undefined]);
    pairs.edit = null;
  }

  /** Sets the pair reply of the next pairing; resolves to its device token once that reply is in. */
  function editNextPairReply(edit: (result: PairCompletionResult) => PairCompletionResult): Promise<string> {
    return new Promise<string>((resolve) => {
      pairs.edit = (result) => {
        pairs.edit = null;
        resolve(result.deviceToken);
        return edit(result);
      };
    });
  }

  /** Holds a ping, then asks again while it is in flight: the ping asked again goes once `release` answers the held one. */
  async function holdPingAskedAgain(
    lan: LanPair,
    answers: Array<Promise<RemotePingResult>>,
    reply: RemotePingResult,
  ): Promise<{ sent: number; release: () => void }> {
    let release!: () => void;
    answers.push(new Promise((resolve) => (release = () => resolve(reply))));
    const sent = pings.calls.length;
    const local = async (): Promise<void> => {
      expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    };
    await lan.connect('remote-control');
    await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the held ping');
    await local();
    await lan.connect('remote-control');
    await local();
    expect(pings.calls).toHaveLength(sent + 1);
    return { sent, release };
  }

  function pingReplyOf(lan: LanPair, relay: RelayEndpoint, name: string): RemotePingResult {
    return {
      ok: true,
      hostId: lan.hostId,
      name,
      scope: 'control',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay,
      path: 'direct',
    };
  }

  function relayFor(script: string): RelayEndpoint {
    return { url: `https://${script}.studio.workers.dev`, accessKey: newRelayKey() };
  }

  async function savedOnDisk(
    lan: LanPair,
  ): Promise<{ route: RelayEndpoint | null; relay: string | undefined; token: string | null }> {
    const reopened = await openRemoteStore({ dir: lan.air.remoteDir, secretBox: lan.air.secretBox });
    return {
      route: reopened.getHostRelay(lan.hostId),
      relay: reopened.getSavedHost(lan.hostId)?.relay?.url,
      token: reopened.getHostToken(lan.hostId),
    };
  }

  it("saves the relay a ping under the newer pairing's token answers with while an older pairing of the host is still saving", async () => {
    const holds = createWriteHolds();
    const lan = await pairOnLan({ writePrivateFile: holds.writePrivateFile });
    await lan.turnOnCloudflare();
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });
    const savedNameIn = (config: string): string | undefined =>
      (JSON.parse(config) as { savedHosts: SavedRemoteHost[] }).savedHosts.find((saved) => saved.hostId === lan.hostId)
        ?.name;

    const cases = [
      ['code', 'request', 'host'],
      ['request', 'code', 'host'],
      ['code', 'code', 'key'],
      ['code', 'request', 'url'],
    ] as const;
    for (const [index, [older, newer, step]] of cases.entries()) {
      const label = [older, newer, step];
      await dropSavedRelay(lan, label);
      const stale = await holdPingAskedAgain(
        lan,
        answers,
        pingReplyOf(lan, relayFor('portato-relay-old'), 'Mac Studio'),
      );

      let writes = 0;
      const olderWrite = holds.hold(() => (writes += 1) === OLDER_WRITE[step].at);
      const first = lan.repair(older);
      expect([...label, await olderWrite.reached]).toEqual([...label, OLDER_WRITE[step].file]);

      const name = `Mac Studio ${String(index)}`;
      const newerToken = editNextPairReply((result) => ({ ...result, name }));
      const again = lan.repair(newer);
      const token = await newerToken;
      await settleTurns();
      const newerWrite = holds.hold((file, content) => file === 'config.json' && savedNameIn(content) === name);
      olderWrite.release();
      expect([...label, await newerWrite.reached]).toEqual([...label, 'config.json']);

      const pinged = relayFor(`portato-relay-ping-${String(index)}`);
      answers.push(Promise.resolve(pingReplyOf(lan, pinged, name)));
      stale.release();
      await waitFor(() => pings.calls.length === stale.sent + 2, 3_000, 'the ping asked again');
      expect([...label, pings.calls.at(-1)!.token]).toEqual([...label, token]);
      await pings.calls.at(-1)!.settled;
      await settleTurns();
      newerWrite.release();
      expect([...label, (await first).ok, (await again).ok]).toEqual([...label, true, true]);

      await waitFor(() => lan.relayOfSaved() === pinged.url, 3_000, 'the relay of the ping under the newer token');
      expect([...label, await savedOnDisk(lan)]).toEqual([...label, { route: pinged, relay: pinged.url, token }]);
    }
  });

  it("writes the pairing's own relay when a ping under its token answered while it was saving could not write the ping's relay", async () => {
    const holds = createWriteHolds();
    let hostId = '';
    let keyFailures = 0;
    const writesRelayKey = (file: string, content: string): boolean =>
      file === 'secrets.json' &&
      (JSON.parse(content) as { relayKeys?: Record<string, unknown> }).relayKeys?.[hostId] !== undefined;
    const lan = await pairOnLan({
      writePrivateFile: async (filePath, content) => {
        if (keyFailures > 0 && writesRelayKey(basename(filePath), content)) {
          keyFailures -= 1;
          throw new Error('disk full');
        }
        await holds.writePrivateFile(filePath, content);
      },
    });
    hostId = lan.hostId;
    const relayUrl = await lan.turnOnCloudflare();
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });

    const cases = [
      ['code', 'ping'],
      ['request', 'ping'],
      ['code', 'both'],
      ['request', 'both'],
      ['code', 'none'],
    ] as const;
    for (const [index, [flow, failing]] of cases.entries()) {
      const label = [flow, failing];
      await dropSavedRelay(lan, label);
      const stale = await holdPingAskedAgain(
        lan,
        answers,
        pingReplyOf(lan, relayFor('portato-relay-old'), 'Mac Studio'),
      );

      let writes = 0;
      const upsert = holds.hold(() => (writes += 1) === 1);
      let paired: RelayEndpoint | null | undefined;
      const token = editNextPairReply((result) => {
        paired = result.relay;
        return result;
      });
      const repaired = lan.repair(flow);
      expect([...label, await upsert.reached]).toEqual([...label, 'config.json']);

      const pinged = relayFor(`portato-relay-ping-${String(index)}`);
      answers.push(Promise.resolve(pingReplyOf(lan, pinged, 'Mac Studio')));
      keyFailures = failing === 'both' ? 2 : failing === 'ping' ? 1 : 0;
      stale.release();
      await waitFor(() => pings.calls.length === stale.sent + 2, 3_000, 'the ping asked again');
      expect([...label, pings.calls.at(-1)!.token]).toEqual([...label, await token]);
      await pings.calls.at(-1)!.settled;
      await settleTurns();
      upsert.release();
      const res = await repaired;
      expect([...label, keyFailures]).toEqual([...label, 0]);

      if (failing === 'both') expect([...label, res]).toEqual([...label, relayNotSaved(RELAY_NOT_UPDATED)]);
      else expect([...label, res.ok]).toEqual([...label, true]);
      expect([...label, paired?.url]).toEqual([...label, relayUrl]);
      const kept = failing === 'none' ? pinged : failing === 'ping' ? paired : undefined;
      await waitFor(() => lan.relayOfSaved() === kept?.url, 3_000, 'the saved host to hold the relay that was written');
      expect([...label, await savedOnDisk(lan)]).toEqual([
        ...label,
        { route: kept ?? null, relay: kept?.url, token: await token },
      ]);
    }
  });

  it("saves the newer pairing's relay over a ping under the older pairing's token answered while the newer pairing waits to save", async () => {
    const holds = createWriteHolds();
    const lan = await pairOnLan({ writePrivateFile: holds.writePrivateFile });
    await lan.turnOnCloudflare();
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });

    const cases = [
      ['code', 'request', 'host'],
      ['request', 'code', 'host'],
    ] as const;
    for (const [index, [older, newer, step]] of cases.entries()) {
      const label = [older, newer, step];
      await dropSavedRelay(lan, label);
      const stale = await holdPingAskedAgain(
        lan,
        answers,
        pingReplyOf(lan, relayFor('portato-relay-old'), 'Mac Studio'),
      );

      let writes = 0;
      const olderWrite = holds.hold(() => (writes += 1) === OLDER_WRITE[step].at);
      const olderToken = editNextPairReply((result) => result);
      const first = lan.repair(older);
      expect([...label, await olderWrite.reached]).toEqual([...label, OLDER_WRITE[step].file]);

      const paired = relayFor(`portato-relay-newer-${String(index)}`);
      const newerToken = editNextPairReply((result) => ({ ...result, relay: paired }));
      const again = lan.repair(newer);
      const token = await newerToken;
      await settleTurns();

      answers.push(Promise.resolve(pingReplyOf(lan, relayFor(`portato-relay-ping-${String(index)}`), 'Mac Studio')));
      stale.release();
      await waitFor(() => pings.calls.length === stale.sent + 2, 3_000, 'the ping asked again');
      expect([...label, pings.calls.at(-1)!.token]).toEqual([...label, await olderToken]);
      await pings.calls.at(-1)!.settled;
      await settleTurns();
      olderWrite.release();
      expect([...label, (await first).ok, (await again).ok]).toEqual([...label, true, true]);

      expect([...label, lan.relayOfSaved()]).toEqual([...label, paired.url]);
      expect([...label, await savedOnDisk(lan)]).toEqual([...label, { route: paired, relay: paired.url, token }]);
    }
  });

  it("keeps the relay a ping under the older pairing's token answers with when the newer pairing says nothing about a relay", async () => {
    const holds = createWriteHolds();
    const lan = await pairOnLan({ writePrivateFile: holds.writePrivateFile });
    await lan.turnOnCloudflare();
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });

    const cases = [
      ['code', 'request', 'after'],
      ['request', 'code', 'after'],
      ['code', 'request', 'before'],
    ] as const;
    for (const [index, [older, newer, answered]] of cases.entries()) {
      const label = [older, newer, answered];
      await dropSavedRelay(lan, label);
      const stale = await holdPingAskedAgain(
        lan,
        answers,
        pingReplyOf(lan, relayFor('portato-relay-old'), 'Mac Studio'),
      );

      let writes = 0;
      const olderWrite = holds.hold(() => (writes += 1) === OLDER_WRITE.host.at);
      const olderToken = editNextPairReply((result) => result);
      const first = lan.repair(older);
      expect([...label, await olderWrite.reached]).toEqual([...label, OLDER_WRITE.host.file]);

      const pinged = relayFor(`portato-relay-ping-${String(index)}`);
      const pingUnderOlder = async (): Promise<void> => {
        answers.push(Promise.resolve(pingReplyOf(lan, pinged, 'Mac Studio')));
        stale.release();
        await waitFor(() => pings.calls.length === stale.sent + 2, 3_000, 'the ping asked again');
        expect([...label, pings.calls.at(-1)!.token]).toEqual([...label, await olderToken]);
        await pings.calls.at(-1)!.settled;
        await settleTurns();
      };
      if (answered === 'before') await pingUnderOlder();
      const newerToken = editNextPairReply(({ relay: _left, ...result }) => result);
      const again =
        newer === 'code'
          ? lan.air.manager.handleAction({
              action: 'pair-host',
              payload: { pairingCode: await codeWith(lan, ['127.0.0.1'], false) },
            })
          : lan.repair('request');
      const token = await newerToken;
      await settleTurns();
      if (answered === 'after') await pingUnderOlder();
      olderWrite.release();
      expect([...label, (await first).ok, (await again).ok]).toEqual([...label, true, true]);

      await waitFor(() => lan.relayOfSaved() === pinged.url, 3_000, 'the relay of the ping under the older token');
      expect([...label, await savedOnDisk(lan)]).toEqual([...label, { route: pinged, relay: pinged.url, token }]);
    }
  });

  it('keeps the relay of a ping whose Name write a pairing with no word on a relay waits behind, unless that pairing brings one or the host is forgotten', async () => {
    const holds = createWriteHolds();
    const lan = await pairOnLan({ writePrivateFile: holds.writePrivateFile });
    await lan.turnOnCloudflare();
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });
    const savedNameIn = (config: string): string | undefined =>
      (JSON.parse(config) as { savedHosts: SavedRemoteHost[] }).savedHosts.find((saved) => saved.hostId === lan.hostId)
        ?.name;
    const isSaved = (): boolean => lan.air.manager.getState().savedHosts.some((saved) => saved.hostId === lan.hostId);
    const relayOfEmitted = (): string | undefined =>
      lan.air.states.at(-1)?.savedHosts.find((saved) => saved.hostId === lan.hostId)?.relay?.url;

    const cases = [
      ['code', 'no relay'],
      ['request', 'no relay'],
      ['code', 'its relay'],
      ['request', 'its relay'],
      ['code', 'forget'],
    ] as const;
    for (const [index, [flow, then]] of cases.entries()) {
      const label = [flow, then];
      await dropSavedRelay(lan, label);
      const name = `Mac Studio ${String(index)}`;
      const pinged = relayFor(`portato-relay-ping-${String(index)}`);
      let releasePing!: () => void;
      answers.push(new Promise((resolve) => (releasePing = () => resolve(pingReplyOf(lan, pinged, name)))));
      const sent = pings.calls.length;
      await lan.connect('remote-control');
      await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the ping');
      expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);

      const nameWrite = holds.hold((file, content) => file === 'config.json' && savedNameIn(content) === name);
      releasePing();
      expect([...label, await nameWrite.reached]).toEqual([...label, 'config.json']);

      const forgotten =
        then === 'forget' ? lan.air.manager.handleAction({ action: 'forget-host', hostId: lan.hostId }) : null;
      if (forgotten !== null) await waitFor(() => !isSaved(), 3_000, 'the host to be forgotten');
      const paired = then === 'its relay' ? relayFor(`portato-relay-paired-${String(index)}`) : null;
      const newerToken = editNextPairReply(({ relay: _left, ...result }) =>
        paired === null ? result : { ...result, relay: paired },
      );
      const again =
        flow === 'code'
          ? lan.air.manager.handleAction({
              action: 'pair-host',
              payload: { pairingCode: await codeWith(lan, ['127.0.0.1'], false) },
            })
          : lan.repair('request');
      const token = await newerToken;
      await settleTurns();
      nameWrite.release();
      expect([...label, (await again).ok, forgotten === null || (await forgotten).ok]).toEqual([...label, true, true]);

      const kept = then === 'no relay' ? pinged : paired;
      await waitFor(() => lan.relayOfSaved() === kept?.url, 3_000, `the relay after a ${flow} pairing with ${then}`);
      await settleTurns();
      expect([...label, lan.relayOfSaved(), relayOfEmitted()]).toEqual([...label, kept?.url, kept?.url]);
      expect([...label, await savedOnDisk(lan)]).toEqual([...label, { route: kept, relay: kept?.url, token }]);
    }
  });

  it('saves the relay of the pairing that saves last when two pairings of one host overlap without a ping', async () => {
    const holds = createWriteHolds();
    const lan = await pairOnLan({ writePrivateFile: holds.writePrivateFile });
    await lan.turnOnCloudflare();
    cleanups.push(() => {
      pairs.edit = null;
    });

    const cases = [
      ['code', 'request', 'host'],
      ['request', 'code', 'key'],
      ['code', 'code', 'url'],
    ] as const;
    for (const [index, [older, newer, step]] of cases.entries()) {
      const label = [older, newer, step];
      await dropSavedRelay(lan, label);

      let writes = 0;
      const olderWrite = holds.hold(() => (writes += 1) === OLDER_WRITE[step].at);
      void editNextPairReply((result) => ({ ...result, relay: relayFor(`portato-relay-older-${String(index)}`) }));
      const first = lan.repair(older);
      expect([...label, await olderWrite.reached]).toEqual([...label, OLDER_WRITE[step].file]);

      const paired = relayFor(`portato-relay-newer-${String(index)}`);
      const newerToken = editNextPairReply((result) => ({ ...result, relay: paired }));
      const again = lan.repair(newer);
      const token = await newerToken;
      await settleTurns();
      olderWrite.release();
      expect([...label, (await first).ok, (await again).ok]).toEqual([...label, true, true]);

      expect([...label, lan.relayOfSaved()]).toEqual([...label, paired.url]);
      expect([...label, await savedOnDisk(lan)]).toEqual([...label, { route: paired, relay: paired.url, token }]);
    }
  });

  it("saves no relay from a pairing code when the host's pair reply says it has none", async () => {
    const lan = await pairOnLan({});
    const relayUrl = await lan.turnOnCloudflare();
    const pairingCode = await lan.pairingCode();
    expect(parsePairingCode(pairingCode)?.relay?.url).toBe(relayUrl);
    await lan.turnOffCloudflare();

    expect((await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);
    expect(lan.relayOfSaved()).toBeUndefined();
    expect(await lan.savedRoute()).toBeNull();
  });

  it("drops the relay a request through it paired with when the host's pair reply says it has none", async () => {
    const lan = await pairOnLan({});
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    expect(lan.relayOfSaved()).toBe(relayUrl);
    pairs.edit = (result) => ({ ...result, relay: null });
    cleanups.push(() => {
      pairs.edit = null;
    });

    expect((await lan.repair('relay')).ok).toBe(true);
    expect(lan.relayOfSaved()).toBeUndefined();
    expect(await lan.savedRoute()).toBeNull();
  });

  it("saves the pairing code's relay when the host's pair reply leaves its relay out", async () => {
    let locked = false;
    const keychain = createTestSecretBox();
    const lan = await pairOnLan(
      {},
      {
        ...keychain,
        decrypt: (ciphertext) => {
          if (locked) throw new Error('The keychain is locked.');
          return keychain.decrypt(ciphertext);
        },
      },
    );
    const relayUrl = await lan.turnOnCloudflare();
    const pairingCode = await lan.pairingCode();
    const codeRelay = parsePairingCode(pairingCode)?.relay;
    expect(codeRelay?.url).toBe(relayUrl);
    locked = true;

    expect((await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);
    expect(lan.relayOfSaved()).toBe(relayUrl);
    expect(await lan.savedRoute()).toEqual(codeRelay);
  });

  it("saves the code's or request's relay over the one an earlier ping saved when the pair reply leaves its relay out, and the reply's own relay or none over both", async () => {
    const dead = '192.0.2.1';
    const lan = await pairOnLan({
      connectDirect: (host, port, timeoutMs, signal) =>
        host === dead ? Promise.reject(new Error('No route to host')) : connectDirectTcp(host, port, timeoutMs, signal),
    });
    await lan.turnOnCloudflare();
    const coded = parsePairingCode(await lan.pairingCode())!.relay!;
    const answers: Array<Promise<RemotePingResult>> = [];
    pings.answer = () => answers.shift() ?? Promise.reject(new Error('No answer for this ping.'));
    cleanups.push(() => {
      pings.answer = null;
      pairs.edit = null;
    });
    const relayOfEmitted = (): string | undefined =>
      lan.air.states.at(-1)?.savedHosts.find((saved) => saved.hostId === lan.hostId)?.relay?.url;

    const cases = [
      ['code', 'by ping', 'left out'],
      ['code', 'none', 'left out'],
      ['code through its relay', 'by ping', 'left out'],
      ['request through its relay', 'by ping', 'left out'],
      ['request', 'by ping', 'left out'],
      ['code', 'by ping', 'its own'],
      ['code', 'by ping', 'none'],
      ['request through its relay', 'by ping', 'none'],
    ] as const;
    for (const [index, [flow, saved, reply]] of cases.entries()) {
      const label = [flow, saved, reply];
      await dropSavedRelay(lan, label);
      const pinged = relayFor(`portato-relay-ping-${String(index)}`);
      if (saved === 'by ping') {
        answers.push(Promise.resolve(pingReplyOf(lan, pinged, 'Mac Studio')));
        const sent = pings.calls.length;
        await lan.connect('remote-control');
        await waitFor(() => pings.calls.length === sent + 1, 3_000, 'the ping');
        await waitFor(() => lan.relayOfSaved() === pinged.url, 3_000, 'the relay of the ping');
        expect((await lan.air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
      }

      const paired = relayFor(`portato-relay-paired-${String(index)}`);
      const token = editNextPairReply(({ relay: _left, ...result }) =>
        reply === 'left out' ? result : { ...result, relay: reply === 'its own' ? paired : null },
      );
      const again =
        flow === 'code' || flow === 'code through its relay'
          ? await lan.air.manager.handleAction({
              action: 'pair-host',
              payload: { pairingCode: await codeWith(lan, [flow === 'code' ? '127.0.0.1' : dead], true) },
            })
          : await lan.repair(flow === 'request' ? 'request' : 'relay');
      expect([...label, again.ok]).toEqual([...label, true]);

      const kept = reply === 'its own' ? paired : reply === 'none' ? null : flow === 'request' ? pinged : coded;
      expect([...label, lan.relayOfSaved(), relayOfEmitted()]).toEqual([...label, kept?.url, kept?.url]);
      expect([...label, await savedOnDisk(lan)]).toEqual([
        ...label,
        { route: kept, relay: kept?.url, token: await token },
      ]);
    }
  });

  it("saves the pairing code's relay over the older one an earlier pairing saved when the host's pair reply leaves its relay out", async () => {
    let locked = false;
    let directDown = false;
    const keychain = createTestSecretBox();
    const lan = await pairOnLan(
      {
        connectDirect: (host, port, timeoutMs, signal) =>
          directDown ? Promise.reject(new Error('No route to host')) : connectDirectTcp(host, port, timeoutMs, signal),
      },
      {
        ...keychain,
        decrypt: (ciphertext) => {
          if (locked) throw new Error('The keychain is locked.');
          return keychain.decrypt(ciphertext);
        },
      },
    );
    const relayUrl = await lan.turnOnCloudflare();
    expect((await lan.repair('code')).ok).toBe(true);
    const before = await lan.savedRoute();
    await lan.turnOffCloudflare();
    expect(await lan.turnOnCloudflare()).toBe(relayUrl);
    const pairingCode = await codeWith(lan, ['127.0.0.1'], true);
    const codeRelay = parsePairingCode(pairingCode)!.relay!;
    expect(codeRelay.accessKey).not.toBe(before?.accessKey);
    const replies: Array<[string, boolean]> = [];
    pairs.edit = (result) => {
      replies.push([result.path, 'relay' in result]);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });
    locked = true;

    expect((await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } })).ok).toBe(true);
    expect(replies).toEqual([['direct', false]]);
    expect(lan.relayOfSaved()).toBe(relayUrl);
    expect(await lan.savedRoute()).toEqual(codeRelay);

    directDown = true;
    await lan.connect('remote-control');
    expect(lan.air.manager.getState().savedHosts.find((saved) => saved.hostId === lan.hostId)?.path).toBe('relay');
  });

  /** A pairing code Mac Studio shows now, with these addresses and, when asked, its relay. */
  async function codeWith(lan: LanPair, addresses: string[], withRelay: boolean): Promise<string> {
    const { relay, ...shown } = parsePairingCode(await lan.pairingCode())!;
    expect(relay).toBeDefined();
    return encodePairingCode({ ...shown, addresses, ...(withRelay ? { relay } : {}) });
  }

  it("pairs from a code directly with the first of its addresses that answers, and through the code's relay only when none does", async () => {
    const dead = ['192.0.2.1', '192.0.2.2'];
    const live = '127.0.0.1';
    const directTries: string[] = [];
    const lan = await pairOnLan({
      connectDirect: (host, port, timeoutMs, signal) => {
        directTries.push(host);
        return dead.includes(host)
          ? Promise.reject(new Error('No route to host'))
          : connectDirectTcp(host, port, timeoutMs, signal);
      },
    });
    const relayUrl = await lan.turnOnCloudflare();
    const paths: string[] = [];
    pairs.edit = (result) => {
      paths.push(result.path);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });
    const savedOf = (res: ApiResponse): SavedRemoteHost => (res as { ok: true; body: SavedRemoteHost }).body;
    const take = <T>(list: T[]): T[] => list.splice(0, list.length);
    take(directTries);

    const direct = await lan.air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: await codeWith(lan, [dead[0]!, live], true) },
    });
    expect(direct.ok).toBe(true);
    expect(savedOf(direct)).toMatchObject({ host: live, addresses: [live, dead[0]], relay: { url: relayUrl } });
    expect(take(paths)).toEqual(['direct']);
    expect(take(directTries)).toEqual([dead[0], live, live]);

    const relayed = await lan.air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: await codeWith(lan, dead, true) },
    });
    expect(relayed.ok).toBe(true);
    expect(savedOf(relayed)).toMatchObject({ host: dead[0], addresses: dead, relay: { url: relayUrl } });
    expect(savedOf(relayed).port).toBeGreaterThan(0);
    expect(take(paths)).toEqual(['relay']);
    expect(take(directTries)).toEqual(dead);

    const none = await lan.air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: await codeWith(lan, dead, false) },
    });
    expect(none).toEqual({ ok: false, code: 'E_UNAVAILABLE', status: 503, message: 'No route to host' });
    expect(take(paths)).toEqual([]);
    expect(take(directTries)).toEqual(dead);
  });

  it("leaves the code's relay its time after addresses that never answer", async () => {
    const silent = Array.from({ length: 8 }, (_, i) => `192.0.2.${String(i + 1)}`);
    const directWaits: number[] = [];
    const lan = await pairOnLan({
      connectDirect: (host, port, timeoutMs, signal) => {
        if (!silent.includes(host)) return connectDirectTcp(host, port, timeoutMs, signal);
        directWaits.push(timeoutMs);
        vi.setSystemTime(Date.now() + timeoutMs);
        return Promise.reject(new Error(`Direct connection timed out after ${String(timeoutMs)} ms`));
      },
    });
    await lan.turnOnCloudflare();
    const pairingCode = await codeWith(lan, silent, true);

    vi.useFakeTimers({ toFake: ['Date'] });
    const startedAt = Date.now();
    const res = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    const directMs = Date.now() - startedAt;
    vi.useRealTimers();

    expect(res.ok).toBe(true);
    expect((res as { ok: true; body: SavedRemoteHost }).body.host).toBe(silent[0]);
    expect(directWaits).toHaveLength(silent.length);
    expect(directMs).toBeLessThanOrEqual(silent.length * 1_500);
  });

  it("goes on to the code's next address, then its relay, past an address where another TLS server answers", async () => {
    const other = https.createServer(
      createPqTlsServerOptions(await loadOrCreateHostIdentity(await makeTempDir('portato-other-server-'), 'Other Mac')),
    );
    const otherPort = await new Promise<number>((resolve, reject) => {
      other.once('error', reject);
      other.listen(0, '127.0.0.1', () => resolve((other.address() as AddressInfo).port));
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          other.closeAllConnections();
          other.close(() => resolve());
        }),
    );
    const notHost = '192.0.2.50';
    const live = '127.0.0.1';
    const lan = await pairOnLan({
      connectDirect: (host, port, timeoutMs, signal) =>
        host === notHost
          ? connectDirectTcp(live, otherPort, timeoutMs, signal)
          : connectDirectTcp(host, port, timeoutMs, signal),
    });
    await lan.turnOnCloudflare();
    const paths: string[] = [];
    pairs.edit = (result) => {
      paths.push(result.path);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });

    const next = await lan.air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: await codeWith(lan, [notHost, live], true) },
    });
    expect(next).toMatchObject({ ok: true });
    expect((next as { ok: true; body: SavedRemoteHost }).body.host).toBe(live);
    expect(paths.splice(0, paths.length)).toEqual(['direct']);

    const relayed = await lan.air.manager.handleAction({
      action: 'pair-host',
      payload: { pairingCode: await codeWith(lan, [notHost], true) },
    });
    expect(relayed).toMatchObject({ ok: true });
    expect(paths.splice(0, paths.length)).toEqual(['relay']);
  });

  it("gives the code's addresses a direct try with the time left when its relay cannot be reached", async () => {
    const live = '127.0.0.1';
    const dead = '192.0.2.1';
    const tries: Array<[string, number]> = [];
    let slowOnce = false;
    const lan = await pairOnLan({
      relayConnectSocket: () => Promise.reject(new Error('getaddrinfo ENOTFOUND relay')),
      connectDirect: (host, port, timeoutMs, signal) => {
        if (!slowOnce) return connectDirectTcp(host, port, timeoutMs, signal);
        tries.push([host, timeoutMs]);
        if (host === dead) return Promise.reject(new Error('No route to host'));
        if (tries.length === 1) {
          return Promise.reject(new Error(`Direct connection timed out after ${String(timeoutMs)} ms`));
        }
        return connectDirectTcp(host, port, timeoutMs, signal);
      },
    });
    await lan.turnOnCloudflare();
    const slowCode = await codeWith(lan, [live], true);
    const paths: string[] = [];
    pairs.edit = (result) => {
      paths.push(result.path);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });

    slowOnce = true;
    const slow = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode: slowCode } });
    expect(slow).toMatchObject({ ok: true });
    expect((slow as { ok: true; body: SavedRemoteHost }).body.host).toBe(live);
    expect(paths).toEqual(['direct']);
    const [probe, again] = tries.splice(0, tries.length);
    expect(probe![1]).toBeLessThanOrEqual(1_500);
    expect(again![1]).toBeGreaterThan(1_500);

    const deadCode = await codeWith(lan, [dead], true);
    const none = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode: deadCode } });
    expect(none).toEqual({ ok: false, code: 'E_UNAVAILABLE', status: 503, message: 'getaddrinfo ENOTFOUND relay' });
    expect(tries.map(([host]) => host)).toEqual([dead, dead]);
  });

  it("gives each address an equal share of the time its relay left, and shows the relay's error once that time is gone", async () => {
    const silent = ['192.0.2.1', '192.0.2.2', '192.0.2.3', '192.0.2.4'];
    const live = '127.0.0.1';
    const liveConnectMs = 2_000;
    const relayError = 'Relay connection timed out after 5000 ms';
    let timed = false;
    let answered = false;
    const tries: Array<[string, number]> = [];
    const lan = await pairOnLan({
      pairTimeoutMs: 5_000,
      maxPairBudgetMs: 25_000,
      relayConnectSocket: () => {
        if (timed) vi.setSystemTime(Date.now() + 5_000);
        return Promise.reject(new RelayConnectError('network', relayError));
      },
      connectDirect: (host, port, timeoutMs, signal) => {
        if (!timed) return connectDirectTcp(host, port, timeoutMs, signal);
        tries.push([host, timeoutMs]);
        if (host === live && (answered || timeoutMs > liveConnectMs)) {
          if (!answered) vi.setSystemTime(Date.now() + liveConnectMs);
          answered = true;
          return connectDirectTcp(host, port, timeoutMs, signal);
        }
        vi.setSystemTime(Date.now() + timeoutMs);
        return Promise.reject(new Error(`Direct connection timed out after ${String(timeoutMs)} ms`));
      },
    });
    await lan.turnOnCloudflare();
    const allSilentCode = await codeWith(lan, silent, true);
    const lastLiveCode = await codeWith(lan, [...silent.slice(0, 3), live], true);
    const paths: string[] = [];
    pairs.edit = (result) => {
      paths.push(result.path);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });

    vi.useFakeTimers({ toFake: ['Date'] });
    timed = true;
    const paired = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode: lastLiveCode } });
    const pairedTries = tries.splice(0, tries.length);
    const none = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode: allSilentCode } });
    timed = false;
    vi.useRealTimers();

    expect(paired).toMatchObject({ ok: true });
    expect((paired as { ok: true; body: SavedRemoteHost }).body.host).toBe(live);
    expect(paths).toEqual(['direct']);
    const [s1, s2, s3, s4] = silent as [string, string, string, string];
    // 25 s - 4 probes of 1.5 s - 5 s of relay = 14 s, a quarter each; the pair request takes what the connect left.
    expect(pairedTries).toEqual([
      [s1, 1_500],
      [s2, 1_500],
      [s3, 1_500],
      [live, 1_500],
      [s1, 3_500],
      [s2, 3_500],
      [s3, 3_500],
      [live, 3_500],
      [live, 1_500],
    ]);
    expect(none).toEqual({ ok: false, code: 'E_TIMEOUT', status: 504, message: relayError });
    expect(tries).toEqual([
      [s1, 1_500],
      [s2, 1_500],
      [s3, 1_500],
      [s4, 1_500],
      [s1, 3_500],
      [s2, 3_500],
      [s3, 3_500],
      [s4, 3_500],
    ]);
  });

  it('gives the time addresses that fail at once leave to a slow address when its relay cannot be reached', async () => {
    const live = '127.0.0.1';
    const unreachable = Array.from({ length: 7 }, (_, i) => `192.0.2.${String(i + 1)}`);
    const liveConnectMs = 3_500;
    let timed = false;
    let answered = false;
    const tries: Array<[string, number]> = [];
    const lan = await pairOnLan({
      pairTimeoutMs: 5_000,
      maxPairBudgetMs: 25_000,
      relayConnectSocket: () => Promise.reject(new Error('getaddrinfo ENOTFOUND relay')),
      connectDirect: (host, port, timeoutMs, signal) => {
        if (!timed) return connectDirectTcp(host, port, timeoutMs, signal);
        tries.push([host, timeoutMs]);
        if (host !== live) return Promise.reject(new Error('No route to host'));
        if (answered || timeoutMs >= liveConnectMs) {
          if (!answered) vi.setSystemTime(Date.now() + liveConnectMs);
          answered = true;
          return connectDirectTcp(host, port, timeoutMs, signal);
        }
        vi.setSystemTime(Date.now() + timeoutMs);
        return Promise.reject(new Error(`Direct connection timed out after ${String(timeoutMs)} ms`));
      },
    });
    await lan.turnOnCloudflare();
    const pairingCode = await codeWith(lan, [live, ...unreachable], true);
    const paths: string[] = [];
    pairs.edit = (result) => {
      paths.push(result.path);
      return result;
    };
    cleanups.push(() => {
      pairs.edit = null;
    });

    vi.useFakeTimers({ toFake: ['Date'] });
    timed = true;
    const res = await lan.air.manager.handleAction({ action: 'pair-host', payload: { pairingCode } });
    timed = false;
    vi.useRealTimers();

    expect(res).toMatchObject({ ok: true });
    expect((res as { ok: true; body: SavedRemoteHost }).body.host).toBe(live);
    expect(paths).toEqual(['direct']);
    // 25 s - the 1.5 s probe of the slow address = 23.5 s, split over the addresses still to try, quickest first.
    expect(tries).toEqual([
      [live, 1_500],
      ...unreachable.map((addr): [string, number] => [addr, 1_500]),
      ...unreachable.map((addr, i): [string, number] => [addr, Math.min(5_000, Math.ceil(23_500 / (8 - i)))]),
      [live, 5_000],
      [live, 1_500],
    ]);
  });

  it('sets up the relay, pairs with a Cloudflare address, and runs both modes through it', async () => {
    const api = createFakeCloudflare();
    const relay = await startFakeRelay({ hostKey: newRelayKey(), accessKey: newRelayKey() });
    cleanups.push(() => relay.close());
    api.onUpload = (upload) => relay.setKeyHashes(upload);
    const viaRelay: RelaySocketConnector = (o) =>
      connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE });
    const sidecar = await createMockSidecar({ authToken: 'studio-secret-xyz' });
    const incoming: IncomingPairRequest[] = [];
    // Two networks: the Air never sees the Studio over Bonjour.
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      getInferenceTarget: () => ({ url: sidecar.url, authToken: sidecar.authToken }),
      onPairRequest: (request) => incoming.push(request),
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {} },
      relayConnectSocket: viaRelay,
    });
    const air = await createPeerHarness('MacBook Air', createMockMdnsBus(), {
      cloudflare: { env: {} },
      relayConnectSocket: viaRelay,
    });
    expect(studio.manager.getState().cloudflare.status).toBe('sharing-off');
    const host = await startHostSharing(studio, 'control', false);
    expect(studio.manager.getState().cloudflare.status).toBe('not-set-up');

    expect((await studio.manager.handleAction({ action: 'cloudflare-address' })).ok).toBe(false);
    const setUp = await studio.manager.handleAction({ action: 'cloudflare-set-up-token', token: 'cf-api-token' });
    expect(setUp.ok).toBe(true);
    await waitFor(() => studio.manager.getState().cloudflare.status === 'ready', 5_000, 'the relay to connect');
    const addressRes = await studio.manager.handleAction({ action: 'cloudflare-address' });
    const { address } = (addressRes as { ok: true; body: CloudflareAddressResponse }).body;
    const relayUrl = address.slice(0, address.indexOf('/#'));
    const relayHost = relayUrl.slice('https://'.length);
    expect(studio.manager.getState().cloudflare.hostName).toBe(relayHost);

    const requested = await air.manager.handleAction({
      action: 'request-pair',
      payload: { id: 'out-1', host: address },
    });
    expect(requested.ok).toBe(true);
    expect(air.manager.getState().outgoingPair).toMatchObject({
      hostId: host.hostId,
      hostName: 'Mac Studio',
      address: relayHost,
      status: 'waiting',
    });
    expect(incoming[0]?.address).toBe('203.0.113.7 through Cloudflare');

    const approved = await studio.manager.handleAction({
      action: 'approve-pair-request',
      id: incoming[0]!.id,
      scope: 'control',
    });
    const session = (approved as { ok: true; body: PairingSessionInfo }).body;
    await waitFor(() => air.manager.getState().outgoingPair?.status === 'approved', 5_000, 'the approval');
    const paired = await air.manager.handleAction({
      action: 'pair-host',
      payload: { pin: session.pin, expectedShortCode: host.shortCode },
    });
    expect(paired.ok).toBe(true);
    expect((paired as { ok: true; body: SavedRemoteHost }).body).toMatchObject({
      hostId: host.hostId,
      host: '',
      port: 0,
      relay: { url: relayUrl },
    });

    const control = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-control', hostId: host.hostId },
    });
    expect(control.ok).toBe(true);
    expect(air.manager.getState().active).toMatchObject({ status: 'connected', hostAddress: relayHost });
    expect(air.manager.getState().savedHosts[0]!.path).toBe('relay');
    const rpc = createRpcClient(air.attachedRendererPorts.at(-1)!, { timeoutMs: 5_000 });
    cleanups.push(() => rpc.close());
    const hostRes = await rpc.call({ method: 'GET', path: '/api/host' });
    expect(hostRes).toMatchObject({ ok: true, body: { host: 'Mac Studio', path: '/api/host' } });
    await waitFor(() => studio.manager.getState().host.activeConnections === 1, 3_000, 'the control connection');

    const engine = await air.manager.handleAction({
      action: 'connect',
      payload: { mode: 'remote-engine', hostId: host.hostId },
    });
    expect(engine.ok).toBe(true);
    const snap = air.manager.getRemoteEngineSnapshot()!;
    const models = await httpRequest(`${snap.localUrl!}/v1/models`, {
      headers: { Authorization: `Bearer ${snap.localToken!}` },
    });
    expect(models.status).toBe(200);
    expect((JSON.parse(models.body) as { data: unknown[] }).data).toHaveLength(2);

    await air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } });
    const off = await studio.manager.handleAction({ action: 'cloudflare-turn-off' });
    expect(off.ok).toBe(true);
    expect(api.scripts.size).toBe(0);
    expect(studio.manager.getState().cloudflare).toMatchObject({ status: 'not-set-up', setUp: false });
  });
});

describe('RemoteManager: quit start', () => {
  it('sends no Cloudflare delete once quit has begun, before dispose, and keeps the relay', async () => {
    const api = createFakeCloudflare();
    const relay = await startFakeRelay({ hostKey: newRelayKey(), accessKey: newRelayKey() });
    cleanups.push(() => relay.close());
    api.onUpload = (upload) => relay.setKeyHashes(upload);
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      cloudflare: { fetch: api.fetch, apiBaseUrl: FAKE_API_BASE, env: {} },
      relayConnectSocket: (o) =>
        connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE }),
    });
    await startHostSharing(studio, 'control', false);
    expect((await studio.manager.handleAction({ action: 'cloudflare-set-up-token', token: 'cf-api-token' })).ok).toBe(
      true,
    );

    studio.manager.beginQuit();
    expect(await studio.manager.handleAction({ action: 'cloudflare-turn-off' })).toMatchObject({ ok: false });
    expect(api.calls.filter((call) => call.method === 'DELETE')).toEqual([]);
    expect(api.scripts.size).toBe(1);
    expect(studio.manager.getState().cloudflare).toMatchObject({ setUp: true });
  });
});

describe('RemoteManager: a paired device manages the engine and models of its host', () => {
  type Supervisor = 'stopped' | 'starting' | 'failed' | 'running';

  interface EngineHost {
    studio: TestPeerHarness;
    air: TestPeerHarness;
    hostId: string;
    sidecar: MockSidecar;
    /** What the host's supervisor is in. */
    set: (state: Supervisor) => void;
    /** Engine calls the host's runtime took. */
    engineCalls: () => string[];
  }

  const JOB_ID = '3f1f4c1e-8a0e-4a52-9b57-0d4f3c0f7a11';

  function studioRuntime(call: ApiCall): ApiResponse {
    switch (`${call.method} ${call.path}`) {
      case 'GET /api/host':
        return {
          ok: true,
          status: 200,
          body: { totalMemBytes: 9, diskFreeBytes: 5, platform: 'darwin', engineControl: true },
        };
      case 'GET /api/models':
        return {
          ok: true,
          status: 200,
          body: { dir: '/Users/studio/models', models: [], companions: [], warnings: [] },
        };
      case 'GET /api/downloads':
        return {
          ok: true,
          status: 200,
          body: {
            jobs: [
              {
                id: JOB_ID,
                slug: 'qwen',
                repo: 'org/qwen',
                kind: 'install',
                state: 'done',
                receivedBytes: 3,
                totalBytes: 3,
                keptDir: '/Users/studio/models/.staging/qwen',
              },
            ],
          },
        };
      case 'POST /api/downloads':
        return { ok: true, status: 202, body: { id: JOB_ID, slug: 'qwen', repo: 'org/qwen', kind: 'install' } };
      case 'POST /api/engine/start':
        return { ok: true, status: 200, body: { requested: 'start' } };
      case 'POST /api/engine/stop':
        return { ok: true, status: 200, body: { requested: 'stop' } };
      default:
        return { ok: false, status: 404, code: 'E_NOT_FOUND', message: `No cancellable download "${call.path}"` };
    }
  }

  async function engineHost(
    over: {
      state?: Supervisor;
      /** A host that does not say why its engine is off, as Portato 0.0.32. */
      silent?: boolean;
      onCall?: (call: ApiCall) => ApiResponse | null;
      air?: Partial<RemoteManagerOptions>;
      studio?: Partial<RemoteManagerOptions>;
    } = {},
  ): Promise<EngineHost> {
    const bus = createMockMdnsBus();
    const sidecar = await createMockSidecar({ label: 'studio' });
    let state = over.state ?? 'stopped';
    const studio = await createPeerHarness('Mac Studio', bus, {
      getInferenceTarget: () => (state === 'running' ? { url: sidecar.url, authToken: sidecar.authToken } : null),
      ...(over.silent === true ? {} : { getEngineState: () => (state === 'running' ? 'starting' : state) }),
      studioCallHandler: async (call) => over.onCall?.(call) ?? studioRuntime(call),
      ...over.studio,
    });
    const air = await createPeerHarness('MacBook Air', bus, over.air);
    const host = await startHostSharing(studio, 'inference', false);
    await pairWithCode(studio, air, 'inference');
    return {
      studio,
      air,
      hostId: host.hostId,
      sidecar,
      set: (next) => {
        state = next;
      },
      engineCalls: () =>
        studio.studioCalls.filter((call) => call.path.startsWith('/api/engine/')).map((call) => call.path),
    };
  }

  const connectTo = (hostId: string, startEngine?: true) => ({
    action: 'connect' as const,
    payload: { mode: 'remote-engine' as const, hostId, ...(startEngine !== undefined ? { startEngine } : {}) },
  });

  /** A server with the host's own identity on its port, in place of it. */
  async function standIn(host: EngineHost, handler: http.RequestListener): Promise<void> {
    const port = host.studio.manager.getState().host.boundPort!;
    const identity = await loadOrCreateHostIdentity(host.studio.remoteDir, 'Mac Studio');
    await host.studio.manager.dispose();
    const server = https.createServer(createPqTlsServerOptions(identity), handler);
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen(port, '127.0.0.1', () => resolve());
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          server.closeAllConnections();
          server.close(() => resolve());
        }),
    );
  }

  /** The answers of a Portato 0.0.32 host whose engine is off. */
  function olderHost(hostId: string): http.RequestListener {
    return (req, res) => {
      const send = (status: number, body: unknown): void => {
        res.writeHead(status, { 'content-type': 'application/json' });
        res.end(JSON.stringify(body));
      };
      if (req.url === '/remote/ping') {
        send(200, {
          ok: true,
          hostId,
          name: 'Mac Studio',
          scope: 'inference',
          pqGroup: PQ_TLS_GROUP,
          engineRunning: false,
          relay: null,
          deviceKind: 'mac',
        });
      } else if (req.url === '/health' || req.url?.startsWith('/v1/') === true) {
        send(503, {
          error: { type: 'engine_unavailable', message: 'Inference engine is not running on this host.' },
        });
      } else {
        send(404, { error: { type: 'not_found', message: 'Not found.' } });
      }
    };
  }

  it('says why the engine of a host is off, and connects once it runs', async () => {
    const host = await engineHost();
    const { air, hostId } = host;
    for (const [state, reason, message] of [
      ['stopped', 'engine-stopped', 'The engine on Mac Studio is not running.'],
      ['starting', 'engine-starting', 'The engine on Mac Studio is starting. Try again in a moment.'],
      ['failed', 'engine-failed', 'The engine on Mac Studio could not start. Its Engine page shows the reason.'],
    ] as const) {
      host.set(state);
      expect(await air.manager.handleAction(connectTo(hostId))).toEqual({
        ok: false,
        code: 'E_UNAVAILABLE',
        status: 503,
        message,
        reason,
      });
      expect(air.manager.getState().active.mode).toBe('local');
    }
    expect(host.engineCalls()).toEqual([]);

    host.set('running');
    expect(await air.manager.handleAction(connectTo(hostId))).toMatchObject({ ok: true });
    expect('engineOff' in air.manager.getState().active).toBe(false);
  });

  it('says when the host itself uses the engine of another device, and does not start one there', async () => {
    const host = await engineHost({
      onCall: (call) =>
        call.path === '/api/engine/start'
          ? {
              ok: false,
              status: 409,
              code: 'E_CONFLICT',
              message: 'Local engine cannot be started while using a remote engine. Switch to This Mac first.',
              reason: 'remote-engine-active',
            }
          : null,
    });
    const other = await createMockSidecar({ label: 'other', authHeader: 'authorization' });
    const added = await host.studio.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Lab', url: other.url, token: other.authToken },
    });
    const lab = (added as { ok: true; body: SavedRemoteHost }).body;
    expect(await host.studio.manager.handleAction(connectTo(lab.hostId))).toMatchObject({ ok: true });

    const refusal = {
      ok: false,
      code: 'E_UNAVAILABLE',
      reason: 'host-uses-remote-engine',
      message: 'Mac Studio is using the engine of another device. Switch it back to its own engine first.',
    };
    expect(await host.air.manager.handleAction(connectTo(host.hostId))).toMatchObject(refusal);
    expect(await host.air.manager.handleAction(connectTo(host.hostId, true))).toMatchObject(refusal);
    expect(
      await host.air.manager.handleAction({
        action: 'host-api',
        hostId: host.hostId,
        method: 'POST',
        path: 'engine/start',
      }),
    ).toMatchObject({ ...refusal, code: 'E_CONFLICT', status: 409 });
    expect(
      await host.air.manager.handleAction({ action: 'host-api', hostId: host.hostId, method: 'GET', path: 'host' }),
    ).toMatchObject({ ok: true, body: { engine: 'remote-engine' } });
  });

  it('reaches the runtime of a saved host with no connection, and brings no path back', async () => {
    const host = await engineHost();
    const call = (path: string, method = 'GET', body?: unknown) =>
      host.air.manager.handleLocalRemoteApiCall({
        method,
        path: `/api/remote/hosts/${host.hostId}/${path}`,
        ...(body !== undefined ? { body } : {}),
      });

    expect(host.air.manager.getState().active.mode).toBe('local');
    expect(await call('host')).toEqual({
      ok: true,
      status: 200,
      body: { totalMemBytes: 9, diskFreeBytes: 5, platform: 'darwin', engineControl: true, engine: 'stopped' },
    });
    expect(await call('models')).toEqual({ ok: true, status: 200, body: { models: [], companions: [], warnings: [] } });
    const downloads = await call('downloads');
    expect(downloads).toMatchObject({ ok: true, body: { jobs: [{ id: JOB_ID, state: 'done' }] } });
    expect(JSON.stringify(downloads)).not.toContain('/Users');
    expect(await call('downloads', 'POST', { slug: 'qwen' })).toEqual({
      ok: true,
      status: 202,
      body: { id: JOB_ID, slug: 'qwen', repo: 'org/qwen', kind: 'install' },
    });
    expect(await call('engine/stop', 'POST')).toEqual({ ok: true, status: 200, body: { requested: 'stop' } });
    // The runtime's own 404 is not an older host.
    expect(await call(`downloads/${JOB_ID}`, 'DELETE')).toMatchObject({ ok: false, code: 'E_NOT_FOUND', status: 404 });

    expect(host.studio.studioCalls).toEqual([
      { method: 'GET', path: '/api/host' },
      { method: 'GET', path: '/api/models' },
      { method: 'GET', path: '/api/downloads' },
      { method: 'POST', path: '/api/downloads', body: { slug: 'qwen' } },
      { method: 'POST', path: '/api/engine/stop' },
      { method: 'DELETE', path: `/api/downloads/${JOB_ID}` },
    ]);
  });

  it('keeps each refusal of the host apart', async () => {
    const host = await engineHost({
      onCall: (call) =>
        call.path === '/api/models'
          ? {
              ok: false,
              status: 503,
              code: 'E_UNAVAILABLE',
              message: 'The models folder /Volumes/T9/models is not connected.',
              reason: 'models-dir-unavailable',
            }
          : null,
      air: { pairTimeoutMs: 1_000 },
    });
    const { air, studio, hostId } = host;
    const read = { action: 'host-api', hostId, method: 'GET', path: 'models' } as const;
    expect(await air.manager.handleAction(read)).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      reason: 'models-dir-unavailable',
      message: 'The models folder on Mac Studio is not available. Connect its disk, then try again.',
    });

    expect(await air.manager.handleAction({ ...read, hostId: 'nobody' })).toMatchObject({ code: 'E_NOT_FOUND' });
    const added = await air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Lab', url: host.sidecar.url },
    });
    const lab = (added as { ok: true; body: SavedRemoteHost }).body;
    expect(await air.manager.handleAction({ ...read, hostId: lab.hostId })).toMatchObject({ code: 'E_BAD_REQUEST' });

    const before = studio.studioCalls.length;
    for (const bad of [
      { method: 'GET', path: 'sessions' },
      { method: 'DELETE', path: 'models/qwen' },
      { method: 'DELETE', path: 'downloads/../models' },
      { method: 'get', path: 'models' },
      { method: 'POST', path: 'downloads', body: { slug: 'qwen', adopt: 'x' } },
      { method: 'POST', path: 'engine/start', body: {} },
    ]) {
      expect(
        await air.manager.handleAction({ action: 'host-api', hostId, ...bad } as unknown as typeof read),
        `${bad.method} ${bad.path}`,
      ).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
    }
    expect(studio.studioCalls).toHaveLength(before);

    const device = studio.manager.getState().host.devices[0]!;
    await studio.manager.handleAction({ action: 'revoke-device', deviceId: device.id });
    expect(await air.manager.handleAction(read)).toMatchObject({
      code: 'E_FORBIDDEN',
      reason: 'not-paired',
      message: 'Mac Studio no longer accepts this Mac. Pair them again.',
    });

    await studio.manager.dispose();
    expect(
      await air.manager.handleAction({ action: 'host-api', hostId, method: 'POST', path: 'engine/start' }),
    ).toMatchObject({ code: 'E_UNAVAILABLE', reason: 'host-unreachable' });
  });

  it("says an answer that never came may have changed the host, and says the host's Portato is not ready when nothing was sent", async () => {
    const host = await engineHost({ onCall: () => null });
    const start = { action: 'host-api', hostId: host.hostId, method: 'POST', path: 'engine/start' } as const;
    await standIn(host, (req, res) => {
      if (req.method === 'GET') {
        res.writeHead(503, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({ error: { type: 'panel_unavailable', message: 'Portato on this host is not ready.' } }),
        );
        return;
      }
      res.destroy();
    });
    expect(await host.air.manager.handleAction(start)).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      reason: 'outcome-unknown',
      message: 'Mac Studio did not answer in time. The change may have been made.',
    });
    expect(
      await host.air.manager.handleAction({ action: 'host-api', hostId: host.hostId, method: 'GET', path: 'models' }),
    ).toMatchObject({ code: 'E_UNAVAILABLE', reason: 'host-not-ready' });
  });

  it('asks the runtime once and calls a change it did not answer unknown', async () => {
    const host = await engineHost({
      studio: {
        openHostControlPort: async () => {
          const [gatewayEnd, runtimeEnd] = createPairedRpcPorts();
          runtimeEnd.listen({ onMessage: () => runtimeEnd.close(), onClose: () => {} });
          return gatewayEnd;
        },
      },
    });
    expect(
      await host.air.manager.handleAction({
        action: 'host-api',
        hostId: host.hostId,
        method: 'POST',
        path: 'engine/stop',
      }),
    ).toMatchObject({ code: 'E_TIMEOUT', reason: 'outcome-unknown' });

    const noPanel = await engineHost({ studio: { openHostControlPort: async () => null } });
    expect(
      await noPanel.air.manager.handleAction({
        action: 'host-api',
        hostId: noPanel.hostId,
        method: 'POST',
        path: 'engine/stop',
      }),
    ).toMatchObject({ code: 'E_UNAVAILABLE', reason: 'host-not-ready' });
  });

  it('asks for an update of an older host that has no management, and still says its engine is stopped', async () => {
    const host = await engineHost();
    await standIn(host, olderHost(host.hostId));
    const tooOld = {
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      reason: 'host-too-old',
      message: 'Update Portato on Mac Studio to manage its engine from here.',
    };
    for (const request of [
      { method: 'GET', path: 'models' },
      { method: 'POST', path: 'engine/start' },
      { method: 'POST', path: 'downloads', body: { slug: 'qwen' } },
      { method: 'DELETE', path: `downloads/${JOB_ID}` },
    ] as const) {
      expect(await host.air.manager.handleAction({ action: 'host-api', hostId: host.hostId, ...request })).toEqual(
        tooOld,
      );
    }
    expect(await host.air.manager.handleAction(connectTo(host.hostId, true))).toEqual(tooOld);
    expect(await host.air.manager.handleAction(connectTo(host.hostId))).toMatchObject({
      code: 'E_UNAVAILABLE',
      reason: 'engine-stopped',
      message: 'The engine on Mac Studio is not running.',
    });
  });

  /** Moves the faked clock until one more ping goes out, in small steps, as calls may be on the wire. */
  async function nextPing(): Promise<void> {
    const sent = pings.calls.length;
    await waitFor(
      () => {
        if (pings.calls.length === sent) vi.advanceTimersByTime(10);
        return pings.calls.length > sent;
      },
      5_000,
      'the next ping',
    );
  }

  it('starts the engine of the host on request, waits until it serves, then connects', async () => {
    const host = await engineHost({ state: 'failed' });
    const { air, hostId } = host;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    const sentBefore = pings.calls.length;
    const asked = air.manager.handleAction(connectTo(hostId, true));
    let settled = false;
    void asked.then(() => {
      settled = true;
    });
    const turn = async (): Promise<void> => {
      await nextPing();
      await settlePings();
    };
    await waitFor(() => host.engineCalls().length === 1, 5_000, 'the start');

    // The state from before the start does not end the wait.
    await turn();
    expect(settled).toBe(false);
    host.set('starting');
    await turn();
    await turn();
    expect(settled).toBe(false);
    expect(air.manager.getState().active.mode).toBe('local');
    host.set('running');
    await turn();
    vi.useRealTimers();

    expect(await asked).toMatchObject({ ok: true });
    expect(air.manager.getState().active).toMatchObject({ mode: 'remote-engine', status: 'connected', hostId });
    expect(host.engineCalls()).toEqual(['/api/engine/start']);
    expect(pings.calls.length - sentBefore).toBeGreaterThanOrEqual(5);
  });

  it('connects at once, with no start, to a host whose engine runs', async () => {
    const host = await engineHost({ state: 'running' });
    expect(await host.air.manager.handleAction(connectTo(host.hostId, true))).toMatchObject({ ok: true });
    expect(host.engineCalls()).toEqual([]);
  });

  type EngineAt = (poll: number) => RemotePingResult['engine'];

  /** Answers the polls of a wait for an engine, a second apart, with `engine` until `asked` settles; counts them. */
  async function settleWhile(
    asked: Promise<ApiResponse>,
    hostId: string,
    engine: EngineAt,
  ): Promise<{ answer: ApiResponse; polls: number }> {
    let polls = 0;
    pings.answer = async () => {
      polls += 1;
      return {
        ok: true,
        hostId,
        name: 'Mac Studio',
        scope: 'inference',
        pqGroup: PQ_TLS_GROUP,
        engineRunning: false,
        engine: engine(polls),
        path: 'direct',
      };
    };
    const box: { answer: ApiResponse | null } = { answer: null };
    void asked.then((answer) => {
      box.answer = answer;
    });
    await waitFor(
      () => {
        // Small steps while the start itself is still on the wire.
        if (box.answer === null) vi.advanceTimersByTime(polls === 0 ? 10 : 1_000);
        return box.answer !== null;
      },
      10_000,
      'the end of the wait',
    );
    pings.answer = null;
    return { answer: box.answer!, polls };
  }

  it('gives up on an engine that fails, that stops again, or that does not serve in 90 seconds', async () => {
    const host = await engineHost();
    const { air, hostId } = host;
    cleanups.push(() => {
      pings.answer = null;
    });
    const run = async (engine: EngineAt) => {
      pings.answer = async () => {
        throw new Error('no route yet');
      };
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
      const started = host.engineCalls().length;
      const asked = air.manager.handleAction(connectTo(hostId, true));
      await waitFor(() => host.engineCalls().length > started, 5_000, 'the start');
      const out = await settleWhile(asked, hostId, engine);
      vi.useRealTimers();
      return out;
    };

    const failed = await run((poll) => (poll < 3 ? 'starting' : 'failed'));
    expect(failed.answer).toMatchObject({ code: 'E_UNAVAILABLE', reason: 'engine-failed' });
    expect(failed.polls).toBe(3);

    const stopped = await run((poll) => (poll < 3 ? 'starting' : 'stopped'));
    expect(stopped.answer).toMatchObject({ code: 'E_UNAVAILABLE', reason: 'engine-stopped' });

    // Never seen starting: a `failed` counts once the start had time to be taken.
    const stillFailed = await run(() => 'failed');
    expect(stillFailed.answer).toMatchObject({ reason: 'engine-failed' });
    expect(stillFailed.polls).toBe(3);

    const slow = await run(() => 'starting');
    expect(slow.answer).toMatchObject({
      code: 'E_UNAVAILABLE',
      reason: 'engine-starting',
      message: 'The engine on Mac Studio is starting. Try again in a moment.',
    });
    expect(slow.polls).toBe(90);
    expect(air.manager.getState().active.mode).toBe('local');
  });

  it('ends the wait for a newer connect, a forgotten host and a quit', async () => {
    const host = await engineHost({ state: 'starting' });
    const { air, hostId } = host;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    /** In a list, so awaiting this does not await the connect itself. */
    const ask = async (): Promise<[Promise<ApiResponse>]> => {
      const started = host.engineCalls().length;
      const asked = air.manager.handleAction(connectTo(hostId, true));
      await waitFor(() => host.engineCalls().length > started, 5_000, 'the start');
      // A ping after the start means its answer came and the wait began.
      await nextPing();
      await settlePings();
      return [asked];
    };
    const superseded = { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };

    const [first] = await ask();
    expect((await air.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    expect(await first).toMatchObject(superseded);

    const [second] = await ask();
    await air.manager.handleAction({ action: 'forget-host', hostId });
    expect(await second).toMatchObject(superseded);

    await pairWithCode(host.studio, air, 'inference');
    const [third] = await ask();
    const quit = air.manager.dispose();
    expect(await third).toMatchObject(superseded);
    await quit;
  });

  it('sends no change for a device that was removed while the host waited for its own runtime', async () => {
    let open: (port: RpcPort | null) => void = () => {};
    let asked = 0;
    const host = await engineHost({
      state: 'running',
      studio: {
        openHostControlPort: () => {
          asked += 1;
          return new Promise((resolve) => {
            open = resolve;
          });
        },
      },
    });
    const { air, studio, hostId } = host;
    const stop = air.manager.handleAction({ action: 'host-api', hostId, method: 'POST', path: 'engine/stop' });
    await waitFor(() => asked === 1, 5_000, 'the port is asked for');
    const device = studio.manager.getState().host.devices[0]!;
    expect((await studio.manager.handleAction({ action: 'revoke-device', deviceId: device.id })).ok).toBe(true);

    const [gatewayEnd, runtimeEnd] = createPairedRpcPorts();
    const sent: unknown[] = [];
    runtimeEnd.listen({ onMessage: (message) => sent.push(message), onClose: () => {} });
    cleanups.push(() => {
      runtimeEnd.close();
      gatewayEnd.close();
    });
    open(gatewayEnd);
    expect(await stop).toMatchObject({ ok: false, reason: 'not-paired' });
    expect(sent).toEqual([]);
  });

  it('takes a start only with a Remote Engine connect to a Portato host', async () => {
    const host = await engineHost();
    const added = await host.air.manager.handleAction({
      action: 'add-manual-host',
      payload: { name: 'Lab', url: host.sidecar.url },
    });
    const lab = (added as { ok: true; body: SavedRemoteHost }).body;
    for (const payload of [
      { mode: 'remote-engine', hostId: lab.hostId, startEngine: true },
      { mode: 'remote-control', hostId: host.hostId, startEngine: true },
      { mode: 'local', startEngine: true },
    ] as const) {
      expect(await host.air.manager.handleAction({ action: 'connect', payload })).toMatchObject({
        code: 'E_BAD_REQUEST',
      });
    }
    expect(host.engineCalls()).toEqual([]);
  });

  it('marks a connection whose host turned its engine off, tells it from a lost host, and never starts an engine itself', async () => {
    const host = await engineHost({ state: 'running', air: { healthIntervalMs: 1_000, probeTimeoutMs: 2_000 } });
    const { air, hostId } = host;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    expect((await air.manager.handleAction(connectTo(hostId))).ok).toBe(true);
    const active = () => air.manager.getState().active;
    const poll = async (until: () => boolean, label: string): Promise<void> => {
      await waitFor(() => vi.getTimerCount() > 0, 5_000, 'the next poll');
      await vi.advanceTimersByTimeAsync(1_000);
      await waitFor(until, 5_000, label);
    };

    host.set('stopped');
    await poll(() => active().status === 'reconnecting', 'the stopped engine');
    expect(active()).toMatchObject({
      mode: 'remote-engine',
      engineOff: 'engine-stopped',
      error: 'The engine on Mac Studio is not running.',
    });
    expect(isRemoteState(air.manager.getState())).toBe(true);
    host.set('starting');
    await poll(() => active().engineOff === 'engine-starting', 'the starting engine');
    host.set('running');
    await poll(() => active().status === 'connected', 'the engine again');
    expect('engineOff' in active()).toBe(false);

    host.set('failed');
    await poll(() => active().engineOff === 'engine-failed', 'the failed engine');
    await host.studio.manager.dispose();
    await poll(() => active().engineOff === undefined, 'the lost host');
    expect(active().status).toBe('reconnecting');
    expect(host.engineCalls()).toEqual([]);
  });

  it('keeps the reason through an app start that cannot resume, without starting the engine', async () => {
    const host = await engineHost({ state: 'running' });
    expect((await host.air.manager.handleAction(connectTo(host.hostId))).ok).toBe(true);
    await host.air.manager.dispose();
    host.set('stopped');

    const again = await createPeerHarness('MacBook Air', createMockMdnsBus(), { remoteDir: host.air.remoteDir });
    expect(again.manager.getState().active).toMatchObject({
      mode: 'remote-engine',
      status: 'error',
      hostId: host.hostId,
      engineOff: 'engine-stopped',
    });
    expect(again.manager.getRemoteEngineSnapshot()).toMatchObject({ engineOff: 'engine-stopped' });
    expect(host.engineCalls()).toEqual([]);

    expect((await again.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).ok).toBe(true);
    expect('engineOff' in again.manager.getState().active).toBe(false);
  });
});

interface Phone {
  id: string;
  token: string;
  /** Any call to the host, with the token of the phone or of an app on it. */
  request: (
    method: string,
    path: string,
    body?: unknown,
    token?: string,
  ) => Promise<{ status: number; body: Record<string, unknown> }>;
  registration: { address: string; key: string; needsPerson: boolean; finished: boolean };
  call: (method: 'PUT' | 'DELETE') => Promise<number>;
}

async function pairPhone(studio: TestPeerHarness): Promise<Phone> {
  const started = await studio.manager.handleAction({ action: 'start-pairing', payload: { scope: 'control' } });
  const { pin } = (started as { ok: true; body: PairingSessionInfo }).body;
  const { boundPort, hostId, certFingerprint256 } = studio.manager.getState().host;
  const request = async (method: string, path: string, body?: unknown, token?: string) => {
    const res = await requestOverPqTls({
      host: '127.0.0.1',
      port: boundPort!,
      method,
      path,
      ...(token !== undefined ? { headers: { authorization: `Bearer ${token}` } } : {}),
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
      expectedFingerprint256: certFingerprint256,
    });
    return { status: res.statusCode, body: JSON.parse(res.body.toString('utf8')) as Record<string, unknown> };
  };
  const paired = await request('POST', '/remote/pair', {
    pinProof: computePairingPinProof(pin, hostId, certFingerprint256),
    deviceName: 'iPhone',
    deviceKind: 'mobile',
    scope: 'control',
  });
  expect(paired.status).toBe(200);
  const registration = {
    address: `p1.${randomBytes(120).toString('base64url')}`,
    key: randomBytes(32).toString('base64url'),
    needsPerson: true,
    finished: false,
  };
  return {
    id: paired.body.deviceId as string,
    token: paired.body.deviceToken as string,
    request,
    registration,
    call: async (method) =>
      (
        await request(
          method,
          '/remote/push',
          method === 'PUT' ? { v: 1, ...registration } : undefined,
          paired.body.deviceToken as string,
        )
      ).status,
  };
}

describe('RemoteManager: pushes to a paired phone', () => {
  const NOTICE: Notice = {
    id: '6f1c2f0e-8a53-4c0e-9d7b-2d8f0f5f2a11',
    subject: '0193a1b2-0000-7000-8000-000000000001',
    kind: 'permission',
    needsPerson: true,
    mode: 'work',
    title: 'Fix the menu',
    body: 'Wants to run a command.',
    at: 1_797_480_000_000,
    tookMs: null,
    fromPeer: false,
  };

  /** The studio with a fake push service; with the `status` null it never answers. */
  async function pushingStudio() {
    const service = {
      status: 200,
      calls: [] as Array<{ url: string; body: Record<string, unknown> }>,
    };
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      pushFetch: (async (url: string, init: RequestInit) => {
        const body = JSON.parse(init.body as string) as Record<string, unknown>;
        service.calls.push({ url, body });
        return new Response('{}', { status: service.status });
      }) as typeof fetch,
    });
    const { push } = studio.manager;
    expect(push.targets()).toEqual([]);
    await startHostSharing(studio, 'control', false);
    return { studio, service, push, phone: await pairPhone(studio) };
  }

  const pushOf = (state: RemoteState | undefined) => state?.host.devices.map((device) => device.push);

  it('tells the window when a registration comes and goes, and never the address or the key', async () => {
    const { studio, push, phone } = await pushingStudio();
    expect(pushOf(studio.manager.getState())).toEqual([undefined]);

    studio.states.length = 0;
    expect(await phone.call('PUT')).toBe(200);
    expect(pushOf(studio.states.at(-1))).toEqual([true]);
    expect(isRemoteState(studio.states.at(-1))).toBe(true);
    expect(push.targets()).toEqual([{ deviceId: phone.id, needsPerson: true, finished: false }]);

    studio.states.length = 0;
    expect(await phone.call('DELETE')).toBe(200);
    expect(pushOf(studio.states.at(-1))).toEqual([undefined]);
    expect(push.targets()).toEqual([]);

    expect(await phone.call('PUT')).toBe(200);
    const revoked = await studio.manager.handleAction({ action: 'revoke-device', deviceId: phone.id });
    expect(revoked.ok).toBe(true);
    expect(push.targets()).toEqual([]);
    const everything = JSON.stringify([studio.states, studio.manager.getState()]);
    expect(everything).not.toContain(phone.registration.address);
    expect(everything).not.toContain(phone.registration.key);
  });

  it("seals a push with this host's id and current Name, and ends a registration the service calls gone", async () => {
    const { studio, service, push, phone } = await pushingStudio();
    await renameHost(studio, 'Studio 2');
    await phone.call('PUT');
    push.send(phone.id, NOTICE);
    await waitFor(() => service.calls.length === 1, 3_000, 'the push');
    expect(service.calls[0]!.url).toBe(PUSH_ENDPOINT);
    expect(service.calls[0]!.body.address).toBe(phone.registration.address);
    const sealed = Buffer.from(service.calls[0]!.body.sealed as string, 'base64url');
    const opener = createDecipheriv(
      'aes-256-gcm',
      Buffer.from(phone.registration.key, 'base64url'),
      sealed.subarray(0, 12),
    );
    opener.setAAD(Buffer.from(`portato-push-1:${studio.manager.getState().host.hostId}`));
    opener.setAuthTag(sealed.subarray(-16));
    const words = opener.update(sealed.subarray(12, -16), undefined, 'utf8') + opener.final('utf8');
    expect(JSON.parse(words)).toMatchObject({ id: NOTICE.id, title: NOTICE.title, host: 'Studio 2' });

    service.status = 410;
    studio.states.length = 0;
    push.withdraw(phone.id, NOTICE);
    await waitFor(() => push.targets().length === 0, 3_000, 'the end of the registration');
    expect(service.calls).toHaveLength(2);
    expect(pushOf(studio.states.at(-1))).toEqual([undefined]);
    expect(studio.manager.getState().host.devices.map((device) => device.id)).toEqual([phone.id]);
  });

  it('reaches a phone while this host shares its engine only, and not while it shares nothing', async () => {
    const { studio, service, push, phone } = await pushingStudio();
    await phone.call('PUT');
    const setMode = async (mode: HostSharingMode): Promise<void> => {
      expect((await studio.manager.handleAction({ action: 'update-host', payload: { mode } })).ok).toBe(true);
    };
    await setMode('inference');
    expect(push.targets()).toHaveLength(1);
    await setMode('off');
    expect(push.targets()).toEqual([]);
    push.send(phone.id, NOTICE);
    await setMode('control');
    expect(push.targets()).toHaveLength(1);
    expect(service.calls).toEqual([]);
  });

  it('takes a request back before the manager ends, and sends nothing after it', async () => {
    const { studio, service, push, phone } = await pushingStudio();
    await phone.call('PUT');
    push.send(phone.id, NOTICE);
    push.withdraw(phone.id, NOTICE);
    await studio.manager.dispose();
    expect(service.calls.map(({ body }) => body.op)).toEqual(['show', 'clear']);
    expect(push.targets()).toEqual([]);
    push.send(phone.id, { ...NOTICE, id: 'another' });
    expect(service.calls).toHaveLength(2);
  });
});

describe('RemoteManager: an app on a paired phone', () => {
  async function connectApp(phone: Phone): Promise<{ id: string; token: string }> {
    const ask = { app: 'legato', deviceHostId: 'd'.repeat(32) };
    const granted = await phone.request('POST', '/remote/pair/app', ask, phone.token);
    expect(granted.status).toBe(200);
    return { id: granted.body.deviceId as string, token: granted.body.deviceToken as string };
  }

  const rowsOf = (state: RemoteState | undefined) =>
    state?.host.devices.map(({ id, scope, app, on }) => ({ id, scope, app, on }));

  /** A studio with a phone and its app, and an answer of the engine that the app reads until it is cut off. */
  async function studioWithApp() {
    let cut = 0;
    let open = 0;
    const engine = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write('data: {}\n\n');
      open += 1;
      res.once('close', () => {
        cut += 1;
      });
    });
    await new Promise<void>((resolve) => engine.listen(0, '127.0.0.1', () => resolve()));
    cleanups.push(async () => {
      engine.closeAllConnections();
      await new Promise<void>((resolve) => engine.close(() => resolve()));
    });
    const url = `http://127.0.0.1:${String((engine.address() as AddressInfo).port)}`;
    const studio = await createPeerHarness('Mac Studio', createMockMdnsBus(), {
      getInferenceTarget: () => ({ url, authToken: 'engine-token' }),
    });
    await startHostSharing(studio, 'control', false);
    const phone = await pairPhone(studio);
    studio.states.length = 0;
    const app = await connectApp(phone);
    const shown = studio.states.at(-1);
    // It gives up by itself after 10 s, so a test waits less than that for the host to cut it off.
    void phone.request('GET', '/v1/messages', undefined, app.token).catch(() => null);
    await waitFor(() => open === 1, 3_000, 'the answer of the engine');
    return { studio, phone, app, shown, cut: () => cut };
  }

  const revoke = (studio: TestPeerHarness, deviceId: string) =>
    studio.manager.handleAction({ action: 'revoke-device', deviceId });

  it('tells the window at once of a new app, and of the end of one that ends itself', async () => {
    const { studio, phone, app, shown } = await studioWithApp();
    const phoneRow = { id: phone.id, scope: 'control', app: undefined, on: undefined };
    expect(rowsOf(shown)).toEqual([phoneRow, { id: app.id, scope: 'inference', app: 'legato', on: phone.id }]);
    expect(isRemoteState(shown)).toBe(true);

    studio.states.length = 0;
    expect((await phone.request('DELETE', '/remote/pair', undefined, app.token)).status).toBe(200);
    expect(rowsOf(studio.states.at(-1))).toEqual([phoneRow]);
  });

  it('ends an app alone, and with its phone, together with its connections', async () => {
    for (const which of ['app', 'phone'] as const) {
      const { studio, phone, app, cut } = await studioWithApp();
      const ping = async (token: string) => (await phone.request('GET', '/remote/ping', undefined, token)).status;
      expect((await revoke(studio, which === 'app' ? app.id : phone.id)).ok).toBe(true);
      await waitFor(() => cut() === 1, 3_000, 'the end of the answer');
      const left = studio.manager.getState().host.devices.map((device) => device.id);
      expect([which, left]).toEqual([which, which === 'app' ? [phone.id] : []]);
      expect([which, await ping(app.token), await ping(phone.token)]).toEqual([
        which,
        401,
        which === 'app' ? 200 : 401,
      ]);
    }
  });

  it('cuts off the app of a revoked phone also when the revoke cannot be written, and shows both until it is', async () => {
    const { studio, phone, app, cut } = await studioWithApp();
    const unblock = await blockConfigWrites(studio.remoteDir);
    cleanups.push(unblock);
    try {
      expect(await revoke(studio, phone.id)).toMatchObject({ ok: false, code: 'E_INTERNAL' });
      await waitFor(() => cut() === 1, 3_000, 'the end of the answer');
      expect((await phone.request('GET', '/remote/ping', undefined, app.token)).status).toBe(401);
      expect(rowsOf(studio.manager.getState())).toMatchObject([{ id: phone.id }, { id: app.id, on: phone.id }]);
    } finally {
      await unblock();
    }
    expect((await revoke(studio, phone.id)).ok).toBe(true);
    expect(studio.manager.getState().host.devices).toEqual([]);
  });
});
