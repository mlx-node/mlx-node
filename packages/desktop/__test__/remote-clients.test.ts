import { mkdtemp, rm } from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import type { AddressInfo, Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import tls from 'node:tls';
import { MessageChannel } from 'node:worker_threads';

import type { ApiCall, ApiResponse, LiveEvent } from '@mlx-node/dashboard';
import {
  publishDesktopEndpoint,
  readDesktopEndpoint,
  type DesktopEndpoint,
} from '@mlx-node/server/host/desktop-endpoint';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  DEFAULT_CLOUDFLARE_STATE,
  type RemoteConnectionStatus,
  type RemoteState,
} from '../../dashboard/src/remote/types.js';
import { createRpcClient } from '../../dashboard/src/rpc/client.js';
import { serveRuntimeOverPort, type RpcRuntime } from '../../dashboard/src/rpc/host.js';
import { bindEventTargetPort } from '../../dashboard/src/rpc/port.js';
import { createRemoteControlBridge, type RemoteControlBridgeStatusUpdate } from '../src/remote/control-bridge.js';
import {
  convertRemoteModelsPayload,
  createRemoteEngineProxy,
  type RemoteEngineProxyStatusUpdate,
} from '../src/remote/engine-proxy.js';
import {
  createPqTlsServerOptions,
  generateSelfSignedEcCert,
  loadOrCreateHostIdentity,
  PQ_TLS_GROUP,
  verifyPqServerSocket,
  type HostIdentity,
} from '../src/remote/pq-tls.js';
import {
  acceptWebSocketUpgrade,
  createWsRpcPort,
  rejectHttpUpgrade,
  type RemoteWebSocket,
  type WsOptions,
} from '../src/remote/ws.js';

const NO_KEEPALIVE: WsOptions = { pingIntervalMs: 0, pongTimeoutMs: 0 };

const cleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  vi.useRealTimers();
  while (cleanups.length > 0) {
    const fn = cleanups.pop();
    try {
      await fn?.();
    } catch {
      // Already cleaned up by test body.
    }
  }
});

async function makeTempDir(prefix = 'portato-remote-clients-'): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  cleanups.push(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

async function createHostIdentity(commonName = 'Mac Studio Test'): Promise<HostIdentity> {
  const dir = await makeTempDir('portato-id-');
  return await loadOrCreateHostIdentity(dir, commonName);
}

async function listenServer(server: http.Server | https.Server | tls.Server): Promise<number> {
  const port = await new Promise<number>((resolve, reject) => {
    const onError = (err: Error): void => {
      server.off('listening', onListening);
      reject(err);
    };
    const onListening = (): void => {
      server.off('error', onError);
      const addr = server.address() as AddressInfo | null;
      if (addr === null || typeof addr === 'string') {
        reject(new Error('Expected numeric TCP port'));
        return;
      }
      resolve(addr.port);
    };
    server.once('error', onError);
    server.once('listening', onListening);
    server.listen(0, '127.0.0.1');
  });

  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        if (!server.listening) {
          resolve();
          return;
        }
        server.close(() => resolve());
        if ('closeAllConnections' in server && typeof server.closeAllConnections === 'function') {
          server.closeAllConnections();
        }
      }),
  );

  return port;
}

/** Real event-loop turns until `predicate` holds: socket I/O runs, fake timers stay where they are. */
async function waitFor(predicate: () => boolean, timeoutMs = 5_000, label = 'condition'): Promise<void> {
  const deadline = performance.now() + timeoutMs;
  while (performance.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setImmediate(resolve));
  }
  throw new Error(`Timed out waiting for ${label} after ${String(timeoutMs)} ms`);
}

/** Real event-loop turns with no wait on any timer. */
async function ioTurns(count: number): Promise<void> {
  for (let turn = 0; turn < count; turn += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

/** Counts a TLS server's TCP connections and how many of them have closed. */
function trackConnections(server: tls.Server): { readonly opened: number; readonly closed: number } {
  const counts = { opened: 0, closed: 0 };
  server.on('connection', (socket: Socket) => {
    counts.opened += 1;
    socket.once('close', () => {
      counts.closed += 1;
    });
  });
  return counts;
}

function makeSampleRemoteState(overrides: Partial<RemoteState> = {}): RemoteState {
  const base: RemoteState = {
    available: true,
    isRemoteSession: true,
    deviceKind: 'mac',
    host: {
      mode: 'off',
      running: false,
      port: 8443,
      boundPort: null,
      hostName: 'MacBook Air',
      advertiseMdns: false,
      hostId: 'air-host-id-0001',
      addresses: ['192.168.1.20'],
      certFingerprint256: 'AA:BB:CC',
      shortCode: 'ABCD-1234',
      pqGroup: PQ_TLS_GROUP,
      identityAlgorithm: 'ML-DSA-65',
      activePairing: null,
      pairRequests: [],
      devices: [],
      activeConnections: 0,
      error: null,
    },
    active: {
      mode: 'remote-control',
      status: 'connected',
      hostId: 'studio-host-id-0001',
      hostName: 'Mac Studio',
      hostAddress: '192.168.1.10:8443',
      pqGroup: PQ_TLS_GROUP,
      error: null,
      localProxyUrl: null,
    },
    discovered: [],
    savedHosts: [],
    discovering: false,
    outgoingPair: null,
    cloudflare: { ...DEFAULT_CLOUDFLARE_STATE },
  };
  return { ...base, ...overrides };
}

function makeHttpRequest(
  url: string,
  opts: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
  } = {},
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

// ===========================================================================
// Mode 2: Remote Engine Loopback Proxy (`engine-proxy.ts`)
// ===========================================================================

describe('Mode 2: createRemoteEngineProxy', () => {
  it('converts remote /v1/models payloads into valid DesktopEndpointModel rows', () => {
    const models = convertRemoteModelsPayload(
      {
        object: 'list',
        data: [
          {
            id: 'Qwen/Qwen3-32B-4bit',
            model_family: 'qwen3',
            supports_images: true,
            reasoningEfforts: [
              { value: 'low', label: 'Low' },
              { value: 'high', label: 'High', default: true },
              { value: 'bad-default', default: false },
              { value: '' },
            ],
          },
          {
            id: 'llama-3.3-70b.gguf',
            kind: 'chat',
          },
          {
            id: 'Qwen/Qwen3-32B-4bit', // duplicate id should be skipped
          },
          {
            id: '   ', // empty id should be skipped
          },
        ],
      },
      'studio/host:1',
    );

    expect(models).toHaveLength(2);
    expect(models[0]).toMatchObject({
      name: 'Qwen/Qwen3-32B-4bit',
      base: 'Qwen/Qwen3-32B-4bit',
      variant: 'remote',
      format: 'mlx',
      modelType: 'qwen3',
      images: true,
      reasoningEfforts: [
        { value: 'low', label: 'Low' },
        { value: 'high', label: 'High', default: true },
        { value: 'bad-default' },
      ],
    });
    expect(isAbsolute(models[0]!.path)).toBe(true);
    expect(models[1]).toMatchObject({
      name: 'llama-3.3-70b.gguf',
      base: 'llama-3.3-70b.gguf',
      variant: 'remote',
      format: 'gguf',
      kind: 'chat',
    });
    expect(isAbsolute(models[1]!.path)).toBe(true);
  });

  it('excludes non-chat ASR, TTS, rerank, and picture models from converted remote models while keeping chat and decision models', () => {
    const models = convertRemoteModelsPayload(
      {
        object: 'list',
        data: [
          { id: 'qwen3-asr-1.7b', modality: 'audio', task: 'asr', model_family: 'qwen3-asr' },
          { id: 'qwen3-tts-0.6b', modality: 'audio', task: 'tts', model_family: 'qwen3-tts' },
          { id: 'harrier-rerank', modality: 'text', task: 'rerank', model_family: 'harrier' },
          { id: 'audio-only-model', modality: 'audio' },
          { id: 'Qwen-Image-2.1', modality: 'image', task: 'text-to-image' },
          { id: 'qwen3-32b-4bit', model_family: 'qwen3', supports_images: true },
          { id: 'clairic-extractor', model_family: 'clairic', kind: 'decision' },
        ],
      },
      'studio-host',
    );

    expect(models.map((m) => m.name)).toEqual(['qwen3-32b-4bit', 'clairic-extractor']);
    expect(models[0]?.modelType).toBe('qwen3');
    expect(models[1]?.kind).toBe('decision');
  });

  it('proxies /v1/models, /health, and SSE /v1/messages over PQ TLS + cert pin, enforces local token, swaps tokens, and publishes/cleans desktop endpoint', async () => {
    const identity = await createHostIdentity('Mac Studio PQ');
    const deviceToken = 'studio-device-token-secret-xyz';
    const seenAuthHeaders: Array<string | undefined> = [];
    const seenApiKeyHeaders: Array<string | string[] | undefined> = [];
    const seenPaths: string[] = [];
    const seenPostBodies: string[] = [];
    let firstSseChunkWritten = false;

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      const pqCheck = verifyPqServerSocket(req.socket as tls.TLSSocket);
      if (!pqCheck.ok) {
        res.writeHead(426, { 'Content-Type': 'text/plain' });
        res.end(pqCheck.reason);
        return;
      }

      seenPaths.push(req.url ?? '');
      seenAuthHeaders.push(req.headers.authorization);
      seenApiKeyHeaders.push(req.headers['x-api-key']);

      if (req.headers.authorization !== `Bearer ${deviceToken}`) {
        res.writeHead(401, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'unauthorized' }));
        return;
      }

      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok', host: 'mac-studio' }));
        return;
      }

      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            object: 'list',
            data: [
              {
                id: 'qwen3-32b-4bit',
                object: 'model',
                model_family: 'qwen3',
                supports_images: false,
                reasoning_efforts: [{ value: 'medium', label: 'Medium', default: true }],
              },
              {
                id: 'gemma-3-27b.gguf',
                object: 'model',
                format: 'gguf',
              },
            ],
          }),
        );
        return;
      }

      if (req.method === 'POST' && req.url === '/v1/messages?stream=true') {
        const chunks: Buffer[] = [];
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => {
          seenPostBodies.push(Buffer.concat(chunks).toString('utf8'));
          res.writeHead(200, {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'X-Upstream-Host': 'mac-studio',
          });
          res.flushHeaders();
          res.write('event: content_block_delta\ndata: {"text":"Hello "}\n\n');
          firstSseChunkWritten = true;
          setTimeout(() => {
            res.write('event: content_block_delta\ndata: {"text":"from Studio!"}\n\n');
            res.end();
          }, 20);
        });
        return;
      }

      res.writeHead(404, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'not_found' }));
    });

    const port = await listenServer(server);
    const endpointDir = await makeTempDir('portato-endpoint-');
    const endpointPath = join(endpointDir, 'inference.json');
    const statuses: RemoteEngineProxyStatusUpdate[] = [];

    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: (ep: DesktopEndpoint) => publishDesktopEndpoint(ep, endpointPath),
      healthIntervalMs: 0,
      onStatus: (u) => statuses.push(u),
    });
    cleanups.push(() => proxy.stop());

    await proxy.start();

    const snap = proxy.getSnapshot();
    expect(snap.status).toBe('connected');
    expect(snap.pqGroup).toBe(PQ_TLS_GROUP);
    expect(snap.modelsCount).toBe(2);
    expect(snap.error).toBeNull();
    expect(snap.localUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
    expect(snap.localToken).toBeTruthy();
    expect(statuses.map((s) => s.status)).toEqual(['connecting', 'connected']);

    // Verify real desktop-endpoint.ts readDesktopEndpoint validates our published file!
    const published = await readDesktopEndpoint(endpointPath);
    expect(published).not.toBeNull();
    expect(published!.version).toBe(1);
    expect(published!.pid).toBe(process.pid);
    expect(published!.url).toBe(snap.localUrl);
    expect(published!.token).toBe(snap.localToken);
    expect(published!.models).toHaveLength(2);
    expect(published!.models.every((m) => isAbsolute(m.path))).toBe(true);
    expect(published!.remote).toEqual({ name: 'Mac Studio' });

    const localUrl = snap.localUrl!;
    const localToken = snap.localToken!;

    // 1. Missing token on /v1/models -> 401
    const noAuth = await makeHttpRequest(`${localUrl}/v1/models`);
    expect(noAuth.status).toBe(401);
    expect(noAuth.headers['www-authenticate']).toContain('Bearer');

    // 2. Wrong local token -> 401
    const badBearer = await makeHttpRequest(`${localUrl}/v1/models`, {
      headers: { Authorization: 'Bearer wrong-token' },
    });
    expect(badBearer.status).toBe(401);

    const badApiKey = await makeHttpRequest(`${localUrl}/v1/models`, {
      headers: { 'x-api-key': 'wrong-key' },
    });
    expect(badApiKey.status).toBe(401);

    // 3. Wrong token on /health -> 401 (mirrors server auth contract)
    const badHealth = await makeHttpRequest(`${localUrl}/health`, {
      headers: { Authorization: 'Bearer wrong-token' },
    });
    expect(badHealth.status).toBe(401);

    // 4. Unauthenticated /health -> 200 minimal liveness only (does NOT forward upstream!)
    const pathsBeforeUnauthHealth = seenPaths.length;
    const unauthHealth = await makeHttpRequest(`${localUrl}/health`);
    expect(unauthHealth.status).toBe(200);
    const unauthHealthBody = JSON.parse(unauthHealth.body) as Record<string, unknown>;
    expect(unauthHealthBody).toEqual({
      status: 'ok',
      uptimeMs: expect.any(Number),
      pid: process.pid,
    });
    expect(unauthHealthBody.host).toBeUndefined();
    expect(seenPaths.length).toBe(pathsBeforeUnauthHealth);

    // 4b. Authenticated /health -> 200 proxied upstream with deviceToken
    const authHealth = await makeHttpRequest(`${localUrl}/health`, {
      headers: { Authorization: `Bearer ${localToken}` },
    });
    expect(authHealth.status).toBe(200);
    expect(JSON.parse(authHealth.body)).toEqual({ status: 'ok', host: 'mac-studio' });

    // 5. Valid x-api-key on /v1/models -> 200, token swapped upstream
    const modelsResp = await makeHttpRequest(`${localUrl}/v1/models`, {
      headers: { 'x-api-key': localToken },
    });
    expect(modelsResp.status).toBe(200);
    const modelsBody = JSON.parse(modelsResp.body) as { data: Array<{ id: string }> };
    expect(modelsBody.data.map((m) => m.id)).toEqual(['qwen3-32b-4bit', 'gemma-3-27b.gguf']);

    // 6. Disallowed paths (/remote/pair and path-traversal /v1/../remote/pair) -> 404 locally, never sent upstream
    const pathsBeforeDisallowed = seenPaths.length;
    const blocked1 = await makeHttpRequest(`${localUrl}/remote/pair`, {
      headers: { Authorization: `Bearer ${localToken}` },
    });
    const blocked2 = await makeHttpRequest(`${localUrl}/v1/../remote/pair`, {
      headers: { Authorization: `Bearer ${localToken}` },
    });
    expect(blocked1.status).toBe(404);
    expect(blocked2.status).toBe(404);
    expect(seenPaths.length).toBe(pathsBeforeDisallowed);

    // 7. Streaming SSE POST /v1/messages?stream=true
    const ssePayload = JSON.stringify({
      model: 'qwen3-32b-4bit',
      stream: true,
      messages: [{ role: 'user', content: 'hi' }],
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const ssePending = makeHttpRequest(`${localUrl}/v1/messages?stream=true`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${localToken}`,
        'Content-Type': 'application/json',
      },
      body: ssePayload,
    });
    await waitFor(() => firstSseChunkWritten, 3_000, 'the first SSE chunk');
    await vi.advanceTimersByTimeAsync(20);
    const sseResp = await ssePending;
    expect(sseResp.status).toBe(200);
    expect(sseResp.headers['content-type']).toContain('text/event-stream');
    expect(sseResp.headers['x-upstream-host']).toBe('mac-studio');
    expect(sseResp.body).toContain('Hello ');
    expect(sseResp.body).toContain('from Studio!');
    expect(seenPostBodies).toEqual([ssePayload]);

    // Verify localToken NEVER leaked upstream and deviceToken was always sent!
    expect(seenAuthHeaders.every((h) => h === `Bearer ${deviceToken}`)).toBe(true);
    expect(seenApiKeyHeaders.every((h) => h === undefined)).toBe(true);

    // Stop proxy and verify inference.json is cleaned up!
    await proxy.stop();
    expect(await readDesktopEndpoint(endpointPath)).toBeNull();
    expect(proxy.getSnapshot().status).toBe('disconnected');
  });

  it('propagates client abort mid-SSE stream to upstream PQ TLS server so GPU work cancels', async () => {
    const identity = await createHostIdentity('Mac Studio Abort Test');
    const deviceToken = 'abort-test-device-token';
    let upstreamAborted = false;
    let firstChunkSentOnServer = false;

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [{ id: 'qwen3' }] }));
        return;
      }
      if (req.url === '/v1/messages') {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
        });
        res.flushHeaders();
        res.write('data: {"delta":"token-1"}\n\n');
        firstChunkSentOnServer = true;
        res.on('close', () => {
          if (!res.writableEnded) {
            upstreamAborted = true;
          }
        });
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(server);
    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async () => async () => {},
      healthIntervalMs: 0,
    });
    cleanups.push(() => proxy.stop());

    await proxy.start();
    const { localUrl, localToken } = proxy.getSnapshot();

    // Open SSE stream, read first chunk, then immediately destroy the client request.
    const parsed = new URL(`${localUrl!}/v1/messages`);
    await new Promise<void>((resolve, reject) => {
      const clientReq = http.request(
        {
          hostname: parsed.hostname,
          port: Number(parsed.port),
          path: '/v1/messages',
          method: 'POST',
          headers: {
            Authorization: `Bearer ${localToken!}`,
            'Content-Type': 'application/json',
          },
          agent: false,
        },
        (res) => {
          res.once('data', (chunk: Buffer) => {
            expect(chunk.toString('utf8')).toContain('token-1');
            res.destroy();
            clientReq.destroy();
            resolve();
          });
          res.on('error', () => {
            // Expected on destroy.
          });
        },
      );
      clientReq.on('error', (err) => {
        if (!firstChunkSentOnServer) reject(err);
      });
      clientReq.end(JSON.stringify({ stream: true }));
    });

    await waitFor(() => upstreamAborted, 3_000, 'upstream abort signal');
    expect(upstreamAborted).toBe(true);
  });

  it('rejects upstream server with mismatched cert fingerprint and NEVER leaks deviceToken', async () => {
    const realIdentity = await createHostIdentity('Real Studio');
    const rogueIdentity = await createHostIdentity('Rogue MITM');
    const secretToken = 'top-secret-device-token-never-leak';
    let rogueDecryptedBytes = 0;

    // Raw TLS server capturing every decrypted application byte after handshake.
    const rogueServer = tls.createServer(createPqTlsServerOptions(rogueIdentity), (socket) => {
      socket.on('data', (chunk: Buffer) => {
        rogueDecryptedBytes += chunk.length;
      });
      socket.on('error', () => {
        // Expected when client destroys socket upon pin mismatch.
      });
    });

    const rogueConnections = trackConnections(rogueServer);
    const roguePort = await listenServer(rogueServer);
    let publishCalled = false;

    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: realIdentity.hostId,
        hostName: 'Real Studio',
        host: '127.0.0.1',
        port: roguePort,
        certFingerprint256: realIdentity.certFingerprint256,
        deviceToken: secretToken,
      },
      publishEndpoint: async () => {
        publishCalled = true;
        return async () => {};
      },
      healthIntervalMs: 0,
    });
    cleanups.push(() => proxy.stop());

    await expect(proxy.start()).rejects.toThrow(/fingerprint/i);
    await waitFor(
      () => rogueConnections.opened > 0 && rogueConnections.closed === rogueConnections.opened,
      3_000,
      'the rogue server to see every connection close',
    );

    expect(rogueDecryptedBytes).toBe(0);
    expect(publishCalled).toBe(false);
    expect(proxy.getSnapshot().status).toBe('error');
    expect(proxy.getSnapshot().localUrl).toBeNull();
    expect(proxy.getSnapshot().pqGroup).toBeNull();
  });

  it('rejects classical non-PQ TLS 1.3 downgrade server and NEVER leaks deviceToken', async () => {
    const cert = generateSelfSignedEcCert('Classical TLS Server');
    let serverDecryptedBytes = 0;

    const nonPqServer = tls.createServer(
      {
        key: cert.keyPem,
        cert: cert.certPem,
        minVersion: 'TLSv1.3',
        maxVersion: 'TLSv1.3',
        ecdhCurve: 'X25519',
      },
      (socket) => {
        socket.on('data', (chunk: Buffer) => {
          serverDecryptedBytes += chunk.length;
        });
        socket.on('error', () => {});
      },
    );

    const nonPqConnections = trackConnections(nonPqServer);
    const port = await listenServer(nonPqServer);

    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: 'non-pq-host',
        hostName: 'Classical Host',
        host: '127.0.0.1',
        port,
        certFingerprint256: cert.fingerprint256,
        deviceToken: 'secret-token-no-downgrade',
      },
      publishEndpoint: async () => async () => {},
      healthIntervalMs: 0,
    });
    cleanups.push(() => proxy.stop());

    await expect(proxy.start()).rejects.toThrow();
    await waitFor(
      () => nonPqConnections.opened > 0 && nonPqConnections.closed === nonPqConnections.opened,
      3_000,
      'the classical server to see every connection close',
    );
    expect(serverDecryptedBytes).toBe(0);
  });

  it('supports standalone mlx-serve plain HTTP target with optional bearer token and path prefix', async () => {
    const seenUrls: string[] = [];
    const seenAuths: Array<string | undefined> = [];

    const mlxServe = http.createServer((req, res) => {
      seenUrls.push(req.url ?? '');
      seenAuths.push(req.headers.authorization);

      if (req.url === '/mlx/v1/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
        return;
      }
      if (req.url === '/mlx/health') {
        // Test /health -> /v1/health 404 fallback!
        res.writeHead(404);
        res.end();
        return;
      }
      if (req.url === '/mlx/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [{ id: 'mlx-community/Qwen3-8B-4bit' }] }));
        return;
      }
      if (req.url === '/mlx/v1/messages' && req.method === 'POST') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true, from: 'mlx-serve' }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(mlxServe);
    let publishedEndpoint: DesktopEndpoint | null = null;
    let unpublished = false;

    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'mlx-serve',
        hostId: 'manual-mlx-serve',
        hostName: 'Lab Server',
        baseUrl: `http://127.0.0.1:${String(port)}/mlx`,
        token: 'serve-optional-secret',
      },
      publishEndpoint: async (ep) => {
        publishedEndpoint = ep;
        return async () => {
          unpublished = true;
        };
      },
      healthIntervalMs: 0,
    });
    cleanups.push(() => proxy.stop());

    await proxy.start();
    const snap = proxy.getSnapshot();
    expect(snap.status).toBe('connected');
    expect(snap.pqGroup).toBeNull();
    expect(snap.modelsCount).toBe(1);
    expect(publishedEndpoint).not.toBeNull();

    const resp = await makeHttpRequest(`${snap.localUrl!}/v1/messages`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${snap.localToken!}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ prompt: 'hello' }),
    });
    expect(resp.status).toBe(200);
    expect(JSON.parse(resp.body)).toEqual({ ok: true, from: 'mlx-serve' });
    expect(seenUrls).toContain('/mlx/v1/health');
    expect(seenUrls).toContain('/mlx/v1/messages');
    expect(seenAuths.every((a) => a === 'Bearer serve-optional-secret')).toBe(true);

    await proxy.stop();
    expect(unpublished).toBe(true);
  });

  it('handles updateTargetAddress() seamlessly without restarting loopback server or invalidating inference.json', async () => {
    const sharedIdentity = await createHostIdentity('Mac Studio DHCP');
    const deviceToken = 'dhcp-device-token';

    const makeStudioServer = (label: string): https.Server =>
      https.createServer(createPqTlsServerOptions(sharedIdentity), (req, res) => {
        if (req.url === '/health') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ status: 'ok', label }));
          return;
        }
        if (req.url === '/v1/models') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ object: 'list', data: [{ id: 'shared-model' }] }));
          return;
        }
        if (req.url === '/v1/whoami') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ label }));
          return;
        }
        res.writeHead(404);
        res.end();
      });

    const portA = await listenServer(makeStudioServer('address-A'));
    const portB = await listenServer(makeStudioServer('address-B'));

    let publishCount = 0;
    let unpublishCount = 0;
    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: sharedIdentity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port: portA,
        certFingerprint256: sharedIdentity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async () => {
        publishCount += 1;
        return async () => {
          unpublishCount += 1;
        };
      },
      healthIntervalMs: 0,
    });
    cleanups.push(() => proxy.stop());

    await proxy.start();
    const snapBefore = proxy.getSnapshot();

    const r1 = await makeHttpRequest(`${snapBefore.localUrl!}/v1/whoami`, {
      headers: { Authorization: `Bearer ${snapBefore.localToken!}` },
    });
    expect(r1.status).toBe(200);
    expect(JSON.parse(r1.body)).toEqual({ label: 'address-A' });

    // Simulate Bonjour DHCP address update to portB
    proxy.updateTargetAddress('127.0.0.1', portB);

    const snapAfter = proxy.getSnapshot();
    expect(snapAfter.localUrl).toBe(snapBefore.localUrl);
    expect(snapAfter.localToken).toBe(snapBefore.localToken);
    expect(publishCount).toBe(1);
    expect(unpublishCount).toBe(0);

    const r2 = await makeHttpRequest(`${snapAfter.localUrl!}/v1/whoami`, {
      headers: { Authorization: `Bearer ${snapAfter.localToken!}` },
    });
    expect(r2.status).toBe(200);
    expect(JSON.parse(r2.body)).toEqual({ label: 'address-B' });
  });

  it('republishes desktop endpoint when remote models change and reports reconnecting/connected transitions on health drops', async () => {
    const identity = await createHostIdentity('Mac Studio Health');
    const deviceToken = 'health-poll-token';
    let healthy = true;
    let modelIds = ['model-alpha'];

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      if (req.url === '/health') {
        res.writeHead(healthy ? 200 : 503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: healthy ? 'ok' : 'error' }));
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: modelIds.map((id) => ({ id })) }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(server);
    const publishedSnapshots: DesktopEndpoint[] = [];
    const statusHistory: RemoteConnectionStatus[] = [];

    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async (ep) => {
        publishedSnapshots.push(ep);
        return async () => {};
      },
      healthIntervalMs: 35,
      onStatus: (u) => {
        statusHistory.push(u.status);
      },
    });
    cleanups.push(() => proxy.stop());

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await proxy.start();
    expect(publishedSnapshots).toHaveLength(1);
    expect(publishedSnapshots[0]!.models.map((m) => m.name)).toEqual(['model-alpha']);

    // Add a model -> periodic poll should republish inference.json
    modelIds = ['model-alpha', 'model-beta'];
    await vi.advanceTimersByTimeAsync(35);
    await waitFor(() => publishedSnapshots.length >= 2, 3_000, 'model list republish');
    expect(publishedSnapshots.at(-1)!.models.map((m) => m.name)).toEqual(['model-alpha', 'model-beta']);
    expect(proxy.getSnapshot().modelsCount).toBe(2);

    // Drop health -> should emit reconnecting
    healthy = false;
    await vi.advanceTimersByTimeAsync(35);
    await waitFor(() => proxy.getSnapshot().status === 'reconnecting', 3_000, 'reconnecting status');
    expect(proxy.getSnapshot().pqGroup).toBeNull();

    // Restore health -> should emit connected with PQ group
    healthy = true;
    await vi.advanceTimersByTimeAsync(35);
    await waitFor(() => proxy.getSnapshot().status === 'connected', 3_000, 'recovered connected status');
    expect(proxy.getSnapshot().pqGroup).toBe(PQ_TLS_GROUP);
    expect(statusHistory).toContain('reconnecting');
  });

  it('serializes endpoint publication and drains an in-flight health-poll publishEndpoint on stop() without clobbering replacement engine', async () => {
    const identity = await createHostIdentity('Mac Studio Drain');
    const deviceToken = 'drain-poll-token';
    let modelIds = ['model-v1'];

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: modelIds.map((id) => ({ id })) }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(server);
    const endpointDir = await makeTempDir('portato-drain-ep-');
    const endpointPath = join(endpointDir, 'inference.json');

    let publishCalls = 0;
    let pollPublishEnteredResolve!: () => void;
    const pollPublishEntered = new Promise<void>((resolve) => {
      pollPublishEnteredResolve = resolve;
    });
    let releasePollPublish!: () => void;
    const pollPublishGate = new Promise<void>((resolve) => {
      releasePollPublish = resolve;
    });

    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async (ep: DesktopEndpoint) => {
        publishCalls += 1;
        if (publishCalls === 1) {
          return await publishDesktopEndpoint(ep, endpointPath);
        }
        // Pause the second publish (from periodic health poll) after writing so stop() races with it.
        const unpublish = await publishDesktopEndpoint(ep, endpointPath);
        pollPublishEnteredResolve();
        await pollPublishGate;
        return unpublish;
      },
      healthIntervalMs: 25,
    });
    cleanups.push(() => proxy.stop());

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await proxy.start();
    expect(publishCalls).toBe(1);

    // Trigger model list change so the next health poll enters publishEndpoint and pauses on the gate.
    modelIds = ['model-v1', 'model-v2'];
    await vi.advanceTimersByTimeAsync(25);
    await pollPublishEntered;

    // Call stop() while the health poll's publishEndpoint is paused.
    let stopResolved = false;
    const stopPromise = proxy.stop().then(() => {
      stopResolved = true;
    });

    // Give microtasks/timers a chance to run; stop() MUST wait for the in-flight poll publish to drain!
    await vi.advanceTimersByTimeAsync(40);
    await ioTurns(20);
    expect(stopResolved).toBe(false);

    // Launch a replacement publisher writing a brand-new engine endpoint concurrently.
    const replacementEndpoint: DesktopEndpoint = {
      version: 1,
      pid: process.pid,
      url: 'http://127.0.0.1:49999',
      token: 'replacement-engine-token-xyz',
      models: [
        {
          name: 'replacement-model',
          path: '/remote/replacement/model',
          base: 'replacement-model',
          variant: 'local',
          format: 'mlx',
        },
      ],
    };
    const unpublishReplacement = await publishDesktopEndpoint(replacementEndpoint, endpointPath);
    cleanups.push(() => unpublishReplacement());

    // Now unblock the retiring proxy's paused publishEndpoint; its immediate cleanup MUST NOT delete replacement!
    releasePollPublish();
    await stopPromise;
    expect(stopResolved).toBe(true);

    // Wait past several old poll intervals to prove zero stale writes happen after stop() resolves.
    const publishCallsAtStop = publishCalls;
    expect(vi.getTimerCount()).toBe(0);
    await vi.advanceTimersByTimeAsync(80);
    await ioTurns(20);
    expect(publishCalls).toBe(publishCallsAtStop);

    const onDisk = await readDesktopEndpoint(endpointPath);
    expect(onDisk).not.toBeNull();
    expect(onDisk!.token).toBe('replacement-engine-token-xyz');
    expect(onDisk!.url).toBe('http://127.0.0.1:49999');
    expect(onDisk!.models.map((m) => m.name)).toEqual(['replacement-model']);
  });

  it('serves liveness-only /, /health, and /v1/health locally without auth, 401s wrong tokens, and proxies full health only with valid localToken', async () => {
    const identity = await createHostIdentity('Mac Studio Liveness');
    const deviceToken = 'liveness-upstream-secret';
    let upstreamHealthHits = 0;
    let upstreamRootHits = 0;
    let healthy = true;

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      if (req.url === '/') {
        upstreamRootHits += 1;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ leaked: 'upstream-root' }));
        return;
      }
      if (req.url === '/health' || req.url === '/v1/health') {
        upstreamHealthHits += 1;
        res.writeHead(healthy ? 200 : 503, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            status: healthy ? 'ok' : 'error',
            models: { resident: [{ name: 'secret-internal-model', path: '/Users/studio/private/model' }] },
          }),
        );
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [{ id: 'secret-internal-model' }] }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(server);
    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async () => async () => {},
      healthIntervalMs: 30,
    });
    cleanups.push(() => proxy.stop());

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await proxy.start();
    const { localUrl, localToken } = proxy.getSnapshot();
    const hitsAfterStart = upstreamHealthHits;

    // 1. GET / and HEAD / return local service stub without forwarding upstream
    const getRoot = await makeHttpRequest(`${localUrl!}/`, { method: 'GET' });
    expect(getRoot.status).toBe(200);
    expect(JSON.parse(getRoot.body)).toEqual({ service: 'mlx-node' });

    const headRoot = await makeHttpRequest(`${localUrl!}/`, { method: 'HEAD' });
    expect(headRoot.status).toBe(200);
    expect(headRoot.body).toBe('');

    const postRoot = await makeHttpRequest(`${localUrl!}/`, { method: 'POST' });
    expect(postRoot.status).toBe(405);
    expect(upstreamRootHits).toBe(0);

    // 2. Unauthenticated GET /health and GET /v1/health return minimal liveness only (no models/paths!)
    const unauth1 = await makeHttpRequest(`${localUrl!}/health`);
    const unauth2 = await makeHttpRequest(`${localUrl!}/v1/health`);
    expect(unauth1.status).toBe(200);
    expect(unauth2.status).toBe(200);
    const body1 = JSON.parse(unauth1.body) as Record<string, unknown>;
    const body2 = JSON.parse(unauth2.body) as Record<string, unknown>;
    expect(body1).toEqual({ status: 'ok', uptimeMs: expect.any(Number), pid: process.pid });
    expect(body2).toEqual({ status: 'ok', uptimeMs: expect.any(Number), pid: process.pid });
    expect(unauth1.body).not.toContain('secret-internal-model');
    expect(unauth2.body).not.toContain('/Users/studio/private');

    // 3. Wrong token on /, /health, and /v1/health -> 401 with WWW-Authenticate
    for (const path of ['/', '/health', '/v1/health']) {
      const bad = await makeHttpRequest(`${localUrl!}${path}`, {
        headers: { Authorization: 'Bearer wrong-token' },
      });
      expect(bad.status).toBe(401);
      expect(bad.headers['www-authenticate']).toBe('Bearer realm="mlx-node"');
    }

    // 4. Valid localToken proxies upstream health and returns full upstream payload
    const auth1 = await makeHttpRequest(`${localUrl!}/health`, {
      headers: { Authorization: `Bearer ${localToken!}` },
    });
    const auth2 = await makeHttpRequest(`${localUrl!}/v1/health`, {
      headers: { 'x-api-key': localToken! },
    });
    expect(auth1.status).toBe(200);
    expect(auth2.status).toBe(200);
    expect(JSON.parse(auth1.body)).toMatchObject({
      status: 'ok',
      models: { resident: [{ name: 'secret-internal-model', path: '/Users/studio/private/model' }] },
    });
    expect(JSON.parse(auth2.body)).toMatchObject({
      status: 'ok',
      models: { resident: [{ name: 'secret-internal-model', path: '/Users/studio/private/model' }] },
    });
    expect(upstreamHealthHits).toBeGreaterThanOrEqual(hitsAfterStart + 2);

    // 5. When remote becomes unhealthy (reconnecting), unauthenticated /health reports 'degraded' locally
    healthy = false;
    await vi.advanceTimersByTimeAsync(30);
    await waitFor(() => proxy.getSnapshot().status === 'reconnecting', 3_000, 'reconnecting status');
    const degraded = await makeHttpRequest(`${localUrl!}/health`);
    expect(degraded.status).toBe(200);
    expect(JSON.parse(degraded.body)).toEqual({ status: 'degraded', uptimeMs: expect.any(Number), pid: process.pid });
  });
});

// ===========================================================================
// Mode 1: Remote Control Bridge (`control-bridge.ts`)
// ===========================================================================

interface MockStudioRpcServer {
  port: number;
  identity: HostIdentity;
  receivedCalls: ApiCall[];
  liveListeners: Set<(event: LiveEvent) => void>;
  sockets: Set<RemoteWebSocket>;
  setAcceptUpgrades(allow: boolean): void;
  emitRemoteLiveEvent(event: unknown): void;
  dropAllClients(): void;
}

async function createMockStudioRpcServer(
  deviceToken: string,
  options: {
    identity?: HostIdentity;
    callHandler?: (call: ApiCall, signal?: AbortSignal) => Promise<ApiResponse>;
  } = {},
): Promise<MockStudioRpcServer> {
  const identity = options.identity ?? (await createHostIdentity('Mac Studio RPC'));
  const receivedCalls: ApiCall[] = [];
  const liveListeners = new Set<(event: LiveEvent) => void>();
  const sockets = new Set<RemoteWebSocket>();
  let acceptUpgrades = true;

  const runtime: RpcRuntime = {
    async call(call: ApiCall, signal?: AbortSignal): Promise<ApiResponse> {
      receivedCalls.push(call);
      if (options.callHandler !== undefined) {
        return await options.callHandler(call, signal);
      }
      return {
        ok: true,
        status: 200,
        body: { echoedBy: 'mac-studio', method: call.method, path: call.path },
      };
    },
    subscribe(): () => void {
      return () => {};
    },
    watchLive(listener: (event: LiveEvent) => void): () => void {
      liveListeners.add(listener);
      return () => {
        liveListeners.delete(listener);
      };
    },
    watchImages(listener): () => void {
      listener({ jobs: [], failures: [], images: [] });
      return () => {};
    },
  };

  const server = https.createServer(createPqTlsServerOptions(identity));
  server.on('upgrade', (req, socket, head) => {
    const pq = verifyPqServerSocket(socket as tls.TLSSocket);
    if (!pq.ok) {
      rejectHttpUpgrade(socket, 426, pq.reason);
      return;
    }
    if (!acceptUpgrades) {
      rejectHttpUpgrade(socket, 503, 'Host temporarily unavailable');
      return;
    }
    if (req.url !== '/remote/rpc') {
      rejectHttpUpgrade(socket, 404, 'Not found');
      return;
    }
    if (req.headers.authorization !== `Bearer ${deviceToken}`) {
      rejectHttpUpgrade(socket, 401, 'Unauthorized');
      return;
    }
    const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE);
    if (ws === null) return;
    sockets.add(ws);
    const dispose = serveRuntimeOverPort(runtime, createWsRpcPort(ws));
    ws.once('close', () => {
      sockets.delete(ws);
      dispose();
    });
  });

  const port = await listenServer(server);
  cleanups.push(() => {
    for (const ws of sockets) {
      ws.terminate();
    }
    sockets.clear();
  });

  return {
    port,
    identity,
    receivedCalls,
    liveListeners,
    sockets,
    setAcceptUpgrades(allow: boolean): void {
      acceptUpgrades = allow;
    },
    emitRemoteLiveEvent(event: unknown): void {
      for (const listener of Array.from(liveListeners)) {
        listener(event as LiveEvent);
      }
    },
    dropAllClients(): void {
      for (const ws of Array.from(sockets)) {
        ws.terminate();
      }
    },
  };
}

describe('Mode 1: createRemoteControlBridge', () => {
  it('bridges RpcClient over MessagePort <-> PQ TLS /remote/rpc WebSocket, intercepts /api/remote/* locally, and forwards /api/remote/fs', async () => {
    const deviceToken = 'control-bridge-device-token';
    const studio = await createMockStudioRpcServer(deviceToken, {
      callHandler: async (call) => {
        if (call.path.startsWith('/api/remote/fs')) {
          return {
            ok: true,
            status: 200,
            body: {
              path: '/Users/studio/projects',
              parent: '/Users/studio',
              home: '/Users/studio',
              entries: [{ name: 'mlx-node', path: '/Users/studio/projects/mlx-node', isDirectory: true }],
            },
          };
        }
        return {
          ok: true,
          status: 200,
          body: { host: 'mac-studio', method: call.method, path: call.path },
        };
      },
    });

    const localCallsReceived: ApiCall[] = [];
    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    const statuses: RemoteControlBridgeStatusUpdate[] = [];
    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async (call) => {
        localCallsReceived.push(call);
        return {
          ok: true,
          status: 200,
          body: { handledLocally: true, path: call.path },
        };
      },
      wsOptions: NO_KEEPALIVE,
      onStatus: (s) => statuses.push(s),
    });
    cleanups.push(() => bridge.stop());

    const client = createRpcClient(bindEventTargetPort(channel.port1));
    cleanups.push(() => client.close());

    await bridge.start();
    expect(statuses.map((s) => s.status)).toEqual(['connecting', 'connected']);
    expect(statuses.at(-1)?.pqGroup).toBe(PQ_TLS_GROUP);

    // 1. Normal dashboard RPC crosses to Mac Studio
    const remoteModels = await client.call({ method: 'GET', path: '/api/models' });
    expect(remoteModels).toEqual({
      ok: true,
      status: 200,
      body: { host: 'mac-studio', method: 'GET', path: '/api/models' },
    });

    // 2. `/api/remote/state`, `/api/remote/connect`, and path-normalized `/api/remote/fs/../state` stay LOCAL!
    const stateRes = await client.call({ method: 'GET', path: '/api/remote/state' });
    const connectRes = await client.call({
      method: 'POST',
      path: '/api/remote/connect',
      body: { mode: 'local' },
    });
    const traversalRes = await client.call({ method: 'GET', path: '/api/remote/fs/../state' });

    expect(stateRes).toEqual({ ok: true, status: 200, body: { handledLocally: true, path: '/api/remote/state' } });
    expect(connectRes).toEqual({ ok: true, status: 200, body: { handledLocally: true, path: '/api/remote/connect' } });
    expect(traversalRes).toEqual({
      ok: true,
      status: 200,
      body: { handledLocally: true, path: '/api/remote/fs/../state' },
    });
    expect(localCallsReceived.map((c) => c.path)).toEqual([
      '/api/remote/state',
      '/api/remote/connect',
      '/api/remote/fs/../state',
    ]);
    // Mac Studio MUST NEVER have seen any intercepted `/api/remote/*` call!
    expect(
      studio.receivedCalls.some((c) => c.path.includes('/api/remote/state') || c.path.includes('/api/remote/connect')),
    ).toBe(false);

    // 3. `/api/remote/fs` IS forwarded to Mac Studio!
    const fsRes = await client.call({ method: 'GET', path: '/api/remote/fs?path=%2FUsers%2Fstudio%2Fprojects' });
    expect(fsRes.ok).toBe(true);
    expect((fsRes as { ok: true; body: { path: string } }).body.path).toBe('/Users/studio/projects');
    expect(studio.receivedCalls.some((c) => c.path === '/api/remote/fs?path=%2FUsers%2Fstudio%2Fprojects')).toBe(true);
    expect(localCallsReceived.some((c) => c.path.startsWith('/api/remote/fs?'))).toBe(false);

    // 4. The Images page's stream is Mac Studio's
    const images = await new Promise((resolve) => client.subscribeImages(resolve));
    expect(images).toEqual({ jobs: [], failures: [], images: [] });
  });

  it('refuses /api/onepassword* in place: no account id or sign-in address reaches the controlled Mac', async () => {
    const deviceToken = 'onepassword-guard-token';
    const studio = await createMockStudioRpcServer(deviceToken);
    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });
    const localCalls: ApiCall[] = [];
    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async (call) => {
        localCalls.push(call);
        return { ok: true, status: 200, body: {} };
      },
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => bridge.stop());
    const client = createRpcClient(bindEventTargetPort(channel.port1));
    cleanups.push(() => client.close());
    await bridge.start();

    const refused = {
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
      message: '1Password can only be set up on the Mac you are using.',
    };
    for (const call of [
      { method: 'GET', path: '/api/onepassword' },
      { method: 'DELETE', path: '/api/onepassword/accounts/Personal' },
      { method: 'POST', path: '/api/onepassword/connect', body: { account: 'A1', url: 'my.1password.com' } },
      { method: 'POST', path: '/api/models/../onepassword/connect', body: { account: 'A1' } },
    ] as const) {
      expect(await client.call(call)).toEqual(refused);
    }
    expect(await client.call({ method: 'GET', path: '/api/models' })).toMatchObject({ ok: true });
    expect(studio.receivedCalls.map((c) => c.path)).toEqual(['/api/models']);
    expect(localCalls).toEqual([]);
  });

  it('suppresses remote { type: "remote" } LiveEvents and injects local pushLocalRemoteState() into watchLive', async () => {
    const deviceToken = 'live-event-token';
    const studio = await createMockStudioRpcServer(deviceToken);

    const initialState: RemoteState = makeSampleRemoteState();

    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async () => ({ ok: true, status: 200, body: {} }),
      initialLocalRemoteState: initialState,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => bridge.stop());

    const client = createRpcClient(bindEventTargetPort(channel.port1));
    cleanups.push(() => client.close());

    await bridge.start();

    const receivedEvents: unknown[] = [];
    const unsubscribe = client.watchLive((event) => {
      receivedEvents.push(event);
    });
    cleanups.push(unsubscribe);

    // Initial local RemoteState should be replayed immediately on watch open!
    await waitFor(() => receivedEvents.length >= 1, 3_000, 'initial local remote state event');
    expect(receivedEvents[0]).toEqual({ type: 'remote', state: initialState });

    // Wait until Mac Studio receives the forwarded watch subscription.
    await waitFor(() => studio.liveListeners.size === 1, 3_000, 'remote watchLive listener');

    // Emit Mac Studio's OWN `{ type: 'remote' }` event (must be suppressed!) followed by a real `data` event.
    const studioOwnRemoteState = makeSampleRemoteState({
      isRemoteSession: false,
      host: { ...initialState.host, hostName: 'Mac Studio (MUST BE SUPPRESSED)' },
    });
    studio.emitRemoteLiveEvent({ type: 'remote', state: studioOwnRemoteState });
    studio.emitRemoteLiveEvent({ type: 'data', version: 7, traces: true, runtime: false });

    await waitFor(() => receivedEvents.length >= 2, 3_000, 'remote data event');
    expect(receivedEvents).toEqual([
      { type: 'remote', state: initialState },
      { type: 'data', version: 7, traces: true, runtime: false },
    ]);

    // Push an updated local RemoteState -> delivered immediately to renderer watchLive!
    const updatedLocalState = makeSampleRemoteState({
      active: { ...initialState.active, status: 'reconnecting', error: 'Wi-Fi switching' },
    });
    bridge.pushLocalRemoteState(updatedLocalState);

    await waitFor(() => receivedEvents.length >= 3, 3_000, 'pushed local remote state');
    expect(receivedEvents[2]).toEqual({ type: 'remote', state: updatedLocalState });
  });

  it('fails fast in-flight remote calls on WS drop, keeps rendererPort & /api/remote/* alive while down, and reconnects automatically', async () => {
    const deviceToken = 'reconnect-token';
    let slowCallStarted = false;

    const studio = await createMockStudioRpcServer(deviceToken, {
      callHandler: async (call, signal) => {
        if (call.path === '/api/slow-call') {
          slowCallStarted = true;
          return await new Promise<ApiResponse>((resolve) => {
            signal?.addEventListener('abort', () => {
              resolve({ ok: false, code: 'E_UNAVAILABLE', status: 503, message: 'aborted' });
            });
          });
        }
        return { ok: true, status: 200, body: { ok: true, path: call.path } };
      },
    });

    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    const statuses: RemoteControlBridgeStatusUpdate[] = [];
    let reconnectedCount = 0;
    let clientPortWentDown = false;

    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async (call) => ({
        ok: true,
        status: 200,
        body: { localOfflineSafe: true, path: call.path },
      }),
      reconnectBaseMs: 30,
      reconnectMaxMs: 120,
      wsOptions: NO_KEEPALIVE,
      onStatus: (s) => statuses.push(s),
      onReconnected: () => {
        reconnectedCount += 1;
      },
    });
    cleanups.push(() => bridge.stop());

    const client = createRpcClient(bindEventTargetPort(channel.port1), {
      onDown: () => {
        clientPortWentDown = true;
      },
    });
    cleanups.push(() => client.close());

    await bridge.start();

    const liveEvents: unknown[] = [];
    const unsub = client.watchLive((ev) => liveEvents.push(ev));
    cleanups.push(unsub);
    await waitFor(() => studio.liveListeners.size === 1, 3_000, 'initial watch registered');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    // Start a slow remote call that will stay in-flight when the WS drops.
    const slowPromise = client.call({ method: 'POST', path: '/api/slow-call' });
    await waitFor(() => slowCallStarted, 3_000, 'slow call reaching Mac Studio');

    // Simulate Mac Studio going offline & dropping the WebSocket.
    studio.setAcceptUpgrades(false);
    studio.dropAllClients();

    // 1. In-flight remote mutation (POST) fails fast with 504 E_TIMEOUT (uncertain outcome)!
    const slowRes = await slowPromise;
    expect(slowRes).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      message: 'Connection interrupted while this request was in flight. Check whether it already ran before retrying.',
    });

    // 2. rendererPort MUST NOT be closed!
    expect(clientPortWentDown).toBe(false);
    expect(statuses.some((s) => s.status === 'reconnecting')).toBe(true);

    // 3. New remote call while disconnected fails fast with 503 E_UNAVAILABLE!
    const offlineRemoteRes = await client.call({ method: 'GET', path: '/api/models' });
    expect(offlineRemoteRes).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Disconnected from remote host.',
    });

    // 4. Local `/api/remote/*` STILL succeeds while offline so user can click "Back to This Mac"!
    const localWhileDown = await client.call({
      method: 'POST',
      path: '/api/remote/connect',
      body: { mode: 'local' },
    });
    expect(localWhileDown).toEqual({
      ok: true,
      status: 200,
      body: { localOfflineSafe: true, path: '/api/remote/connect' },
    });

    // 5. Local pushLocalRemoteState STILL delivers to renderer while offline!
    const reconnectingState = makeSampleRemoteState({
      active: { ...makeSampleRemoteState().active, status: 'reconnecting', pqGroup: null },
    });
    bridge.pushLocalRemoteState(reconnectingState);
    await waitFor(() => liveEvents.length >= 1, 3_000, 'local state while reconnecting');
    expect(liveEvents[0]).toEqual({ type: 'remote', state: reconnectingState });

    // A retry while Mac Studio is still offline fails and backs off from 30 ms to 60 ms.
    await vi.advanceTimersByTimeAsync(30);
    await waitFor(
      () => statuses.filter((s) => s.status === 'reconnecting').length === 2,
      3_000,
      'the offline retry to fail',
    );
    expect(reconnectedCount).toBe(0);

    // 6. Bring Mac Studio back online -> bridge auto-reconnects, calls onReconnected, replays watch!
    studio.setAcceptUpgrades(true);
    await vi.advanceTimersByTimeAsync(60);
    await waitFor(() => reconnectedCount >= 1, 3_000, 'automatic reconnect');
    expect(statuses.at(-1)).toEqual({ status: 'connected', pqGroup: PQ_TLS_GROUP, error: null });

    const recoveredCall = await client.call({ method: 'GET', path: '/api/models' });
    expect(recoveredCall).toEqual({ ok: true, status: 200, body: { ok: true, path: '/api/models' } });

    // Existing watchLive should have been replayed automatically on the new WS!
    await waitFor(() => studio.liveListeners.size === 1, 3_000, 'replayed watch on new WS');
    studio.emitRemoteLiveEvent({ type: 'data', version: 99, traces: false, runtime: true });
    await waitFor(
      () => liveEvents.some((ev) => (ev as { type?: string; version?: number }).version === 99),
      3_000,
      'post-reconnect remote live event',
    );
  });

  it('supports attachRendererPort() hot-swap without RPC ID collisions and replays cached local RemoteState', async () => {
    const deviceToken = 'port-swap-token';
    const studio = await createMockStudioRpcServer(deviceToken);
    const initialState = makeSampleRemoteState();

    const ch1 = new MessageChannel();
    const ch2 = new MessageChannel();
    cleanups.push(() => {
      ch1.port1.close();
      ch1.port2.close();
      ch2.port1.close();
      ch2.port2.close();
    });

    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(ch1.port2),
      handleLocalRemoteCall: async (call) => ({ ok: true, status: 200, body: { local: call.path } }),
      initialLocalRemoteState: initialState,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => bridge.stop());

    const client1 = createRpcClient(bindEventTargetPort(ch1.port1));
    cleanups.push(() => client1.close());
    await bridge.start();

    const r1 = await client1.call({ method: 'GET', path: '/api/gen1' });
    expect(r1.ok).toBe(true);

    // Hot-swap renderer port (simulating window reload / reconnect generation swap)
    bridge.attachRendererPort(bindEventTargetPort(ch2.port2));
    const client2 = createRpcClient(bindEventTargetPort(ch2.port1));
    cleanups.push(() => client2.close());

    const eventsGen2: unknown[] = [];
    const unsub2 = client2.watchLive((ev) => eventsGen2.push(ev));
    cleanups.push(unsub2);

    const r2 = await client2.call({ method: 'GET', path: '/api/gen2' });
    expect(r2).toEqual({
      ok: true,
      status: 200,
      body: { echoedBy: 'mac-studio', method: 'GET', path: '/api/gen2' },
    });

    await waitFor(() => eventsGen2.length >= 1, 3_000, 'cached remote state on new port');
    expect(eventsGen2[0]).toEqual({ type: 'remote', state: initialState });
  });

  it('rejects remote server with wrong cert pin and NEVER sends deviceToken', async () => {
    const realIdentity = await createHostIdentity('Real Studio Control');
    const rogueIdentity = await createHostIdentity('Rogue Studio Control');
    const secretToken = 'control-secret-must-never-leak';
    let rogueDecryptedBytes = 0;

    const rogueServer = tls.createServer(createPqTlsServerOptions(rogueIdentity), (socket) => {
      socket.on('data', (chunk: Buffer) => {
        rogueDecryptedBytes += chunk.length;
      });
      socket.on('error', () => {});
    });
    const rogueConnections = trackConnections(rogueServer);
    const roguePort = await listenServer(rogueServer);

    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    const statuses: RemoteControlBridgeStatusUpdate[] = [];
    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: roguePort,
      certFingerprint256: realIdentity.certFingerprint256,
      deviceToken: secretToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async () => ({ ok: true, status: 200, body: {} }),
      wsOptions: NO_KEEPALIVE,
      onStatus: (s) => statuses.push(s),
    });
    cleanups.push(() => bridge.stop());

    await expect(bridge.start()).rejects.toThrow(/fingerprint/i);
    await waitFor(
      () => rogueConnections.opened > 0 && rogueConnections.closed === rogueConnections.opened,
      3_000,
      'the rogue server to see every connection close',
    );

    expect(rogueDecryptedBytes).toBe(0);
    expect(statuses.at(-1)?.status).toBe('error');
    expect(statuses.at(-1)?.pqGroup).toBeNull();
  });

  it('re-points to a new address with updateAddress() + reconnectNow()', async () => {
    const sharedIdentity = await createHostIdentity('Mac Studio Roaming');
    const deviceToken = 'roaming-control-token';

    const studioA = await createMockStudioRpcServer(deviceToken, {
      identity: sharedIdentity,
      callHandler: async () => ({ ok: true, status: 200, body: { server: 'studio-A' } }),
    });
    const studioB = await createMockStudioRpcServer(deviceToken, {
      identity: sharedIdentity,
      callHandler: async () => ({ ok: true, status: 200, body: { server: 'studio-B' } }),
    });

    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    let reconnected = false;
    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studioA.port,
      certFingerprint256: sharedIdentity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async () => ({ ok: true, status: 200, body: {} }),
      wsOptions: NO_KEEPALIVE,
      onReconnected: () => {
        reconnected = true;
      },
    });
    cleanups.push(() => bridge.stop());

    const client = createRpcClient(bindEventTargetPort(channel.port1));
    cleanups.push(() => client.close());

    await bridge.start();
    const resA = await client.call({ method: 'GET', path: '/api/id' });
    expect(resA).toEqual({ ok: true, status: 200, body: { server: 'studio-A' } });

    bridge.updateAddress('127.0.0.1', studioB.port);
    bridge.reconnectNow();
    await waitFor(() => reconnected, 3_000, 'reconnect to studio B');

    const resB = await client.call({ method: 'GET', path: '/api/id' });
    expect(resB).toEqual({ ok: true, status: 200, body: { server: 'studio-B' } });
  });

  it('Round-3 Fix 4: reports uncertain-outcome message for in-flight mutations when stop() interrupts them, while keeping GET disconnect message', async () => {
    const deviceToken = 'stop-mid-mutation-token';
    const reachedPaths: string[] = [];
    const studio = await createMockStudioRpcServer(deviceToken, {
      callHandler: async (call) => {
        reachedPaths.push(`${call.method} ${call.path}`);
        // Hold all three calls open until bridge.stop() tears down the connection.
        return await new Promise<ApiResponse>(() => {});
      },
    });

    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async () => ({ ok: true, status: 200, body: {} }),
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => bridge.stop());

    const client = createRpcClient(bindEventTargetPort(channel.port1));
    cleanups.push(() => client.close());

    await bridge.start();

    const getPromise = client.call({ method: 'GET', path: '/api/models' });
    const postPromise = client.call({ method: 'POST', path: '/api/downloads', body: { repo: 'test/model' } });
    const deletePromise = client.call({ method: 'DELETE', path: '/api/models/old' });

    await waitFor(() => reachedPaths.length === 3, 3_000, 'all three in-flight calls reached studio');

    // Deliberate switch / stop while GET, POST, and DELETE are all in flight.
    bridge.stop();

    const [getRes, postRes, deleteRes] = await Promise.all([getPromise, postPromise, deletePromise]);
    expect(getRes).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Disconnected from remote host.',
    });
    expect(postRes).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      message: 'Switched hosts while this request was in flight. Check whether it already ran before retrying.',
    });
    expect(deleteRes).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      message: 'Switched hosts while this request was in flight. Check whether it already ran before retrying.',
    });
  });

  it('Round-4 Fix 5: fails in-flight POST with 504 E_TIMEOUT on WS drop while in-flight GET and never-forwarded calls return 503 E_UNAVAILABLE', async () => {
    const deviceToken = 'ws-drop-mutation-code-token';
    const reachedPaths: string[] = [];
    const studio = await createMockStudioRpcServer(deviceToken, {
      callHandler: async (call) => {
        reachedPaths.push(`${call.method} ${call.path}`);
        return await new Promise<ApiResponse>(() => {});
      },
    });

    const channel = new MessageChannel();
    cleanups.push(() => {
      channel.port1.close();
      channel.port2.close();
    });

    const bridge = createRemoteControlBridge({
      host: '127.0.0.1',
      port: studio.port,
      certFingerprint256: studio.identity.certFingerprint256,
      deviceToken,
      rendererPort: bindEventTargetPort(channel.port2),
      handleLocalRemoteCall: async () => ({ ok: true, status: 200, body: {} }),
      reconnectBaseMs: 5_000,
      reconnectMaxMs: 5_000,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => bridge.stop());

    const client = createRpcClient(bindEventTargetPort(channel.port1));
    cleanups.push(() => client.close());

    await bridge.start();

    const inFlightGet = client.call({ method: 'GET', path: '/api/models' });
    const inFlightPost = client.call({ method: 'POST', path: '/api/downloads', body: { repo: 'org/model' } });
    const inFlightPut = client.call({ method: 'PUT', path: '/api/settings', body: { theme: 'dark' } });

    await waitFor(() => reachedPaths.length === 3, 3_000, 'all three calls reached studio before WS drop');

    // Unexpected WebSocket drop while GET, POST, and PUT are all in flight.
    studio.setAcceptUpgrades(false);
    studio.dropAllClients();

    const [getRes, postRes, putRes] = await Promise.all([inFlightGet, inFlightPost, inFlightPut]);
    expect(getRes).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Disconnected from remote host.',
    });
    expect(postRes).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      message: 'Connection interrupted while this request was in flight. Check whether it already ran before retrying.',
    });
    expect(putRes).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      message: 'Connection interrupted while this request was in flight. Check whether it already ran before retrying.',
    });

    // A POST issued while already disconnected (never forwarded) MUST return 503 E_UNAVAILABLE!
    const neverForwardedPost = await client.call({
      method: 'POST',
      path: '/api/downloads',
      body: { repo: 'org/model' },
    });
    expect(neverForwardedPost).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Disconnected from remote host.',
    });
  });
});

// ===========================================================================
// Mode 2: Remote Engine Telemetry (`fetchEngineLive` & `fetchEngineSeries`)
// ===========================================================================

describe('Mode 2: RemoteEngineProxy telemetry (fetchEngineLive & fetchEngineSeries)', () => {
  it('fetches live + series from a Portato host over PQ TLS, falls back on 404, and handles offline/errors', async () => {
    const identity = await createHostIdentity('Mac Studio Telemetry');
    const deviceToken = 'telemetry-device-token-123';

    let mode: 'full' | 'legacy-404' | 'unauthorized' | 'server-503' = 'full';
    const seenPaths: string[] = [];

    const hostLivePayload = {
      now: 1_700_000_050_000,
      status: 'running',
      supervisor: { state: 'running', pid: 7777 },
      processes: [
        {
          pid: 7777,
          startedAt: 1_700_000_000_000,
          ts: 1_700_000_049_500,
          intervalMs: 1000,
          host: 'desktop',
          version: '1.2.3',
          port: 8080,
          status: 'running',
          ageMs: 500,
          formFactor: 'desktop',
          persistPagedCache: true,
          coldCapture: null,
          health: 'ok',
          mem: {
            active: 8_000_000_000,
            peak: 9_000_000_000,
            cache: 1_000_000_000,
            wiredLimit: 96_000_000_000,
            rss: 8_500_000_000,
          },
          governor: null,
          work: { ms: { loading: 0, waiting: 0, prepare: 5, prefill: 120, decode: 900, running: 0 } },
          rates: { windowMs: 10_000, outputTps: 74.2, prefillTps: 1500 },
          loading: [],
          counters: { ok: 5, error: 0, cancelled: 0, outputTokens: 1024, loads: 1, rejected: 0 },
          models: [],
          turns: [
            {
              traceId: 't1',
              model: 'qwen3-32b',
              startedAt: 1_700_000_049_000,
              stream: true,
              clientSession: 'leaked-session',
            },
          ],
        },
      ],
    };

    const hostSeriesPayload = {
      range: { from: 1_700_000_000_000, to: 1_700_000_060_000 },
      bucketMs: 5_000,
      points: [
        {
          t: 1_700_000_000_000,
          samples: 5,
          memActiveAvg: 8_000_000_000,
          memActiveMax: 8_200_000_000,
          memPeakMax: 9_000_000_000,
          memCacheAvg: 1_000_000_000,
          rssMax: 8_500_000_000,
          inFlightAvg: 1,
          inFlightMax: 2,
          queuedMax: 0,
          busyMs: 1000,
          okTurns: 2,
          errorTurns: 0,
          cancelledTurns: 0,
          outTokens: 128,
          rejected: 0,
          phaseMs: { loading: 0, waiting: 0, prepare: 5, prefill: 120, decode: 875, running: 0 },
          rateOutTokens: 126,
          rateOutMs: 875,
          ratePrefillTokens: 512,
          ratePrefillMs: 120,
        },
      ],
      procs: [],
      loads: [],
      sched: [],
    };

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      const pq = verifyPqServerSocket(req.socket as tls.TLSSocket);
      if (!pq.ok) {
        res.writeHead(426);
        res.end();
        return;
      }
      seenPaths.push(req.url ?? '');
      if (req.headers.authorization !== `Bearer ${deviceToken}`) {
        res.writeHead(401, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Unauthorized' } }));
        return;
      }
      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            status: 'ok',
            uptimeMs: 60_000,
            pid: 5555,
            models: { resident: ['qwen3-32b-4bit'], count: 1 },
            work: { inFlight: 2, drainPending: false, releasePending: false, writerActive: false, waitingWriters: 0 },
            queue: { depth: 1, limit: 8, saturated: false },
            lastLoad: {
              label: 'qwen3-32b-4bit',
              startedAt: 1_700_000_000_000,
              finishedAt: 1_700_000_002_500,
              ok: true,
              error: null,
            },
            kv: { 'qwen3-32b-4bit': { maximum_context_tokens: 32768 } },
          }),
        );
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            object: 'list',
            data: [{ id: 'qwen3-32b-4bit', model_family: 'qwen3', supports_images: true }],
          }),
        );
        return;
      }
      if (req.url === '/remote/engine/live') {
        if (mode === 'legacy-404') {
          res.writeHead(404, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'not_found' }));
          return;
        }
        if (mode === 'unauthorized') {
          res.writeHead(401, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'unauthorized' }));
          return;
        }
        if (mode === 'server-503') {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'unavailable' }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(hostLivePayload));
        return;
      }
      if (req.url?.startsWith('/remote/engine/series?')) {
        if (mode === 'legacy-404') {
          res.writeHead(404, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'not_found' }));
          return;
        }
        if (mode === 'server-503') {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'Telemetry DB unavailable' } }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(hostSeriesPayload));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(server);
    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async () => async () => {},
      healthIntervalMs: 0,
      probeTimeoutMs: 2_000,
    });
    cleanups.push(() => proxy.stop());

    await proxy.start();

    // 1. Full Portato host live + series over PQ TLS.
    const live = await proxy.fetchEngineLive();
    expect(live.status).toBe('running');
    expect(live.supervisor).toBeNull();
    expect(live.processes).toHaveLength(1);
    expect(live.processes[0]?.pid).toBe(7777);
    expect(live.processes[0]?.turns[0]?.clientSession).toBeNull();

    const series = await proxy.fetchEngineSeries({
      from: 1_700_000_000_000,
      to: 1_700_000_060_000,
      bucketMs: 5_000,
    });
    expect(series).toEqual(hostSeriesPayload);

    // 2. Older Portato host (404) falls back to synthesized RuntimeLive from /health and empty RuntimeSeries.
    mode = 'legacy-404';
    const fallbackLive = await proxy.fetchEngineLive();
    expect(fallbackLive.status).toBe('running');
    expect(fallbackLive.supervisor).toBeNull();
    expect(fallbackLive.processes).toHaveLength(1);
    expect(fallbackLive.processes[0]?.pid).toBe(5555);
    expect(fallbackLive.processes[0]?.models).toEqual([
      {
        name: 'qwen3-32b-4bit',
        modelType: 'qwen3',
        ctxWindow: 32768,
        paged: false,
        maxConcurrent: 1,
        loadedAt: 1_700_000_002_500,
        loadMs: 2500,
        inFlight: 2,
        queued: 1,
        queueLimit: 8,
        pool: null,
        experts: null,
        images: true,
      },
    ]);

    const fallbackSeries = await proxy.fetchEngineSeries({
      from: 1_700_000_000_000,
      to: 1_700_000_060_000,
      bucketMs: 5_000,
    });
    expect(fallbackSeries).toEqual({
      range: { from: 1_700_000_000_000, to: 1_700_000_060_000 },
      bucketMs: 5_000,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    });

    // 3. 401/503 returns unresponsive for live and throws Error for series.
    mode = 'unauthorized';
    const unauthLive = await proxy.fetchEngineLive();
    expect(unauthLive.status).toBe('unresponsive');
    expect(unauthLive.supervisor).toBeNull();
    expect(unauthLive.processes).toEqual([]);

    mode = 'server-503';
    await expect(
      proxy.fetchEngineSeries({ from: 1_700_000_000_000, to: 1_700_000_060_000, bucketMs: 5_000 }),
    ).rejects.toThrow(/Telemetry DB unavailable/);

    // 4. Offline server -> live returns unresponsive, series throws.
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections();
    });
    const offlineLive = await proxy.fetchEngineLive();
    expect(offlineLive.status).toBe('unresponsive');
    expect(offlineLive.processes).toEqual([]);
    await expect(
      proxy.fetchEngineSeries({ from: 1_700_000_000_000, to: 1_700_000_060_000, bucketMs: 5_000 }),
    ).rejects.toThrow();
  });

  it('synthesizes RuntimeLive from ServerHealth + cached models for standalone mlx-serve and returns empty RuntimeSeries immediately', async () => {
    let healthStatus: 'ok' | 'loading' | 'error' = 'ok';
    let includeScheduler = true;
    const seenUrls: string[] = [];

    const mlxServe = http.createServer((req, res) => {
      seenUrls.push(req.url ?? '');
      if (req.url === '/health') {
        // Test /health -> /v1/health fallback too
        res.writeHead(404);
        res.end();
        return;
      }
      if (req.url === '/v1/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            status: healthStatus,
            uptimeMs: 120_000,
            pid: 9876,
            models: { resident: ['qwen3-8b', 'gemma3-4b'], count: 2 },
            work: { inFlight: 3, drainPending: false, releasePending: false, writerActive: false, waitingWriters: 0 },
            queue: { depth: 2, limit: 16, saturated: false },
            lastLoad: null,
            kv: {
              'qwen3-8b': { maximum_context_tokens: 65536, format: 'int8' },
              'gemma3-4b': { maximum_context_tokens: 8192, format: 'bf16' },
            },
            memory_governor: {
              limit: 32_000_000_000,
              charged: 12_000_000_000,
              headroom: 20_000_000_000,
              pressure: 'warning',
              denied_reservations: 4,
              host: {
                measured: true,
                available: 48_000_000_000,
                spare: 14_000_000_000,
                spare_reserve: 4_000_000_000,
                headroom: 10_000_000_000,
                system_pressure: 'normal',
                growth_allowed: true,
              },
              counters: {
                publications_refused: 2,
                metal_out_of_memory: 1,
              },
              dflash2_states: {
                disk_state_publications: 7,
              },
              scheduler: includeScheduler
                ? [
                    {
                      model: 'qwen3-8b',
                      model_id: 1,
                      queued: 1,
                      waiting_resources: 0,
                      waiting_prefix: 0,
                      prefilling: 1,
                      decoding: 1,
                    },
                    {
                      model: 'gemma3-4b',
                      model_id: 2,
                      queued: 0,
                      waiting_resources: 0,
                      waiting_prefix: 0,
                      prefilling: 0,
                      decoding: 1,
                    },
                  ]
                : [],
            },
          }),
        );
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            object: 'list',
            data: [
              { id: 'qwen3-8b', model_family: 'qwen3', supports_images: false },
              { id: 'gemma3-4b', model_family: 'gemma3', supports_images: true },
            ],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(mlxServe);
    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'mlx-serve',
        hostId: 'standalone-serve',
        hostName: 'Lab Box',
        baseUrl: `http://127.0.0.1:${String(port)}`,
        token: 'serve-token',
      },
      publishEndpoint: async () => async () => {},
      healthIntervalMs: 0,
      probeTimeoutMs: 2_000,
    });
    cleanups.push(() => proxy.stop());

    await proxy.start();

    // 1. With per-model scheduler entries + governor populated.
    const live = await proxy.fetchEngineLive();
    expect(live.status).toBe('running');
    expect(live.supervisor).toBeNull();
    expect(live.processes).toHaveLength(1);
    const proc = live.processes[0]!;
    expect(proc.pid).toBe(9876);
    expect(proc.host).toBe('serve');
    expect(proc.port).toBe(port);
    expect(proc.status).toBe('running');
    expect(proc.ageMs).toBe(0);
    expect(proc.health).toBe('ok');
    expect(proc.mem).toEqual({
      active: 12_000_000_000,
      peak: 12_000_000_000,
      cache: 0,
      wiredLimit: 32_000_000_000,
      rss: 0,
    });
    expect(proc.governor).toEqual({
      pressure: 'warning',
      hostPressure: 'normal',
      growthAllowed: true,
      hostSpareBytes: 14_000_000_000,
      hostSpareReserveBytes: 4_000_000_000,
      hostHeadroomBytes: 10_000_000_000,
      publicationsRefused: 2,
      diskStatePublications: 7,
      deniedReservations: 4,
      metalOutOfMemory: 1,
    });
    expect(proc.models).toEqual([
      {
        name: 'qwen3-8b',
        modelType: 'qwen3',
        ctxWindow: 65536,
        paged: false,
        maxConcurrent: 1,
        loadedAt: null,
        loadMs: null,
        inFlight: 2,
        queued: 1,
        queueLimit: 16,
        pool: null,
        experts: null,
        images: false,
      },
      {
        name: 'gemma3-4b',
        modelType: 'gemma3',
        ctxWindow: 8192,
        paged: false,
        maxConcurrent: 1,
        loadedAt: null,
        loadMs: null,
        inFlight: 1,
        queued: 0,
        queueLimit: 16,
        pool: null,
        experts: null,
        images: true,
      },
    ]);
    expect(proc.turns).toEqual([]);

    // 2. Without scheduler attribution, work.inFlight & queue.depth attribute to the first resident model.
    includeScheduler = false;
    healthStatus = 'loading';
    const loadingLive = await proxy.fetchEngineLive();
    expect(loadingLive.status).toBe('loading');
    expect(loadingLive.processes[0]?.health).toBe('loading');
    expect(loadingLive.processes[0]?.models[0]?.inFlight).toBe(3);
    expect(loadingLive.processes[0]?.models[0]?.queued).toBe(2);
    expect(loadingLive.processes[0]?.models[1]?.inFlight).toBe(0);
    expect(loadingLive.processes[0]?.models[1]?.queued).toBe(0);

    // 3. Health error maps to RuntimeLive.status === 'failed'.
    healthStatus = 'error';
    const failedLive = await proxy.fetchEngineLive();
    expect(failedLive.status).toBe('failed');
    expect(failedLive.processes[0]?.health).toBe('error');

    // 4. fetchEngineSeries returns empty series immediately without hitting upstream!
    const urlsBeforeSeries = seenUrls.length;
    const series = await proxy.fetchEngineSeries({ from: 1_000, to: 61_000, bucketMs: 5_000 });
    expect(series).toEqual({
      range: { from: 1_000, to: 61_000 },
      bucketMs: 5_000,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    });
    expect(seenUrls.length).toBe(urlsBeforeSeries);
  });

  it('rejects malformed, mismatched-range/bucketMs, and oversized RuntimeSeries payloads from a Portato host', async () => {
    const identity = await createHostIdentity('Mac Studio Malformed Series');
    const deviceToken = 'series-bounds-device-token';
    let livePayload: unknown = { now: 1_700_000_050_000, status: 'stopped', supervisor: null, processes: [] };
    let seriesPayload: unknown = {};

    const server = https.createServer(createPqTlsServerOptions(identity), (req, res) => {
      const pq = verifyPqServerSocket(req.socket as tls.TLSSocket);
      if (!pq.ok) {
        res.writeHead(426);
        res.end();
        return;
      }
      if (req.headers.authorization !== `Bearer ${deviceToken}`) {
        res.writeHead(401);
        res.end();
        return;
      }
      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [] }));
        return;
      }
      if (req.url === '/remote/engine/live') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(livePayload));
        return;
      }
      if (req.url?.startsWith('/remote/engine/series?')) {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(seriesPayload));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const port = await listenServer(server);
    const proxy = createRemoteEngineProxy({
      target: {
        kind: 'portato',
        hostId: identity.hostId,
        hostName: 'Mac Studio',
        host: '127.0.0.1',
        port,
        certFingerprint256: identity.certFingerprint256,
        deviceToken,
      },
      publishEndpoint: async () => async () => {},
      healthIntervalMs: 0,
      probeTimeoutMs: 2_000,
    });
    cleanups.push(() => proxy.stop());
    await proxy.start();

    const query = { from: 1_700_000_000_000, to: 1_700_000_060_000, bucketMs: 5_000 };

    // 1. Out-of-bounds query rejected locally before making any request.
    await expect(proxy.fetchEngineSeries({ from: 0, to: 1_000_000_000_000, bucketMs: 1 })).rejects.toThrow(
      /at most 2000 buckets/i,
    );
    await expect(proxy.fetchEngineSeries({ from: 5_000, to: 1_000, bucketMs: 1_000 })).rejects.toThrow(
      /Invalid engine series query/i,
    );

    // 2. Mismatched range/bucketMs (renderer DoS vector: 0..1e12 with bucketMs=1).
    seriesPayload = {
      range: { from: 0, to: 1_000_000_000_000 },
      bucketMs: 1,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/does not match requested query/i);

    // Mismatched range.from only.
    seriesPayload = {
      range: { from: query.from - 5_000, to: query.to },
      bucketMs: query.bucketMs,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/does not match requested query/i);

    // Mismatched range.to only.
    seriesPayload = {
      range: { from: query.from, to: query.to + 5_000 },
      bucketMs: query.bucketMs,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/does not match requested query/i);

    // Mismatched bucketMs only.
    seriesPayload = {
      range: { from: query.from, to: query.to },
      bucketMs: 15_000,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/does not match requested query/i);

    // 3. Oversized arrays rejected cleanly.
    const validBase = {
      range: { from: query.from, to: query.to },
      bucketMs: query.bucketMs,
      points: [] as unknown[],
      procs: [] as unknown[],
      loads: [] as unknown[],
      sched: [] as unknown[],
    };

    seriesPayload = { ...validBase, points: Array.from({ length: 2002 }, () => ({})) };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/points.*exceeds limit/i);

    seriesPayload = { ...validBase, procs: Array.from({ length: 501 }, () => ({})) };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/procs.*exceeds limit/i);

    seriesPayload = { ...validBase, loads: Array.from({ length: 5001 }, () => ({})) };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/loads.*exceeds limit/i);

    seriesPayload = { ...validBase, sched: Array.from({ length: 501 }, () => ({})) };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/sched.*exceeds limit/i);

    const samplePoint = {
      t: query.from,
      samples: 1,
      memActiveAvg: 100,
      memActiveMax: 100,
      memPeakMax: 200,
      memCacheAvg: 10,
      rssMax: 150,
      inFlightAvg: 0,
      inFlightMax: 1,
      queuedMax: 0,
      busyMs: 100,
      okTurns: 1,
      errorTurns: 0,
      cancelledTurns: 0,
      outTokens: 10,
      rejected: 0,
      phaseMs: { loading: 0, waiting: 0, prepare: 1, prefill: 10, decode: 89, running: 0 },
      rateOutTokens: 9,
      rateOutMs: 89,
      ratePrefillTokens: 256,
      ratePrefillMs: 10,
    };
    const sampleProc = {
      procKey: 'proc-1',
      pid: 1234,
      startedAt: query.from - 10_000,
      host: 'desktop',
      version: '0.1.0',
      port: 8080,
      chip: 'Apple M4',
      wiredLimitBytes: 64_000_000_000,
      totalMemBytes: 128_000_000_000,
      firstTs: query.from,
      lastTs: query.to,
      exitTs: null,
    };
    const sampleLoad = {
      ts: query.from,
      procKey: 'proc-1',
      model: 'qwen3-8b',
      modelType: 'qwen3',
      capability: 'chat',
      ms: 500,
      ok: true,
    };
    const sampleSchedSnap = {
      ts: query.from,
      blockCapacity: 100,
      allocatedBlocks: 10,
      freeBlocks: 90,
      reclaimableBlocks: 5,
      watermarkBlocks: 20,
      reservedBlocks: 0,
      memoryCapacityBytes: 1_000_000,
      maxBatchOccupancy: 2,
      turns: 4,
    };
    const sampleSched = {
      procKey: 'proc-1',
      model: 'qwen3-8b',
      latest: sampleSchedSnap,
      snapshots: [sampleSchedSnap],
      delta: {
        globalSteps: 10,
        admitted: 1,
        completed: 1,
        preemptions: 0,
        preemptionsRecompute: 0,
        preemptionsSsd: 0,
        admissionDeferredBlocks: 0,
        admissionDeferredState: 0,
        rowsAllocEvicted: 0,
        ssdRestoreBytes: 0,
        ssdRestoreWaitMs: 0,
        turns: 1,
        occupancy: [{ occupancy: 1, steps: 10 }],
      },
    };

    // 4. Malformed nested RuntimeSeries entries throw descriptive error.
    seriesPayload = { ...validBase, points: [{ ...samplePoint, phaseMs: null }] };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/malformed runtime series payload/i);

    seriesPayload = { ...validBase, procs: [{ ...sampleProc, procKey: 123 }] };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/malformed runtime series payload/i);

    seriesPayload = { ...validBase, loads: [{ ...sampleLoad, ok: 'yes' }] };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/malformed runtime series payload/i);

    seriesPayload = {
      ...validBase,
      sched: [{ ...sampleSched, delta: { ...sampleSched.delta, occupancy: null } }],
    };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/malformed runtime series payload/i);

    seriesPayload = {
      ...validBase,
      sched: [{ ...sampleSched, latest: { ...sampleSchedSnap, blockCapacity: 'bad' } }],
    };
    await expect(proxy.fetchEngineSeries(query)).rejects.toThrow(/malformed runtime series payload/i);

    // 5. Malformed nested RuntimeLive degrades cleanly to offline unresponsive snapshot.
    const validLiveProc = {
      pid: 1234,
      startedAt: query.from,
      ts: query.to,
      intervalMs: 1000,
      host: 'desktop',
      version: '0.1.0',
      port: 8080,
      status: 'running',
      ageMs: 0,
      formFactor: null,
      persistPagedCache: null,
      coldCapture: null,
      health: 'ok',
      mem: { active: 1, peak: 2, cache: 0, wiredLimit: 10, rss: 2 },
      governor: null,
      work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 } },
      rates: { windowMs: 10_000, outputTps: null, prefillTps: null },
      loading: [],
      counters: { ok: 0, error: 0, cancelled: 0, rejected: 0, outputTokens: 0, loads: 0 },
      models: [],
      turns: [],
    };

    const { models: _omittedModels, ...procMissingModels } = validLiveProc;
    livePayload = { now: query.to, status: 'running', supervisor: null, processes: [procMissingModels] };
    const degradedMissingModels = await proxy.fetchEngineLive();
    expect(degradedMissingModels.status).toBe('unresponsive');
    expect(degradedMissingModels.supervisor).toBeNull();
    expect(degradedMissingModels.processes).toEqual([]);

    livePayload = {
      now: query.to,
      status: 'running',
      supervisor: null,
      processes: [{ ...validLiveProc, work: { ms: { loading: 0 } } }],
    };
    const degradedBadWork = await proxy.fetchEngineLive();
    expect(degradedBadWork.status).toBe('unresponsive');
    expect(degradedBadWork.processes).toEqual([]);

    livePayload = {
      now: query.to,
      status: 'running',
      supervisor: null,
      processes: Array.from({ length: 33 }, () => validLiveProc),
    };
    const degradedTooManyProcs = await proxy.fetchEngineLive();
    expect(degradedTooManyProcs.status).toBe('unresponsive');
    expect(degradedTooManyProcs.processes).toEqual([]);

    // 6. Omitted nullable fields on RuntimeLive (experts/pool/governor/coldCapture/formFactor/persistPagedCache/turns)
    // normalize to explicit `null` (never `undefined`) so Engine UI `!== null` checks never throw!
    const sparseProc = {
      pid: 4444,
      startedAt: query.from,
      ts: query.to,
      intervalMs: 1000,
      host: 'desktop',
      version: '0.1.0',
      port: 8080,
      status: 'running',
      ageMs: 0,
      health: 'ok',
      mem: { active: 1, peak: 2, cache: 0, wiredLimit: 10, rss: 2 },
      work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 } },
      rates: { windowMs: 10_000 },
      loading: [{ model: 'qwen3-8b', startedAt: query.from, phase: 'weights' }],
      counters: { ok: 0, error: 0, cancelled: 0, rejected: 0, outputTokens: 0, loads: 0 },
      models: [
        {
          name: 'qwen3-8b',
          modelType: 'qwen3',
          ctxWindow: 32768,
          paged: false,
          maxConcurrent: 1,
          inFlight: 0,
          queued: 0,
        },
      ],
      turns: [{ traceId: 't-sparse', model: 'qwen3-8b', startedAt: query.from, stream: true }],
    };
    livePayload = { now: query.to, status: 'running', supervisor: null, processes: [sparseProc] };
    const normalizedLive = await proxy.fetchEngineLive();
    expect(normalizedLive.status).toBe('running');
    expect(normalizedLive.supervisor).toBeNull();
    expect(normalizedLive.processes).toHaveLength(1);
    const normProc = normalizedLive.processes[0]!;
    expect(normProc.formFactor).toBeNull();
    expect(normProc.persistPagedCache).toBeNull();
    expect(normProc.coldCapture).toBeNull();
    expect(normProc.governor).toBeNull();
    expect(normProc.rates).toEqual({ windowMs: 10_000, outputTps: null, prefillTps: null });
    expect(normProc.loading).toEqual([
      { model: 'qwen3-8b', startedAt: query.from, phase: 'weights', stepsDone: null, steps: null },
    ]);
    expect(normProc.models).toEqual([
      {
        name: 'qwen3-8b',
        modelType: 'qwen3',
        ctxWindow: 32768,
        paged: false,
        maxConcurrent: 1,
        loadedAt: null,
        loadMs: null,
        inFlight: 0,
        queued: 0,
        queueLimit: null,
        pool: null,
        experts: null,
        images: null,
      },
    ]);
    expect(normProc.turns).toEqual([
      {
        traceId: 't-sparse',
        model: 'qwen3-8b',
        modelId: null,
        ctxWindow: null,
        startedAt: query.from,
        stream: true,
        dispatch: 'start',
        phase: null,
        waitMs: null,
        slotMs: null,
        slotReason: null,
        prepareMs: null,
        prefillElapsedMs: null,
        decodeElapsedMs: null,
        promptTokens: null,
        cachedTokens: null,
        prefillTotal: null,
        prefillDone: null,
        generatedTokens: null,
        clientSession: null,
      },
    ]);

    // 7. Malformed non-null experts / pool / governor / coldCapture / load / turn degrade cleanly to unresponsive!
    const validModelBase = {
      name: 'qwen3-8b',
      modelType: 'qwen3',
      ctxWindow: 32768,
      paged: false,
      maxConcurrent: 1,
      loadedAt: null,
      loadMs: null,
      inFlight: 0,
      queued: 0,
      queueLimit: null,
      pool: null,
      experts: null,
      images: null,
    };
    const malformedLiveProcs: unknown[] = [
      { ...validLiveProc, models: [{ ...validModelBase, experts: { inMemory: 'bad' } }] },
      { ...validLiveProc, models: [{ ...validModelBase, pool: {} }] },
      { ...validLiveProc, governor: {} },
      { ...validLiveProc, coldCapture: { blocks: 'bad', ms: 10 } },
      { ...validLiveProc, loading: [{ model: 'qwen3-8b', startedAt: query.from, phase: 'unknown-phase' }] },
      {
        ...validLiveProc,
        turns: [{ traceId: 't1', model: 'qwen3-8b', startedAt: query.from, stream: true, phase: 'bogus-phase' }],
      },
    ];
    for (const badProc of malformedLiveProcs) {
      livePayload = { now: query.to, status: 'running', supervisor: null, processes: [badProc] };
      const degraded = await proxy.fetchEngineLive();
      expect(degraded.status).toBe('unresponsive');
      expect(degraded.supervisor).toBeNull();
      expect(degraded.processes).toEqual([]);
    }

    // Exact boundary counts with valid entries are accepted.
    seriesPayload = {
      ...validBase,
      points: Array.from({ length: 2001 }, () => samplePoint),
      procs: Array.from({ length: 500 }, () => sampleProc),
      loads: Array.from({ length: 5000 }, () => sampleLoad),
      sched: Array.from({ length: 500 }, () => sampleSched),
    };
    const atLimit = await proxy.fetchEngineSeries(query);
    expect(atLimit.points).toHaveLength(2001);
    expect(atLimit.procs).toHaveLength(500);
    expect(atLimit.loads).toHaveLength(5000);
    expect(atLimit.sched).toHaveLength(500);
  });
});
