import { randomBytes } from 'node:crypto';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import tls from 'node:tls';
import { MessageChannel } from 'node:worker_threads';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { LiveEvent } from '../../dashboard/src/live.js';
import {
  DEFAULT_CLOUDFLARE_STATE,
  isRemoteState,
  type DeviceKind,
  type HostSharingMode,
  type RemoteHostApiRequest,
  type RemoteScope,
  type RemoteState,
  type SavedRemoteHost,
} from '../../dashboard/src/remote/types.js';
import { createRpcClient } from '../../dashboard/src/rpc/client.js';
import { serveRuntimeOverPort, type RpcRuntime } from '../../dashboard/src/rpc/host.js';
import { bindEventTargetPort } from '../../dashboard/src/rpc/port.js';
import {
  cancelRemotePairRequest,
  createRemoteGateway,
  DEVICE_HOST_ID_HEADER,
  DEVICE_NAME_HEADER,
  deviceAuthHeaders,
  fetchRemoteHostInfo,
  openVerifiedPqTlsSocket,
  PAIR_REQUEST_SECRET_HEADER,
  pairWithRemoteHost,
  pingRemoteHost,
  pollRemotePairRequest,
  RemoteGatewayHttpError,
  requestManagedHost,
  requestOverPqTls,
  requestRemotePairing,
  unpairFromRemoteHost,
  type InferenceTarget,
  type RemoteGateway,
  type RemotePairRequestTarget,
} from '../src/remote/gateway.js';
import type { HostControlOutcome, HostEngineOff } from '../src/remote/manage.js';
import {
  computePairingPinProof,
  createPqTlsClientOptions,
  createPqTlsServerOptions,
  loadOrCreateHostIdentity,
  PQ_TLS_GROUP,
  verifyCertBinding,
  verifyPqSocket,
  type HostIdentity,
} from '../src/remote/pq-tls.js';
import { newRelayKey, type RelayEndpoint } from '../src/remote/relay/address.js';
import {
  atomicWritePrivateFile,
  createPlainSecretBox,
  createSafeStorageSecretBox,
  encodePairingCode,
  MAX_OPEN_PAIR_REQUESTS,
  MAX_PAIR_REQUESTS_PER_ADDRESS,
  MAX_PAIR_REQUESTS_TOTAL,
  MAX_PAIRING_ATTEMPTS,
  openRemoteStore,
  PAIR_REQUEST_DENY_COOLDOWN_MS,
  PAIR_REQUEST_RETENTION_MS,
  PAIR_REQUEST_TTL_MS,
  PAIR_REQUEST_WINDOW_MS,
  PAIRING_CODE_PREFIX,
  PAIRING_TTL_MS,
  parsePairingCode,
  type PairingCodePayload,
  type RemoteStore,
  type SecretBox,
} from '../src/remote/store.js';
import { connectWebSocket, createWsRpcPort, type WsOptions } from '../src/remote/ws.js';

const NO_KEEPALIVE: WsOptions = { pingIntervalMs: 0, pongTimeoutMs: 0 };

const tempDirs: string[] = [];
const cleanups: Array<() => Promise<void> | void> = [];

async function makeTempDir(prefix = 'portato-remote-gw-'): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  vi.useRealTimers();
  while (cleanups.length > 0) {
    const fn = cleanups.pop();
    try {
      await fn?.();
    } catch {
      // Ignore cleanup errors for already-closed resources.
    }
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir !== undefined) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

function createXorSecretBox(keyByte = 0x5a, available = true): SecretBox {
  const xor = (buf: Buffer): Buffer => {
    const out = Buffer.allocUnsafe(buf.length);
    for (let i = 0; i < buf.length; i += 1) {
      out[i] = buf[i]! ^ keyByte;
    }
    return out;
  };
  return {
    isAvailable: () => available,
    isOsBacked: () => available,
    encrypt: (plaintext: string) => xor(Buffer.from(plaintext, 'utf8')),
    decrypt: (ciphertext: Buffer) => xor(ciphertext).toString('utf8'),
  };
}

async function startHttpServer(
  handler: http.RequestListener,
): Promise<{ server: http.Server; port: number; url: string }> {
  const server = http.createServer(handler);
  const port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      const addr = server.address();
      if (addr === null || typeof addr === 'string') {
        reject(new Error('Expected TCP address from HTTP server'));
        return;
      }
      resolve(addr.port);
    });
  });
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  );
  return { server, port, url: `http://127.0.0.1:${String(port)}` };
}

async function createHostFixture(opts?: {
  initialMode?: HostSharingMode;
  hostName?: string;
  now?: () => number;
  pairingTtlMs?: number;
  getInferenceTarget?: () => InferenceTarget | null;
  openControlPort?: () => Promise<ReturnType<typeof bindEventTargetPort> | null>;
  getEngineLive?: () => Promise<unknown>;
  getEngineSeries?: (query: { from: number; to: number; bucketMs: number }) => Promise<unknown>;
  onConnectionsChange?: (ids: ReadonlySet<string>, count: number) => void;
  getDeviceKind?: () => DeviceKind;
  getUi?: () => boolean | undefined;
  getRelay?: () => RelayEndpoint | null;
  getEngineState?: () => HostEngineOff;
  callRuntime?: (request: RemoteHostApiRequest, stillAllowed: () => boolean) => Promise<HostControlOutcome>;
  secretBox?: SecretBox;
}): Promise<{
  dir: string;
  identity: HostIdentity;
  store: RemoteStore;
  gateway: RemoteGateway;
  port: number;
  setMode: (mode: HostSharingMode) => void;
  setInferenceTarget: (target: InferenceTarget | null) => void;
}> {
  const dir = await makeTempDir();
  const identity = await loadOrCreateHostIdentity(join(dir, 'identity'), opts?.hostName ?? 'Mac Studio Host');
  const store = await openRemoteStore({
    dir: join(dir, 'store'),
    secretBox: opts?.secretBox ?? createXorSecretBox(),
    now: opts?.now,
    pairingTtlMs: opts?.pairingTtlMs,
    lastSeenDebounceMs: 60_000,
  });

  let mode: HostSharingMode = opts?.initialMode ?? 'control';
  let inferenceTarget: InferenceTarget | null = null;
  const hostName = opts?.hostName ?? 'Mac Studio Host';

  const gateway = createRemoteGateway({
    identity,
    store,
    getMode: () => mode,
    getHostName: () => hostName,
    port: 0,
    host: '127.0.0.1',
    getInferenceTarget: opts?.getInferenceTarget ?? (() => inferenceTarget),
    openControlPort: opts?.openControlPort,
    getEngineLive: opts?.getEngineLive,
    getEngineSeries: opts?.getEngineSeries,
    onConnectionsChange: opts?.onConnectionsChange,
    wsOptions: NO_KEEPALIVE,
    ...(opts?.getDeviceKind !== undefined ? { getDeviceKind: opts.getDeviceKind } : {}),
    ...(opts?.getUi !== undefined ? { getUi: opts.getUi } : {}),
    ...(opts?.getRelay !== undefined ? { getRelay: opts.getRelay } : {}),
    ...(opts?.getEngineState !== undefined ? { getEngineState: opts.getEngineState } : {}),
    ...(opts?.callRuntime !== undefined ? { callRuntime: opts.callRuntime } : {}),
  });

  const { port } = await gateway.start();
  cleanups.push(async () => {
    await gateway.stop();
    await store.flush();
  });

  return {
    dir,
    identity,
    store,
    gateway,
    port,
    setMode: (next: HostSharingMode) => {
      mode = next;
    },
    setInferenceTarget: (target: InferenceTarget | null) => {
      inferenceTarget = target;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Store, Pairing Code Codec & SecretBox Persistence
// ---------------------------------------------------------------------------

describe('RemoteStore, pairing code codec, and SecretBox persistence', () => {
  it('round-trips pairing codes and rejects malformed inputs without throwing', () => {
    const payload: PairingCodePayload = {
      version: 1,
      hostId: 'a'.repeat(32),
      hostName: 'Mac Studio Ultra',
      addresses: ['192.168.1.42', 'fd00::42'],
      port: 8443,
      certFingerprint256: `${'AB:'.repeat(31)}CD`,
      shortCode: 'a1b2-c3d4',
      pin: '048291',
      scope: 'control',
      expiresAt: Date.now() + PAIRING_TTL_MS,
    };

    const encoded = encodePairingCode(payload);
    expect(encoded.startsWith(PAIRING_CODE_PREFIX)).toBe(true);

    const parsed = parsePairingCode(`  ${encoded}  `);
    expect(parsed).toEqual({
      ...payload,
      shortCode: 'A1B2-C3D4',
    });

    // Reject malformed strings safely.
    expect(parsePairingCode('')).toBeNull();
    expect(parsePairingCode('wrong-prefix:abc')).toBeNull();
    expect(parsePairingCode(`${PAIRING_CODE_PREFIX}not+valid+base64url===`)).toBeNull();
    expect(parsePairingCode(`${PAIRING_CODE_PREFIX}${Buffer.from('not-json').toString('base64url')}`)).toBeNull();
    expect(parsePairingCode(encodePairingCode({ ...payload, port: 0 }))).toBeNull();
    expect(parsePairingCode(encodePairingCode({ ...payload, pin: '12345' }))).toBeNull();
    expect(parsePairingCode(encodePairingCode({ ...payload, certFingerprint256: 'DE:AD' }))).toBeNull();
    expect(parsePairingCode(encodePairingCode({ ...payload, shortCode: 'BAD' }))).toBeNull();
    expect(parsePairingCode(encodePairingCode({ ...payload, scope: 'admin' as RemoteScope }))).toBeNull();
  });

  it('persists config.json and encrypted secrets.json with 0o600 permissions and reloads cleanly', async () => {
    const baseDir = await makeTempDir('portato-store-');
    const storeDir = join(baseDir, 'remote');
    const secretBox = createXorSecretBox(0x73, true);
    const store = await openRemoteStore({ dir: storeDir, secretBox });

    await store.updateHostConfig({
      mode: 'control',
      port: 9443,
      hostName: 'Studio Rack',
      advertiseMdns: false,
    });

    const savedHost: SavedRemoteHost = {
      hostId: 'b'.repeat(32),
      name: 'Studio Rack',
      kind: 'mlx-serve',
      host: '192.168.1.50',
      port: 8080,
      addresses: ['192.168.1.50'],
      baseUrl: 'http://192.168.1.50:8080',
      scope: 'inference',
      pqVerified: false,
      lastConnectedAt: 1700000000000,
      addedAt: 1700000000000,
      tokenLink: null,
    };
    const rawToken = 'super-secret-bearer-token-xyz-987654321';
    await store.upsertSavedHost(savedHost, rawToken);
    await store.setActivePreference({ mode: 'remote-engine', hostId: savedHost.hostId });
    await store.flush();

    // Check file permissions (0o700 dir, 0o600 files on POSIX).
    if (process.platform !== 'win32') {
      const dirMode = (await stat(storeDir)).mode & 0o777;
      const cfgMode = (await stat(join(storeDir, 'config.json'))).mode & 0o777;
      const secMode = (await stat(join(storeDir, 'secrets.json'))).mode & 0o777;
      expect(dirMode).toBe(0o700);
      expect(cfgMode).toBe(0o600);
      expect(secMode).toBe(0o600);
    }

    // Raw plaintext token MUST NOT appear on disk when SecretBox is available.
    const rawSecretsText = await readFile(join(storeDir, 'secrets.json'), 'utf8');
    expect(rawSecretsText).not.toContain(rawToken);
    const parsedSecrets = JSON.parse(rawSecretsText) as {
      version: number;
      tokens: Record<string, { encrypted: boolean; data: string }>;
    };
    expect(parsedSecrets.version).toBe(1);
    expect(parsedSecrets.tokens[savedHost.hostId]?.encrypted).toBe(true);

    // Re-open with same SecretBox and verify full round-trip.
    const reloaded = await openRemoteStore({ dir: storeDir, secretBox });
    expect(reloaded.getHostConfig()).toEqual({
      mode: 'control',
      port: 9443,
      hostName: 'Studio Rack',
      advertiseMdns: false,
    });
    expect(reloaded.getSavedHost(savedHost.hostId)).toEqual(savedHost);
    expect(reloaded.getHostToken(savedHost.hostId)).toBe(rawToken);
    expect(reloaded.getActivePreference()).toEqual({ mode: 'remote-engine', hostId: savedHost.hostId });

    // Re-open with unavailable SecretBox returns null instead of throwing.
    const unavailable = await openRemoteStore({ dir: storeDir, secretBox: createPlainSecretBox() });
    expect(unavailable.getHostToken(savedHost.hostId)).toBeNull();

    // Update DHCP IP address + port via updateHostAddresses.
    const changed = await reloaded.updateHostAddresses(savedHost.hostId, ['192.168.1.99', '192.168.1.100'], 8443);
    expect(changed).toBe(true);
    expect(reloaded.getSavedHost(savedHost.hostId)?.host).toBe('192.168.1.99');
    expect(reloaded.getSavedHost(savedHost.hostId)?.addresses).toEqual(['192.168.1.99', '192.168.1.100']);
    expect(reloaded.getSavedHost(savedHost.hostId)?.port).toBe(8443);
    // Repeated identical update is a no-op.
    expect(await reloaded.updateHostAddresses(savedHost.hostId, ['192.168.1.99', '192.168.1.100'], 8443)).toBe(false);

    // Removing host cleans up saved host, token, and resets activePreference.
    expect(await reloaded.removeSavedHost(savedHost.hostId)).toBe(true);
    expect(reloaded.getSavedHost(savedHost.hostId)).toBeUndefined();
    expect(reloaded.getHostToken(savedHost.hostId)).toBeNull();
    expect(reloaded.getActivePreference()).toEqual({ mode: 'local', hostId: null });

    // Validate `SavedRemoteHost.baseUrl` with dashboard `isRemoteState`.
    const sampleState: RemoteState = {
      available: true,
      isRemoteSession: false,
      deviceKind: 'mac',
      host: {
        mode: 'off',
        running: false,
        port: 8443,
        boundPort: null,
        hostName: 'Host',
        advertiseMdns: true,
        hostId: 'a'.repeat(32),
        addresses: [],
        certFingerprint256: `${'AA:'.repeat(31)}AA`,
        shortCode: '1234-5678',
        pqGroup: PQ_TLS_GROUP,
        identityAlgorithm: 'ML-DSA-65',
        activePairing: null,
        pairRequests: [],
        devices: [],
        activeConnections: 0,
        error: null,
      },
      active: {
        mode: 'local',
        status: 'disconnected',
        hostId: null,
        hostName: null,
        hostAddress: null,
        pqGroup: null,
        error: null,
      },
      discovered: [],
      savedHosts: [savedHost],
      discovering: false,
      outgoingPair: null,
      cloudflare: { ...DEFAULT_CLOUDFLARE_STATE },
    };
    expect(isRemoteState(sampleState)).toBe(true);
  });

  it('supports createPlainSecretBox and createSafeStorageSecretBox adapters', async () => {
    const plain = createPlainSecretBox();
    expect(plain.isAvailable()).toBe(false);
    expect(plain.decrypt(plain.encrypt('hello'))).toBe('hello');

    const safeBox = createSafeStorageSecretBox({
      isEncryptionAvailable: () => true,
      encryptString: (text) => Buffer.from(`enc:${text}`, 'utf8'),
      decryptString: (buf) => buf.toString('utf8').replace(/^enc:/, ''),
    });
    expect(safeBox.isAvailable()).toBe(true);
    expect(safeBox.decrypt(safeBox.encrypt('token-123'))).toBe('token-123');

    // Verify store persists plaintext fallback when SecretBox is unavailable.
    const dir = await makeTempDir('portato-plain-store-');
    const store = await openRemoteStore({ dir, secretBox: plain });
    await store.upsertSavedHost(
      {
        hostId: 'plain-host',
        name: 'Plain Host',
        kind: 'mlx-serve',
        host: '127.0.0.1',
        port: 8080,
        addresses: ['127.0.0.1'],
        scope: 'inference',
        pqVerified: false,
        lastConnectedAt: null,
        addedAt: Date.now(),
        tokenLink: null,
      },
      'plain-token-abc',
    );
    const reopened = await openRemoteStore({ dir, secretBox: plain });
    expect(reopened.getHostToken('plain-host')).toBe('plain-token-abc');
  });
});

// ---------------------------------------------------------------------------
// 2. End-to-End PQ TLS + ML-DSA-65 Pairing & PIN Security
// ---------------------------------------------------------------------------

describe('PQ TLS + ML-DSA-65 pairing flow and PIN security', () => {
  it('completes full PQ TLS (X25519MLKEM768) + ML-DSA-65 info and pairing flow end-to-end', async () => {
    const host = await createHostFixture({ initialMode: 'control', hostName: 'Studio M4 Ultra' });

    // Before opening pairing, /remote/info reports pairingOpen: false and valid ML-DSA-65 binding.
    const infoClosed = await fetchRemoteHostInfo({ host: '127.0.0.1', port: host.port });
    expect(infoClosed.version).toBe(1);
    expect(infoClosed.hostId).toBe(host.identity.hostId);
    expect(infoClosed.name).toBe('Studio M4 Ultra');
    expect(infoClosed.pqGroup).toBe(PQ_TLS_GROUP);
    expect(infoClosed.verifiedPqGroup).toBe(PQ_TLS_GROUP);
    expect(infoClosed.certFingerprint256).toBe(host.identity.certFingerprint256);
    expect(infoClosed.shortCode).toBe(host.identity.shortCode);
    expect(infoClosed.capabilities).toEqual(['inference', 'control']);
    expect(infoClosed.pairingOpen).toBe(false);
    expect(
      verifyCertBinding(
        infoClosed.hostId,
        infoClosed.certFingerprint256,
        infoClosed.identityPubKeyPem,
        infoClosed.certBindingSignature,
      ),
    ).toBe(true);

    // Start pairing on host.
    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Studio M4 Ultra',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    expect(session.pin).toMatch(/^\d{6}$/);

    const parsedCode = parsePairingCode(session.pairingCode);
    expect(parsedCode).not.toBeNull();
    expect(parsedCode?.pin).toBe(session.pin);
    expect(parsedCode?.shortCode).toBe(host.identity.shortCode);

    const infoOpen = await fetchRemoteHostInfo({ host: '127.0.0.1', port: host.port });
    expect(infoOpen.pairingOpen).toBe(true);

    // Pair from client with expectedShortCode and expectedHostId.
    const paired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      scope: 'control',
      expectedShortCode: session.shortCode,
      expectedHostId: host.identity.hostId,
    });

    expect(paired.deviceId).toBeTruthy();
    expect(paired.deviceToken.length).toBeGreaterThanOrEqual(40);
    expect(paired.scope).toBe('control');
    expect(paired.hostId).toBe(host.identity.hostId);
    expect(paired.certFingerprint256).toBe(host.identity.certFingerprint256);
    expect(paired.shortCode).toBe(host.identity.shortCode);
    expect(paired.pqGroup).toBe(PQ_TLS_GROUP);

    // PIN was single-use: active pairing is cleared immediately and reuse fails with 401.
    expect(host.store.getActivePairing()).toBeNull();
    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: session.pin,
        deviceName: 'Replay Attacker',
        expectedShortCode: session.shortCode,
      }),
    ).rejects.toMatchObject({ statusCode: 401 });

    // Authenticated /remote/ping works with both Bearer and x-api-key and updates lastSeenAt.
    const pingRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/ping',
      headers: { Authorization: `Bearer ${paired.deviceToken}` },
      expectedFingerprint256: paired.certFingerprint256,
    });
    expect(pingRes.statusCode).toBe(200);
    expect(JSON.parse(pingRes.body.toString('utf8'))).toEqual({
      ok: true,
      hostId: host.identity.hostId,
      name: 'Studio M4 Ultra',
      scope: 'control',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay: null,
    });

    await host.store.flush();
    const persisted = await openRemoteStore({ dir: join(host.dir, 'store') });
    const devices = persisted.listDevices();
    expect(devices).toHaveLength(1);
    expect(devices[0]?.id).toBe(paired.deviceId);
    expect(devices[0]?.lastSeenAt).not.toBeNull();
  });

  it('rejects wrong PIN (401), locks out after 5 wrong attempts (429), and rejects expired PIN', async () => {
    let clock = 1_700_000_000_000;
    const host = await createHostFixture({
      initialMode: 'control',
      now: () => clock,
      pairingTtlMs: PAIRING_TTL_MS,
    });

    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });

    const wrongPin = session.pin === '000000' ? '999999' : '000000';

    // First 4 wrong attempts return 401.
    for (let attempt = 1; attempt < MAX_PAIRING_ATTEMPTS; attempt += 1) {
      await expect(
        pairWithRemoteHost({
          host: '127.0.0.1',
          port: host.port,
          pin: wrongPin,
          deviceName: `Guesser ${String(attempt)}`,
          expectedShortCode: session.shortCode,
        }),
      ).rejects.toMatchObject({ statusCode: 401 });
      expect(host.store.getActivePairing()).not.toBeNull();
    }

    // 5th wrong attempt returns 429 and clears the active pairing session.
    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: wrongPin,
        deviceName: 'Guesser 5',
        expectedShortCode: session.shortCode,
      }),
    ).rejects.toMatchObject({ statusCode: 429 });
    expect(host.store.getActivePairing()).toBeNull();

    // Even the real PIN fails now that lockout cleared the session.
    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: session.pin,
        deviceName: 'Too Late',
        expectedShortCode: session.shortCode,
      }),
    ).rejects.toMatchObject({ statusCode: 401 });

    // Start a fresh session and expire it via clock advance.
    const expiring = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    clock += PAIRING_TTL_MS + 1;

    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: expiring.pin,
        deviceName: 'Expired Client',
        expectedShortCode: expiring.shortCode,
      }),
    ).rejects.toMatchObject({ statusCode: 401 });
    expect(host.store.getActivePairing()).toBeNull();
  });

  it('aborts pairing BEFORE transmitting PIN when expectedShortCode mismatches, and rejects tampered ML-DSA-65 bindings', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });

    const wrongShortCode = host.identity.shortCode === '0000-0000' ? 'FFFF-FFFF' : '0000-0000';

    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: session.pin,
        deviceName: 'Cautious Client',
        expectedShortCode: wrongShortCode,
      }),
    ).rejects.toThrow(/verification code/i);

    // Crucially, the PIN was never sent to the host, so the session is still unconsumed!
    expect(host.store.getActivePairing()?.pin).toBe(session.pin);

    // Oversized /remote/pair payload (> 16 KiB) is rejected with 413, and invalid JSON with 400.
    const hugeRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'POST',
      path: '/remote/pair',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ pin: session.pin, deviceName: 'x'.repeat(20_000) }),
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(hugeRes.statusCode).toBe(413);

    const badJsonRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'POST',
      path: '/remote/pair',
      headers: { 'content-type': 'application/json' },
      body: '{not-json',
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(badJsonRes.statusCode).toBe(400);

    // Concurrent valid-PIN pairing attempts: strictly one succeeds (single-use atomic consumption).
    const [raceA, raceB] = await Promise.allSettled([
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: session.pin,
        deviceName: 'Racer A',
        expectedShortCode: session.shortCode,
      }),
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: session.pin,
        deviceName: 'Racer B',
        expectedShortCode: session.shortCode,
      }),
    ]);
    const fulfilled = [raceA, raceB].filter((r) => r.status === 'fulfilled');
    const rejected = [raceA, raceB].filter((r) => r.status === 'rejected');
    expect(fulfilled).toHaveLength(1);
    expect(rejected).toHaveLength(1);
    expect((rejected[0] as PromiseRejectedResult).reason).toMatchObject({ statusCode: 401 });

    // Spin up a rogue PQ TLS server serving a tampered ML-DSA-65 certBindingSignature.
    const rogueServer = https.createServer(createPqTlsServerOptions(host.identity), (_req, res) => {
      const body = JSON.stringify({
        version: 1,
        hostId: host.identity.hostId,
        name: 'Tampered Host',
        certFingerprint256: host.identity.certFingerprint256,
        identityPubKeyPem: host.identity.identityPubKeyPem,
        certBindingSignature: 'A'.repeat(host.identity.certBindingSignature.length),
        shortCode: host.identity.shortCode,
        pqGroup: PQ_TLS_GROUP,
        capabilities: ['inference'],
        pairingOpen: true,
      });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(body);
    });
    const roguePort = await new Promise<number>((resolve, reject) => {
      rogueServer.once('error', reject);
      rogueServer.listen(0, '127.0.0.1', () => {
        rogueServer.off('error', reject);
        const addr = rogueServer.address();
        if (addr === null || typeof addr === 'string') {
          reject(new Error('Expected TCP address'));
          return;
        }
        resolve(addr.port);
      });
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          rogueServer.closeAllConnections();
          rogueServer.close(() => resolve());
        }),
    );

    await expect(fetchRemoteHostInfo({ host: '127.0.0.1', port: roguePort })).rejects.toThrow(/ML-DSA-65/i);
  });

  it('rejects classical X25519 TLS connections on both client and server', async () => {
    const host = await createHostFixture({ initialMode: 'control' });

    // Classical-only client cannot complete TLS handshake against the PQ-only gateway.
    await expect(
      new Promise<void>((resolve, reject) => {
        const sock = tls.connect(
          {
            host: '127.0.0.1',
            port: host.port,
            minVersion: 'TLSv1.3',
            maxVersion: 'TLSv1.3',
            ecdhCurve: 'X25519',
            rejectUnauthorized: false,
          },
          () => {
            sock.destroy();
            resolve();
          },
        );
        sock.once('error', reject);
      }),
    ).rejects.toThrow();

    // Classical-only server is rejected by fetchRemoteHostInfo.
    const classicalServer = https.createServer(
      {
        key: host.identity.keyPem,
        cert: host.identity.certPem,
        minVersion: 'TLSv1.3',
        maxVersion: 'TLSv1.3',
        ecdhCurve: 'X25519',
      },
      (_req, res) => {
        res.writeHead(200);
        res.end('{}');
      },
    );
    const classicalPort = await new Promise<number>((resolve, reject) => {
      classicalServer.once('error', reject);
      classicalServer.listen(0, '127.0.0.1', () => {
        classicalServer.off('error', reject);
        const addr = classicalServer.address();
        if (addr === null || typeof addr === 'string') {
          reject(new Error('Expected TCP address'));
          return;
        }
        resolve(addr.port);
      });
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          classicalServer.closeAllConnections();
          classicalServer.close(() => resolve());
        }),
    );

    await expect(fetchRemoteHostInfo({ host: '127.0.0.1', port: classicalPort })).rejects.toThrow();
  });
});

// ---------------------------------------------------------------------------
// 3. Scope Enforcement, Host Modes & Inference Proxy (SSE + Auth Swap + Abort)
// ---------------------------------------------------------------------------

describe('scope enforcement, host modes, and /v1/* inference proxy', () => {
  it('enforces inference vs control scope and host modes (off / inference / control)', async () => {
    const sidecarToken = 'internal-sidecar-secret-token-999';
    const capturedHeaders: http.IncomingHttpHeaders[] = [];

    const sidecar = await startHttpServer((req, res) => {
      capturedHeaders.push({ ...req.headers });
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [{ id: 'qwen3-8b' }] }));
        return;
      }
      if (req.url === '/health' || req.url === '/v1/health') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const host = await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        const ch = new MessageChannel();
        return bindEventTargetPort(ch.port1);
      },
    });
    host.setInferenceTarget({ url: sidecar.url, authToken: sidecarToken });

    // Pair an inference-only device.
    const infSession = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    // Attempting to escalate an inference pairing session to control fails with 403.
    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: infSession.pin,
        deviceName: 'Escalation Client',
        scope: 'control',
        expectedShortCode: infSession.shortCode,
      }),
    ).rejects.toMatchObject({ statusCode: 403 });

    const infDevice = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: infSession.pin,
      deviceName: 'Inference Laptop',
      scope: 'inference',
      expectedShortCode: infSession.shortCode,
    });
    expect(infDevice.scope).toBe('inference');

    // Pair a control-scoped device.
    const ctrlSession = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const ctrlDevice = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: ctrlSession.pin,
      deviceName: 'Admin Laptop',
      scope: 'control',
      expectedShortCode: ctrlSession.shortCode,
    });
    expect(ctrlDevice.scope).toBe('control');

    // Inference-scoped device CAN call /v1/models and /health, and auth header is swapped to sidecarToken.
    const modelsRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: {
        Authorization: `Bearer ${infDevice.deviceToken}`,
        'x-api-key': 'spoofed-client-key',
      },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(modelsRes.statusCode).toBe(200);
    expect(JSON.parse(modelsRes.body.toString('utf8'))).toEqual({
      object: 'list',
      data: [{ id: 'qwen3-8b' }],
    });
    expect(capturedHeaders.at(-1)?.['x-api-key']).toBe(sidecarToken);
    expect(capturedHeaders.at(-1)?.authorization).toBeUndefined();

    const healthRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/health',
      headers: { 'x-api-key': infDevice.deviceToken },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(healthRes.statusCode).toBe(200);

    // Inference-scoped device CANNOT upgrade /remote/rpc -> 403!
    const dialRpc = (token: string) =>
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: { Authorization: `Bearer ${token}` },
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      });

    await expect(dialRpc(infDevice.deviceToken)).rejects.toThrow(/403/);

    // Switch host mode to 'inference': even a 'control'-scoped device is rejected on /remote/rpc (403).
    host.setMode('inference');
    await expect(dialRpc(ctrlDevice.deviceToken)).rejects.toThrow(/403/);

    // Inference calls still work in 'inference' mode.
    const modelsInInferenceMode = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: { Authorization: `Bearer ${ctrlDevice.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(modelsInInferenceMode.statusCode).toBe(200);

    // When inference target is null, /v1/* returns 503 engine_unavailable.
    host.setInferenceTarget(null);
    const unavailableRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: { Authorization: `Bearer ${infDevice.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(unavailableRes.statusCode).toBe(503);
    expect(JSON.parse(unavailableRes.body.toString('utf8'))).toMatchObject({
      error: { type: 'engine_unavailable' },
    });

    // Switch host mode to 'off': rejects both /v1/* (403) and /remote/pair (403).
    host.setInferenceTarget({ url: sidecar.url, authToken: sidecarToken });
    host.setMode('off');

    const offModelsRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: { Authorization: `Bearer ${infDevice.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(offModelsRes.statusCode).toBe(403);

    const offSession = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: offSession.pin,
        deviceName: 'Blocked Client',
        expectedShortCode: offSession.shortCode,
      }),
    ).rejects.toMatchObject({ statusCode: 403 });
  });

  it('streams SSE /v1/messages chunks in real time, swaps x-api-key, and propagates client aborts to upstream', async () => {
    const sidecarToken = 'sidecar-sse-token-42';
    let capturedAuth: string | undefined;
    let capturedApiKey: string | string[] | undefined;
    let capturedBody = '';
    let pushNextChunk: (() => void) | null = null;
    let resolveUpstreamAborted!: () => void;
    const upstreamAbortedPromise = new Promise<void>((resolve) => {
      resolveUpstreamAborted = resolve;
    });

    const sidecar = await startHttpServer((req, res) => {
      capturedAuth = req.headers.authorization;
      capturedApiKey = req.headers['x-api-key'];

      const bodyChunks: Buffer[] = [];
      req.on('data', (c: Buffer) => bodyChunks.push(c));
      req.once('end', () => {
        capturedBody = Buffer.concat(bodyChunks).toString('utf8');

        res.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          'cache-control': 'no-cache',
          connection: 'keep-alive',
        });
        res.flushHeaders();

        if (req.url === '/v1/messages?stream=abort-test') {
          res.write('event: token\ndata: {"text":"first"}\n\n');
          res.once('close', () => {
            if (!res.writableEnded) {
              resolveUpstreamAborted();
            }
          });
          return;
        }

        // Send chunk 1 immediately; wait for client signal before sending chunk 2.
        // If the proxy buffered the response until upstream end, the client would never
        // receive chunk 1 and trigger pushNextChunk, proving true real-time streaming.
        res.write('event: token\ndata: {"text":"hello"}\n\n');
        pushNextChunk = () => {
          res.write('event: token\ndata: {"text":" world"}\n\n');
          res.end();
        };
      });
    });

    const host = await createHostFixture({ initialMode: 'inference' });
    host.setInferenceTarget({ url: sidecar.url, authToken: sidecarToken });

    const session = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'Streaming Client',
      scope: 'inference',
      expectedShortCode: session.shortCode,
    });

    // 1. Real-time SSE streaming (no buffering).
    const verified1 = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: host.port,
      expectedFingerprint256: host.identity.certFingerprint256,
    });

    const receivedEvents: string[] = [];
    await new Promise<void>((resolve, reject) => {
      const req = http.request({
        method: 'POST',
        path: '/v1/messages',
        headers: {
          Host: `127.0.0.1:${String(host.port)}`,
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
          Authorization: `Bearer ${device.deviceToken}`,
          Connection: 'close',
        },
        createConnection: () => verified1.socket,
      });

      req.on('error', reject);
      req.on('response', (res) => {
        expect(res.statusCode).toBe(200);
        expect(res.headers['content-type']).toContain('text/event-stream');
        res.setEncoding('utf8');
        res.on('data', (chunk: string) => {
          receivedEvents.push(chunk);
          if (chunk.includes('"hello"') && pushNextChunk !== null) {
            const trigger = pushNextChunk;
            pushNextChunk = null;
            trigger();
          }
        });
        res.once('end', () => {
          verified1.socket.end();
          resolve();
        });
        res.on('error', reject);
      });

      req.end(JSON.stringify({ model: 'qwen3', stream: true }));
    });

    expect(receivedEvents.join('')).toBe(
      'event: token\ndata: {"text":"hello"}\n\nevent: token\ndata: {"text":" world"}\n\n',
    );
    expect(capturedApiKey).toBe(sidecarToken);
    expect(capturedAuth).toBeUndefined();
    expect(capturedApiKey).not.toBe(device.deviceToken);
    expect(JSON.parse(capturedBody)).toEqual({ model: 'qwen3', stream: true });

    // 2. Client abort mid-SSE stream immediately aborts the upstream sidecar request.
    const verified2 = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: host.port,
      expectedFingerprint256: host.identity.certFingerprint256,
    });

    await new Promise<void>((resolve) => {
      const req = http.request({
        method: 'POST',
        path: '/v1/messages?stream=abort-test',
        headers: {
          Host: `127.0.0.1:${String(host.port)}`,
          'Content-Type': 'application/json',
          Authorization: `Bearer ${device.deviceToken}`,
        },
        createConnection: () => verified2.socket,
      });

      req.on('error', () => {
        // Expected after req.destroy().
      });
      req.on('response', (res) => {
        res.setEncoding('utf8');
        res.once('data', (chunk: string) => {
          expect(chunk).toContain('"first"');
          req.destroy();
          verified2.socket.destroy();
          resolve();
        });
        res.once('error', () => {});
      });
      req.end(JSON.stringify({ model: 'qwen3', stream: true }));
    });

    // Upstream sidecar must observe the abort promptly.
    await Promise.race([
      upstreamAbortedPromise,
      new Promise<never>((_, reject) =>
        setTimeout(() => reject(new Error('Timed out waiting for upstream SSE abort propagation')), 3000),
      ),
    ]);
  });
});

// ---------------------------------------------------------------------------
// 4. End-to-End /remote/rpc Control Bridge & Live Device Revocation
// ---------------------------------------------------------------------------

describe('/remote/rpc control bridge and live device revocation', () => {
  it('bridges createRpcClient <-> serveRuntimeOverPort over PQ TLS WebSocket and enforces live revocation', async () => {
    const liveListeners = new Set<(event: LiveEvent) => void>();
    const connectionSnapshots: Array<{ ids: string[]; count: number }> = [];
    const hostPortDisposers: Array<() => void> = [];

    const mockRuntime: RpcRuntime = {
      async call(apiCall) {
        if (apiCall.method === 'GET' && apiCall.path === '/api/models') {
          return {
            ok: true,
            status: 200,
            body: { models: [{ id: 'mlx-community/Qwen3-8B-4bit' }] },
          };
        }
        if (apiCall.method === 'POST' && apiCall.path === '/api/echo') {
          return {
            ok: true,
            status: 200,
            body: { echoed: apiCall.body },
          };
        }
        return {
          ok: false,
          code: 'E_NOT_FOUND',
          message: `Unknown path: ${apiCall.path}`,
          status: 404,
        };
      },
      subscribe() {
        return () => {};
      },
      watchLive(listener) {
        liveListeners.add(listener);
        return () => {
          liveListeners.delete(listener);
        };
      },
    };

    const host = await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        const channel = new MessageChannel();
        const runtimePort = bindEventTargetPort(channel.port1);
        const gatewayPort = bindEventTargetPort(channel.port2);
        const dispose = serveRuntimeOverPort(mockRuntime, runtimePort);
        hostPortDisposers.push(dispose);
        return gatewayPort;
      },
      onConnectionsChange(ids, count) {
        connectionSnapshots.push({ ids: [...ids], count });
      },
    });
    cleanups.push(() => {
      for (const dispose of hostPortDisposers) {
        dispose();
      }
    });

    // Pair a control-scoped client.
    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'Control MacBook',
      scope: 'control',
      expectedShortCode: session.shortCode,
    });

    // Connect over PQ TLS WebSocket to /remote/rpc.
    const { ws } = await connectWebSocket({
      host: '127.0.0.1',
      port: host.port,
      path: '/remote/rpc',
      tls: createPqTlsClientOptions({
        host: '127.0.0.1',
        port: host.port,
        expectedFingerprint256: host.identity.certFingerprint256,
      }),
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      verifyTlsSocket(sock) {
        const check = verifyPqSocket(sock, host.identity.certFingerprint256);
        if (!check.ok) throw new Error(check.reason);
      },
      wsOptions: NO_KEEPALIVE,
    });

    let resolveDown!: (reason: string) => void;
    const downPromise = new Promise<string>((resolve) => {
      resolveDown = resolve;
    });
    let resolveWsClose!: () => void;
    const wsClosePromise = new Promise<void>((resolve) => {
      resolveWsClose = resolve;
    });
    ws.once('close', () => resolveWsClose());

    const rpcClient = createRpcClient(createWsRpcPort(ws), {
      timeoutMs: 5_000,
      onDown: (reason) => resolveDown(reason),
    });
    cleanups.push(() => rpcClient.close());

    // Execute RPC calls over the PQ TLS WebSocket bridge.
    const modelsReply = await rpcClient.call({ method: 'GET', path: '/api/models' });
    expect(modelsReply).toEqual({
      ok: true,
      status: 200,
      body: { models: [{ id: 'mlx-community/Qwen3-8B-4bit' }] },
    });

    const echoReply = await rpcClient.call({
      method: 'POST',
      path: '/api/echo',
      body: { prompt: 'hello pq-rpc' },
    });
    expect(echoReply).toEqual({
      ok: true,
      status: 200,
      body: { echoed: { prompt: 'hello pq-rpc' } },
    });

    // Verify gateway tracks connected device ID and active count.
    expect(host.gateway.getActiveConnectionCount()).toBe(1);
    expect([...host.gateway.getConnectedDeviceIds()]).toEqual([device.deviceId]);
    expect(host.store.listDevices(host.gateway.getConnectedDeviceIds())[0]?.connected).toBe(true);

    // Subscribe to live events from the host runtime across the WebSocket bridge.
    const receivedLive: LiveEvent[] = [];
    let resolveLiveEvent!: () => void;
    const liveEventPromise = new Promise<void>((resolve) => {
      resolveLiveEvent = resolve;
    });
    const unsub = rpcClient.watchLive((ev) => {
      receivedLive.push(ev);
      resolveLiveEvent();
    });

    // Wait briefly until host registered the live subscription.
    const waitStart = Date.now();
    while (liveListeners.size === 0 && Date.now() - waitStart < 2_000) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(liveListeners.size).toBe(1);

    const syntheticLive: LiveEvent = { type: 'data', version: 1, traces: false, runtime: true };
    for (const listener of liveListeners) {
      listener(syntheticLive);
    }
    await liveEventPromise;
    expect(receivedLive).toEqual([syntheticLive]);
    unsub();

    // Revoke the device AND disconnect it from the gateway!
    expect(await host.store.revokeDevice(device.deviceId)).toBe(true);
    host.gateway.disconnectDevice(device.deviceId);

    // Gateway immediately drops count to 0 and notifies observers.
    expect(host.gateway.getActiveConnectionCount()).toBe(0);
    expect(host.gateway.getConnectedDeviceIds().size).toBe(0);
    expect(connectionSnapshots.at(-1)).toEqual({ ids: [], count: 0 });

    // Client WebSocket & RpcClient observe immediate drop!
    await Promise.race([
      Promise.all([downPromise, wsClosePromise]),
      new Promise<never>((_, reject) =>
        setTimeout(() => reject(new Error('Timed out waiting for revoked WebSocket termination')), 3000),
      ),
    ]);

    // Subsequent HTTP and WebSocket requests with the revoked token are rejected with 401.
    const revokedPing = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/ping',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(revokedPing.statusCode).toBe(401);

    const revokedModels = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(revokedModels.statusCode).toBe(401);

    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      }),
    ).rejects.toThrow(/401/);
  });

  it('rejects /remote/rpc upgrade with HTTP 503 BEFORE sending 101 when openControlPort returns null, throws, or is unavailable', async () => {
    let behavior: 'null' | 'throw' | 'delayed-downgrade' | 'delayed-revoke' = 'null';
    let delayedPortClosed = false;
    let resolveDelayed!: (port: ReturnType<typeof bindEventTargetPort> | null) => void;
    let openStarted!: () => void;
    let openStartedPromise = new Promise<void>((resolve) => {
      openStarted = resolve;
    });

    const host = await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        if (behavior === 'null') return null;
        if (behavior === 'throw') throw new Error('broker not ready');
        openStarted();
        return await new Promise<ReturnType<typeof bindEventTargetPort> | null>((resolve) => {
          resolveDelayed = resolve;
        });
      },
    });

    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'No Panel Client',
      scope: 'control',
      expectedShortCode: session.shortCode,
    });

    const dialRpc = () =>
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      });

    // 1. openControlPort returns null -> HTTP 503 BEFORE 101 (never resolves an open WebSocket).
    await expect(dialRpc()).rejects.toThrow(/HTTP 503/);
    expect(host.gateway.getActiveConnectionCount()).toBe(0);

    // 2. openControlPort throws -> HTTP 503 BEFORE 101.
    behavior = 'throw';
    await expect(dialRpc()).rejects.toThrow(/HTTP 503/);
    expect(host.gateway.getActiveConnectionCount()).toBe(0);

    // 3. Mode downgrades to 'inference' while openControlPort is pending -> HTTP 403 BEFORE 101 and port closed!
    behavior = 'delayed-downgrade';
    const downgradeDial = dialRpc();
    await openStartedPromise;
    host.setMode('inference');
    const ch1 = new MessageChannel();
    const peer1 = bindEventTargetPort(ch1.port1);
    const port1 = bindEventTargetPort(ch1.port2);
    peer1.listen({
      onMessage: () => {},
      onClose: () => {
        delayedPortClosed = true;
      },
    });
    cleanups.push(() => {
      ch1.port1.close();
      ch1.port2.close();
    });
    resolveDelayed(port1);
    await expect(downgradeDial).rejects.toThrow(/HTTP 403/);
    expect(host.gateway.getActiveConnectionCount()).toBe(0);
    // Allow microtask/worker port close event to propagate.
    const waitDeadline = Date.now() + 2_000;
    while (!delayedPortClosed && Date.now() < waitDeadline) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(delayedPortClosed).toBe(true);

    // 4. Device revoked while openControlPort is pending -> HTTP 401 BEFORE 101 and port closed!
    host.setMode('control');
    behavior = 'delayed-revoke';
    delayedPortClosed = false;
    openStartedPromise = new Promise<void>((resolve) => {
      openStarted = resolve;
    });
    const revokeDial = dialRpc();
    await openStartedPromise;
    await host.store.revokeDevice(device.deviceId);
    const ch2 = new MessageChannel();
    const peer2 = bindEventTargetPort(ch2.port1);
    const port2 = bindEventTargetPort(ch2.port2);
    peer2.listen({
      onMessage: () => {},
      onClose: () => {
        delayedPortClosed = true;
      },
    });
    cleanups.push(() => {
      ch2.port1.close();
      ch2.port2.close();
    });
    resolveDelayed(port2);
    await expect(revokeDial).rejects.toThrow(/HTTP 401/);
    expect(host.gateway.getActiveConnectionCount()).toBe(0);
    const waitDeadline2 = Date.now() + 2_000;
    while (!delayedPortClosed && Date.now() < waitDeadline2) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(delayedPortClosed).toBe(true);
  });

  it('returns 404 for unknown HTTP paths and unknown upgrade paths, and exposes RemoteGatewayHttpError statusCode', async () => {
    const host = await createHostFixture({ initialMode: 'control' });

    const notFoundRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/unknown/route',
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(notFoundRes.statusCode).toBe(404);

    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/other',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      }),
    ).rejects.toThrow(/404/);

    // Unauthenticated /remote/pair fails with RemoteGatewayHttpError(401).
    let caught: unknown;
    try {
      await pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: '123456',
        deviceName: 'No Session',
        expectedShortCode: host.identity.shortCode,
      });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(RemoteGatewayHttpError);
    expect((caught as RemoteGatewayHttpError).statusCode).toBe(401);
  });

  it('requires expectedShortCode or expectedFingerprint256 before connecting and rejects raw pin or MITM-bound pinProof', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const mitmDir = await makeTempDir('portato-mitm-id-');
    const mitmIdentity = await loadOrCreateHostIdentity(mitmDir, 'MITM Rogue');

    // Spin up a counting TCP listener to prove pairWithRemoteHost throws BEFORE opening any socket.
    let tcpConnections = 0;
    const countingServer = http.createServer();
    countingServer.on('connection', (sock) => {
      tcpConnections += 1;
      sock.destroy();
    });
    const countingPort = await new Promise<number>((resolve, reject) => {
      countingServer.once('error', reject);
      countingServer.listen(0, '127.0.0.1', () => {
        const addr = countingServer.address();
        if (addr === null || typeof addr === 'string') {
          reject(new Error('Expected TCP port'));
          return;
        }
        resolve(addr.port);
      });
    });
    cleanups.push(
      () =>
        new Promise<void>((resolve) => {
          countingServer.closeAllConnections();
          countingServer.close(() => resolve());
        }),
    );

    // 1. Omitting both expectedShortCode and expectedFingerprint256 rejects BEFORE any socket opens.
    await expect(
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: countingPort,
        pin: '123456',
        deviceName: 'Unverified Client',
      }),
    ).rejects.toThrow(/verification code or certificate fingerprint/i);
    expect(tcpConnections).toBe(0);

    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });

    // 2. POST /remote/pair rejects raw `pin` without `pinProof` with 400 (raw PIN never accepted over wire).
    const rawPinRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'POST',
      path: '/remote/pair',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ pin: session.pin, deviceName: 'Legacy Raw Pin Client' }),
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(rawPinRes.statusCode).toBe(400);
    expect(host.store.getActivePairing()?.pin).toBe(session.pin);

    // 3. A `pinProof` computed against a MITM's certificate fingerprint is REJECTED (401) when replayed against the real host!
    const mitmBoundProof = computePairingPinProof(session.pin, host.identity.hostId, mitmIdentity.certFingerprint256);
    const replayRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'POST',
      path: '/remote/pair',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ pinProof: mitmBoundProof, deviceName: 'MITM Replay Attacker' }),
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(replayRes.statusCode).toBe(401);
    expect(host.store.listDevices()).toHaveLength(0);

    // 4. Legitimate client using normalized unhyphenated shortCode succeeds with cert-bound pinProof.
    const unhyphenatedCode = session.shortCode.replace('-', '').toLowerCase();
    const legit = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'Verified Client',
      expectedShortCode: unhyphenatedCode,
    });
    expect(legit.hostId).toBe(host.identity.hostId);
  });

  it('disconnectControlSessions() drops /remote/rpc with 1008 while keeping /v1/models working, and live frames re-check mode', async () => {
    const sidecarToken = 'sidecar-token-keep-alive';
    const sidecar = await startHttpServer((req, res) => {
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [{ id: 'qwen3-8b' }] }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const receivedRpcPaths: string[] = [];
    const mockRuntime: RpcRuntime = {
      async call(apiCall) {
        receivedRpcPaths.push(apiCall.path);
        return { ok: true, status: 200, body: { path: apiCall.path } };
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
    };

    const host = await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        const ch = new MessageChannel();
        const dispose = serveRuntimeOverPort(mockRuntime, bindEventTargetPort(ch.port1));
        cleanups.push(() => {
          dispose();
          ch.port1.close();
          ch.port2.close();
        });
        return bindEventTargetPort(ch.port2);
      },
    });
    host.setInferenceTarget({ url: sidecar.url, authToken: sidecarToken });

    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'Control Client',
      scope: 'control',
      expectedShortCode: session.shortCode,
    });

    const dialControl = () =>
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      });

    // 1. disconnectControlSessions() closes /remote/rpc with code 1008 while /v1/models stays working.
    const { ws: ws1 } = await dialControl();
    const rpc1 = createRpcClient(createWsRpcPort(ws1), { timeoutMs: 3_000 });
    cleanups.push(() => rpc1.close());
    expect((await rpc1.call({ method: 'GET', path: '/api/ok-1' })).ok).toBe(true);

    const close1Promise = new Promise<{ code: number; reason: string }>((resolve) => {
      ws1.once('close', (code, reason) => resolve({ code, reason }));
    });
    host.setMode('inference');
    host.gateway.disconnectControlSessions();
    const closed1 = await close1Promise;
    expect(closed1.code).toBe(1008);
    expect(closed1.reason).toBe('Remote control disabled by host');
    expect(host.gateway.getActiveConnectionCount()).toBe(0);

    // /v1/models inference proxy STILL works after disconnectControlSessions()!
    const modelsRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(modelsRes.statusCode).toBe(200);

    // 2. Live inbound /remote/rpc frame re-checks getMode() even if disconnectControlSessions() wasn't called.
    host.setMode('control');
    const { ws: ws2 } = await dialControl();
    const rpc2 = createRpcClient(createWsRpcPort(ws2), { timeoutMs: 3_000 });
    cleanups.push(() => rpc2.close());
    expect((await rpc2.call({ method: 'GET', path: '/api/ok-2' })).ok).toBe(true);

    const close2Promise = new Promise<{ code: number; reason: string }>((resolve) => {
      ws2.once('close', (code, reason) => resolve({ code, reason }));
    });
    host.setMode('inference');
    const blockedCallPromise = rpc2.call({ method: 'GET', path: '/api/must-be-dropped' });
    const closed2 = await close2Promise;
    expect(closed2.code).toBe(1008);
    expect(closed2.reason).toBe('Remote control disabled by host');
    const blockedReply = await blockedCallPromise;
    expect(blockedReply.ok).toBe(false);
    expect(receivedRpcPaths).not.toContain('/api/must-be-dropped');
  });

  it('Round-3 Fix 1: re-checks getMode() on outbound controlPort messages, closing WS 1008 without forwarding', async () => {
    let hostSidePort: ReturnType<typeof bindEventTargetPort> | null = null;
    let hostSideClosed = false;

    const host = await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        const ch = new MessageChannel();
        const hostEnd = bindEventTargetPort(ch.port1);
        const gatewayEnd = bindEventTargetPort(ch.port2);
        hostSidePort = hostEnd;
        hostEnd.listen({
          onMessage: () => {},
          onClose: () => {
            hostSideClosed = true;
          },
        });
        cleanups.push(() => {
          ch.port1.close();
          ch.port2.close();
        });
        return gatewayEnd;
      },
    });

    const session = host.store.startPairing({
      scope: 'control',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'Control Client',
      scope: 'control',
      expectedShortCode: session.shortCode,
    });

    const { ws } = await connectWebSocket({
      host: '127.0.0.1',
      port: host.port,
      path: '/remote/rpc',
      tls: createPqTlsClientOptions({
        host: '127.0.0.1',
        port: host.port,
        expectedFingerprint256: host.identity.certFingerprint256,
      }),
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      verifyTlsSocket(sock) {
        const check = verifyPqSocket(sock, host.identity.certFingerprint256);
        if (!check.ok) throw new Error(check.reason);
      },
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => ws.terminate());

    const receivedFrames: unknown[] = [];
    ws.on('message', (payload) => {
      const text = typeof payload === 'string' ? payload : payload.toString('utf8');
      receivedFrames.push(JSON.parse(text));
    });
    const closePromise = new Promise<{ code: number; reason: string }>((resolve) => {
      ws.once('close', (code, reason) => resolve({ code, reason }));
    });

    // Confirm outbound messages DO cross while mode === 'control'.
    hostSidePort!.postMessage({ kind: 'live', id: 1, event: { type: 'data', version: 1 } });
    const deadline1 = Date.now() + 2_000;
    while (receivedFrames.length === 0 && Date.now() < deadline1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(receivedFrames).toEqual([{ kind: 'live', id: 1, event: { type: 'data', version: 1 } }]);

    // Downgrade mode away from 'control' WITHOUT calling disconnectControlSessions().
    host.setMode('inference');

    // Emit an outbound message from controlPort: MUST close WS 1008 and NEVER forward the frame!
    hostSidePort!.postMessage({
      kind: 'response',
      id: 99,
      response: { ok: true, status: 200, body: { secret: 'must-not-be-forwarded' } },
    });

    const closed = await closePromise;
    expect(closed.code).toBe(1008);
    expect(closed.reason).toBe('Remote control disabled by host');
    expect(receivedFrames).toEqual([{ kind: 'live', id: 1, event: { type: 'data', version: 1 } }]);
    expect(host.gateway.getActiveConnectionCount()).toBe(0);

    const deadline2 = Date.now() + 2_000;
    while (!hostSideClosed && Date.now() < deadline2) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(hostSideClosed).toBe(true);
  });

  it('store.flush() persists pending revocations on shutdown after an earlier disk write failure', async () => {
    const dir = await makeTempDir('portato-flush-revoke-');
    let failWrites = false;
    const store = await openRemoteStore({
      dir,
      secretBox: createPlainSecretBox(),
      writePrivateFile: async (path, content) => {
        if (failWrites && path.endsWith('config.json')) {
          throw new Error('simulated transient ENOSPC');
        }
        await atomicWritePrivateFile(path, content);
      },
    });
    const identity = await loadOrCreateHostIdentity(dir, 'Flush Host');
    const session = store.startPairing({
      scope: 'control',
      hostId: identity.hostId,
      hostName: 'Flush Host',
      addresses: ['127.0.0.1'],
      port: 8443,
      certFingerprint256: identity.certFingerprint256,
      shortCode: identity.shortCode,
    });
    const paired = await store.consumePairingPin({
      pinProof: computePairingPinProof(session.pin, identity.hostId, identity.certFingerprint256),
      hostId: identity.hostId,
      certFingerprint256: identity.certFingerprint256,
      deviceName: 'MacBook Air',
      requestedScope: 'control',
      maxAllowedScope: 'control',
    });
    expect(paired.ok).toBe(true);
    if (!paired.ok) return;

    // Trigger a failing revocation write -> device is immediately rejected, revocation stays pending.
    failWrites = true;
    await expect(store.revokeDevice(paired.device.id)).rejects.toThrow(/ENOSPC/);
    expect(store.authenticateDevice(paired.deviceToken)).toBeNull();
    expect(store.listDevices().some((d) => d.id === paired.device.id)).toBe(true);

    // Disk recovers before clean shutdown -> flush() MUST commit the pending revocation.
    failWrites = false;
    await store.flush();
    expect(store.listDevices()).toEqual([]);

    // Reopening the store from disk must keep the revoked token rejected.
    const reopened = await openRemoteStore({ dir, secretBox: createPlainSecretBox() });
    expect(reopened.listDevices()).toEqual([]);
    expect(reopened.authenticateDevice(paired.deviceToken)).toBeNull();
  });

  it('defaults to a dual-stack listener reachable over both IPv6 (::1) and IPv4 (127.0.0.1)', async () => {
    const dir = await makeTempDir('portato-dual-stack-');
    const identity = await loadOrCreateHostIdentity(dir, 'Dual Stack Studio');
    const store = await openRemoteStore({ dir, secretBox: createPlainSecretBox() });
    const gateway = createRemoteGateway({
      identity,
      store,
      getMode: () => 'inference',
      getHostName: () => 'Dual Stack Studio',
      port: 0,
      // Omit `host` to exercise the default '::' dual-stack bind.
      getInferenceTarget: () => null,
      wsOptions: NO_KEEPALIVE,
    });
    const { port } = await gateway.start();
    cleanups.push(() => gateway.stop());

    const family = gateway.getBoundFamily();
    expect(family === 'dual' || family === 'ipv4').toBe(true);

    // IPv4 always reaches the gateway.
    const v4Info = await fetchRemoteHostInfo({ host: '127.0.0.1', port });
    expect(v4Info.hostId).toBe(identity.hostId);

    // When dual-stack is active, IPv6 ::1 must reach the exact same gateway too.
    if (family === 'dual') {
      const v6Info = await fetchRemoteHostInfo({ host: '::1', port });
      expect(v6Info.hostId).toBe(identity.hostId);
      expect(v6Info.certFingerprint256).toBe(identity.certFingerprint256);
    }
  });
});

// ---------------------------------------------------------------------------
// 5. Read-Only Engine Telemetry Endpoints (/remote/engine/live & /series)
// ---------------------------------------------------------------------------

describe('GET /remote/engine/live and GET /remote/engine/series', () => {
  it('serves sanitized RuntimeLive to inference-scoped devices, enforces auth/mode/method/PQ TLS, and handles errors', async () => {
    const rawLive = {
      now: 1_700_000_010_000,
      status: 'running',
      supervisor: {
        state: 'running',
        pid: 4321,
        generation: 2,
        streak: 0,
        shortLivedFailures: 0,
        lastExit: null,
        healthStatus: 'ok',
        nativeErrorCount: 0,
        nativeErrorsCapped: false,
        lastNativeErrorContext: null,
        lastNativeErrorAt: null,
        failureReason: null,
        writtenAt: 1_700_000_009_000,
      },
      processes: [
        {
          pid: 4321,
          startedAt: 1_700_000_000_000,
          ts: 1_700_000_009_500,
          intervalMs: 1000,
          host: 'desktop',
          version: '0.1.0',
          port: 8080,
          status: 'running',
          ageMs: 500,
          formFactor: 'desktop',
          persistPagedCache: true,
          coldCapture: null,
          health: 'ok',
          mem: {
            active: 4_000_000_000,
            peak: 5_000_000_000,
            cache: 512_000_000,
            wiredLimit: 64_000_000_000,
            rss: 4_500_000_000,
          },
          governor: null,
          work: { ms: { loading: 0, waiting: 0, prepare: 10, prefill: 100, decode: 500, running: 0 } },
          rates: { windowMs: 10_000, outputTps: 68.5, prefillTps: 1200 },
          loading: [],
          counters: { ok: 12, error: 0, cancelled: 0, outputTokens: 2048, loads: 1, rejected: 0 },
          models: [],
          turns: [
            {
              traceId: 'trace-1',
              model: 'qwen3-32b',
              modelId: 'qwen3-32b',
              ctxWindow: 32768,
              startedAt: 1_700_000_009_000,
              stream: true,
              dispatch: 'start',
              phase: 'decode',
              waitMs: 1,
              slotMs: 0,
              slotReason: null,
              prepareMs: 5,
              prefillElapsedMs: 40,
              decodeElapsedMs: 300,
              promptTokens: 256,
              cachedTokens: 0,
              prefillTotal: 256,
              prefillDone: 256,
              generatedTokens: 42,
              clientSession: 'other-client-secret-session-id',
            },
          ],
        },
      ],
    };

    let liveResponse: unknown = rawLive;
    let shouldThrowLive = false;

    const host = await createHostFixture({
      initialMode: 'inference',
      getEngineLive: async () => {
        if (shouldThrowLive) throw new Error('control panel rpc failure');
        return liveResponse;
      },
    });

    // Pair an inference-only device.
    const session = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      scope: 'inference',
      expectedShortCode: session.shortCode,
    });

    // 1. Inference-scoped device succeeds and receives sanitized payload (supervisor=null, clientSession=null).
    const okRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(okRes.statusCode).toBe(200);
    const body = JSON.parse(okRes.body.toString('utf8')) as {
      status: string;
      supervisor: unknown;
      processes: Array<{ pid: number; turns: Array<{ traceId: string; clientSession: unknown }> }>;
    };
    expect(body.status).toBe('running');
    expect(body.supervisor).toBeNull();
    expect(body.processes).toHaveLength(1);
    expect(body.processes[0]?.pid).toBe(4321);
    expect(body.processes[0]?.turns[0]?.traceId).toBe('trace-1');
    expect(body.processes[0]?.turns[0]?.clientSession).toBeNull();
    // Original object on host must not have been mutated.
    expect(rawLive.supervisor).not.toBeNull();
    expect(rawLive.processes[0]?.turns[0]?.clientSession).toBe('other-client-secret-session-id');

    // 2. Unauthenticated or invalid token -> 401.
    const unauthRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(unauthRes.statusCode).toBe(401);

    const badTokRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      headers: { Authorization: 'Bearer invalid-token' },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(badTokRes.statusCode).toBe(401);

    // 3. POST -> 405 Method Not Allowed.
    const postRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'POST',
      path: '/remote/engine/live',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(postRes.statusCode).toBe(405);

    // 4. mode === 'off' -> 403.
    host.setMode('off');
    const offRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(offRes.statusCode).toBe(403);
    host.setMode('inference');

    // 5. getEngineLive returns null -> 503.
    liveResponse = null;
    const nullRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(nullRes.statusCode).toBe(503);

    // 6. getEngineLive throws -> 502 JSON cleanly.
    shouldThrowLive = true;
    const errRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(errRes.statusCode).toBe(502);

    // 7. Classical non-PQ TLS client is rejected at TLS handshake.
    await expect(
      new Promise<void>((resolve, reject) => {
        const sock = tls.connect(
          {
            host: '127.0.0.1',
            port: host.port,
            minVersion: 'TLSv1.3',
            maxVersion: 'TLSv1.3',
            ecdhCurve: 'X25519',
            rejectUnauthorized: false,
          },
          () => {
            sock.destroy();
            resolve();
          },
        );
        sock.once('error', reject);
      }),
    ).rejects.toThrow();
  });

  it('validates query params on GET /remote/engine/series, works for inference scope, and handles 503/502/405/403/401', async () => {
    const receivedQueries: Array<{ from: number; to: number; bucketMs: number }> = [];
    let seriesResult: unknown = {
      range: { from: 1_700_000_000_000, to: 1_700_000_060_000 },
      bucketMs: 5_000,
      points: [],
      procs: [],
      loads: [],
      sched: [],
    };
    let shouldThrowSeries = false;

    const host = await createHostFixture({
      initialMode: 'inference',
      getEngineSeries: async (query) => {
        receivedQueries.push(query);
        if (shouldThrowSeries) throw new Error('series rpc exploded');
        return seriesResult;
      },
    });

    const session = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      scope: 'inference',
      expectedShortCode: session.shortCode,
    });

    // 1. Valid query forwarded for inference-scoped device.
    const okRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/series?from=1700000000000&to=1700000060000&bucketMs=5000',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(okRes.statusCode).toBe(200);
    expect(JSON.parse(okRes.body.toString('utf8'))).toEqual(seriesResult);
    expect(receivedQueries).toEqual([{ from: 1_700_000_000_000, to: 1_700_000_060_000, bucketMs: 5_000 }]);

    // 2. Invalid query parameters -> 400 (never invokes getEngineSeries).
    const badPaths = [
      '/remote/engine/series',
      '/remote/engine/series?from=1000&to=2000',
      '/remote/engine/series?from=1.5&to=2000&bucketMs=5000',
      '/remote/engine/series?from=abc&to=2000&bucketMs=5000',
      '/remote/engine/series?from=-1&to=2000&bucketMs=5000',
      '/remote/engine/series?from=2000&to=1000&bucketMs=5000',
      '/remote/engine/series?from=1000&to=2000&bucketMs=0',
      '/remote/engine/series?from=1000&to=2000&bucketMs=-5000',
      '/remote/engine/series?from=0&to=10005000&bucketMs=5000', // 2001 buckets > 2000
      '/remote/engine/series?from=1000&from=1000&to=2000&bucketMs=5000', // duplicate param
    ];
    for (const path of badPaths) {
      const badRes = await requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'GET',
        path,
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        expectedFingerprint256: host.identity.certFingerprint256,
      });
      expect(badRes.statusCode, `expected 400 for ${path}`).toBe(400);
    }
    expect(receivedQueries).toHaveLength(1);

    // 3. Unauthenticated -> 401, POST -> 405, mode=off -> 403.
    const unauth = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/series?from=1000&to=2000&bucketMs=5000',
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(unauth.statusCode).toBe(401);

    const postRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'POST',
      path: '/remote/engine/series?from=1000&to=2000&bucketMs=5000',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(postRes.statusCode).toBe(405);

    host.setMode('off');
    const offRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/series?from=1000&to=2000&bucketMs=5000',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(offRes.statusCode).toBe(403);
    host.setMode('inference');

    // 4. Null result -> 503; async throw -> 502.
    seriesResult = null;
    const nullRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/series?from=1000&to=2000&bucketMs=5000',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(nullRes.statusCode).toBe(503);

    shouldThrowSeries = true;
    const errRes = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/series?from=1000&to=2000&bucketMs=5000',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(errRes.statusCode).toBe(502);
  });

  it('caps concurrent engine telemetry calls at 8 and returns 429 rate_limited until slots free up', async () => {
    const waiters: Array<{ resolve: (val: unknown) => void; reject: (err: Error) => void }> = [];
    let activeNow = 0;
    let maxObserved = 0;

    const host = await createHostFixture({
      initialMode: 'inference',
      getEngineLive: () =>
        new Promise((resolve, reject) => {
          activeNow += 1;
          maxObserved = Math.max(maxObserved, activeNow);
          waiters.push({
            resolve: (val) => {
              activeNow -= 1;
              resolve(val);
            },
            reject: (err) => {
              activeNow -= 1;
              reject(err);
            },
          });
        }),
      getEngineSeries: () =>
        new Promise((resolve, reject) => {
          activeNow += 1;
          maxObserved = Math.max(maxObserved, activeNow);
          waiters.push({
            resolve: (val) => {
              activeNow -= 1;
              resolve(val);
            },
            reject: (err) => {
              activeNow -= 1;
              reject(err);
            },
          });
        }),
    });

    const session = host.store.startPairing({
      scope: 'inference',
      hostId: host.identity.hostId,
      hostName: 'Mac Studio Host',
      addresses: ['127.0.0.1'],
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      shortCode: host.identity.shortCode,
    });
    const device = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'Flood Client',
      scope: 'inference',
      expectedShortCode: session.shortCode,
    });

    // Launch 8 in-flight calls (4 live + 4 series) filling the cap.
    const inFlight = Array.from({ length: 8 }, (_, i) =>
      requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'GET',
        path: i % 2 === 0 ? '/remote/engine/live' : '/remote/engine/series?from=1000&to=6000&bucketMs=5000',
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        expectedFingerprint256: host.identity.certFingerprint256,
      }),
    );

    const deadline = Date.now() + 3_000;
    while (waiters.length < 8 && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(waiters).toHaveLength(8);
    expect(maxObserved).toBe(8);

    // 9th live and 10th series call must immediately get 429 rate_limited!
    const [overflowLive, overflowSeries] = await Promise.all([
      requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'GET',
        path: '/remote/engine/live',
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        expectedFingerprint256: host.identity.certFingerprint256,
      }),
      requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'GET',
        path: '/remote/engine/series?from=1000&to=6000&bucketMs=5000',
        headers: { Authorization: `Bearer ${device.deviceToken}` },
        expectedFingerprint256: host.identity.certFingerprint256,
      }),
    ]);
    expect(overflowLive.statusCode).toBe(429);
    expect(JSON.parse(overflowLive.body.toString('utf8'))).toMatchObject({
      error: { type: 'rate_limited', message: 'Too many concurrent engine telemetry requests.' },
    });
    expect(overflowSeries.statusCode).toBe(429);
    expect(maxObserved).toBe(8);

    // Reject one waiter (502) and resolve the remaining 7 (200) -> all 8 slots must be released!
    waiters[0]!.reject(new Error('boom'));
    for (let i = 1; i < 8; i += 1) {
      waiters[i]!.resolve(
        i % 2 === 0
          ? { now: 1, status: 'stopped', supervisor: null, processes: [] }
          : { range: { from: 1000, to: 6000 }, bucketMs: 5000, points: [], procs: [], loads: [], sched: [] },
      );
    }
    const settled = await Promise.all(inFlight);
    expect(settled[0]!.statusCode).toBe(502);
    expect(settled.slice(1).every((r) => r.statusCode === 200)).toBe(true);

    // After slots free up, a new request succeeds cleanly.
    const nextPromise = requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/engine/live',
      headers: { Authorization: `Bearer ${device.deviceToken}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    const deadline2 = Date.now() + 3_000;
    while (waiters.length < 9 && Date.now() < deadline2) {
      await new Promise((r) => setTimeout(r, 10));
    }
    waiters[8]!.resolve({ now: 2, status: 'stopped', supervisor: null, processes: [] });
    const nextRes = await nextPromise;
    expect(nextRes.statusCode).toBe(200);
  });
});

// ---------------------------------------------------------------------------
// Request to pair: POST / GET (long-poll) / DELETE /remote/pair/request
// ---------------------------------------------------------------------------

function newRequestSecret(): string {
  return randomBytes(16).toString('hex');
}

/** Real event-loop turns until `check` holds: socket I/O runs, fake timers stay where they are. */
async function until(check: () => boolean, label: string): Promise<void> {
  const deadline = performance.now() + 5_000;
  while (!check()) {
    if (performance.now() > deadline) throw new Error(`Timed out waiting for ${label}`);
    await new Promise((resolve) => setImmediate(resolve));
  }
}

function track<T>(promise: Promise<T>): { readonly settled: boolean; readonly result: Promise<T> } {
  let settled = false;
  const result = promise.finally(() => {
    settled = true;
  });
  return {
    get settled() {
      return settled;
    },
    result,
  };
}

function pairingStartOptions(
  host: { identity: HostIdentity; port: number },
  scope: RemoteScope,
): Parameters<RemoteStore['startPairing']>[0] {
  return {
    scope,
    hostId: host.identity.hostId,
    hostName: 'Mac Studio Host',
    addresses: ['127.0.0.1'],
    port: host.port,
    certFingerprint256: host.identity.certFingerprint256,
    shortCode: host.identity.shortCode,
  };
}

async function askToPair(
  host: { identity: HostIdentity; port: number },
  deviceName = 'MacBook Air',
): Promise<RemotePairRequestTarget> {
  const requestSecret = newRequestSecret();
  const accepted = await requestRemotePairing({ host: '127.0.0.1', port: host.port, deviceName, requestSecret });
  expect(accepted.hostId).toBe(host.identity.hostId);
  expect(accepted.certFingerprint256).toBe(host.identity.certFingerprint256);
  return { host: '127.0.0.1', port: host.port, certFingerprint256: accepted.certFingerprint256, requestSecret };
}

describe('request to pair', () => {
  it('wakes the long-poll on approve and binds the PIN to the request: a wrong or missing secret is refused and never locks the PIN', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const target = await askToPair(host);

    const listed = host.store.listPairRequests();
    expect(listed).toHaveLength(1);
    const incoming = listed[0]!;
    expect(incoming).toMatchObject({ deviceName: 'MacBook Air', address: '127.0.0.1', status: 'pending' });
    expect(incoming.expiresAt - incoming.createdAt).toBe(PAIR_REQUEST_TTL_MS);
    expect(JSON.stringify(listed)).not.toContain(target.requestSecret);

    const subscribe = vi.spyOn(host.store, 'subscribePairRequests');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const startedAt = Date.now();
    const waiting = track(
      pollRemotePairRequest({ ...target, waitSeconds: 20, knownStatus: 'pending', timeoutMs: 30_000 }),
    );
    await until(() => subscribe.mock.calls.length === 1, 'the long-poll to wait');
    const approved = host.store.approvePairRequest(incoming.id, pairingStartOptions(host, 'control'));
    expect(approved.ok).toBe(true);
    const session = approved.ok ? approved.session : null;
    expect(session).toMatchObject({ requestId: incoming.id, deviceName: 'MacBook Air', scope: 'control' });
    await until(() => waiting.settled, 'the approval to wake the long-poll');
    expect(await waiting.result).toEqual({ status: 'approved', pinExpiresAt: session!.expiresAt });
    expect(Date.now() - startedAt).toBeLessThan(5_000);
    vi.useRealTimers();
    expect(host.store.listPairRequests()[0]).toMatchObject({ status: 'approved', expiresAt: session!.expiresAt });

    // A PIN bound to one request is not open to every Mac on the network.
    expect((await fetchRemoteHostInfo({ host: '127.0.0.1', port: host.port })).pairingOpen).toBe(false);

    const pairOptions = {
      host: '127.0.0.1',
      port: host.port,
      pin: session!.pin,
      deviceName: 'Someone Else',
      expectedShortCode: host.identity.shortCode,
    };
    await expect(pairWithRemoteHost(pairOptions)).rejects.toMatchObject({
      statusCode: 401,
      message: 'This PIN was issued for another device.',
    });
    for (let attempt = 0; attempt <= MAX_PAIRING_ATTEMPTS; attempt += 1) {
      await expect(pairWithRemoteHost({ ...pairOptions, requestSecret: newRequestSecret() })).rejects.toMatchObject({
        statusCode: 401,
      });
    }
    expect(host.store.getActivePairing()?.pin).toBe(session!.pin);

    const wrongPin = session!.pin === '000000' ? '999999' : '000000';
    await expect(
      pairWithRemoteHost({ ...pairOptions, pin: wrongPin, requestSecret: target.requestSecret }),
    ).rejects.toMatchObject({ statusCode: 401, message: 'Invalid pairing PIN.' });

    const paired = await pairWithRemoteHost({
      ...pairOptions,
      deviceName: 'MacBook Air',
      requestSecret: target.requestSecret.toUpperCase(),
    });
    expect(paired.scope).toBe('control');
    expect(host.store.getActivePairing()).toBeNull();
    expect(host.store.listPairRequests()[0]).toMatchObject({
      status: 'paired',
      pairedDeviceId: paired.deviceId,
      scope: 'control',
    });

    // The final status is readable once, then the secret no longer finds the request.
    expect(await pollRemotePairRequest({ ...target, waitSeconds: 0, knownStatus: 'approved' })).toEqual({
      status: 'paired',
      pinExpiresAt: null,
    });
    await expect(pollRemotePairRequest({ ...target, waitSeconds: 0, knownStatus: 'approved' })).rejects.toMatchObject({
      statusCode: 404,
    });
    expect(host.store.listPairRequests()[0]?.status).toBe('paired');
  });

  it('takes a request for Full control only while it shares it, and approves it with nothing less', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const ask = async (scope: unknown): Promise<{ statusCode: number; type: unknown }> => {
      const res = await requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'POST',
        path: '/remote/pair/request',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ requestSecret: newRequestSecret(), deviceName: 'iPhone', scope }),
        expectedFingerprint256: host.identity.certFingerprint256,
      });
      const body = JSON.parse(res.body.toString('utf8')) as { error?: { type?: unknown } };
      return { statusCode: res.statusCode, type: body.error?.type };
    };

    expect(await ask('admin')).toEqual({ statusCode: 400, type: 'invalid_request' });
    host.setMode('inference');
    expect(await ask('control')).toEqual({ statusCode: 403, type: 'control_disabled' });
    expect(host.store.listPairRequests()).toEqual([]);

    host.setMode('control');
    expect((await ask('control')).statusCode).toBe(202);
    const incoming = host.store.listPairRequests()[0]!;
    expect(incoming).toMatchObject({ deviceName: 'iPhone', status: 'pending', requestedScope: 'control' });
    expect(host.store.approvePairRequest(incoming.id, pairingStartOptions(host, 'inference'))).toMatchObject({
      ok: false,
      status: 409,
    });
    expect(host.store.getActivePairing()).toBeNull();
    expect(host.store.approvePairRequest(incoming.id, pairingStartOptions(host, 'control')).ok).toBe(true);
  });

  it('gives a phone Full control while it shares its engine only, and keeps computers out', async () => {
    const runtime: RpcRuntime = {
      call: async (apiCall) => ({ ok: true, status: 200, body: { path: apiCall.path } }),
      subscribe: () => () => {},
      watchLive: () => () => {},
    };
    const host = await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        const ch = new MessageChannel();
        const dispose = serveRuntimeOverPort(runtime, bindEventTargetPort(ch.port1));
        cleanups.push(() => {
          dispose();
          ch.port1.close();
          ch.port2.close();
        });
        return bindEventTargetPort(ch.port2);
      },
    });
    const post = async (path: string, body: Record<string, unknown>) => {
      const res = await requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'POST',
        path,
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ deviceName: 'iPhone', scope: 'control', ...body }),
        expectedFingerprint256: host.identity.certFingerprint256,
      });
      return { statusCode: res.statusCode, body: JSON.parse(res.body.toString('utf8')) as Record<string, unknown> };
    };
    const dial = (token: string) =>
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: { Authorization: `Bearer ${token}` },
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      });

    const computer = await pairDevice(host, 'control');
    const { ws: computerWs } = await dial(computer.deviceToken);
    const computerClosed = new Promise<number>((resolve) => computerWs.once('close', (code) => resolve(code)));

    host.setMode('inference');
    const requestSecret = newRequestSecret();
    expect((await post('/remote/pair/request', { requestSecret })).statusCode).toBe(403);
    expect((await post('/remote/pair/request', { requestSecret, deviceKind: 'mobile' })).statusCode).toBe(202);
    const incoming = host.store.listPairRequests()[0]!;
    expect(incoming).toMatchObject({ status: 'pending', requestedScope: 'control', mobile: true });
    const approved = host.store.approvePairRequest(incoming.id, pairingStartOptions(host, 'control'));
    if (!approved.ok) throw new Error(approved.error);

    const pinProof = computePairingPinProof(
      approved.session.pin,
      host.identity.hostId,
      host.identity.certFingerprint256,
    );
    const paired = await post('/remote/pair', { pinProof, requestSecret });
    expect(paired).toMatchObject({ statusCode: 200, body: { scope: 'control' } });
    expect(host.store.listDevices().map((device) => device.mobile === true)).toEqual([false, true]);

    const { ws: phoneWs } = await dial(paired.body.deviceToken as string);
    const phone = createRpcClient(createWsRpcPort(phoneWs), { timeoutMs: 3_000 });
    cleanups.push(() => phone.close());
    host.gateway.disconnectControlSessions();
    expect(await computerClosed).toBe(1008);
    expect((await phone.call({ method: 'GET', path: '/api/after' })).ok).toBe(true);
    await expect(dial(computer.deviceToken)).rejects.toThrow('403');

    // Off limits a phone too, and an open PIN for the engine never grows.
    host.setMode('off');
    await expect(dial(paired.body.deviceToken as string)).rejects.toThrow('403');
    host.setMode('inference');
    const open = host.store.startPairing(pairingStartOptions(host, 'inference'));
    const openProof = computePairingPinProof(open.pin, host.identity.hostId, host.identity.certFingerprint256);
    expect((await post('/remote/pair', { pinProof: openProof, deviceKind: 'mobile' })).statusCode).toBe(403);
  });

  it('an app on a phone that asks for the engine gets the engine only', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const requestSecret = newRequestSecret();
    const post = async (path: string, body: Record<string, unknown>) => {
      const res = await requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'POST',
        path,
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ requestSecret, deviceName: 'iPhone (Legato)', deviceKind: 'mobile', ...body }),
        expectedFingerprint256: host.identity.certFingerprint256,
      });
      return { statusCode: res.statusCode, body: JSON.parse(res.body.toString('utf8')) as Record<string, unknown> };
    };

    expect((await post('/remote/pair/request', { scope: 'inference' })).statusCode).toBe(202);
    const incoming = host.store.listPairRequests()[0]!;
    expect(incoming).toMatchObject({ requestedScope: 'inference', mobile: true });
    const approved = host.store.approvePairRequest(incoming.id, pairingStartOptions(host, 'inference'));
    if (!approved.ok) throw new Error(approved.error);
    const pinProof = computePairingPinProof(
      approved.session.pin,
      host.identity.hostId,
      host.identity.certFingerprint256,
    );
    expect((await post('/remote/pair', { pinProof, scope: 'control' })).statusCode).toBe(403);
    expect(await post('/remote/pair', { pinProof, scope: 'inference' })).toMatchObject({
      statusCode: 200,
      body: { scope: 'inference' },
    });
  });

  it('rate limits: one open request per address, three open in total, and a 30 s cooldown after Deny', async () => {
    let clock = 1_700_000_000_000;
    const host = await createHostFixture({ initialMode: 'control', now: () => clock });

    const first = await askToPair(host);
    await expect(
      requestRemotePairing({
        host: '127.0.0.1',
        port: host.port,
        deviceName: 'Again',
        requestSecret: newRequestSecret(),
      }),
    ).rejects.toMatchObject({ statusCode: 429 });

    for (let i = 1; i < MAX_OPEN_PAIR_REQUESTS; i += 1) {
      const created = host.store.createPairRequest({
        requestSecret: newRequestSecret(),
        deviceName: `Mac ${String(i)}`,
        address: `10.0.0.${String(i)}`,
      });
      expect(created.ok).toBe(true);
    }
    expect(
      host.store.createPairRequest({
        requestSecret: newRequestSecret(),
        deviceName: 'One too many',
        address: '10.0.0.9',
      }),
    ).toMatchObject({ ok: false, status: 429 });

    // The same secret again (the client lost the answer) is the same request, not a second popup.
    const openBefore = host.store.listPairRequests();
    expect(
      host.store.createPairRequest({ requestSecret: first.requestSecret, deviceName: 'Copy', address: '10.0.0.10' }),
    ).toMatchObject({ ok: true, request: { id: openBefore[0]!.id, deviceName: 'MacBook Air', status: 'pending' } });
    await requestRemotePairing({
      host: '127.0.0.1',
      port: host.port,
      deviceName: 'MacBook Air',
      requestSecret: first.requestSecret,
    });
    expect(host.store.listPairRequests()).toEqual(openBefore);
    // A malformed secret or name is a bad request.
    const badRequests = [
      { requestSecret: 'abc', deviceName: 'MacBook Air' },
      { requestSecret: `${'g'.repeat(32)}`, deviceName: 'MacBook Air' },
      { requestSecret: newRequestSecret(), deviceName: '   ' },
      { requestSecret: newRequestSecret(), deviceName: 'Line\nbreak' },
      { requestSecret: newRequestSecret(), deviceName: 'x'.repeat(129) },
      { requestSecret: 42, deviceName: 'MacBook Air' },
    ];
    for (const body of badRequests) {
      const res = await requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'POST',
        path: '/remote/pair/request',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
        expectedFingerprint256: host.identity.certFingerprint256,
      });
      expect(res.statusCode).toBe(400);
    }

    const fromLoopback = host.store.listPairRequests().find((request) => request.address === '127.0.0.1')!;
    expect(host.store.denyPairRequest(fromLoopback.id)).toEqual({ ok: true });
    expect(host.store.denyPairRequest(fromLoopback.id)).toMatchObject({ ok: false, status: 409 });
    expect(
      host.store.createPairRequest({
        requestSecret: first.requestSecret,
        deviceName: 'MacBook Air',
        address: '10.0.0.10',
      }),
    ).toMatchObject({ ok: false, status: 409 });
    expect(await pollRemotePairRequest({ ...first, waitSeconds: 0, knownStatus: 'pending' })).toEqual({
      status: 'denied',
      pinExpiresAt: null,
    });

    await expect(
      requestRemotePairing({
        host: '127.0.0.1',
        port: host.port,
        deviceName: 'Again',
        requestSecret: newRequestSecret(),
      }),
    ).rejects.toMatchObject({ statusCode: 429, message: 'This host declined a moment ago. Try again later.' });
    clock += PAIR_REQUEST_DENY_COOLDOWN_MS - 1;
    await expect(
      requestRemotePairing({
        host: '127.0.0.1',
        port: host.port,
        deviceName: 'Again',
        requestSecret: newRequestSecret(),
      }),
    ).rejects.toMatchObject({ statusCode: 429 });
    clock += 1;
    await askToPair(host, 'Again');

    // Sharing off refuses new requests.
    host.setMode('off');
    await expect(
      requestRemotePairing({
        host: '127.0.0.1',
        port: host.port,
        deviceName: 'Off',
        requestSecret: newRequestSecret(),
      }),
    ).rejects.toMatchObject({ statusCode: 403 });
  });

  it('expires after 60 s, answers a long-poll at its wait cap, and lets the client cancel a pending or approved request', async () => {
    let clock = 1_700_000_000_000;
    const host = await createHostFixture({ initialMode: 'control', now: () => clock });
    const subscribe = vi.spyOn(host.store, 'subscribePairRequests');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });

    const expiring = await askToPair(host);
    const atCap = track(pollRemotePairRequest({ ...expiring, waitSeconds: 1, knownStatus: 'pending' }));
    await until(() => subscribe.mock.calls.length === 1, 'the long-poll to wait');
    await vi.advanceTimersByTimeAsync(999);
    await fetchRemoteHostInfo({ host: '127.0.0.1', port: host.port });
    expect(atCap.settled).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    await until(() => atCap.settled, 'the long-poll to answer at its cap');
    expect(await atCap.result).toEqual({
      status: 'pending',
      pinExpiresAt: null,
    });

    clock += PAIR_REQUEST_TTL_MS - 1;
    expect(host.store.listPairRequests()[0]?.status).toBe('pending');
    clock += 1;
    expect(host.store.listPairRequests()[0]?.status).toBe('expired');
    expect(await pollRemotePairRequest({ ...expiring, waitSeconds: 5, knownStatus: 'pending' })).toEqual({
      status: 'expired',
      pinExpiresAt: null,
    });
    await expect(pollRemotePairRequest({ ...expiring, waitSeconds: 0, knownStatus: 'pending' })).rejects.toMatchObject({
      statusCode: 404,
    });
    clock += PAIR_REQUEST_RETENTION_MS;
    expect(host.store.listPairRequests()).toEqual([]);

    // Client cancel while pending: the waiting long-poll returns at once and the host request closes.
    const pending = await askToPair(host);
    const waiting = track(
      pollRemotePairRequest({ ...pending, waitSeconds: 20, knownStatus: 'pending', timeoutMs: 30_000 }),
    );
    await until(() => subscribe.mock.calls.length === 2, 'the long-poll to wait');
    const cancelStartedAt = Date.now();
    await cancelRemotePairRequest(pending);
    await until(() => waiting.settled, 'the cancel to wake the long-poll');
    expect((await waiting.result).status).toBe('cancelled');
    expect(Date.now() - cancelStartedAt).toBeLessThan(5_000);
    expect(host.store.listPairRequests().find((request) => request.status === 'cancelled')).toBeDefined();
    await cancelRemotePairRequest(pending);

    // Client cancel after approval ends the PIN shown for it.
    const approvedTarget = await askToPair(host);
    const request = host.store.listPairRequests().find((entry) => entry.status === 'pending')!;
    expect(host.store.approvePairRequest(request.id, pairingStartOptions(host, 'control')).ok).toBe(true);
    expect(host.store.getActivePairing()?.requestId).toBe(request.id);
    await cancelRemotePairRequest(approvedTarget);
    expect(host.store.getActivePairing()).toBeNull();
    expect(host.store.listPairRequests().find((entry) => entry.id === request.id)?.status).toBe('cancelled');
  });

  it('takes the request secret from the header only, never from the URL', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const target = await askToPair(host);

    const pollWith = (path: string, headers?: Record<string, string>) =>
      requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'GET',
        path,
        ...(headers !== undefined ? { headers } : {}),
        expectedFingerprint256: host.identity.certFingerprint256,
      });

    expect((await pollWith(`/remote/pair/request?wait=0&requestSecret=${target.requestSecret}`)).statusCode).toBe(400);
    expect(
      (await pollWith('/remote/pair/request?wait=0', { [PAIR_REQUEST_SECRET_HEADER]: newRequestSecret() })).statusCode,
    ).toBe(404);
    expect(
      (await pollWith('/remote/pair/request?wait=soon', { [PAIR_REQUEST_SECRET_HEADER]: target.requestSecret }))
        .statusCode,
    ).toBe(400);
    expect(
      (await pollWith('/remote/pair/request?status=later', { [PAIR_REQUEST_SECRET_HEADER]: target.requestSecret }))
        .statusCode,
    ).toBe(400);
    const ok = await pollWith('/remote/pair/request?wait=0', { [PAIR_REQUEST_SECRET_HEADER]: target.requestSecret });
    expect(ok.statusCode).toBe(200);
    expect(JSON.parse(ok.body.toString('utf8'))).toEqual({ status: 'pending' });

    const wrongMethod = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'PUT',
      path: '/remote/pair/request',
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(wrongMethod.statusCode).toBe(405);
  });

  it('keeps a PIN this Mac made on its own unbound: it pairs without a secret, ignores a stray one, and opens pairing for all', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const session = host.store.startPairing(pairingStartOptions(host, 'inference'));
    expect(session.requestId).toBeNull();
    expect(session.deviceName).toBeNull();
    expect((await fetchRemoteHostInfo({ host: '127.0.0.1', port: host.port })).pairingOpen).toBe(true);

    const paired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      expectedShortCode: session.shortCode,
      requestSecret: newRequestSecret(),
    });
    expect(paired.scope).toBe('inference');

    // Approving a request replaces any other session, and that request ends as declined.
    const replaced = await askToPair(host, 'First');
    const firstId = host.store.listPairRequests().find((entry) => entry.deviceName === 'First')!.id;
    expect(host.store.approvePairRequest(firstId, pairingStartOptions(host, 'control')).ok).toBe(true);
    host.store.startPairing(pairingStartOptions(host, 'control'));
    expect(host.store.getActivePairing()?.requestId).toBeNull();
    expect(await pollRemotePairRequest({ ...replaced, waitSeconds: 0, knownStatus: 'approved' })).toEqual({
      status: 'denied',
      pinExpiresAt: null,
    });
    expect(host.store.approvePairRequest(firstId, pairingStartOptions(host, 'control'))).toMatchObject({
      ok: false,
      status: 409,
    });
    expect(host.store.approvePairRequest('missing', pairingStartOptions(host, 'control'))).toMatchObject({
      ok: false,
      status: 404,
    });
  });

  it('counts every new request for a minute, so withdrawing one does not buy a fresh popup', async () => {
    let clock = 1_700_000_000_000;
    const store = await openRemoteStore({
      dir: await makeTempDir(),
      secretBox: createXorSecretBox(),
      now: () => clock,
    });
    const askAndWithdraw = (address: string): boolean => {
      const requestSecret = newRequestSecret();
      const created = store.createPairRequest({ requestSecret, deviceName: 'MacBook Air', address });
      if (!created.ok) return false;
      expect(store.cancelPairRequest(requestSecret)?.status).toBe('cancelled');
      return true;
    };

    for (let i = 0; i < MAX_PAIR_REQUESTS_PER_ADDRESS; i += 1) expect(askAndWithdraw('10.0.0.1')).toBe(true);
    expect(
      store.createPairRequest({ requestSecret: newRequestSecret(), deviceName: 'MacBook Air', address: '10.0.0.1' }),
    ).toMatchObject({ ok: false, status: 429 });

    for (let i = MAX_PAIR_REQUESTS_PER_ADDRESS; i < MAX_PAIR_REQUESTS_TOTAL; i += 1) {
      expect(askAndWithdraw(`10.0.1.${String(i)}`)).toBe(true);
    }
    expect(askAndWithdraw('10.0.2.1')).toBe(false);

    clock += PAIR_REQUEST_WINDOW_MS;
    expect(askAndWithdraw('10.0.0.1')).toBe(true);
  });

  it('reads paired only once the device record is on disk, and a failed write takes the device back', async () => {
    let gate: Promise<void> | null = null;
    let held = false;
    let failWrite = false;
    const store = await openRemoteStore({
      dir: await makeTempDir(),
      secretBox: createXorSecretBox(),
      writePrivateFile: async (filePath, content) => {
        if (gate !== null) {
          held = true;
          await gate;
        }
        if (failWrite) throw new Error('disk full');
        await atomicWritePrivateFile(filePath, content);
      },
    });
    const start = {
      scope: 'control' as const,
      hostId: 'host-1',
      hostName: 'Mac Studio',
      addresses: ['127.0.0.1'],
      port: 8443,
      certFingerprint256: 'ab'.repeat(32),
      shortCode: 'ABCD-1234',
    };
    const approveNew = (address: string): { id: string; requestSecret: string; pin: string } => {
      const requestSecret = newRequestSecret();
      const created = store.createPairRequest({ requestSecret, deviceName: 'MacBook Air', address });
      if (!created.ok) throw new Error(created.error);
      const approved = store.approvePairRequest(created.request.id, start);
      if (!approved.ok) throw new Error(approved.error);
      return { id: created.request.id, requestSecret, pin: approved.session.pin };
    };
    const consume = (asked: { requestSecret: string; pin: string }) =>
      store.consumePairingPin({
        pin: asked.pin,
        hostId: start.hostId,
        certFingerprint256: start.certFingerprint256,
        deviceName: 'MacBook Air',
        maxAllowedScope: 'control',
        requestSecret: asked.requestSecret,
      });
    const statusOf = (id: string) => store.listPairRequests().find((request) => request.id === id)?.status;

    failWrite = true;
    const failed = approveNew('10.0.0.1');
    await expect(consume(failed)).rejects.toThrow('disk full');
    expect(statusOf(failed.id)).toBe('expired');
    expect(store.listDevices()).toEqual([]);
    expect(store.getActivePairing()).toBeNull();

    failWrite = false;
    let release: () => void = () => undefined;
    gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const slow = approveNew('10.0.0.2');
    const committing = consume(slow);
    await until(() => held, 'the device record write to start');
    expect(store.getActivePairing()).toBeNull();
    expect(statusOf(slow.id)).toBe('approved');
    gate = null;
    release();
    const result = await committing;
    expect(result.ok).toBe(true);
    expect(store.listPairRequests().find((request) => request.id === slow.id)).toMatchObject({
      status: 'paired',
      pairedDeviceId: result.ok ? result.device.id : 'none',
    });
    expect(store.listDevices().map((device) => device.name)).toEqual(['MacBook Air']);
  });
});

// ---------------------------------------------------------------------------
// Device labels: a paired client's current Name and its own host id
// ---------------------------------------------------------------------------

const CLIENT_HOST_ID = 'a'.repeat(32);
const OTHER_HOST_ID = '0123456789abcdef0123456789abcdef';

describe('device labels', () => {
  it('takes a new Name and host id from an authenticated ping, and ignores bad or unauthenticated ones', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const session = host.store.startPairing(pairingStartOptions(host, 'control'));
    const paired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'JYTVH93H6Y',
      deviceHostId: CLIENT_HOST_ID,
      scope: 'inference',
      expectedShortCode: host.identity.shortCode,
    });
    const before = host.store.listDevices()[0]!;
    expect(before).toMatchObject({ name: 'JYTVH93H6Y', peerHostId: CLIENT_HOST_ID, scope: 'inference' });

    const ping = (headers: Record<string, string>) =>
      requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'GET',
        path: '/remote/ping',
        headers,
        expectedFingerprint256: host.identity.certFingerprint256,
      });
    const labelsOf = () => {
      const device = host.store.listDevices()[0]!;
      return { id: device.id, name: device.name, peerHostId: device.peerHostId, scope: device.scope };
    };

    await pingRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      deviceToken: paired.deviceToken,
      labels: { name: 'Ylong 的 MacBook', hostId: OTHER_HOST_ID },
    });
    expect(labelsOf()).toEqual({
      id: before.id,
      name: 'Ylong 的 MacBook',
      peerHostId: OTHER_HOST_ID,
      scope: 'inference',
    });

    const auth = deviceAuthHeaders(paired.deviceToken, null);
    const badLabels: Array<Record<string, string>> = [
      { [DEVICE_NAME_HEADER]: '%E0%A4%A' },
      { [DEVICE_NAME_HEADER]: encodeURIComponent('x'.repeat(129)) },
      { [DEVICE_NAME_HEADER]: encodeURIComponent('   ') },
      { [DEVICE_NAME_HEADER]: encodeURIComponent('Line\nbreak') },
      { [DEVICE_HOST_ID_HEADER]: 'not-a-host-id' },
      { [DEVICE_HOST_ID_HEADER]: `${OTHER_HOST_ID}0` },
    ];
    for (const bad of badLabels) {
      expect((await ping({ ...auth, ...bad })).statusCode).toBe(200);
      expect(labelsOf()).toEqual({
        id: before.id,
        name: 'Ylong 的 MacBook',
        peerHostId: OTHER_HOST_ID,
        scope: 'inference',
      });
    }

    const stranger = await ping(deviceAuthHeaders('not-a-device-token', { name: 'Intruder', hostId: CLIENT_HOST_ID }));
    expect(stranger.statusCode).toBe(401);
    expect(labelsOf().name).toBe('Ylong 的 MacBook');

    // Labels never widen access: the device stays inference-only, so Remote Control is still refused.
    const renamed = deviceAuthHeaders(paired.deviceToken, { name: 'Ylong', hostId: CLIENT_HOST_ID });
    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: renamed,
        verifyTlsSocket(sock) {
          const check = verifyPqSocket(sock, host.identity.certFingerprint256);
          if (!check.ok) throw new Error(check.reason);
        },
        wsOptions: NO_KEEPALIVE,
      }),
    ).rejects.toThrow('403');
    expect(labelsOf()).toEqual({ id: before.id, name: 'Ylong', peerHostId: CLIENT_HOST_ID, scope: 'inference' });
    const pong = await ping(renamed);
    expect(JSON.parse(pong.body.toString('utf8'))).toMatchObject({ scope: 'inference' });

    await host.store.flush();
    const reopened = await openRemoteStore({ dir: join(host.dir, 'store') });
    expect(reopened.listDevices()[0]).toMatchObject({ name: 'Ylong', peerHostId: CLIENT_HOST_ID, scope: 'inference' });
  });

  it('reads the labels on proxied engine calls and never forwards them to the engine', async () => {
    const seen: http.IncomingHttpHeaders[] = [];
    const sidecar = await startHttpServer((req, res) => {
      seen.push({ ...req.headers });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [] }));
    });
    const host = await createHostFixture({ initialMode: 'inference' });
    host.setInferenceTarget({ url: sidecar.url, authToken: 'sidecar-token' });
    const session = host.store.startPairing(pairingStartOptions(host, 'inference'));
    const paired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      expectedShortCode: host.identity.shortCode,
    });
    expect(host.store.listDevices()[0]).toMatchObject({ name: 'MacBook Air', peerHostId: null });

    const res = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/v1/models',
      headers: deviceAuthHeaders(paired.deviceToken, { name: 'Ylong', hostId: CLIENT_HOST_ID }),
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(res.statusCode).toBe(200);
    expect(seen).toHaveLength(1);
    expect(seen[0]![DEVICE_NAME_HEADER]).toBeUndefined();
    expect(seen[0]![DEVICE_HOST_ID_HEADER]).toBeUndefined();
    expect(seen[0]!['x-api-key']).toBe('sidecar-token');
    expect(host.store.listDevices()[0]).toMatchObject({ name: 'Ylong', peerHostId: CLIENT_HOST_ID });
  });

  it('keeps the host id from the pair body, else from the approved request, and ignores a malformed one', async () => {
    const host = await createHostFixture({ initialMode: 'control' });

    const requestSecret = newRequestSecret();
    await requestRemotePairing({
      host: '127.0.0.1',
      port: host.port,
      deviceName: 'MacBook Air',
      deviceHostId: CLIENT_HOST_ID,
      requestSecret,
    });
    const requestId = host.store.listPairRequests()[0]!.id;
    const approved = host.store.approvePairRequest(requestId, pairingStartOptions(host, 'control'));
    const pin = approved.ok ? approved.session.pin : '';
    const viaRequest = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin,
      deviceName: 'MacBook Air',
      expectedShortCode: host.identity.shortCode,
      requestSecret,
    });

    const session = host.store.startPairing(pairingStartOptions(host, 'control'));
    const viaBody = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Pro',
      deviceHostId: OTHER_HOST_ID.toUpperCase(),
      expectedShortCode: host.identity.shortCode,
    });

    const session2 = host.store.startPairing(pairingStartOptions(host, 'control'));
    const malformed = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session2.pin,
      deviceName: 'iMac',
      deviceHostId: 'not-a-host-id',
      expectedShortCode: host.identity.shortCode,
    });

    const byId = new Map(host.store.listDevices().map((device) => [device.id, device.peerHostId]));
    expect(byId.get(viaRequest.deviceId)).toBe(CLIENT_HOST_ID);
    expect(byId.get(viaBody.deviceId)).toBe(OTHER_HOST_ID);
    expect(byId.get(malformed.deviceId)).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// One row per device: a new pairing replaces the old one, and Forget on the device removes it
// ---------------------------------------------------------------------------

describe('one pairing per device', () => {
  const controlRuntime: RpcRuntime = {
    call: async () => ({ ok: true, status: 200, body: {} }),
    subscribe: () => () => {},
    watchLive: () => () => {},
  };

  async function controlHost() {
    const disposers: Array<() => void> = [];
    cleanups.push(() => {
      for (const dispose of disposers) dispose();
    });
    return await createHostFixture({
      initialMode: 'control',
      openControlPort: async () => {
        const channel = new MessageChannel();
        disposers.push(serveRuntimeOverPort(controlRuntime, bindEventTargetPort(channel.port1)));
        return bindEventTargetPort(channel.port2);
      },
    });
  }

  type Host = Awaited<ReturnType<typeof controlHost>>;

  const waitFor = async (done: () => boolean, what: string): Promise<void> => {
    const end = Date.now() + 3_000;
    while (!done()) {
      if (Date.now() > end) throw new Error(`Timed out waiting for ${what}`);
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
  };

  const pair = async (host: Host, deviceName: string, deviceHostId?: string) => {
    const session = host.store.startPairing(pairingStartOptions(host, 'control'));
    return await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName,
      ...(deviceHostId !== undefined ? { deviceHostId } : {}),
      scope: 'control',
      expectedShortCode: host.identity.shortCode,
    });
  };

  const target = (host: Host, deviceToken: string) => ({
    host: '127.0.0.1',
    port: host.port,
    certFingerprint256: host.identity.certFingerprint256,
    deviceToken,
    labels: { name: 'any', hostId: null },
  });

  const openControl = async (host: Host, deviceToken: string) => {
    const { ws } = await connectWebSocket({
      host: '127.0.0.1',
      port: host.port,
      path: '/remote/rpc',
      tls: createPqTlsClientOptions({
        host: '127.0.0.1',
        port: host.port,
        expectedFingerprint256: host.identity.certFingerprint256,
      }),
      headers: { Authorization: `Bearer ${deviceToken}` },
      verifyTlsSocket(sock) {
        const check = verifyPqSocket(sock, host.identity.certFingerprint256);
        if (!check.ok) throw new Error(check.reason);
      },
      wsOptions: NO_KEEPALIVE,
    });
    const closed = new Promise<void>((resolve) => ws.once('close', () => resolve()));
    cleanups.push(() => ws.terminate());
    // In an object: an async function that returns the promise itself would wait for the close.
    return { closed };
  };

  const ids = (host: Host) =>
    host.store
      .listDevices()
      .map((device) => device.id)
      .sort();

  it('ends the older pairings of a device that pairs again, and their connections, and no other device', async () => {
    const host = await controlHost();
    const first = await pair(host, 'LYN', CLIENT_HOST_ID);
    const other = await pair(host, 'MacBook Pro', OTHER_HOST_ID);
    const noId = await pair(host, 'iMac');
    const noIdAgain = await pair(host, 'iMac');
    const { closed } = await openControl(host, first.deviceToken);
    await waitFor(() => host.gateway.getConnectedDeviceIds().has(first.deviceId), 'the control session');

    const again = await pair(host, 'LYN', CLIENT_HOST_ID);
    await closed;
    expect(host.gateway.getConnectedDeviceIds().size).toBe(0);
    expect(ids(host)).toEqual([other.deviceId, noId.deviceId, noIdAgain.deviceId, again.deviceId].sort());
    await expect(pingRemoteHost(target(host, first.deviceToken))).rejects.toMatchObject({ statusCode: 401 });
    expect((await pingRemoteHost(target(host, again.deviceToken))).ok).toBe(true);
    expect((await pingRemoteHost(target(host, other.deviceToken))).ok).toBe(true);

    const reopened = await openRemoteStore({ dir: join(host.dir, 'store'), secretBox: createXorSecretBox() });
    expect(ids({ ...host, store: reopened })).toEqual(ids(host));
  });

  it('saves the new pairing and the end of the older one in one write, also when two pairings overlap', async () => {
    const dir = await makeTempDir('portato-pair-again-');
    let failWrites = false;
    let configWrites = 0;
    const store = await openRemoteStore({
      dir,
      secretBox: createPlainSecretBox(),
      writePrivateFile: async (path, content) => {
        if (failWrites && path.endsWith('config.json')) throw new Error('simulated ENOSPC');
        if (path.endsWith('config.json')) configWrites += 1;
        await atomicWritePrivateFile(path, content);
      },
    });
    const identity = await loadOrCreateHostIdentity(dir, 'Studio');
    const consume = () => {
      const session = store.startPairing({
        scope: 'control',
        hostId: identity.hostId,
        hostName: 'Studio',
        addresses: ['127.0.0.1'],
        port: 8443,
        certFingerprint256: identity.certFingerprint256,
        shortCode: identity.shortCode,
      });
      return store.consumePairingPin({
        pinProof: computePairingPinProof(session.pin, identity.hostId, identity.certFingerprint256),
        hostId: identity.hostId,
        certFingerprint256: identity.certFingerprint256,
        deviceName: 'LYN',
        deviceHostId: CLIENT_HOST_ID,
        requestedScope: 'control',
        maxAllowedScope: 'control',
      });
    };
    const first = await consume();
    if (!first.ok) throw new Error('the first pairing failed');
    expect(first.replacedDeviceIds).toEqual([]);

    failWrites = true;
    await expect(consume()).rejects.toThrow(/ENOSPC/);
    expect(store.listDevices().map((device) => device.id)).toEqual([first.device.id]);
    expect(store.authenticateDevice(first.deviceToken)?.id).toBe(first.device.id);

    failWrites = false;
    configWrites = 0;
    const again = await consume();
    if (!again.ok) throw new Error('the second pairing failed');
    expect(again.replacedDeviceIds).toEqual([first.device.id]);
    expect(store.listDevices().map((device) => device.id)).toEqual([again.device.id]);
    expect(configWrites).toBe(1);

    const [early, late] = await Promise.all([consume(), consume()]);
    if (!early.ok || !late.ok) throw new Error('an overlapping pairing failed');
    for (const open of [store, await openRemoteStore({ dir, secretBox: createPlainSecretBox() })]) {
      expect(open.listDevices().map((device) => device.id)).toEqual([late.device.id]);
      expect(open.authenticateDevice(late.deviceToken)?.id).toBe(late.device.id);
      for (const old of [first, again, early]) expect(open.authenticateDevice(old.deviceToken)).toBeNull();
    }
  });

  it('lets a device end its own pairing, and only with its own token', async () => {
    const host = await controlHost();
    const mine = await pair(host, 'LYN', CLIENT_HOST_ID);
    const other = await pair(host, 'MacBook Pro', OTHER_HOST_ID);
    const { closed } = await openControl(host, mine.deviceToken);
    await waitFor(() => host.gateway.getConnectedDeviceIds().has(mine.deviceId), 'the control session');

    const unpair = (headers: Record<string, string>) =>
      requestOverPqTls({
        host: '127.0.0.1',
        port: host.port,
        method: 'DELETE',
        path: '/remote/pair',
        headers,
        expectedFingerprint256: host.identity.certFingerprint256,
      });
    expect((await unpair({})).statusCode).toBe(401);
    expect((await unpair({ authorization: 'Bearer not-a-token' })).statusCode).toBe(401);
    expect(ids(host)).toEqual([mine.deviceId, other.deviceId].sort());

    await unpairFromRemoteHost(target(host, mine.deviceToken));
    await closed;
    expect(ids(host)).toEqual([other.deviceId]);
    await expect(pingRemoteHost(target(host, mine.deviceToken))).rejects.toMatchObject({ statusCode: 401 });
    expect((await pingRemoteHost(target(host, other.deviceToken))).ok).toBe(true);
    // Done already: a second Forget has nothing left to end.
    await unpairFromRemoteHost(target(host, mine.deviceToken));
  });
});

// ---------------------------------------------------------------------------
// A saved host's Name: the ping reply and the store's rename
// ---------------------------------------------------------------------------

async function startPqServer(identity: HostIdentity, body: string): Promise<number> {
  const server = https.createServer(createPqTlsServerOptions(identity), (_req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(body);
  });
  const port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      const addr = server.address();
      if (addr === null || typeof addr === 'string') {
        reject(new Error('Expected TCP address'));
        return;
      }
      resolve(addr.port);
    });
  });
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  );
  return port;
}

describe("a saved host's Name", () => {
  it('reads the host id and Name from the ping reply, and refuses a reply it cannot read', async () => {
    const host = await createHostFixture({ initialMode: 'inference', hostName: 'Mac Studio' });
    const session = host.store.startPairing(pairingStartOptions(host, 'inference'));
    const paired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: host.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      expectedShortCode: host.identity.shortCode,
    });
    const target = {
      host: '127.0.0.1',
      certFingerprint256: host.identity.certFingerprint256,
      deviceToken: paired.deviceToken,
      labels: { name: 'MacBook Air', hostId: CLIENT_HOST_ID },
    };

    await expect(pingRemoteHost({ ...target, port: host.port })).resolves.toEqual({
      ok: true,
      hostId: host.identity.hostId,
      name: 'Mac Studio',
      scope: 'inference',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay: null,
      path: 'direct',
    });

    const good = {
      ok: true,
      hostId: host.identity.hostId,
      name: 'Mac Studio',
      scope: 'inference',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
    };
    const readable = await startPqServer(host.identity, JSON.stringify(good));
    await expect(pingRemoteHost({ ...target, port: readable })).resolves.toEqual({ ...good, path: 'direct' });
    const notJson = await startPqServer(host.identity, '{"ok":true');
    await expect(pingRemoteHost({ ...target, port: notJson })).rejects.toThrow('invalid JSON for /remote/ping');
    const unreadable = [
      { ...good, name: '' },
      { ...good, hostId: 7 },
      { ...good, scope: 'root' },
      { ...good, ok: false },
      { ...good, engineRunning: 'yes' },
    ];
    for (const body of unreadable) {
      const port = await startPqServer(host.identity, JSON.stringify(body));
      await expect(pingRemoteHost({ ...target, port })).rejects.toThrow(
        '/remote/ping response is missing required fields',
      );
    }
  });

  it('tells a paired device its relay, that it has none, or nothing while it cannot read the relay', async () => {
    const endpoint: RelayEndpoint = {
      url: 'https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
      accessKey: newRelayKey(),
    };
    let relay: RelayEndpoint | null = endpoint;
    const host = await createHostFixture({ initialMode: 'inference', getRelay: () => relay });
    const pair = () =>
      pairWithRemoteHost({
        host: '127.0.0.1',
        port: host.port,
        pin: host.store.startPairing(pairingStartOptions(host, 'inference')).pin,
        deviceName: 'MacBook Air',
        expectedShortCode: host.identity.shortCode,
      });
    const paired = await pair();
    expect(paired.relay).toEqual(endpoint);
    const target = {
      host: '127.0.0.1',
      certFingerprint256: host.identity.certFingerprint256,
      deviceToken: paired.deviceToken,
      labels: { name: 'MacBook Air', hostId: CLIENT_HOST_ID },
    };
    expect((await pingRemoteHost({ ...target, port: host.port })).relay).toEqual(endpoint);

    relay = null;
    const config = vi.spyOn(host.store, 'getCloudflareConfig').mockReturnValue({
      accountId: 'acc-1',
      accountName: 'Alice',
      scriptName: 'portato-relay-1a2b3c4d5e6f7a8b',
      subdomain: 'alice',
      url: endpoint.url,
      deployedVersion: '1',
      auth: 'oauth',
    });
    cleanups.push(() => config.mockRestore());
    expect('relay' in (await pingRemoteHost({ ...target, port: host.port }))).toBe(false);
    expect('relay' in (await pair())).toBe(false);

    config.mockReturnValue(null);
    expect((await pingRemoteHost({ ...target, port: host.port })).relay).toBeNull();
    expect((await pair()).relay).toBeNull();

    const good = {
      ok: true,
      hostId: host.identity.hostId,
      name: 'Mac Studio',
      scope: 'inference',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
    };
    for (const [body, read] of [
      [good, undefined],
      [{ ...good, relay: null }, null],
      [{ ...good, relay: endpoint }, endpoint],
    ] as const) {
      const port = await startPqServer(host.identity, JSON.stringify(body));
      const reply = await pingRemoteHost({ ...target, port });
      expect([body, 'relay' in reply, reply.relay]).toEqual([body, read !== undefined, read]);
    }
    const unusable = [
      { ...good, relay: false },
      { ...good, relay: endpoint.url },
      { ...good, relay: {} },
      { ...good, relay: { url: endpoint.url } },
      { ...good, relay: { url: endpoint.url, accessKey: 'short' } },
      { ...good, relay: { url: 'https://evil.example.com', accessKey: endpoint.accessKey } },
    ];
    for (const body of unusable) {
      const port = await startPqServer(host.identity, JSON.stringify(body));
      await expect(pingRemoteHost({ ...target, port })).rejects.toThrow(
        '/remote/ping response has a relay this Mac cannot use',
      );
    }
  });

  it('renames a saved host with the pairing name rules and keeps the new Name on disk', async () => {
    const dir = join(await makeTempDir('portato-store-'), 'remote');
    const secretBox = createXorSecretBox();
    const store = await openRemoteStore({ dir, secretBox });
    const saved: SavedRemoteHost = {
      hostId: 'c'.repeat(32),
      name: 'Mac Studio',
      kind: 'portato',
      host: '127.0.0.1',
      port: 7443,
      addresses: ['127.0.0.1'],
      certFingerprint256: `${'AB:'.repeat(31)}AB`,
      scope: 'control',
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: 1700000000000,
      tokenLink: null,
    };
    await store.upsertSavedHost(saved, 'device-token');

    for (const rejected of ['', '   ', 'x'.repeat(129), 'Line\nbreak', 'Tab\there', 'Mac Studio', '  Mac Studio  ']) {
      expect(await store.renameSavedHost(saved.hostId, rejected)).toBe(false);
    }
    expect(await store.renameSavedHost('d'.repeat(32), 'Studio 2')).toBe(false);
    expect(store.getSavedHost(saved.hostId)?.name).toBe('Mac Studio');

    expect(await store.renameSavedHost(saved.hostId, '  Ylong 的 Mac Studio  ')).toBe(true);
    expect(store.getSavedHost(saved.hostId)?.name).toBe('Ylong 的 Mac Studio');
    expect(await store.renameSavedHost(saved.hostId, 'x'.repeat(128))).toBe(true);

    const reopened = await openRemoteStore({ dir, secretBox });
    expect(reopened.getSavedHost(saved.hostId)).toEqual({ ...saved, name: 'x'.repeat(128) });
    expect(reopened.getHostToken(saved.hostId)).toBe('device-token');
  });
});

describe("a host's device kind", () => {
  it('rides in the pair and ping replies; a host without one sends none, and an unknown one reads as a device', async () => {
    const spark = await createHostFixture({ initialMode: 'inference', getDeviceKind: () => 'rtx-spark' });
    const session = spark.store.startPairing(pairingStartOptions(spark, 'inference'));
    const paired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: spark.port,
      pin: session.pin,
      deviceName: 'MacBook Air',
      expectedShortCode: spark.identity.shortCode,
    });
    expect(paired.deviceKind).toBe('rtx-spark');
    const target = {
      host: '127.0.0.1',
      certFingerprint256: spark.identity.certFingerprint256,
      deviceToken: paired.deviceToken,
      labels: { name: 'MacBook Air', hostId: CLIENT_HOST_ID },
    };
    expect((await pingRemoteHost({ ...target, port: spark.port })).deviceKind).toBe('rtx-spark');

    const good = {
      ok: true,
      hostId: spark.identity.hostId,
      name: 'Spark',
      scope: 'inference',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
    };
    const newer = await startPqServer(spark.identity, JSON.stringify({ ...good, deviceKind: 'jetson' }));
    expect((await pingRemoteHost({ ...target, port: newer })).deviceKind).toBe('device');
    const older = await startPqServer(spark.identity, JSON.stringify(good));
    expect('deviceKind' in (await pingRemoteHost({ ...target, port: older }))).toBe(false);

    const plain = await createHostFixture({ initialMode: 'inference' });
    const plainSession = plain.store.startPairing(pairingStartOptions(plain, 'inference'));
    const plainPaired = await pairWithRemoteHost({
      host: '127.0.0.1',
      port: plain.port,
      pin: plainSession.pin,
      deviceName: 'MacBook Air',
      expectedShortCode: plain.identity.shortCode,
    });
    expect(plainPaired.deviceKind).toBeNull();
  });

  it("keeps a saved host's kind on disk, and reads a kind this build does not know as a device", async () => {
    const dir = join(await makeTempDir('portato-store-'), 'remote');
    const secretBox = createXorSecretBox();
    const store = await openRemoteStore({ dir, secretBox });
    const saved: SavedRemoteHost = {
      hostId: 'c'.repeat(32),
      name: 'Spark',
      kind: 'portato',
      host: '127.0.0.1',
      port: 7443,
      addresses: ['127.0.0.1'],
      scope: 'control',
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: 1700000000000,
      tokenLink: null,
    };
    await store.upsertSavedHost(saved, 'device-token');
    expect(await store.setHostDeviceKind(saved.hostId, 'dgx-spark')).toBe(true);
    expect(await store.setHostDeviceKind(saved.hostId, 'dgx-spark')).toBe(false);
    expect(await store.setHostDeviceKind('d'.repeat(32), 'mac')).toBe(false);
    await store.flush();
    expect((await openRemoteStore({ dir, secretBox })).getSavedHost(saved.hostId)?.deviceKind).toBe('dgx-spark');

    const configPath = join(dir, 'config.json');
    const config = JSON.parse(await readFile(configPath, 'utf8')) as { savedHosts: Array<Record<string, unknown>> };
    config.savedHosts[0]!.deviceKind = 'jetson';
    await writeFile(configPath, JSON.stringify(config));
    expect((await openRemoteStore({ dir, secretBox })).getSavedHost(saved.hostId)?.deviceKind).toBe('device');
  });
});

// ---------------------------------------------------------------------------
// /remote/manage/*: engine start and stop, models and downloads of this host
// ---------------------------------------------------------------------------

const JOB_ID = '3f1f4c1e-8a0e-4a52-9b57-0d4f3c0f7a11';

type HostFixture = Awaited<ReturnType<typeof createHostFixture>>;

async function pairDevice(
  host: HostFixture,
  scope: RemoteScope = 'inference',
  deviceName = 'MacBook Air',
): Promise<{ deviceId: string; deviceToken: string }> {
  const session = host.store.startPairing(pairingStartOptions(host, scope));
  return await pairWithRemoteHost({
    host: '127.0.0.1',
    port: host.port,
    pin: session.pin,
    deviceName,
    scope,
    expectedShortCode: session.shortCode,
  });
}

async function pairPhone(host: HostFixture, scope: RemoteScope = 'control', deviceHostId?: string) {
  const session = host.store.startPairing(pairingStartOptions(host, scope));
  const paired = await host.store.consumePairingPin({
    pin: session.pin,
    hostId: host.identity.hostId,
    certFingerprint256: host.identity.certFingerprint256,
    deviceName: 'iPhone',
    deviceHostId,
    mobile: true,
    maxAllowedScope: scope,
  });
  if (!paired.ok) throw new Error(paired.error);
  return { deviceId: paired.device.id, deviceToken: paired.deviceToken };
}

/** The headers and a part of the body of a `PUT /remote/push` or the like; `finish` sends the rest. */
async function sendSlowly(host: HostFixture, token: string, call: string, body: string) {
  const { socket } = await openVerifiedPqTlsSocket({
    host: '127.0.0.1',
    port: host.port,
    expectedFingerprint256: host.identity.certFingerprint256,
  });
  cleanups.push(() => {
    socket.destroy();
  });
  let answer = '';
  socket.on('data', (chunk: Buffer) => {
    answer += chunk.toString('utf8');
  });
  socket.on('error', () => {});
  const seen = vi.spyOn(host.store, 'authenticateDevice');
  socket.write(
    `${call} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${token}\r\n` +
      `Content-Length: ${String(body.length)}\r\n\r\n${body.slice(0, 4)}`,
  );
  await until(() => seen.mock.calls.length > 0, 'the request headers');
  seen.mockRestore();
  return {
    finish: () => socket.write(body.slice(4)),
    answer: () => answer,
  };
}

/** `path` goes out as written: Node's client neither decodes nor normalizes it. */
async function callManage(
  host: HostFixture,
  token: string | null,
  method: string,
  path: string,
  body?: string,
): Promise<{ status: number; body: Record<string, unknown>; text: string }> {
  const res = await requestOverPqTls({
    host: '127.0.0.1',
    port: host.port,
    method,
    path,
    ...(token !== null ? { headers: { authorization: `Bearer ${token}` } } : {}),
    ...(body !== undefined ? { body } : {}),
    expectedFingerprint256: host.identity.certFingerprint256,
  });
  const text = res.body.toString('utf8');
  return { status: res.statusCode, body: text === '' ? {} : (JSON.parse(text) as Record<string, unknown>), text };
}

/** Sends `head` byte for byte and resolves with everything the host answers until it closes. */
async function sendRaw(host: HostFixture, head: string): Promise<string> {
  const { socket } = await openVerifiedPqTlsSocket({
    host: '127.0.0.1',
    port: host.port,
    expectedFingerprint256: host.identity.certFingerprint256,
  });
  cleanups.push(() => {
    socket.destroy();
  });
  return await new Promise<string>((resolve) => {
    let text = '';
    socket.on('data', (chunk: Buffer) => {
      text += chunk.toString('utf8');
    });
    socket.on('error', () => {});
    socket.once('close', () => resolve(text));
    socket.write(head);
  });
}

function runtimeReply(request: RemoteHostApiRequest): unknown {
  switch (request.path) {
    case 'host':
      return { totalMemBytes: 8, diskFreeBytes: 4, platform: 'darwin', engineControl: true };
    case 'models':
      return { dir: '/Users/ada/models', models: [], companions: [], warnings: [] };
    case 'catalog':
    case 'catalog/updates':
      return { items: [] };
    case 'engine/start':
      return { requested: 'start' };
    case 'engine/stop':
      return { requested: 'stop' };
    case 'downloads':
      return request.method === 'GET' ? { jobs: [] } : { id: JOB_ID, slug: 'qwen', repo: 'org/repo', kind: 'install' };
    default:
      return { cancelled: true, id: JOB_ID };
  }
}

function answering(calls: RemoteHostApiRequest[]): (request: RemoteHostApiRequest) => Promise<HostControlOutcome> {
  return async (request) => {
    calls.push(request);
    const status = request.method === 'POST' && request.path === 'downloads' ? 202 : 200;
    return { kind: 'answered', response: { ok: true, status, body: runtimeReply(request) } };
  };
}

describe('Remote host management for paired devices', () => {
  it("does not pass on the engine's own refresh and standby routes", async () => {
    const host = await createHostFixture({ initialMode: 'control', callRuntime: answering([]) });
    const { deviceToken } = await pairDevice(host, 'control');
    expect((await callManage(host, deviceToken, 'POST', '/v1/models/refresh')).status).toBe(404);
    expect((await callManage(host, deviceToken, 'POST', '/v1/memory/standby')).status).toBe(404);
  });

  it('serves the nine calls to a device of either scope', async () => {
    for (const scope of ['inference', 'control'] as const) {
      const calls: RemoteHostApiRequest[] = [];
      const host = await createHostFixture({
        initialMode: scope,
        callRuntime: answering(calls),
        getEngineState: () => 'stopped',
      });
      const { deviceToken } = await pairDevice(host, scope);

      expect(await callManage(host, deviceToken, 'GET', '/remote/manage/host')).toMatchObject({
        status: 200,
        body: { totalMemBytes: 8, engineControl: true, engine: 'stopped' },
      });
      expect((await callManage(host, deviceToken, 'GET', '/remote/manage/models')).body).toEqual({
        models: [],
        companions: [],
        warnings: [],
      });
      expect((await callManage(host, deviceToken, 'GET', '/remote/manage/catalog')).status).toBe(200);
      expect((await callManage(host, deviceToken, 'GET', '/remote/manage/catalog/updates')).status).toBe(200);
      expect((await callManage(host, deviceToken, 'GET', '/remote/manage/downloads')).body).toEqual({ jobs: [] });
      expect(
        await callManage(host, deviceToken, 'POST', '/remote/manage/downloads', JSON.stringify({ slug: 'qwen' })),
      ).toMatchObject({ status: 202, body: { id: JOB_ID, slug: 'qwen', repo: 'org/repo', kind: 'install' } });
      expect((await callManage(host, deviceToken, 'DELETE', `/remote/manage/downloads/${JOB_ID}`)).body).toEqual({
        cancelled: true,
        id: JOB_ID,
      });
      expect((await callManage(host, deviceToken, 'POST', '/remote/manage/engine/start')).body).toEqual({
        requested: 'start',
      });
      expect((await callManage(host, deviceToken, 'POST', '/remote/manage/engine/stop')).body).toEqual({
        requested: 'stop',
      });

      expect(calls).toEqual([
        { method: 'GET', path: 'host' },
        { method: 'GET', path: 'models' },
        { method: 'GET', path: 'catalog' },
        { method: 'GET', path: 'catalog/updates' },
        { method: 'GET', path: 'downloads' },
        { method: 'POST', path: 'downloads', body: { slug: 'qwen' } },
        { method: 'DELETE', path: `downloads/${JOB_ID}` },
        { method: 'POST', path: 'engine/start' },
        { method: 'POST', path: 'engine/stop' },
      ]);
    }
  });

  it('refuses a caller without a live token and every call while sharing is off, before anything reaches the runtime', async () => {
    const calls: RemoteHostApiRequest[] = [];
    const host = await createHostFixture({ initialMode: 'inference', callRuntime: answering(calls) });
    const { deviceId, deviceToken } = await pairDevice(host);

    for (const token of [null, 'not-a-token']) {
      for (const [method, path] of [
        ['GET', '/remote/manage/models'],
        ['POST', '/remote/manage/engine/stop'],
        ['GET', '/remote/manage/no-such-route'],
      ] as const) {
        expect(await callManage(host, token, method, path)).toMatchObject({
          status: 401,
          body: { error: { type: 'unauthorized' } },
        });
      }
    }

    host.setMode('off');
    for (const token of [deviceToken, null]) {
      expect(await callManage(host, token, 'POST', '/remote/manage/engine/start')).toMatchObject({
        status: 403,
        body: { error: { type: 'sharing_disabled' } },
      });
    }
    host.setMode('inference');

    await host.store.revokeDevice(deviceId);
    expect((await callManage(host, deviceToken, 'GET', '/remote/manage/host')).status).toBe(401);
    expect(calls).toEqual([]);
  });

  it('finds nothing at a path that only a normalizer or a decoder would read as a listed one', async () => {
    const calls: RemoteHostApiRequest[] = [];
    const host = await createHostFixture({ initialMode: 'control', callRuntime: answering(calls) });
    const { deviceToken } = await pairDevice(host, 'control');

    for (const path of [
      '/remote/manage/',
      '/remote/manage',
      '/remote/manage/host/',
      '/remote/manage/host?x=1',
      '/remote/manage/%68ost',
      '/remote/manage/./host',
      '/remote/manage/x/../host',
      '/remote/manage/x/%2e%2e/host',
      '/remote/manage/catalog%2Fupdates',
      '/remote/manage//host',
      '/remote/./manage/host',
      '/remote/%2e/manage/host',
      '/remote/x/../manage/host',
      '/v1/../remote/manage/host',
      '/Remote/manage/host',
      '/remote%2Fmanage/host',
      '/remote/manage\\host',
      '/remote/manage/models/qwen',
      '/remote/manage/sessions',
      '/remote/manage/api/models',
      '/remote/manage/../api/models',
      '/remote/manage/runtime/live',
      '/remote/manage/downloads/adopt-plan/x',
      `/remote/manage/downloads/${JOB_ID}/events`,
      '/remote/manage/downloads/..%2Fmodels',
    ]) {
      const answer = await callManage(host, deviceToken, 'GET', path);
      expect(answer.status, path).toBe(404);
      expect(answer.body, path).toMatchObject({ error: { type: 'not_found' } });
    }

    for (const [method, path] of [
      ['DELETE', '/remote/manage/models'],
      ['PUT', '/remote/manage/downloads'],
      ['HEAD', '/remote/manage/host'],
      ['GET', '/remote/manage/engine/start'],
      ['POST', '/remote/manage/downloads/adopt-plan'],
    ] as const) {
      expect((await callManage(host, deviceToken, method, path)).status, `${method} ${path}`).toBe(405);
    }

    // Methods are case-sensitive, and the parser refuses one it does not know.
    const lower = await sendRaw(
      host,
      `get /remote/manage/host HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${deviceToken}\r\n\r\n`,
    );
    expect(lower).not.toContain(' 200 ');
    expect(calls).toEqual([]);
  });

  it('takes exactly { slug } for a download and no body anywhere else', async () => {
    const calls: RemoteHostApiRequest[] = [];
    const host = await createHostFixture({ initialMode: 'inference', callRuntime: answering(calls) });
    const { deviceToken } = await pairDevice(host);
    const post = (body?: string) => callManage(host, deviceToken, 'POST', '/remote/manage/downloads', body);

    for (const body of [
      undefined,
      '',
      'not json',
      '[]',
      '"qwen"',
      '{}',
      '{"slug":""}',
      '{"slug":7}',
      '{"slug":"qwen","locate":"x"}',
      '{"slug":"qwen","replaceBlocker":{"kind":"directory"}}',
      `{"slug":"qwen","adopt":"${'f'.repeat(64)}"}`,
      '{"slug":"qwen","__proto__":{"adopt":"x"}}',
    ]) {
      expect(await post(body), String(body)).toMatchObject({
        status: 400,
        body: { error: { type: 'invalid_request' } },
      });
    }
    expect(await post(JSON.stringify({ slug: 'q'.repeat(5_000) }))).toMatchObject({
      status: 413,
      body: { error: { type: 'payload_too_large' } },
    });

    for (const [method, path] of [
      ['POST', '/remote/manage/engine/start'],
      ['POST', '/remote/manage/engine/stop'],
      ['DELETE', `/remote/manage/downloads/${JOB_ID}`],
      ['GET', '/remote/manage/models'],
    ] as const) {
      expect((await callManage(host, deviceToken, method, path, '{}')).status, `${method} ${path}`).toBe(400);
    }
    const chunked = await sendRaw(
      host,
      `POST /remote/manage/engine/stop HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${deviceToken}\r\n` +
        'Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n',
    );
    expect(chunked).toContain('HTTP/1.1 400');
    expect(calls).toEqual([]);
  });

  it('makes no change for a device removed, or a mode switched off, while its body was on the way', async () => {
    const calls: RemoteHostApiRequest[] = [];
    const host = await createHostFixture({ initialMode: 'inference', callRuntime: answering(calls) });
    const body = JSON.stringify({ slug: 'qwen' });

    const startSlowly = async (token: string): Promise<{ finish: () => void; answer: Promise<string> }> => {
      const { socket } = await openVerifiedPqTlsSocket({
        host: '127.0.0.1',
        port: host.port,
        expectedFingerprint256: host.identity.certFingerprint256,
      });
      cleanups.push(() => {
        socket.destroy();
      });
      const answer = new Promise<string>((resolve) => {
        socket.once('data', (chunk: Buffer) => resolve(chunk.toString('utf8')));
        socket.on('error', () => {});
        socket.once('close', () => resolve(''));
      });
      const seen = vi.spyOn(host.store, 'authenticateDevice');
      socket.write(
        `POST /remote/manage/downloads HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${token}\r\n` +
          `Content-Length: ${String(body.length)}\r\n\r\n${body.slice(0, 4)}`,
      );
      await until(() => seen.mock.calls.length > 0, 'the request headers');
      seen.mockRestore();
      return { finish: () => socket.write(body.slice(4)), answer };
    };

    const revoked = await pairDevice(host);
    const first = await startSlowly(revoked.deviceToken);
    await host.store.revokeDevice(revoked.deviceId);
    first.finish();
    expect(await first.answer).toContain('HTTP/1.1 401');

    const kept = await pairDevice(host);
    const second = await startSlowly(kept.deviceToken);
    host.setMode('off');
    second.finish();
    expect(await second.answer).toContain('HTTP/1.1 403');
    expect(calls).toEqual([]);
  });

  it('holds back a start that waits for the runtime once the device gave the call up', async () => {
    let allowed: (() => boolean) | null = null;
    const host = await createHostFixture({
      initialMode: 'inference',
      callRuntime: (_request, stillAllowed) => {
        allowed = stillAllowed;
        return new Promise(() => {});
      },
    });
    const { deviceToken } = await pairDevice(host);
    const { socket } = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: host.port,
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    socket.on('error', () => {});
    socket.write(
      `POST /remote/manage/engine/start HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${deviceToken}\r\nContent-Length: 0\r\n\r\n`,
    );
    await until(() => allowed !== null, 'the runtime call');
    expect(allowed!()).toBe(true);
    socket.destroy();
    await until(() => !allowed!(), 'the closed call');
  });

  it('keeps the answer from a device removed, or a mode switched off, while the runtime worked', async () => {
    let release: ((outcome: HostControlOutcome) => void) | null = null;
    const host = await createHostFixture({
      initialMode: 'inference',
      callRuntime: () =>
        new Promise((resolve) => {
          release = resolve;
        }),
    });
    const done = (): void => {
      release?.({
        kind: 'answered',
        response: { ok: true, status: 200, body: { models: [], companions: [], warnings: [], dir: '/Users/ada' } },
      });
      release = null;
    };

    const revoked = await pairDevice(host);
    const first = callManage(host, revoked.deviceToken, 'GET', '/remote/manage/models');
    await until(() => release !== null, 'the runtime call');
    await host.store.revokeDevice(revoked.deviceId);
    done();
    expect(await first).toMatchObject({ status: 401, body: { error: { type: 'unauthorized' } } });

    const kept = await pairDevice(host);
    const second = callManage(host, kept.deviceToken, 'GET', '/remote/manage/models');
    await until(() => release !== null, 'the runtime call');
    host.setMode('off');
    done();
    expect(await second).toMatchObject({ status: 403, body: { error: { type: 'sharing_disabled' } } });
  });

  it('says a change may have been made when the runtime does not answer, and not for a read or a call never sent', async () => {
    let outcome: HostControlOutcome = { kind: 'no-answer' };
    const host = await createHostFixture({ initialMode: 'inference', callRuntime: async () => outcome });
    const { deviceToken } = await pairDevice(host);
    const changes = [
      ['POST', '/remote/manage/engine/start', undefined],
      ['POST', '/remote/manage/engine/stop', undefined],
      ['POST', '/remote/manage/downloads', '{"slug":"qwen"}'],
      ['DELETE', `/remote/manage/downloads/${JOB_ID}`, undefined],
    ] as const;

    for (const [method, path, body] of changes) {
      expect(await callManage(host, deviceToken, method, path, body)).toMatchObject({
        status: 504,
        body: { error: { type: 'outcome_unknown', reason: 'outcome-unknown' } },
      });
    }
    expect(await callManage(host, deviceToken, 'GET', '/remote/manage/models')).toMatchObject({
      status: 503,
      body: { error: { type: 'panel_unavailable' } },
    });

    outcome = { kind: 'not-sent' };
    for (const [method, path, body] of changes) {
      expect(await callManage(host, deviceToken, method, path, body)).toMatchObject({
        status: 503,
        body: { error: { type: 'panel_unavailable' } },
      });
    }

    const bare = await createHostFixture({ initialMode: 'inference' });
    const other = await pairDevice(bare);
    expect((await callManage(bare, other.deviceToken, 'GET', '/remote/manage/host')).status).toBe(503);
  });

  it("passes the runtime's refusal on with its status, code and reason, and no path", async () => {
    let response: Extract<HostControlOutcome, { kind: 'answered' }>['response'] = {
      ok: false,
      status: 409,
      code: 'E_CONFLICT',
      message: 'Local engine cannot be started while using a remote engine.',
      reason: 'remote-engine-active',
    };
    const host = await createHostFixture({
      initialMode: 'inference',
      callRuntime: async () => ({ kind: 'answered', response }),
    });
    const { deviceToken } = await pairDevice(host);

    expect((await callManage(host, deviceToken, 'POST', '/remote/manage/engine/start')).body).toEqual({
      error: {
        type: 'panel_error',
        code: 'E_CONFLICT',
        message: 'Local engine cannot be started while using a remote engine.',
        reason: 'remote-engine-active',
      },
    });

    response = {
      ok: false,
      status: 503,
      code: 'E_UNAVAILABLE',
      message: 'The models folder /Volumes/T9/models is a link to a disk that is not connected.',
      reason: 'models-dir-unavailable',
    };
    const gone = await callManage(host, deviceToken, 'GET', '/remote/manage/models');
    expect(gone).toMatchObject({ status: 503, body: { error: { reason: 'models-dir-unavailable' } } });
    expect(gone.text).not.toContain('Volumes');

    response = { ok: false, status: 500, code: 'E_INTERNAL', message: "EACCES, open '/Users/ada/x'" };
    const failed = await callManage(host, deviceToken, 'GET', '/remote/manage/catalog');
    expect(failed.body).toEqual({
      error: { type: 'panel_error', code: 'E_INTERNAL', message: 'The host could not do this.' },
    });
  });

  it('holds one busy device to its own share, and leaves other devices and engine telemetry alone', async () => {
    const waiting: Array<(outcome: HostControlOutcome) => void> = [];
    const host = await createHostFixture({
      initialMode: 'inference',
      callRuntime: () =>
        new Promise((resolve) => {
          waiting.push(resolve);
        }),
      getEngineLive: async () => ({ now: 1, status: 'stopped', supervisor: null, processes: [] }),
    });
    const ping = { host: '127.0.0.1', port: host.port, certFingerprint256: host.identity.certFingerprint256 };
    const busy = await pairDevice(host, 'inference', 'Busy');
    const calm = await pairDevice(host, 'inference', 'Calm');
    const models: HostControlOutcome = {
      kind: 'answered',
      response: { ok: true, status: 200, body: { models: [], companions: [], warnings: [] } },
    };

    const held = Array.from({ length: 8 }, () => callManage(host, busy.deviceToken, 'GET', '/remote/manage/models'));
    await until(() => waiting.length === 8, 'eight calls');
    expect(await callManage(host, busy.deviceToken, 'GET', '/remote/manage/models')).toMatchObject({
      status: 429,
      body: { error: { type: 'rate_limited' } },
    });

    const other = callManage(host, calm.deviceToken, 'GET', '/remote/manage/models');
    await until(() => waiting.length === 9, "the other device's call");
    waiting[8]!(models);
    expect((await other).status).toBe(200);
    expect((await callManage(host, busy.deviceToken, 'GET', '/remote/engine/live')).status).toBe(200);
    expect(
      (await pingRemoteHost({ ...ping, deviceToken: busy.deviceToken, labels: { name: 'Busy', hostId: null } })).ok,
    ).toBe(true);

    for (const release of waiting.slice(0, 8)) release(models);
    expect((await Promise.all(held)).every((answer) => answer.status === 200)).toBe(true);
    const again = callManage(host, busy.deviceToken, 'GET', '/remote/manage/models');
    await until(() => waiting.length === 10, 'a free share');
    waiting[9]!(models);
    expect((await again).status).toBe(200);
  });

  it('gives a body that does not arrive five seconds, and holds nothing of the runtime meanwhile', async () => {
    const calls: RemoteHostApiRequest[] = [];
    const host = await createHostFixture({ initialMode: 'inference', callRuntime: answering(calls) });
    const slow = await pairDevice(host);
    const { socket } = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: host.port,
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    cleanups.push(() => {
      socket.destroy();
    });
    let answer = '';
    socket.on('data', (chunk: Buffer) => {
      answer += chunk.toString('utf8');
    });
    socket.on('error', () => {});

    const seen = vi.spyOn(host.store, 'authenticateDevice');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    socket.write(
      `POST /remote/manage/downloads HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${slow.deviceToken}\r\n` +
        'Content-Length: 15\r\n\r\n{"sl',
    );
    await until(() => seen.mock.calls.length > 0, 'the request headers');
    await vi.advanceTimersByTimeAsync(4_999);
    expect(answer).toBe('');
    await vi.advanceTimersByTimeAsync(1);
    await until(() => answer !== '', 'the refusal');
    expect(answer).toContain('HTTP/1.1 408');
    expect(answer.toLowerCase()).toContain('connection: close');
    expect(calls).toEqual([]);
  });

  it('tells a paired device why its engine is off, in the ping and in an inference refusal', async () => {
    let state: HostEngineOff = 'stopped';
    const host = await createHostFixture({ initialMode: 'inference', getEngineState: () => state });
    const { deviceToken } = await pairDevice(host);
    const target = {
      host: '127.0.0.1',
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      deviceToken,
      labels: { name: 'MacBook Air', hostId: null },
    };

    for (const next of ['stopped', 'starting', 'failed', 'remote-engine'] as const) {
      state = next;
      expect(await pingRemoteHost(target)).toMatchObject({ engineRunning: false, engine: next });
      expect(await callManage(host, deviceToken, 'GET', '/health')).toMatchObject({
        status: 503,
        body: { error: { type: 'engine_unavailable', engine: next } },
      });
    }
    host.setInferenceTarget({ url: 'http://127.0.0.1:9', authToken: 'x' });
    expect(await pingRemoteHost(target)).toMatchObject({ engineRunning: true, engine: 'running' });

    // A value this build does not know is left out, not shown.
    const newer = await startPqServer(
      host.identity,
      JSON.stringify({
        ok: true,
        hostId: host.identity.hostId,
        name: 'Newer',
        scope: 'inference',
        pqGroup: PQ_TLS_GROUP,
        engineRunning: false,
        engine: 'hibernating',
      }),
    );
    expect('engine' in (await pingRemoteHost({ ...target, port: newer }))).toBe(false);
  });

  it('reports the moment a call goes out, so a failure before it is known to have changed nothing', async () => {
    const host = await createHostFixture({ initialMode: 'inference', callRuntime: answering([]) });
    const { deviceToken } = await pairDevice(host);
    const target = {
      host: '127.0.0.1',
      port: host.port,
      certFingerprint256: host.identity.certFingerprint256,
      deviceToken,
      labels: { name: 'MacBook Air', hostId: null },
      request: { method: 'POST', path: 'engine/start' } as const,
      timeoutMs: 5_000,
    };
    const onSend = vi.fn();
    expect((await requestManagedHost({ ...target, onSend })).statusCode).toBe(200);
    expect(onSend).toHaveBeenCalledTimes(1);

    const wrongPin = vi.fn();
    const certFingerprint256 = `${'AB:'.repeat(31)}CD`;
    await expect(requestManagedHost({ ...target, certFingerprint256, onSend: wrongPin })).rejects.toThrow();
    expect(wrongPin).not.toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// /remote/push: where a paired phone gets its pushes
// ---------------------------------------------------------------------------

describe('push registration of a phone', () => {
  const newBody = () => ({
    v: 1,
    address: `p1.${randomBytes(120).toString('base64url')}`,
    key: randomBytes(32).toString('base64url'),
    needsPerson: true,
    finished: false,
  });

  const registered = (body: ReturnType<typeof newBody>) => {
    const { v: _v, ...registration } = body;
    return registration;
  };

  async function call(host: HostFixture, token: string | null, method: string, body?: unknown) {
    const res = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method,
      path: '/remote/push',
      ...(token !== null ? { headers: { authorization: `Bearer ${token}` } } : {}),
      ...(body !== undefined ? { body: typeof body === 'string' ? body : JSON.stringify(body) } : {}),
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    const text = res.body.toString('utf8');
    const { error, ...rest } = JSON.parse(text) as { error?: { type: string } };
    return { status: res.statusCode, type: error?.type, rest, text, connection: res.headers.connection };
  }

  async function ping(host: HostFixture, token: string): Promise<unknown> {
    const res = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method: 'GET',
      path: '/remote/ping',
      headers: { authorization: `Bearer ${token}` },
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    expect(res.statusCode).toBe(200);
    return JSON.parse(res.body.toString('utf8'));
  }

  const startPut = (host: HostFixture, token: string, body: string) =>
    sendSlowly(host, token, 'PUT /remote/push', body);

  it('keeps and ends the registration of the phone that asks, and tells it in the ping of a phone only', async () => {
    const host = await createHostFixture({ initialMode: 'control', hostName: 'Studio' });
    const phone = await pairPhone(host);
    const computer = await pairDevice(host, 'control');
    const answer = {
      ok: true,
      hostId: host.identity.hostId,
      name: 'Studio',
      scope: 'control',
      pqGroup: PQ_TLS_GROUP,
      engineRunning: false,
      relay: null,
    };
    expect(await ping(host, phone.deviceToken)).toEqual({ ...answer, push: false, tells: true });
    expect(await ping(host, computer.deviceToken)).toEqual(answer);

    const body = newBody();
    expect(await call(host, phone.deviceToken, 'PUT', body)).toMatchObject({ status: 200, rest: { ok: true } });
    // An app from before Personal sends no `tells`, and the store keeps that.
    expect(host.store.listDevicePushes()).toStrictEqual([{ deviceId: phone.deviceId, ...registered(body) }]);
    expect(await ping(host, phone.deviceToken)).toEqual({ ...answer, push: true, tells: true });
    expect(await ping(host, computer.deviceToken)).toEqual(answer);

    const next = { ...newBody(), needsPerson: false, finished: true, tells: 'words' };
    expect((await call(host, phone.deviceToken, 'PUT', next)).status).toBe(200);
    expect(host.store.listDevicePushes()).toEqual([{ deviceId: phone.deviceId, ...registered(next) }]);

    // A computer has nothing to end, and ends nothing of the phone.
    expect((await call(host, computer.deviceToken, 'DELETE')).status).toBe(200);
    expect(host.store.hasDevicePush(phone.deviceId)).toBe(true);
    for (let round = 0; round < 2; round += 1) {
      expect(await call(host, phone.deviceToken, 'DELETE')).toMatchObject({ status: 200, rest: { ok: true } });
      expect(await ping(host, phone.deviceToken)).toEqual({ ...answer, push: false, tells: true });
    }
  });

  it('tells every device whether this host sends view trees, and says nothing while it does not know', async () => {
    let ui: boolean | undefined;
    const host = await createHostFixture({ initialMode: 'control', getUi: () => ui });
    const phone = await pairPhone(host);
    const computer = await pairDevice(host, 'control');
    expect('ui' in ((await ping(host, phone.deviceToken)) as object)).toBe(false);
    ui = true;
    expect(await ping(host, phone.deviceToken)).toMatchObject({ ui: true, tells: true });
    expect(await ping(host, computer.deviceToken)).toMatchObject({ ui: true });
    ui = false;
    expect(await ping(host, phone.deviceToken)).toMatchObject({ ui: false });
  });

  it('takes a registration only from a phone with Full control, while this host shares', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const phone = await pairPhone(host);
    const engineOnly = await pairPhone(host, 'inference');
    const computer = await pairDevice(host, 'control');
    const put = (token: string | null) => call(host, token, 'PUT', newBody());

    for (const token of [null, 'not-a-token']) {
      // The refused body was never read, so the connection cannot serve another request.
      expect(await put(token)).toMatchObject({ status: 401, type: 'unauthorized', connection: 'close' });
      expect(await call(host, token, 'DELETE')).toMatchObject({ status: 401, type: 'unauthorized' });
    }
    expect(await put(engineOnly.deviceToken)).toMatchObject({ status: 403, type: 'control_required' });
    expect(await put(computer.deviceToken)).toMatchObject({ status: 403, type: 'mobile_only', connection: 'close' });
    host.setMode('off');
    for (const token of [phone.deviceToken, null]) {
      expect(await put(token)).toMatchObject({ status: 403, type: 'sharing_disabled', connection: 'close' });
    }
    expect(host.store.listDevicePushes()).toEqual([]);

    // Engine only does not limit a phone.
    host.setMode('inference');
    expect((await put(phone.deviceToken)).status).toBe(200);
    expect(await put(computer.deviceToken)).toMatchObject({ status: 403, type: 'control_required' });
    host.setMode('off');
    expect((await call(host, phone.deviceToken, 'DELETE')).status).toBe(200);
    expect(host.store.listDevicePushes()).toEqual([]);

    for (const method of ['GET', 'POST', 'PATCH']) {
      expect(await call(host, phone.deviceToken, method), method).toMatchObject({
        status: 405,
        type: 'method_not_allowed',
      });
    }
    expect((await call(host, phone.deviceToken, 'POST', newBody())).connection).toBe('close');
  });

  it('takes exactly the fields of a registration, in at most 4 KiB, and repeats none of it in a refusal', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const { deviceToken } = await pairPhone(host);
    const good = newBody();
    const { key: _key, ...short } = good;
    const bad: unknown[] = [
      '',
      'not json',
      '[]',
      short,
      { ...good, extra: 1 },
      { ...good, v: 2 },
      { ...good, address: good.address.slice(1) },
      { ...good, address: `p1.${'A'.repeat(1025)}` },
      { ...good, key: good.key.slice(1) },
      { ...good, finished: null },
      { ...good, tells: 'all' },
    ];
    for (const body of bad) {
      const refused = await call(host, deviceToken, 'PUT', body);
      expect(refused, JSON.stringify(body)).toMatchObject({ status: 400, type: 'invalid_request' });
      expect(refused.text).not.toContain(good.key);
      expect(refused.text).not.toContain(good.address.slice(1));
    }
    expect(await call(host, deviceToken, 'PUT', JSON.stringify(good) + ' '.repeat(4096))).toMatchObject({
      status: 413,
      type: 'payload_too_large',
      connection: 'close',
    });
    expect(host.store.listDevicePushes()).toEqual([]);
    expect((await call(host, deviceToken, 'PUT', good)).status).toBe(200);
  });

  it('keeps nothing for a phone removed, or a mode switched off, while its body was on the way', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const body = JSON.stringify(newBody());

    const revoked = await pairPhone(host);
    const first = await startPut(host, revoked.deviceToken, body);
    await host.store.revokeDevice(revoked.deviceId);
    first.finish();
    await until(() => first.answer() !== '', 'the refusal');
    expect(first.answer()).toContain('HTTP/1.1 401');

    const kept = await pairPhone(host);
    const second = await startPut(host, kept.deviceToken, body);
    host.setMode('off');
    second.finish();
    await until(() => second.answer() !== '', 'the refusal');
    expect(second.answer()).toContain('HTTP/1.1 403');
    expect(host.store.listDevicePushes()).toEqual([]);
  });

  it('gives a body that does not arrive five seconds', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const { deviceToken } = await pairPhone(host);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const { answer } = await startPut(host, deviceToken, JSON.stringify(newBody()));
    await vi.advanceTimersByTimeAsync(4_999);
    expect(answer()).toBe('');
    await vi.advanceTimersByTimeAsync(1);
    await until(() => answer() !== '', 'the refusal');
    expect(answer()).toContain('HTTP/1.1 408');
    expect(answer().toLowerCase()).toContain('connection: close');
  });

  it('refuses a registration that it could only keep in plain text', async () => {
    const host = await createHostFixture({ initialMode: 'control', secretBox: createPlainSecretBox() });
    const { deviceToken } = await pairPhone(host);
    const body = newBody();
    expect(await call(host, deviceToken, 'PUT', body)).toMatchObject({ status: 503, type: 'keychain_unavailable' });
    await host.store.flush();
    expect(await readFile(join(host.dir, 'store', 'config.json'), 'utf8')).not.toContain(body.key);
    expect(await ping(host, deviceToken)).toMatchObject({ push: false });
  });
});

// ---------------------------------------------------------------------------
// POST /remote/pair/app
// ---------------------------------------------------------------------------

describe('a key for an app on a paired phone', () => {
  const PHONE_ID = 'c'.repeat(32);
  const APP_ID = 'd'.repeat(32);
  const ASK = { app: 'legato', deviceHostId: APP_ID };

  async function call(
    host: HostFixture,
    token: string | null,
    body?: unknown,
    { method = 'POST', path = '/remote/pair/app', hostId }: { method?: string; path?: string; hostId?: string } = {},
  ) {
    const res = await requestOverPqTls({
      host: '127.0.0.1',
      port: host.port,
      method,
      path,
      headers: {
        ...(token !== null ? { authorization: `Bearer ${token}` } : {}),
        ...(hostId !== undefined ? { [DEVICE_HOST_ID_HEADER]: hostId } : {}),
      },
      ...(body !== undefined ? { body: typeof body === 'string' ? body : JSON.stringify(body) } : {}),
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    const parsed = JSON.parse(res.body.toString('utf8')) as Record<string, unknown> & { error?: { type: string } };
    return { status: res.statusCode, type: parsed.error?.type, body: parsed, connection: res.headers.connection };
  }

  async function grant(host: HostFixture, token: string, deviceHostId = APP_ID) {
    const { status, body } = await call(host, token, { app: 'legato', deviceHostId });
    expect(status).toBe(200);
    return { deviceId: body.deviceId as string, deviceToken: body.deviceToken as string };
  }

  const pairOverPin = async (host: HostFixture, pin: string, body: Record<string, unknown>) => {
    const { hostId, certFingerprint256 } = host.identity;
    const pinProof = computePairingPinProof(pin, hostId, certFingerprint256);
    return await call(host, null, { pinProof, ...body }, { path: '/remote/pair' });
  };

  const pingStatus = async (host: HostFixture, token: string): Promise<number> =>
    (await call(host, token, undefined, { method: 'GET', path: '/remote/ping' })).status;

  const ids = (host: HostFixture): string[] => host.store.listDevices().map((device) => device.id);

  /** An engine that never finishes an answer, and an answer that this token waits for. */
  async function openAnswer(host: HostFixture, token: string): Promise<{ ended: () => boolean }> {
    let started = false;
    let ended = false;
    const engine = await startHttpServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write('data: {}\n\n');
      started = true;
      res.once('close', () => {
        ended = true;
      });
    });
    host.setInferenceTarget({ url: engine.url, authToken: 'engine-token' });
    const { socket } = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: host.port,
      expectedFingerprint256: host.identity.certFingerprint256,
    });
    cleanups.push(() => {
      socket.destroy();
    });
    socket.on('error', () => {});
    socket.write(
      `POST /v1/messages HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ${token}\r\nContent-Length: 0\r\n\r\n`,
    );
    await until(() => started, 'the answer of the engine');
    host.setInferenceTarget(null);
    return { ended: () => ended };
  }

  it('answers as a pairing does, with a key that can use the models and nothing else', async () => {
    const relay: RelayEndpoint = { url: 'https://relay.example.workers.dev', accessKey: newRelayKey() };
    const host = await createHostFixture({
      initialMode: 'control',
      hostName: 'Studio',
      getDeviceKind: () => 'mac',
      getRelay: () => relay,
    });
    const session = host.store.startPairing(pairingStartOptions(host, 'control'));
    const phone = await pairOverPin(host, session.pin, {
      deviceName: 'iPhone',
      deviceHostId: PHONE_ID,
      deviceKind: 'mobile',
    });
    expect(phone.body.scope).toBe('control');

    const granted = await call(host, phone.body.deviceToken as string, ASK);
    expect(granted.status).toBe(200);
    expect(granted.body).toEqual({
      ...phone.body,
      scope: 'inference',
      deviceId: expect.not.stringMatching(phone.body.deviceId as string),
      deviceToken: expect.not.stringMatching(phone.body.deviceToken as string),
    });
    expect(granted.body).toMatchObject({ relay, deviceKind: 'mac', name: 'Studio' });
    expect(host.store.listDevices()).toEqual([
      expect.objectContaining({ id: phone.body.deviceId, scope: 'control', mobile: true }),
      {
        id: granted.body.deviceId,
        name: 'iPhone',
        scope: 'inference',
        mobile: true,
        createdAt: expect.any(Number),
        lastSeenAt: null,
        peerHostId: APP_ID,
        connected: false,
        app: 'legato',
        on: phone.body.deviceId,
      },
    ]);
    expect(host.store.listDevices()[0]).not.toHaveProperty('app');

    const engine = await startHttpServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' }).end('{"data":[]}');
    });
    host.setInferenceTarget({ url: engine.url, authToken: 'engine-token' });
    const token = granted.body.deviceToken as string;
    expect(await call(host, token, undefined, { method: 'GET', path: '/v1/models' })).toMatchObject({ status: 200 });
    expect(await pingStatus(host, token)).toBe(200);
    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: host.port,
        path: '/remote/rpc',
        tls: createPqTlsClientOptions({
          host: '127.0.0.1',
          port: host.port,
          expectedFingerprint256: host.identity.certFingerprint256,
        }),
        headers: { Authorization: `Bearer ${token}` },
        wsOptions: NO_KEEPALIVE,
      }),
    ).rejects.toThrow('403');
    // It gives no key to anything else, also not under an id of its own.
    expect(await call(host, token, { ...ASK, deviceHostId: 'e'.repeat(32) })).toMatchObject({
      status: 403,
      type: 'control_required',
    });
    expect(ids(host)).toEqual([phone.body.deviceId, granted.body.deviceId]);
  });

  it('manages neither the engine nor the models with the key of an app', async () => {
    const calls: RemoteHostApiRequest[] = [];
    const host = await createHostFixture({ initialMode: 'control', callRuntime: answering(calls) });
    const phone = await pairPhone(host, 'control', PHONE_ID);
    const app = await grant(host, phone.deviceToken);
    for (const [method, path, body] of [
      ['GET', 'host'],
      ['GET', 'models'],
      ['GET', 'catalog'],
      ['GET', 'catalog/updates'],
      ['GET', 'downloads'],
      ['POST', 'downloads', { slug: 'qwen3.8-27b' }],
      ['DELETE', `downloads/${JOB_ID}`],
      ['POST', 'engine/start'],
      ['POST', 'engine/stop'],
    ] as const) {
      const manage = { method, path: `/remote/manage/${path}` };
      expect(await call(host, app.deviceToken, body, manage), `${method} ${path}`).toMatchObject({
        status: 403,
        type: 'models_only',
      });
    }
    expect(calls).toEqual([]);
    expect((await callManage(host, phone.deviceToken, 'GET', '/remote/manage/host')).status).toBe(200);
  });

  it('lets an app ask for models and answers, and keeps the rest of the engine from it', async () => {
    const seen: string[] = [];
    const engine = await startHttpServer((req, res) => {
      seen.push(`${req.method ?? ''} ${req.url ?? ''}`);
      res.writeHead(200, { 'content-type': 'application/json' }).end('{}');
    });
    const loads = [{ ts: 1, model: 'qwen3.8-27b', ok: true, capability: 'chat' }];
    const series = { loads, turns: [{ inputTokens: 41 }], processes: [{ pid: 7 }] };
    const host = await createHostFixture({
      initialMode: 'control',
      getEngineLive: async () => ({ turns: [{ inputTokens: 41 }] }),
      getEngineSeries: async () => series,
    });
    host.setInferenceTarget({ url: engine.url, authToken: 'engine-token' });
    const phone = await pairPhone(host, 'control', PHONE_ID);
    const app = await grant(host, phone.deviceToken);
    const ask = async (token: string, method: string, path: string) =>
      await call(host, token, method === 'POST' ? {} : undefined, { method, path });

    const allowed = ['GET /v1/models', 'GET /v1/health', 'POST /v1/messages'];
    for (const line of allowed) {
      const [method = '', path = ''] = line.split(' ');
      expect((await ask(app.deviceToken, method, path)).status, line).toBe(200);
    }
    expect(seen).toEqual(allowed);
    for (const line of [
      'POST /v1/models/unload',
      'POST /v1/memory/release',
      'POST /v1/models',
      'GET /v1/messages',
      'GET /v1/models/',
      'GET /remote/engine/live',
    ]) {
      const [method = '', path = ''] = line.split(' ');
      expect(await ask(app.deviceToken, method, path), line).toMatchObject({ status: 403, type: 'models_only' });
    }
    expect(seen).toEqual(allowed);

    const history = '/remote/engine/series?from=0&to=1000&bucketMs=1000';
    expect((await ask(app.deviceToken, 'GET', history)).body).toEqual({ loads });
    expect((await ask(phone.deviceToken, 'GET', history)).body).toEqual(series);
    expect((await ask(phone.deviceToken, 'POST', '/v1/models/unload')).status).toBe(200);
  });

  it('takes a request only from a device with Full control, while this host shares', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const phone = await pairPhone(host, 'control', PHONE_ID);
    const engineOnly = await pairPhone(host, 'inference');
    // Portato before 0.0.35 did not save that a device is a phone.
    const oldPairing = await pairDevice(host, 'control');
    const before = ids(host);

    for (const token of [null, 'not-a-token']) {
      // The refused body was never read, so the connection cannot serve another request.
      expect(await call(host, token, ASK)).toMatchObject({ status: 401, type: 'unauthorized', connection: 'close' });
    }
    expect(await call(host, engineOnly.deviceToken, ASK)).toMatchObject({ status: 403, type: 'control_required' });
    host.setMode('off');
    expect(await call(host, phone.deviceToken, ASK)).toMatchObject({ status: 403, type: 'sharing_disabled' });
    host.setMode('inference');
    expect(await call(host, oldPairing.deviceToken, ASK)).toMatchObject({ status: 403, type: 'control_required' });
    for (const method of ['GET', 'PUT', 'DELETE']) {
      expect(await call(host, phone.deviceToken, undefined, { method }), method).toMatchObject({
        status: 405,
        type: 'method_not_allowed',
      });
    }
    expect(ids(host)).toEqual(before);

    // Engine only does not limit a phone.
    expect((await call(host, phone.deviceToken, ASK)).status).toBe(200);
    host.setMode('control');
    expect((await call(host, oldPairing.deviceToken, { ...ASK, deviceHostId: 'e'.repeat(32) })).status).toBe(200);
  });

  it('takes exactly an app that it knows and the id of that app, in at most 4 KiB', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const { deviceToken, deviceId } = await pairPhone(host, 'control', PHONE_ID);

    for (const body of [
      { ...ASK, app: 'Legato' },
      { ...ASK, app: '' },
      { app: 'notes', more: 1 },
    ]) {
      expect(await call(host, deviceToken, body), JSON.stringify(body)).toMatchObject({
        status: 400,
        type: 'unknown_app',
      });
    }
    const wrong: unknown[] = [
      '',
      'not json',
      '[]',
      'null',
      {},
      { app: 'legato' },
      { deviceHostId: APP_ID },
      { ...ASK, app: 1 },
      { ...ASK, scope: 'control' },
      { ...ASK, deviceHostId: APP_ID.slice(1) },
      { ...ASK, deviceHostId: `${APP_ID.slice(1)}g` },
      { ...ASK, deviceHostId: null },
      { ...ASK, deviceHostId: PHONE_ID },
      { ...ASK, deviceHostId: PHONE_ID.toUpperCase() },
    ];
    for (const body of wrong) {
      expect(await call(host, deviceToken, body), JSON.stringify(body)).toMatchObject({
        status: 400,
        type: 'invalid_request',
      });
    }
    // The id that the phone has now counts, not the one that it paired with.
    expect(await call(host, deviceToken, ASK, { hostId: APP_ID })).toMatchObject({
      status: 400,
      type: 'invalid_request',
    });
    expect(await call(host, deviceToken, JSON.stringify(ASK) + ' '.repeat(4096))).toMatchObject({
      status: 413,
      type: 'payload_too_large',
      connection: 'close',
    });
    expect(ids(host)).toEqual([deviceId]);
    expect((await call(host, deviceToken, ASK, { hostId: PHONE_ID })).status).toBe(200);
  });

  it('gives nothing to a phone removed, or once sharing is off, while the body was on the way', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const start = (token: string) => sendSlowly(host, token, 'POST /remote/pair/app', JSON.stringify(ASK));
    const grants = vi.spyOn(host.store, 'grantApp');

    const revoked = await pairPhone(host);
    const first = await start(revoked.deviceToken);
    await host.store.revokeDevice(revoked.deviceId);
    first.finish();
    await until(() => first.answer() !== '', 'the refusal');
    expect(first.answer()).toContain('HTTP/1.1 401');

    const kept = await pairPhone(host);
    const second = await start(kept.deviceToken);
    host.setMode('off');
    second.finish();
    await until(() => second.answer() !== '', 'the refusal');
    expect(second.answer()).toContain('HTTP/1.1 403');
    expect(second.answer()).toContain('sharing_disabled');
    expect(grants).not.toHaveBeenCalled();
    expect(ids(host)).toEqual([kept.deviceId]);
  });

  it('answers 401 for a phone removed while its app was written', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const phone = await pairPhone(host);
    const grantApp = host.store.grantApp.bind(host.store);
    vi.spyOn(host.store, 'grantApp').mockImplementation(async (...args) => {
      const granted = grantApp(...args);
      await host.store.revokeDevice(phone.deviceId);
      return await granted;
    });
    expect(await call(host, phone.deviceToken, ASK)).toMatchObject({ status: 401, type: 'unauthorized' });
    expect(ids(host)).toEqual([]);
  });

  it('gives a body that does not arrive five seconds', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const { deviceToken } = await pairPhone(host);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const { answer } = await sendSlowly(host, deviceToken, 'POST /remote/pair/app', JSON.stringify(ASK));
    await vi.advanceTimersByTimeAsync(4_999);
    expect(answer()).toBe('');
    await vi.advanceTimersByTimeAsync(1);
    await until(() => answer() !== '', 'the refusal');
    expect(answer()).toContain('HTTP/1.1 408');
    expect(answer().toLowerCase()).toContain('connection: close');
  });

  it('ends the older key of the app and its connections, whichever way it got that one', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const phone = await pairPhone(host, 'control', PHONE_ID);
    const withPin = await pairPhone(host, 'inference', APP_ID);
    const pinAnswer = await openAnswer(host, withPin.deviceToken);

    const first = await grant(host, phone.deviceToken);
    await until(pinAnswer.ended, 'the end of the older connection');
    expect(ids(host)).toEqual([phone.deviceId, first.deviceId]);
    expect(await pingStatus(host, withPin.deviceToken)).toBe(401);

    // Legato has a new id after it was installed again.
    const firstAnswer = await openAnswer(host, first.deviceToken);
    const second = await grant(host, phone.deviceToken, 'e'.repeat(32));
    await until(firstAnswer.ended, 'the end of the older connection');
    expect(ids(host)).toEqual([phone.deviceId, second.deviceId]);
    expect(await pingStatus(host, first.deviceToken)).toBe(401);
    expect(await pingStatus(host, second.deviceToken)).toBe(200);

    const session = host.store.startPairing(pairingStartOptions(host, 'inference'));
    const secondAnswer = await openAnswer(host, second.deviceToken);
    const again = await pairOverPin(host, session.pin, {
      deviceName: 'iPhone (Legato)',
      deviceHostId: 'e'.repeat(32),
      deviceKind: 'mobile',
    });
    expect(again).toMatchObject({ status: 200, body: { scope: 'inference' } });
    await until(secondAnswer.ended, 'the end of the older connection');
    expect(ids(host)).toEqual([phone.deviceId, again.body.deviceId]);
    expect(host.store.listDevices().some((device) => 'app' in device)).toBe(false);
  });

  it('keeps an app over a new pairing of its phone, and its connections too', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const phone = await pairPhone(host, 'control', PHONE_ID);
    const app = await grant(host, phone.deviceToken);
    const answer = await openAnswer(host, app.deviceToken);
    const pairAgain = async (scope: RemoteScope) => {
      const session = host.store.startPairing(pairingStartOptions(host, scope));
      const paired = await pairOverPin(host, session.pin, {
        deviceName: 'iPhone',
        deviceHostId: PHONE_ID,
        deviceKind: 'mobile',
      });
      return paired.body.deviceId as string;
    };

    const again = await pairAgain('control');
    expect(host.store.listDevices().map(({ id, on }) => [id, on])).toEqual([
      [app.deviceId, again],
      [again, undefined],
    ]);
    expect(await pingStatus(host, app.deviceToken)).toBe(200);
    expect(answer.ended()).toBe(false);

    // A phone that may not control this host any more keeps no app here either.
    const engineOnly = await pairAgain('inference');
    await until(answer.ended, 'the end of the connection of the app');
    expect(ids(host)).toEqual([engineOnly]);
    expect(await pingStatus(host, app.deviceToken)).toBe(401);
  });

  it('ends the apps of a phone that ends its own pairing, and only the app when the app does', async () => {
    const host = await createHostFixture({ initialMode: 'control' });
    const forget = (token: string) => call(host, token, undefined, { method: 'DELETE', path: '/remote/pair' });
    const other = await pairPhone(host, 'control', OTHER_HOST_ID);
    const otherApp = await grant(host, other.deviceToken, 'e'.repeat(32));
    const phone = await pairPhone(host, 'control', PHONE_ID);

    const first = await grant(host, phone.deviceToken);
    expect((await forget(first.deviceToken)).status).toBe(200);
    expect(ids(host)).toEqual([other.deviceId, otherApp.deviceId, phone.deviceId]);
    expect(await pingStatus(host, phone.deviceToken)).toBe(200);

    const second = await grant(host, phone.deviceToken);
    const answer = await openAnswer(host, second.deviceToken);
    expect((await forget(phone.deviceToken)).status).toBe(200);
    await until(answer.ended, 'the end of the connection of the app');
    expect(await pingStatus(host, second.deviceToken)).toBe(401);
    expect(ids(host)).toEqual([other.deviceId, otherApp.deviceId]);
    expect(await pingStatus(host, otherApp.deviceToken)).toBe(200);
  });
});
