/**
 * Dashboard runtime Remote Access coverage:
 * - route thread ownership (`main`) for all 11 `/api/remote/*` routes
 * - `RemoteFeed` validation, JSON deduplication, replay on subscribe, and `defaultUnavailableRemoteState`
 * - all 11 `/api/remote/*` routes via `createDashboardRuntime` and `handleRemoteApiCall`
 * - `setRemoteState` live channel fan-out and replay
 * - `listRemoteDirectory` directory browsing, `.git` detection, hidden filtering, symlinks, and errors
 * - `createRemoteScopedRuntime` call restrictions, export `canReveal` masking, and live event filtering
 */

import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, parse, resolve } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { EngineAction } from '../src/api/context.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { failure, type ApiResponse } from '../src/api/errors.js';
import { REMOTE_ENGINE_ACTIVE } from '../src/api/handlers/engine.js';
import { handleRemoteApiCall, NO_REMOTE_CONTROL, type RemoteControlHandler } from '../src/api/handlers/remote.js';
import { NO_REVEAL } from '../src/export/types.js';
import type { LiveEvent } from '../src/live.js';
import { createRemoteFeed, defaultUnavailableRemoteState } from '../src/remote/feed.js';
import { listRemoteDirectory } from '../src/remote/fs.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import { isRemoteState, type RemoteActionRequest, type RemoteState } from '../src/remote/types.js';
import type { RpcRuntime } from '../src/rpc/host.js';
import { createDashboardRuntime, type ApiCall, type DashboardRuntime } from '../src/runtime.js';

function sampleRemoteState(overrides: Partial<RemoteState> = {}): RemoteState {
  const base = defaultUnavailableRemoteState();
  return {
    ...base,
    available: true,
    host: {
      ...base.host,
      mode: 'control',
      running: true,
      boundPort: 8443,
      hostName: 'Mac Studio',
      advertiseMdns: true,
      hostId: 'host-studio-1',
      addresses: ['192.168.1.42'],
      certFingerprint256: 'AA:BB:CC',
      shortCode: 'ABCD-1234',
      activePairing: {
        pin: '654321',
        scope: 'control',
        expiresAt: 1_800_000_000_000,
        pairingCode: 'portato://pair?host=192.168.1.42&port=8443',
        shortCode: 'ABCD-1234',
      },
    },
    ...overrides,
  };
}

describe('remote routes — thread ownership', () => {
  it.each<[string, string]>([
    ['GET', '/api/remote/state'],
    ['PUT', '/api/remote/host'],
    ['POST', '/api/remote/host/pair/start'],
    ['POST', '/api/remote/host/pair/cancel'],
    ['DELETE', '/api/remote/host/devices/dev-1'],
    ['POST', '/api/remote/discover'],
    ['POST', '/api/remote/pair'],
    ['POST', '/api/remote/hosts/manual'],
    ['DELETE', '/api/remote/hosts/host-1'],
    ['POST', '/api/remote/connect'],
    ['GET', '/api/remote/fs'],
  ])('owns %s %s on the transport (main) thread', (method, path) => {
    expect(routeThreadFor(method, path)).toBe('main');
  });

  it('returns null for wrong methods on /api/remote/* paths', () => {
    expect(routeThreadFor('POST', '/api/remote/state')).toBe(null);
    expect(routeThreadFor('GET', '/api/remote/host')).toBe(null);
    expect(routeThreadFor('POST', '/api/remote/fs')).toBe(null);
  });
});

describe('RemoteFeed & defaultUnavailableRemoteState', () => {
  it('produces a valid unavailable RemoteState', () => {
    const fallback = defaultUnavailableRemoteState();
    expect(fallback.available).toBe(false);
    expect(fallback.isRemoteSession).toBe(false);
    expect(isRemoteState(fallback)).toBe(true);
    // Returns a fresh object on each call.
    expect(defaultUnavailableRemoteState()).not.toBe(fallback);
  });

  it('validates updates, deduplicates identical JSON snapshots, and replays on subscribe', () => {
    const feed = createRemoteFeed();
    expect(feed.current()).toBe(null);

    const seen: RemoteState[] = [];
    const unsub = feed.subscribe((state) => seen.push(state));
    expect(seen).toEqual([]);

    // Invalid state is rejected and ignored.
    expect(feed.update(null)).toBe(false);
    expect(feed.update({ available: true })).toBe(false);
    expect(feed.current()).toBe(null);
    expect(seen).toEqual([]);

    const state1 = sampleRemoteState();
    expect(feed.update(state1)).toBe(true);
    expect(feed.current()).toEqual(state1);
    expect(seen).toHaveLength(1);

    // Identical snapshot (even a new object) does not spam listeners.
    expect(feed.update(structuredClone(state1))).toBe(true);
    expect(seen).toHaveLength(1);

    // Late subscriber receives current state immediately.
    const late: RemoteState[] = [];
    const unsubLate = feed.subscribe((state) => late.push(state));
    expect(late).toEqual([state1]);

    // A throwing listener does not prevent delivery to others.
    const throwingUnsub = feed.subscribe(() => {
      throw new Error('listener boom');
    });

    const state2 = sampleRemoteState({ discovering: true });
    expect(feed.update(state2)).toBe(true);
    expect(seen).toHaveLength(2);
    expect(late).toHaveLength(2);
    expect(late[1]).toEqual(state2);

    unsub();
    unsubLate();
    throwingUnsub();

    expect(feed.update(sampleRemoteState({ discovering: false }))).toBe(true);
    expect(seen).toHaveLength(2);
    expect(late).toHaveLength(2);
  });
});

describe('listRemoteDirectory', () => {
  let root: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'dash-remote-fs-'));
  });

  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  it('lists subdirectories sorted alphabetically, detects .git, and filters dotfiles except .mlx-node', async () => {
    mkdirSync(join(root, 'zeta'));
    mkdirSync(join(root, 'alpha'));
    mkdirSync(join(root, 'alpha', '.git'));
    mkdirSync(join(root, '.mlx-node'));
    mkdirSync(join(root, '.secret-dir'));
    writeFileSync(join(root, 'plain-file.txt'), 'hello');

    const targetDir = join(root, 'linked-target');
    mkdirSync(targetDir);
    symlinkSync(targetDir, join(root, 'beta-link'));
    symlinkSync(join(root, 'does-not-exist'), join(root, 'broken-link'));
    symlinkSync(join(root, 'plain-file.txt'), join(root, 'file-link'));

    const res = await listRemoteDirectory(root, false);
    expect(res.path).toBe(resolve(root));
    expect(res.parent).toBe(dirname(resolve(root)));
    expect(res.home).toBe(resolve(homedir()));

    expect(res.entries.map((e) => ({ name: e.name, isDirectory: e.isDirectory, isGitRepo: e.isGitRepo }))).toEqual([
      { name: '.mlx-node', isDirectory: true, isGitRepo: false },
      { name: 'alpha', isDirectory: true, isGitRepo: true },
      { name: 'beta-link', isDirectory: true, isGitRepo: false },
      { name: 'linked-target', isDirectory: true, isGitRepo: false },
      { name: 'zeta', isDirectory: true, isGitRepo: false },
    ]);
    expect(res.entries.find((e) => e.name === 'alpha')?.path).toBe(join(resolve(root), 'alpha'));

    const withHidden = await listRemoteDirectory(root, true);
    expect(withHidden.entries.map((e) => e.name)).toContain('.secret-dir');
  });

  it('defaults to os.homedir() and resolves ~ prefix', async () => {
    const home = resolve(homedir());
    const def = await listRemoteDirectory();
    expect(def.path).toBe(home);
    expect(def.home).toBe(home);

    const tilde = await listRemoteDirectory('~');
    expect(tilde.path).toBe(home);
  });

  it('returns null parent at filesystem root', async () => {
    const fsRoot = parse(resolve(root)).root;
    const res = await listRemoteDirectory(fsRoot);
    expect(res.path).toBe(fsRoot);
    expect(res.parent).toBe(null);
  });

  it('throws ApiError on missing path, non-directory path, or invalid NUL path', async () => {
    const missing = join(root, 'no-such-dir');
    await expect(listRemoteDirectory(missing)).rejects.toMatchObject({
      code: 'E_NOT_FOUND',
      status: 404,
    });

    const filePath = join(root, 'file.txt');
    writeFileSync(filePath, 'content');
    await expect(listRemoteDirectory(filePath)).rejects.toMatchObject({
      code: 'E_BAD_REQUEST',
      status: 400,
    });

    await expect(listRemoteDirectory(`${root}\u0000bad`)).rejects.toMatchObject({
      code: 'E_BAD_REQUEST',
      status: 400,
    });
  });
});

describe('remote routes — runtime integration', () => {
  let base: string;
  let runtime: DashboardRuntime | undefined;

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'dash-remote-rt-'));
    mkdirSync(join(base, 'models'), { recursive: true });
    mkdirSync(join(base, 'traces'), { recursive: true });
  });

  afterEach(async () => {
    await runtime?.close();
    runtime = undefined;
    rmSync(base, { recursive: true, force: true });
  });

  function start(
    remoteControl?: RemoteControlHandler,
    engineControl?: (action: EngineAction) => void,
  ): DashboardRuntime {
    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir: join(base, 'models'),
      tracesDir: join(base, 'traces'),
      supervisorPath: join(base, 'supervisor.json'),
      agentHome: join(base, 'agent-home'),
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      probeHostGpu: async () => undefined,
      engineControl,
      remoteControl,
    });
    return runtime;
  }

  it('falls back to unavailable state / feed for GET /api/remote/state and answers 503 on mutations without remoteControl', async () => {
    const rt = start();

    const initial = await rt.call({ method: 'GET', path: '/api/remote/state' });
    expect(initial).toEqual({ ok: true, status: 200, body: defaultUnavailableRemoteState() });

    const pushed = sampleRemoteState();
    expect(rt.setRemoteState(pushed)).toBe(true);
    const fromFeed = await rt.call({ method: 'GET', path: '/api/remote/state' });
    expect(fromFeed).toEqual({ ok: true, status: 200, body: pushed });

    // Every mutating route returns 503 with reason 'no-remote-control'.
    const mutations: ApiCall[] = [
      { method: 'PUT', path: '/api/remote/host', body: { mode: 'inference' } },
      { method: 'POST', path: '/api/remote/host/pair/start', body: { scope: 'control' } },
      { method: 'POST', path: '/api/remote/host/pair/cancel' },
      { method: 'DELETE', path: '/api/remote/host/devices/dev-1' },
      { method: 'POST', path: '/api/remote/discover' },
      { method: 'POST', path: '/api/remote/pair', body: { pairingCode: 'portato://pair?x=1' } },
      { method: 'POST', path: '/api/remote/hosts/manual', body: { name: 'Studio', url: 'https://studio.local:8443' } },
      { method: 'DELETE', path: '/api/remote/hosts/host-1' },
      { method: 'POST', path: '/api/remote/connect', body: { mode: 'local' } },
    ];
    for (const call of mutations) {
      expect(await rt.call(call)).toEqual({
        ok: false,
        code: 'E_UNAVAILABLE',
        status: 503,
        message: 'Remote access is only available in the Portato desktop app.',
        reason: NO_REMOTE_CONTROL,
      });
    }

    // GET /api/remote/fs still works without remoteControl.
    const browseDir = join(base, 'browse');
    mkdirSync(join(browseDir, 'proj', '.git'), { recursive: true });
    const fsRes = await rt.call({
      method: 'GET',
      path: `/api/remote/fs?path=${encodeURIComponent(browseDir)}`,
    });
    expect(fsRes.ok).toBe(true);
    expect(fsRes.ok ? fsRes.body : null).toMatchObject({
      path: resolve(browseDir),
      entries: [{ name: 'proj', isDirectory: true, isGitRepo: true }],
    });
  });

  it('forwards all 10 remoteControl endpoints and propagates structured errors', async () => {
    const received: RemoteActionRequest[] = [];
    const liveState = sampleRemoteState();
    const rt = start(async (request): Promise<ApiResponse> => {
      received.push(request);
      if (request.action === 'revoke-device' && request.deviceId === 'missing-dev') {
        return failure('E_NOT_FOUND', 'Device not found.', 'device-missing');
      }
      if (request.action === 'get-state') {
        return { ok: true, status: 200, body: liveState };
      }
      return { ok: true, status: 200, body: { handled: request.action } };
    });

    expect(await rt.call({ method: 'GET', path: '/api/remote/state' })).toEqual({
      ok: true,
      status: 200,
      body: liveState,
    });

    expect(
      await rt.call({
        method: 'PUT',
        path: '/api/remote/host',
        body: { mode: 'control', port: 9443, hostName: '  Studio Pro  ', advertiseMdns: true },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'update-host' } });

    expect(
      await rt.call({ method: 'POST', path: '/api/remote/host/pair/start', body: { scope: 'inference' } }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'start-pairing' } });

    expect(await rt.call({ method: 'POST', path: '/api/remote/host/pair/cancel' })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'cancel-pairing' },
    });

    expect(await rt.call({ method: 'DELETE', path: '/api/remote/host/devices/dev-42' })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'revoke-device' },
    });

    expect(await rt.call({ method: 'POST', path: '/api/remote/discover' })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'discover' },
    });

    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.42', port: 8443, pin: '123456', scope: 'control', expectedShortCode: 'ABCD-1234' },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'pair-host' } });

    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/hosts/manual',
        body: { name: 'Lab Box', url: 'https://lab.local:8080', token: 'tok-1' },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'add-manual-host' } });

    expect(await rt.call({ method: 'DELETE', path: '/api/remote/hosts/host-99' })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'forget-host' },
    });

    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/connect',
        body: { mode: 'remote-control', hostId: 'host-studio-1' },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'connect' } });

    // Error propagation from remoteControl.
    expect(await rt.call({ method: 'DELETE', path: '/api/remote/host/devices/missing-dev' })).toEqual({
      ok: false,
      code: 'E_NOT_FOUND',
      status: 404,
      message: 'Device not found.',
      reason: 'device-missing',
    });

    expect(received).toEqual([
      { action: 'get-state' },
      {
        action: 'update-host',
        payload: { mode: 'control', port: 9443, hostName: 'Studio Pro', advertiseMdns: true },
      },
      { action: 'start-pairing', payload: { scope: 'inference' } },
      { action: 'cancel-pairing' },
      { action: 'revoke-device', deviceId: 'dev-42' },
      { action: 'discover' },
      {
        action: 'pair-host',
        payload: {
          host: '192.168.1.42',
          port: 8443,
          pin: '123456',
          scope: 'control',
          expectedShortCode: 'ABCD-1234',
        },
      },
      {
        action: 'add-manual-host',
        payload: { name: 'Lab Box', url: 'https://lab.local:8080', token: 'tok-1' },
      },
      { action: 'forget-host', hostId: 'host-99' },
      { action: 'connect', payload: { mode: 'remote-control', hostId: 'host-studio-1' } },
      { action: 'revoke-device', deviceId: 'missing-dev' },
    ]);
  });

  it('rejects malformed payloads with 400 without invoking remoteControl', async () => {
    const received: RemoteActionRequest[] = [];
    const rt = start(async (request) => {
      received.push(request);
      return { ok: true, status: 200, body: {} };
    });

    const badCalls: ApiCall[] = [
      // PUT /api/remote/host
      { method: 'PUT', path: '/api/remote/host', body: null },
      { method: 'PUT', path: '/api/remote/host', body: { mode: 'bogus' } },
      { method: 'PUT', path: '/api/remote/host', body: { port: 0 } },
      { method: 'PUT', path: '/api/remote/host', body: { port: 65536 } },
      { method: 'PUT', path: '/api/remote/host', body: { port: 8443.5 } },
      { method: 'PUT', path: '/api/remote/host', body: { hostName: '   ' } },
      { method: 'PUT', path: '/api/remote/host', body: { hostName: 'x'.repeat(65) } },
      { method: 'PUT', path: '/api/remote/host', body: { advertiseMdns: 'yes' } },
      { method: 'PUT', path: '/api/remote/host', body: { extra: 1 } },
      // POST /api/remote/host/pair/start
      { method: 'POST', path: '/api/remote/host/pair/start', body: {} },
      { method: 'POST', path: '/api/remote/host/pair/start', body: { scope: 'off' } },
      // POST /api/remote/host/pair/cancel & discover reject unexpected bodies
      { method: 'POST', path: '/api/remote/host/pair/cancel', body: { extra: true } },
      { method: 'POST', path: '/api/remote/discover', body: { extra: true } },
      // DELETE whitespace-only ids
      { method: 'DELETE', path: '/api/remote/host/devices/%20%20' },
      { method: 'DELETE', path: '/api/remote/hosts/%20' },
      // POST /api/remote/pair
      { method: 'POST', path: '/api/remote/pair', body: {} },
      { method: 'POST', path: '/api/remote/pair', body: { host: '192.168.1.2' } },
      { method: 'POST', path: '/api/remote/pair', body: { pin: '123456' } },
      { method: 'POST', path: '/api/remote/pair', body: { host: '192.168.1.2', pin: '123456' } },
      {
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.2', pin: '123456', expectedShortCode: '   ' },
      },
      {
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.2', pin: '123456', expectedShortCode: 'ZZZZ-1234' },
      },
      {
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.2', pin: '123456', expectedShortCode: 'ABCD-123' },
      },
      {
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.2', pin: '12345', expectedShortCode: 'ABCD-1234' },
      },
      {
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.2', pin: 'abcdef', expectedShortCode: 'ABCD-1234' },
      },
      {
        method: 'POST',
        path: '/api/remote/pair',
        body: { host: '192.168.1.2', pin: '123456', port: 99999, expectedShortCode: 'ABCD-1234' },
      },
      { method: 'POST', path: '/api/remote/pair', body: { pairingCode: '   ' } },
      { method: 'POST', path: '/api/remote/pair', body: { pairingCode: 'code', scope: 'admin' } },
      // POST /api/remote/hosts/manual
      { method: 'POST', path: '/api/remote/hosts/manual', body: { name: '', url: 'https://a.local' } },
      { method: 'POST', path: '/api/remote/hosts/manual', body: { name: 'Box', url: 'ftp://a.local' } },
      { method: 'POST', path: '/api/remote/hosts/manual', body: { name: 'Box', url: 'not-a-url' } },
      { method: 'POST', path: '/api/remote/hosts/manual', body: { name: 'Box', url: 'http://a.local', token: 42 } },
      // POST /api/remote/connect
      { method: 'POST', path: '/api/remote/connect', body: { mode: 'invalid' } },
      { method: 'POST', path: '/api/remote/connect', body: { mode: 'remote-control' } },
      { method: 'POST', path: '/api/remote/connect', body: { mode: 'remote-engine', hostId: '   ' } },
      // bodyError propagation
      { method: 'POST', path: '/api/remote/connect', body: null, bodyError: 'Malformed JSON body' },
    ];

    for (const call of badCalls) {
      expect(await rt.call(call)).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
    }
    expect(received).toEqual([]);

    // Missing expectedShortCode on Host & PIN returns the specific verification code error message.
    const missingCodeRes = await rt.call({
      method: 'POST',
      path: '/api/remote/pair',
      body: { host: '192.168.1.2', pin: '123456' },
    });
    expect(missingCodeRes).toEqual({
      ok: false,
      code: 'E_BAD_REQUEST',
      status: 400,
      message: 'Verification code (XXXX-XXXX) shown on the host Mac is required to pair safely.',
    });

    // Unhyphenated lowercase 8-hex expectedShortCode normalizes to canonical XXXX-XXXX.
    const normalizedRes = await rt.call({
      method: 'POST',
      path: '/api/remote/pair',
      body: { host: '192.168.1.2', pin: '123456', expectedShortCode: 'ab12cd34' },
    });
    expect(normalizedRes).toEqual({ ok: true, status: 200, body: {} });
    expect(received).toEqual([
      {
        action: 'pair-host',
        payload: { host: '192.168.1.2', pin: '123456', expectedShortCode: 'AB12-CD34' },
      },
    ]);
  });

  it('pushes remote state updates to watchLive and replays current state to late watchers', () => {
    const rt = start();
    const early: LiveEvent[] = [];
    const stopEarly = rt.watchLive((event) => early.push(event));
    expect(early.filter((e) => e.type === 'remote')).toEqual([]);

    expect(rt.setRemoteState({ nope: true })).toBe(false);
    expect(early.filter((e) => e.type === 'remote')).toEqual([]);

    const state1 = sampleRemoteState();
    expect(rt.setRemoteState(state1)).toBe(true);
    expect(early.filter((e) => e.type === 'remote')).toEqual([{ type: 'remote', state: state1 }]);

    // Deduplicated push emits nothing extra.
    expect(rt.setRemoteState(structuredClone(state1))).toBe(true);
    expect(early.filter((e) => e.type === 'remote')).toHaveLength(1);

    // Late watcher gets immediate replay.
    const late: LiveEvent[] = [];
    const stopLate = rt.watchLive((event) => late.push(event));
    expect(late.filter((e) => e.type === 'remote')).toEqual([{ type: 'remote', state: state1 }]);

    stopEarly();
    const state2 = sampleRemoteState({ discovering: true });
    expect(rt.setRemoteState(state2)).toBe(true);
    expect(early.filter((e) => e.type === 'remote')).toHaveLength(1);
    expect(late.filter((e) => e.type === 'remote')).toEqual([
      { type: 'remote', state: state1 },
      { type: 'remote', state: state2 },
    ]);
    stopLate();
  });

  it('supports direct dispatch via handleRemoteApiCall for local bridge calls', async () => {
    const feed = createRemoteFeed();
    const state = sampleRemoteState();
    feed.update(state);

    const stateRes = await handleRemoteApiCall({ remoteFeed: feed }, { method: 'GET', path: '/api/remote/state' });
    expect(stateRes).toEqual({ ok: true, status: 200, body: state });

    const notAllowed = await handleRemoteApiCall({ remoteFeed: feed }, { method: 'POST', path: '/api/remote/state' });
    expect(notAllowed).toMatchObject({ ok: false, code: 'E_METHOD_NOT_ALLOWED', status: 405 });

    const notFound = await handleRemoteApiCall({ remoteFeed: feed }, { method: 'GET', path: '/api/remote/unknown' });
    expect(notFound).toMatchObject({ ok: false, code: 'E_NOT_FOUND', status: 404 });

    const badEscape = await handleRemoteApiCall(
      { remoteFeed: feed },
      { method: 'DELETE', path: '/api/remote/hosts/%' },
    );
    expect(badEscape).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
  });

  it('returns 409 remote-engine-active for POST /api/engine/start in remote-engine mode and allows it in local mode', async () => {
    const asked: EngineAction[] = [];
    const rt = start(undefined, (action) => void asked.push(action));

    const remoteEngineState = sampleRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: 'host-studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: 'X25519MLKEM768',
        error: null,
        localProxyUrl: 'http://127.0.0.1:59001',
      },
    });
    expect(rt.setRemoteState(remoteEngineState)).toBe(true);

    const conflictRes = await rt.call({ method: 'POST', path: '/api/engine/start' });
    expect(conflictRes).toEqual({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      message: 'Local engine cannot be started while using a remote engine. Switch to This Mac first.',
      reason: REMOTE_ENGINE_ACTIVE,
    });
    expect(asked).toEqual([]);

    // Stop remains allowed if a local process is still shutting down during mode switch.
    expect(await rt.call({ method: 'POST', path: '/api/engine/stop' })).toEqual({
      ok: true,
      status: 200,
      body: { requested: 'stop' },
    });
    expect(asked).toEqual(['stop']);

    // Returning to local mode restores POST /api/engine/start.
    expect(rt.setRemoteState(sampleRemoteState())).toBe(true);
    expect(await rt.call({ method: 'POST', path: '/api/engine/start' })).toEqual({
      ok: true,
      status: 200,
      body: { requested: 'start' },
    });
    expect(asked).toEqual(['stop', 'start']);
  });
});

describe('createRemoteScopedRuntime', () => {
  function makeStubRuntime(callImpl?: (call: ApiCall) => Promise<ApiResponse>): {
    stub: RpcRuntime;
    forwarded: ApiCall[];
    emitLive: (event: LiveEvent) => void;
    subCalls: string[];
    chatScopes: unknown[];
    sysOneJobs: string[];
  } {
    const forwarded: ApiCall[] = [];
    const liveListeners = new Set<(event: LiveEvent) => void>();
    const subCalls: string[] = [];
    const chatScopes: unknown[] = [];
    const sysOneJobs: string[] = [];

    const stub: RpcRuntime = {
      async call(apiCall: ApiCall): Promise<ApiResponse> {
        forwarded.push(apiCall);
        if (callImpl !== undefined) return callImpl(apiCall);
        return { ok: true, status: 200, body: { path: apiCall.path } };
      },
      subscribe(jobId) {
        subCalls.push(jobId);
        return () => {};
      },
      watchLive(listener) {
        liveListeners.add(listener);
        return () => {
          liveListeners.delete(listener);
        };
      },
      watchChat(scope) {
        chatScopes.push(scope);
        return () => {};
      },
      watchSystemOne(jobId) {
        sysOneJobs.push(jobId);
        return () => {};
      },
    };

    return {
      stub,
      forwarded,
      emitLive(event: LiveEvent) {
        for (const listener of liveListeners) listener(event);
      },
      subCalls,
      chatScopes,
      sysOneJobs,
    };
  }

  it('blocks host-only /api/remote/*, /api/app/reveal, and all 4 Gmail OAuth sign-in routes while allowing /api/remote/fs, /api/host, and non-OAuth Gmail routes', async () => {
    const { stub, forwarded } = makeStubRuntime();
    const scoped = createRemoteScopedRuntime(stub);

    expect(await scoped.call({ method: 'PUT', path: '/api/remote/host', body: { mode: 'off' } })).toMatchObject({
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
    });
    expect(await scoped.call({ method: 'GET', path: '/api/remote/state' })).toMatchObject({
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
    });
    expect(await scoped.call({ method: 'POST', path: '/api/remote/connect', body: { mode: 'local' } })).toMatchObject({
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
    });
    // Normalized path traversal attempts must also be blocked.
    expect(await scoped.call({ method: 'GET', path: '/api//remote/state' })).toMatchObject({
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
    });
    expect(await scoped.call({ method: 'GET', path: '//api/remote/state' })).toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
      status: 400,
    });
    expect(await scoped.call({ method: 'GET', path: '/api/remote/fs/../host' })).toMatchObject({
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
    });

    expect(await scoped.call({ method: 'POST', path: '/api/app/reveal', body: { path: '/tmp/a.zip' } })).toMatchObject({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      reason: NO_REVEAL,
    });

    for (const gmailOAuthPath of [
      '/api/gmail/connect',
      '/api/gmail/connect/open',
      '/api/gmail/connect/cancel',
      '/api/gmail/allow-send',
      '/api/gmail/switches/../allow-send',
    ]) {
      expect(await scoped.call({ method: 'POST', path: gmailOAuthPath })).toEqual({
        ok: false,
        code: 'E_FORBIDDEN',
        status: 403,
        message: 'Gmail sign-in must be completed directly on the host Mac.',
      });
    }

    expect(forwarded).toEqual([]);

    // Allowed endpoints pass through.
    expect(await scoped.call({ method: 'GET', path: '/api/remote/fs?path=/tmp' })).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/remote/fs?path=/tmp' },
    });
    expect(await scoped.call({ method: 'GET', path: '/api/host' })).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/host' },
    });
    expect(await scoped.call({ method: 'GET', path: '/api/gmail' })).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/gmail' },
    });
    expect(await scoped.call({ method: 'PUT', path: '/api/gmail/switches', body: { askBeforeWeb: false } })).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/gmail/switches' },
    });
    expect(await scoped.call({ method: 'POST', path: '/api/gmail/disconnect', body: {} })).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/gmail/disconnect' },
    });
    expect(await scoped.call({ method: 'GET', path: '/api/gmail/conversations/conv-1/drafts' })).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/gmail/conversations/conv-1/drafts' },
    });
    expect(
      await scoped.call({ method: 'POST', path: '/api/gmail/conversations/conv-1/drafts/call-1/send', body: {} }),
    ).toEqual({
      ok: true,
      status: 200,
      body: { path: '/api/gmail/conversations/conv-1/drafts/call-1/send' },
    });
    expect(forwarded).toHaveLength(7);
  });

  it('masks canReveal to false on POST /api/sessions/:id/export without affecting /export/scan or /export/check', async () => {
    const originalBody = { path: '/tmp/portato-debug-1.zip', name: 'portato-debug-1.zip', canReveal: true };
    const { stub } = makeStubRuntime(async (apiCall) => {
      if (apiCall.path.endsWith('/export')) {
        return { ok: true, status: 200, body: originalBody };
      }
      return { ok: true, status: 200, body: { canReveal: true, subroute: true } };
    });
    const scoped = createRemoteScopedRuntime(stub);

    const exportRes = await scoped.call({ method: 'POST', path: '/api/sessions/sess-1/export' });
    expect(exportRes).toEqual({
      ok: true,
      status: 200,
      body: { path: '/tmp/portato-debug-1.zip', name: 'portato-debug-1.zip', canReveal: false },
    });
    // Shallow copy: original object untouched.
    expect(originalBody.canReveal).toBe(true);

    // Subroutes /export/scan and /export/check are not rewritten.
    const scanRes = await scoped.call({ method: 'POST', path: '/api/sessions/sess-1/export/scan' });
    expect(scanRes).toEqual({ ok: true, status: 200, body: { canReveal: true, subroute: true } });

    const checkRes = await scoped.call({ method: 'POST', path: '/api/sessions/sess-1/export/check' });
    expect(checkRes).toEqual({ ok: true, status: 200, body: { canReveal: true, subroute: true } });
  });

  it('strips { type: "remote" } events from watchLive and forwards subscriptions', () => {
    const { stub, emitLive, subCalls, chatScopes, sysOneJobs } = makeStubRuntime();
    const scoped = createRemoteScopedRuntime(stub);

    const received: LiveEvent[] = [];
    const unsub = scoped.watchLive((event) => received.push(event));

    emitLive({ type: 'remote', state: sampleRemoteState() });
    emitLive({ type: 'data', version: 1, traces: true, runtime: false });
    emitLive({
      type: 'app-update',
      state: { status: 'idle', version: null, percent: null, mode: 'install', announce: null, checkedAt: null },
    });

    expect(received.map((e) => e.type)).toEqual(['data', 'app-update']);
    unsub();

    scoped.subscribe('job-1', () => {});
    scoped.watchChat?.({ scope: 'host' }, () => {});
    scoped.watchSystemOne?.('sys-1', () => {});
    expect(subCalls).toEqual(['job-1']);
    expect(chatScopes).toEqual([{ scope: 'host' }]);
    expect(sysOneJobs).toEqual(['sys-1']);

    // Optional methods omitted on underlying runtime stay omitted on scoped runtime.
    const minimal: RpcRuntime = {
      call: stub.call,
      subscribe: stub.subscribe,
      watchLive: stub.watchLive,
    };
    const scopedMinimal = createRemoteScopedRuntime(minimal);
    expect(scopedMinimal.watchChat).toBeUndefined();
    expect(scopedMinimal.watchSystemOne).toBeUndefined();
  });
});
