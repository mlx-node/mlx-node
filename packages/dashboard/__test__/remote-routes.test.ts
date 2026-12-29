/**
 * Dashboard runtime Remote Access coverage:
 * - route thread ownership (`main`) for all 11 `/api/remote/*` routes
 * - `RemoteFeed` validation, JSON deduplication, replay on subscribe, and `defaultUnavailableRemoteState`
 * - all 11 `/api/remote/*` routes via `createDashboardRuntime` and `handleRemoteApiCall`
 * - `setRemoteState` live channel fan-out and replay
 * - `listRemoteDirectory` directory browsing, `.git` detection, hidden filtering, symlinks, and errors
 * - `createRemoteScopedRuntime` call restrictions, export `canReveal` masking, and live event filtering
 */

import { mkdirSync, mkdtempSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, parse, resolve } from 'node:path';

import { catalogBuildSlug, MODEL_CATALOG } from '@mlx-node/agent/catalog';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { EngineAction, IngestSummary, MainApiContext } from '../src/api/context.js';
import { dispatchMain, routeThreadFor } from '../src/api/dispatch.js';
import { failure, type ApiResponse } from '../src/api/errors.js';
import { REMOTE_ENGINE_ACTIVE } from '../src/api/handlers/engine.js';
import { handleRemoteApiCall, NO_REMOTE_CONTROL, type RemoteControlHandler } from '../src/api/handlers/remote.js';
import type { RuntimeSeries } from '../src/api/handlers/runtime.js';
import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { chatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import { ProvidersService } from '../src/chat/providers/service.js';
import { NO_REVEAL } from '../src/export/types.js';
import {
  createLiveWatcher,
  LIVE_POLL_MS,
  type LiveEvent,
  type LiveWatcher,
  type RuntimeLive,
  type RuntimeProcessLive,
} from '../src/live.js';
import { createRemoteFeed, defaultUnavailableRemoteState } from '../src/remote/feed.js';
import { listRemoteDirectory } from '../src/remote/fs.js';
import { createRemoteScopedRuntime, type PeerRuntime } from '../src/remote/scope.js';
import {
  isRemoteState,
  type RemoteActionRequest,
  type RemoteConnectionStatus,
  type RemoteHostApiRequest,
  type RemoteState,
} from '../src/remote/types.js';
import { createDashboardRuntime, type ApiCall, type DashboardRuntime } from '../src/runtime.js';

function sampleRemoteState(overrides: Partial<RemoteState> = {}): RemoteState {
  const base = defaultUnavailableRemoteState();
  return {
    ...base,
    available: true,
    deviceKind: 'mac',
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
        requestId: null,
        deviceName: null,
      },
    },
    ...overrides,
  };
}

/** The calls about a paired host's engine and models, and what MAIN is asked for each. */
const MANAGED_CALLS: Array<[ApiCall, RemoteHostApiRequest]> = [
  [
    { method: 'GET', path: '/api/remote/hosts/host-1/host' },
    { method: 'GET', path: 'host' },
  ],
  [
    { method: 'GET', path: '/api/remote/hosts/host-1/models' },
    { method: 'GET', path: 'models' },
  ],
  [
    { method: 'GET', path: '/api/remote/hosts/host-1/catalog' },
    { method: 'GET', path: 'catalog' },
  ],
  [
    { method: 'GET', path: '/api/remote/hosts/host-1/catalog/updates' },
    { method: 'GET', path: 'catalog/updates' },
  ],
  [
    { method: 'GET', path: '/api/remote/hosts/host-1/downloads' },
    { method: 'GET', path: 'downloads' },
  ],
  [
    { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'qwen' } },
    { method: 'POST', path: 'downloads', body: { slug: 'qwen' } },
  ],
  [
    { method: 'DELETE', path: '/api/remote/hosts/host-1/downloads/job-1' },
    { method: 'DELETE', path: 'downloads/job-1' },
  ],
  [
    { method: 'POST', path: '/api/remote/hosts/host-1/engine/start' },
    { method: 'POST', path: 'engine/start' },
  ],
  [
    { method: 'POST', path: '/api/remote/hosts/host-1/engine/stop' },
    { method: 'POST', path: 'engine/stop' },
  ],
];

describe('remote routes — thread ownership', () => {
  it.each<[string, string]>([
    ...MANAGED_CALLS.map(([call]): [string, string] => [call.method, call.path]),
    ['GET', '/api/remote/state'],
    ['PUT', '/api/remote/host'],
    ['POST', '/api/remote/host/pair/start'],
    ['POST', '/api/remote/host/pair/cancel'],
    ['POST', '/api/remote/host/pair/requests/req-1/approve'],
    ['POST', '/api/remote/host/pair/requests/req-1/deny'],
    ['DELETE', '/api/remote/host/devices/dev-1'],
    ['POST', '/api/remote/discover'],
    ['POST', '/api/remote/pair'],
    ['POST', '/api/remote/pair/request'],
    ['POST', '/api/remote/pair/request/cancel'],
    ['POST', '/api/remote/pair/request/clear'],
    ['POST', '/api/remote/hosts/manual'],
    ['DELETE', '/api/remote/hosts/host-1'],
    ['POST', '/api/remote/connect'],
    ['GET', '/api/remote/fs'],
    ['POST', '/api/remote/host/cloudflare/set-up'],
    ['POST', '/api/remote/host/cloudflare/token'],
    ['POST', '/api/remote/host/cloudflare/sign-in'],
    ['POST', '/api/remote/host/cloudflare/retry'],
    ['POST', '/api/remote/host/cloudflare/pick-account'],
    ['POST', '/api/remote/host/cloudflare/cancel'],
    ['DELETE', '/api/remote/host/cloudflare'],
    ['GET', '/api/remote/host/cloudflare/address'],
  ])('owns %s %s on the transport (main) thread', (method, path) => {
    expect(routeThreadFor(method, path)).toBe('main');
  });

  it('returns null for wrong methods on /api/remote/* paths', () => {
    expect(routeThreadFor('POST', '/api/remote/state')).toBe(null);
    expect(routeThreadFor('GET', '/api/remote/host')).toBe(null);
    expect(routeThreadFor('POST', '/api/remote/fs')).toBe(null);
    expect(routeThreadFor('GET', '/api/remote/pair/request')).toBe(null);
    expect(routeThreadFor('DELETE', '/api/remote/pair/request')).toBe(null);
    expect(routeThreadFor('GET', '/api/remote/host/pair/requests/req-1/approve')).toBe(null);
    expect(routeThreadFor('DELETE', '/api/remote/hosts/host-1/models')).toBe(null);
    expect(routeThreadFor('GET', '/api/remote/hosts/host-1/engine/start')).toBe(null);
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

  it('accepts each reason a remote engine is off, and no other', () => {
    const withActive = (engineOff: unknown): unknown => {
      const state = sampleRemoteEngineState('reconnecting');
      return { ...state, active: { ...state.active, engineOff } };
    };
    for (const reason of ['engine-stopped', 'engine-starting', 'engine-failed', 'host-uses-remote-engine']) {
      expect(isRemoteState(withActive(reason)), reason).toBe(true);
    }
    for (const bad of ['stopped', '', null, 7]) expect(isRemoteState(withActive(bad))).toBe(false);
  });

  it('accepts a device that takes push notifications, and no other value for it', () => {
    const base = defaultUnavailableRemoteState();
    const withPush = (fields: Record<string, unknown>): unknown => ({
      ...base,
      host: {
        ...base.host,
        devices: [
          {
            id: 'd1',
            name: 'iPhone',
            scope: 'control',
            createdAt: 1,
            lastSeenAt: null,
            peerHostId: null,
            connected: false,
            ...fields,
          },
        ],
      },
    });
    expect(isRemoteState(withPush({}))).toBe(true);
    expect(isRemoteState(withPush({ push: true }))).toBe(true);
    for (const push of [false, null, 1]) expect(isRemoteState(withPush({ push }))).toBe(false);
  });

  it('accepts an app with the phone that it is on, and neither of the two alone', () => {
    const base = defaultUnavailableRemoteState();
    const withApp = (fields: Record<string, unknown>): unknown => {
      const device = { name: 'iPhone', createdAt: 1, lastSeenAt: null, peerHostId: null, connected: false };
      const phone = { ...device, id: 'd1', scope: 'control', mobile: true };
      const app = { ...device, id: 'd2', scope: 'inference', mobile: true, app: 'legato', on: 'd1', ...fields };
      return { ...base, host: { ...base.host, devices: [phone, app] } };
    };
    expect(isRemoteState(withApp({}))).toBe(true);
    for (const bad of [{ app: undefined }, { on: undefined }, { app: 'notes' }, { app: null }, { on: 1 }]) {
      expect(isRemoteState(withApp(bad)), JSON.stringify(bad)).toBe(false);
    }
  });

  it('accepts a Cloudflare state that waits for an account pick, and turns down a bad account list', () => {
    const base = defaultUnavailableRemoteState();
    const withCloudflare = (cloudflare: Record<string, unknown>): unknown => ({
      ...base,
      cloudflare: { ...base.cloudflare, ...cloudflare },
    });
    const accounts = [
      { id: 'acc1', name: 'Alice' },
      { id: 'acc2', name: '' },
    ];
    expect(isRemoteState(withCloudflare({ status: 'pick-account', accounts }))).toBe(true);
    expect(isRemoteState(withCloudflare({ accounts: [] }))).toBe(true);
    const { accounts: _dropped, ...withoutAccounts } = base.cloudflare;
    expect(isRemoteState({ ...base, cloudflare: withoutAccounts })).toBe(false);
    for (const bad of [
      null,
      { id: 'acc1' },
      [{ id: '', name: 'Alice' }],
      [{ id: 'acc1', name: 7 }],
      [{ id: 7, name: 'Alice' }],
      [{ name: 'Alice' }],
      ['acc1'],
      [null],
    ]) {
      expect(isRemoteState(withCloudflare({ status: 'pick-account', accounts: bad }))).toBe(false);
    }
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
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        homeDir: join(base, 'home'),
        secrets: new MemorySecretStore(),
        gmail: { secrets: new MemoryGmailSecretStore() },
      },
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
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/approve', body: { scope: 'control' } },
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/deny' },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', hostId: 'host-studio-1' } },
      { method: 'POST', path: '/api/remote/pair/request/cancel', body: { id: 'out-1' } },
      { method: 'POST', path: '/api/remote/pair/request/clear', body: { id: 'out-1' } },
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

  it('forwards all 15 remoteControl endpoints and propagates structured errors', async () => {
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

    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/host/pair/requests/req%2F7/approve',
        body: { scope: 'control' },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'approve-pair-request' } });

    expect(await rt.call({ method: 'POST', path: '/api/remote/host/pair/requests/req-7/deny' })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'deny-pair-request' },
    });

    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/pair/request',
        body: { id: 'out-1', hostId: '  host-studio-1  ' },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'request-pair' } });

    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/pair/request',
        body: { id: 'out-2', host: ' 192.168.1.42 ', port: 9443 },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'request-pair' } });

    expect(await rt.call({ method: 'POST', path: '/api/remote/pair/request/cancel', body: { id: 'out-2' } })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'cancel-pair-request' },
    });

    expect(await rt.call({ method: 'POST', path: '/api/remote/pair/request/clear', body: { id: 'out-2' } })).toEqual({
      ok: true,
      status: 200,
      body: { handled: 'clear-pair-request' },
    });

    // The PIN of an approved request needs no host: the desktop sends it to the Mac that approved.
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/remote/pair',
        body: { pin: '482913', expectedShortCode: 'a1b2c3d4' },
      }),
    ).toEqual({ ok: true, status: 200, body: { handled: 'pair-host' } });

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
      { action: 'approve-pair-request', id: 'req/7', scope: 'control' },
      { action: 'deny-pair-request', id: 'req-7' },
      { action: 'request-pair', payload: { id: 'out-1', hostId: 'host-studio-1' } },
      { action: 'request-pair', payload: { id: 'out-2', host: '192.168.1.42', port: 9443 } },
      { action: 'cancel-pair-request', id: 'out-2' },
      { action: 'clear-pair-request', id: 'out-2' },
      { action: 'pair-host', payload: { pin: '482913', expectedShortCode: 'A1B2-C3D4' } },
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
      // POST /api/remote/host/pair/requests/:id/approve and /deny
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/approve', body: {} },
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/approve', body: { scope: 'off' } },
      {
        method: 'POST',
        path: '/api/remote/host/pair/requests/req-1/approve',
        body: { scope: 'control', requestSecret: 'a'.repeat(32) },
      },
      { method: 'POST', path: '/api/remote/host/pair/requests/%20/approve', body: { scope: 'control' } },
      { method: 'POST', path: '/api/remote/host/pair/requests/req-1/deny', body: { reason: 'no' } },
      // POST /api/remote/pair/request
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1' } },
      { method: 'POST', path: '/api/remote/pair/request', body: { hostId: 'host-1' } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: '', hostId: 'host-1' } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', hostId: '   ' } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', hostId: 42 } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', host: '' } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', port: 8443 } },
      {
        method: 'POST',
        path: '/api/remote/pair/request',
        body: { id: 'out-1', hostId: 'host-1', host: '192.168.1.2' },
      },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', hostId: 'host-1', port: 8443 } },
      { method: 'POST', path: '/api/remote/pair/request', body: { id: 'out-1', host: '192.168.1.2', port: 0 } },
      {
        method: 'POST',
        path: '/api/remote/pair/request',
        body: { id: 'out-1', host: '192.168.1.2', requestSecret: 'x' },
      },
      // POST /api/remote/pair/request/cancel and /clear name the request and nothing else
      { method: 'POST', path: '/api/remote/pair/request/cancel' },
      { method: 'POST', path: '/api/remote/pair/request/cancel', body: { id: 'out-1', extra: true } },
      { method: 'POST', path: '/api/remote/pair/request/clear', body: { id: 7 } },
      // POST /api/remote/pair without host: the PIN still needs the typed code
      { method: 'POST', path: '/api/remote/pair', body: { pin: '123456', expectedShortCode: 'ABCD-123' } },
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
      message: 'Verification code (XXXX-XXXX) shown on the other device is required to pair safely.',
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

  it('forwards the Cloudflare endpoints and checks the pasted token', async () => {
    const received: RemoteActionRequest[] = [];
    const rt = start(async (request) => {
      received.push(request);
      if (request.action === 'cloudflare-address') {
        return { ok: true, status: 200, body: { address: 'https://r.alice.workers.dev/#k=key' } };
      }
      return { ok: true, status: 200, body: { handled: request.action } };
    });

    for (const path of ['set-up', 'sign-in', 'retry', 'cancel']) {
      expect(await rt.call({ method: 'POST', path: `/api/remote/host/cloudflare/${path}` })).toMatchObject({
        ok: true,
      });
    }
    expect(
      await rt.call({ method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: '  cf-Token_1  ' } }),
    ).toMatchObject({ ok: true });
    expect(
      await rt.call({ method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 'acc2' } }),
    ).toMatchObject({ ok: true });
    expect(await rt.call({ method: 'DELETE', path: '/api/remote/host/cloudflare' })).toMatchObject({ ok: true });
    expect(await rt.call({ method: 'GET', path: '/api/remote/host/cloudflare/address' })).toEqual({
      ok: true,
      status: 200,
      body: { address: 'https://r.alice.workers.dev/#k=key' },
    });
    expect(received).toEqual([
      { action: 'cloudflare-set-up' },
      { action: 'cloudflare-sign-in' },
      { action: 'cloudflare-retry' },
      { action: 'cloudflare-cancel' },
      { action: 'cloudflare-set-up-token', token: 'cf-Token_1' },
      { action: 'cloudflare-pick-account', accountId: 'acc2' },
      { action: 'cloudflare-turn-off' },
      { action: 'cloudflare-address' },
    ]);

    received.length = 0;
    const bad: ApiCall[] = [
      { method: 'POST', path: '/api/remote/host/cloudflare/token' },
      { method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: '   ' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: 'two words' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: 'x'.repeat(513) } },
      { method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: 'abc', extra: 1 } },
      { method: 'POST', path: '/api/remote/host/cloudflare/set-up', body: { extra: true } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account' },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: '' } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 7 } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 'a'.repeat(257) } },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 'acc2', extra: 1 } },
    ];
    for (const call of bad) {
      expect(await rt.call(call)).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
    }
    expect(received).toEqual([]);
    expect(
      await rt.call({ method: 'POST', path: '/api/remote/host/cloudflare/token', body: { token: 'two words' } }),
    ).toMatchObject({ message: 'Paste the whole Cloudflare API token.' });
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

    const received: unknown[] = [];
    const remoteControl: RemoteControlHandler = async (request) => {
      received.push(request);
      return { ok: true, status: 200, body: {} };
    };
    const pick = await handleRemoteApiCall(
      { remoteFeed: feed, remoteControl },
      { method: 'POST', path: '/api/remote/host/cloudflare/pick-account', body: { accountId: 'acc2' } },
    );
    expect(pick).toMatchObject({ ok: true, status: 200 });
    expect(received).toEqual([{ action: 'cloudflare-pick-account', accountId: 'acc2' }]);
  });

  it('sends each call about a paired host to MAIN, through the runtime and through the bridge', async () => {
    const received: RemoteActionRequest[] = [];
    const remoteControl: RemoteControlHandler = async (request) => {
      received.push(request);
      return { ok: true, status: 200, body: { answered: true } };
    };
    const rt = start(remoteControl);
    const ways = [
      (call: ApiCall) => rt.call(call),
      (call: ApiCall) => handleRemoteApiCall({ remoteFeed: createRemoteFeed(), remoteControl }, call),
    ];
    for (const send of ways) {
      for (const [call, request] of MANAGED_CALLS) {
        received.length = 0;
        expect(await send(call), `${call.method} ${call.path}`).toEqual({
          ok: true,
          status: request.method === 'POST' && request.path === 'downloads' ? 202 : 200,
          body: { answered: true },
        });
        expect(received).toEqual([{ action: 'host-api', hostId: 'host-1', ...request }]);
      }

      received.length = 0;
      for (const call of [
        { method: 'POST', path: '/api/remote/hosts/host-1/downloads' },
        { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: '' } },
        { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'q'.repeat(257) } },
        { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'qwen', adopt: 'x' } },
        { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'qwen', locate: 'x' } },
        { method: 'POST', path: '/api/remote/hosts/host-1/downloads', body: { slug: 'qwen', replaceBlocker: {} } },
        { method: 'POST', path: '/api/remote/hosts/host-1/engine/start', body: { force: true } },
        { method: 'POST', path: '/api/remote/connect', body: { mode: 'remote-engine', hostId: 'h', startEngine: 1 } },
        {
          method: 'POST',
          path: '/api/remote/connect',
          body: { mode: 'remote-control', hostId: 'h', startEngine: true },
        },
      ]) {
        expect(await send(call), JSON.stringify(call)).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
      }
      for (const [method, path] of [
        ['GET', '/api/remote/hosts/host-1/sessions'],
        ['DELETE', '/api/remote/hosts/host-1/models/qwen'],
        ['POST', '/api/remote/hosts/host-1/downloads/adopt-plan'],
      ] as const) {
        expect((await send({ method, path })).ok, `${method} ${path}`).toBe(false);
      }
      expect(received).toEqual([]);

      expect(
        await send({
          method: 'POST',
          path: '/api/remote/connect',
          body: { mode: 'remote-engine', hostId: 'host-1', startEngine: true },
        }),
      ).toMatchObject({ ok: true });
      expect(received).toEqual([
        { action: 'connect', payload: { mode: 'remote-engine', hostId: 'host-1', startEngine: true } },
      ]);
    }
  });

  it('gives the refusal of a paired host with its reason', async () => {
    const refusal: ApiResponse = {
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Update Portato on Mac Studio to manage its engine from here.',
      reason: 'host-too-old',
    };
    const rt = start(async () => refusal);
    expect(await rt.call({ method: 'GET', path: '/api/remote/hosts/host-1/models' })).toEqual(refusal);
  });

  it('says a models folder whose disk is missing apart from other failed downloads', async () => {
    const rt = start();
    rmSync(join(base, 'models'), { recursive: true });
    symlinkSync(join(base, 'no-such-disk'), join(base, 'models'));
    const slug = catalogBuildSlug(MODEL_CATALOG[0]!.builds[0]!);
    expect(await rt.call({ method: 'POST', path: '/api/downloads', body: { slug } })).toMatchObject({
      ok: false,
      code: 'E_UNAVAILABLE',
      reason: 'models-dir-unavailable',
    });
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
  /** `callImpl` gets `peer` true for a call through the peer entry (`callPeer`), as the real runtime marks it. */
  function makeStubRuntime(callImpl?: (call: ApiCall, peer: boolean) => Promise<ApiResponse>): {
    stub: PeerRuntime;
    forwarded: ApiCall[];
    peerCalls: ApiCall[];
    emitLive: (event: LiveEvent) => void;
    subCalls: string[];
    chatScopes: unknown[];
    chatOrigins: unknown[];
    sysOneJobs: string[];
  } {
    const forwarded: ApiCall[] = [];
    const peerCalls: ApiCall[] = [];
    const liveListeners = new Set<(event: LiveEvent) => void>();
    const subCalls: string[] = [];
    const chatScopes: unknown[] = [];
    const chatOrigins: unknown[] = [];
    const sysOneJobs: string[] = [];

    const stub: PeerRuntime = {
      async call(apiCall: ApiCall): Promise<ApiResponse> {
        forwarded.push(apiCall);
        if (callImpl !== undefined) return callImpl(apiCall, false);
        return { ok: true, status: 200, body: { path: apiCall.path } };
      },
      async callPeer(apiCall: ApiCall): Promise<ApiResponse> {
        forwarded.push(apiCall);
        peerCalls.push(apiCall);
        if (callImpl !== undefined) return callImpl(apiCall, true);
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
      watchChat(scope, _send, origin) {
        chatScopes.push(scope);
        chatOrigins.push(origin);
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
      peerCalls,
      emitLive(event: LiveEvent) {
        for (const listener of liveListeners) listener(event);
      },
      subCalls,
      chatScopes,
      chatOrigins,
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
    // A paired remote client can neither answer this Mac's pair requests nor send its own from here.
    for (const path of [
      '/api/remote/host/pair/requests/req-1/approve',
      '/api/remote/host/pair/requests/req-1/deny',
      '/api/remote/pair/request',
      '/api/remote/host/cloudflare/set-up',
      '/api/remote/host/cloudflare/token',
    ]) {
      expect(await scoped.call({ method: 'POST', path, body: { scope: 'control' } })).toMatchObject({
        ok: false,
        code: 'E_FORBIDDEN',
        status: 403,
      });
    }
    expect(await scoped.call({ method: 'GET', path: '/api/remote/host/cloudflare/address' })).toMatchObject({
      ok: false,
      code: 'E_FORBIDDEN',
      status: 403,
    });
    // Nor can it reach, through this device, the engine and models of a third one.
    for (const [call] of MANAGED_CALLS) {
      expect(await scoped.call(call), `${call.method} ${call.path}`).toMatchObject({
        ok: false,
        code: 'E_FORBIDDEN',
        status: 403,
      });
    }
    expect(
      await scoped.call({
        method: 'POST',
        path: '/api/remote/connect',
        body: { mode: 'remote-engine', hostId: 'host-1', startEngine: true },
      }),
    ).toMatchObject({ ok: false, code: 'E_FORBIDDEN', status: 403 });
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

  it('lets a peer switch mail for Personal, and keeps the switches of GitHub and iMessage on the host', async () => {
    const { stub, forwarded } = makeStubRuntime();
    const scoped = createRemoteScopedRuntime(stub);
    const put = (path: string) => scoped.call({ method: 'PUT', path, body: { useInPersonal: true } });
    expect(await put('/api/gmail/switches')).toMatchObject({ ok: true });
    expect(forwarded).toHaveLength(1);
    for (const path of ['/api/github/switches', '/api/github/switches/', '/api/imessage/switches']) {
      expect(await put(path), path).toMatchObject({ ok: false, code: 'E_FORBIDDEN', status: 403 });
    }
    expect(forwarded).toHaveLength(1);
  });

  it('blocks every /api/onepassword route: a peer can neither read nor press Connect on the host', async () => {
    const { stub, forwarded } = makeStubRuntime();
    const scoped = createRemoteScopedRuntime(stub);
    for (const [method, path] of [
      ['GET', '/api/onepassword'],
      ['POST', '/api/onepassword/check'],
      ['GET', '/api/onepassword/cli-accounts'],
      ['GET', '/api/onepassword/switch'],
      ['POST', '/api/onepassword/connect'],
      ['POST', '/api/onepassword/connect/cancel'],
      ['DELETE', '/api/onepassword/accounts/Personal'],
      ['GET', '/api/onepassword/book'],
      ['GET', '/api/onepassword/book/candidates?kind=logins'],
      ['POST', '/api/onepassword/book/usernames'],
      ['POST', '/api/onepassword/book'],
      ['DELETE', '/api/onepassword/book/pb_0a1b2c3d'],
      ['PUT', '/api/onepassword/book/settings'],
      ['GET', '/api/onepassword/book/candidates?kind=keys'],
      ['GET', '/api/onepassword/book/fields?account=Personal&vaultId=v1&itemId=exa'],
      ['POST', '/api/onepassword/book/keys'],
      ['DELETE', '/api/onepassword/book/keys/pb_0a1b2c3d'],
      ['POST', '/api/onepassword/peek/match'],
      ['POST', '/api/onepassword/peek/fill'],
      ['POST', '/api/onepassword/peek/cancel'],
      ['POST', '/api/onepassword/peek/clear'],
      ['GET', '/api/onepassword/peek/search?q=git&origin=https%3A%2F%2Fgithub.com'],
      ['POST', '/api/onepassword/peek/open-1password'],
      ['POST', '/api/onepassword/peek/offer'],
      ['POST', '/api/onepassword/peek/save'],
      ['POST', '/api/onepassword/peek/update'],
      ['POST', '/api/onepassword/peek/make'],
      ['POST', '/api/onepassword/peek/not-now'],
      ['POST', '/api/onepassword/peek/never'],
      ['POST', '/api/onepassword/peek/passkey-seen'],
      ['POST', '/api/onepassword/asks/conv-1/iid-1'],
      ['POST', '/api/gmail/../onepassword/connect'],
    ] as const) {
      expect(await scoped.call({ method, path, body: { account: 'Personal' } })).toEqual({
        ok: false,
        code: 'E_FORBIDDEN',
        status: 403,
        message: '1Password can only be set up on the host Mac.',
      });
    }
    expect(forwarded).toEqual([]);
  });

  it("sends every allowed call through the host's peer entry as the peer sent it, and refuses one with a body error", async () => {
    const { stub, forwarded, peerCalls } = makeStubRuntime();
    const scoped = createRemoteScopedRuntime(stub);
    const calls: ApiCall[] = [
      { method: 'POST', path: '/api/providers/exa/validate' },
      { method: 'POST', path: '/api/providers/exa/validate', body: { unlinkedOnly: false } },
      { method: 'POST', path: '/api/chat/conversations/conv-1/prompt', body: { text: 'hi' } },
      { method: 'GET', path: '/api/providers' },
    ];
    for (const apiCall of calls) await scoped.call(apiCall);
    expect(peerCalls).toEqual(calls);
    expect(forwarded).toEqual(calls);
    // A body the peer's side could not send reaches no handler: a bodyless Compact would otherwise run.
    forwarded.length = 0;
    for (const path of ['compact', 'recap', 'queue/release', 'prompt', 'schedules/s1/delete']) {
      expect(
        await scoped.call({
          method: 'POST',
          path: `/api/chat/conversations/conv-1/${path}`,
          bodyError: 'Request body is not valid JSON',
        }),
      ).toEqual({ ok: false, code: 'E_BAD_REQUEST', status: 400, message: 'Request body is not valid JSON' });
    }
    expect(forwarded).toEqual([]);
  });

  it('refuses a peer Check of a linked key in the providers service, a link made after a list read included', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-peer-check-'));
    try {
      let links = new Map<'exa', string>();
      const asked: string[] = [];
      const svc = new ProvidersService({
        paths: chatPaths(join(dir, 'chat')),
        secrets: new MemorySecretStore(),
        fetch: () => Promise.reject(new Error('no network')),
        links: {
          linked: () => Promise.resolve(new Map(links)),
          resolve: (id) => {
            asked.push(id);
            return Promise.resolve({ code: 'denied' });
          },
        },
      });
      const ctx = { providers: svc } as unknown as MainApiContext;
      const host = (apiCall: ApiCall, peer = false): Promise<ApiResponse> => {
        const url = new URL(apiCall.path, 'http://localhost');
        return dispatchMain(ctx, {
          method: apiCall.method,
          pathname: url.pathname,
          query: url.searchParams,
          body: apiCall.body ?? null,
          ...(peer ? { peer: true as const } : {}),
        });
      };
      // The host links Exa in the Password book right after the first call the peer's Check makes inside the host.
      let first = true;
      const { stub } = makeStubRuntime(async (apiCall, peer) => {
        const res = await host(apiCall, peer);
        if (first) {
          first = false;
          links = new Map([['exa', 'pb_0a1b2c3d']]);
          await svc.linksChanged('exa');
        }
        return res;
      });
      const scoped = createRemoteScopedRuntime(stub);
      expect(await scoped.call({ method: 'POST', path: '/api/providers/exa/validate' })).toMatchObject({ ok: true });
      expect(asked).toEqual([]);
      expect(await scoped.call({ method: 'POST', path: '/api/providers/exa/validate' })).toEqual({
        ok: false,
        code: 'E_FORBIDDEN',
        status: 403,
        message: 'A key from 1Password can only be checked on the host Mac.',
      });
      expect(asked).toEqual([]);
      // On the host Mac the same Check reads the linked key.
      expect(await host({ method: 'POST', path: '/api/providers/exa/validate' })).toMatchObject({ status: 503 });
      expect(asked).toEqual(['pb_0a1b2c3d']);
      // A body names no caller: the Check takes none.
      for (const body of [{ unlinkedOnly: true }, { unlinkedOnly: 'yes' }, { other: true }]) {
        expect(await host({ method: 'POST', path: '/api/providers/exa/validate', body })).toMatchObject({
          code: 'E_BAD_REQUEST',
        });
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("hands the Chat service the request's peer mark on each route that may start agent work or give it words", async () => {
    const calls: Array<{ name: string; args: unknown[] }> = [];
    const chat = new Proxy(
      {},
      {
        get:
          (_target, name) =>
          (...args: unknown[]) => {
            calls.push({ name: String(name), args });
            return Promise.resolve({});
          },
      },
    );
    const ctx = { chat } as unknown as MainApiContext;
    const host = (apiCall: ApiCall, peer: boolean): Promise<ApiResponse> => {
      const url = new URL(apiCall.path, 'http://localhost');
      return dispatchMain(ctx, {
        method: apiCall.method,
        pathname: url.pathname,
        query: url.searchParams,
        body: apiCall.body ?? null,
        ...(peer ? { peer: true as const } : {}),
      });
    };
    const { stub } = makeStubRuntime(host);
    const scoped = createRemoteScopedRuntime(stub);
    const c = '/api/chat/conversations/conv-1';
    const routes: Array<[string, unknown, string, number, string?]> = [
      ['/api/chat/conversations', { mode: 'chat', text: 'hi' }, 'create', 1],
      [`${c}/queue/row-1`, { text: 'new words' }, 'queueEdit', 3, 'PATCH'],
      [`${c}/queue/row-1`, { editing: true }, 'queueEdit', 3, 'PATCH'],
      [`${c}/queue/row-1`, undefined, 'queueRemove', 2, 'DELETE'],
      [`${c}/permission-mode`, { mode: 'bypass', up: true }, 'setPermissionMode', 4],
      [`${c}/subagents/child-1/message`, { text: 'hi' }, 'messageSubagent', 3],
      [`${c}/prompt`, { text: 'hi' }, 'prompt', 5],
      [`${c}/prompt`, { text: 'hi', whenBusy: 'queue' }, 'prompt', 5],
      [`${c}/queue/row-1/send`, { how: 'now' }, 'queueSend', 2],
      [`${c}/queue/release`, undefined, 'queueRelease', 1],
      [`${c}/compact`, undefined, 'compact', 1],
      [`${c}/goal`, { action: 'resume' }, 'goal', 2],
      [`${c}/pdf-read`, { pdf: 'k3f7a2c4-40' }, 'readPdf', 2],
      [`${c}/recap`, undefined, 'recap', 1],
      [`${c}/rewind/plan`, { entry: 2, ts: 5 }, 'rewindPlan', 3],
      [`${c}/rewind`, { token: 'tok-1', mode: 'all' }, 'rewind', 2],
      [`${c}/fork`, {}, 'fork', 2],
      [`${c}/fork`, { entry: 2, ts: 5 }, 'fork', 2],
      [`${c}/schedules/sched-1/delete`, undefined, 'deleteSchedule', 2],
      [`${c}/interactions/iid-1`, { optionId: 'reject-once', note: 'not that' }, 'answer', 3],
      [`${c}/interactions/iid-1`, { reply: 'skip' }, 'answer', 3],
      [`${c}/interactions/iid-1`, { decision: 'rejected', feedback: 'no' }, 'answer', 3],
    ];
    for (const [path, body, name, at, method = 'POST'] of routes) {
      for (const [runtime, peer] of [
        [scoped, true],
        [stub, false],
      ] as const) {
        calls.length = 0;
        const res = await runtime.call({ method, path, ...(body === undefined ? {} : { body }) });
        expect([path, peer, res.ok, calls.map((call) => call.name)]).toEqual([path, peer, true, [name]]);
        expect([path, body, calls[0]!.args[at]]).toEqual([path, body, peer]);
      }
      // No body can say who sent it, from this Mac or a peer.
      calls.length = 0;
      const claimed = { ...(body as object | undefined), unlinkedOnly: true };
      for (const runtime of [scoped, stub]) {
        expect(await runtime.call({ method, path, body: claimed })).toMatchObject({ code: 'E_BAD_REQUEST' });
      }
      expect(calls).toEqual([]);
    }
  });

  it('a peer list of the real providers service carries only the linked flag, never where the key lives', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-peer-linked-'));
    try {
      const svc = new ProvidersService({
        paths: chatPaths(join(dir, 'chat')),
        secrets: new MemorySecretStore(),
        fetch: () => Promise.reject(new Error('no network')),
        links: {
          linked: () => Promise.resolve(new Map([['exa', 'pb_0a1b2c3d']])),
          resolve: () => Promise.reject(new Error('never asked')),
        },
      });
      const listed = JSON.stringify(await svc.list());
      expect(listed).toContain('"linked":true');
      for (const word of ['pb_0a1b2c3d', 'Exa API', 'credential', 'op://', '›']) expect(listed).not.toContain(word);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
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
    const { stub, emitLive, subCalls, chatScopes, chatOrigins, sysOneJobs } = makeStubRuntime();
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
    // The host learns whose screen shows it.
    expect(chatOrigins).toEqual(['peer']);
    expect(sysOneJobs).toEqual(['sys-1']);

    // Optional methods omitted on underlying runtime stay omitted on scoped runtime.
    const minimal: PeerRuntime = {
      call: stub.call,
      callPeer: stub.callPeer,
      subscribe: stub.subscribe,
      watchLive: stub.watchLive,
    };
    const scopedMinimal = createRemoteScopedRuntime(minimal);
    expect(scopedMinimal.watchChat).toBeUndefined();
    expect(scopedMinimal.watchSystemOne).toBeUndefined();
  });
});

function emptyIngestSummary(): IngestSummary {
  return {
    traces: { files: 0, records: 0, pruned: 0, warnings: [] },
    runtime: { files: 0, records: 0, pruned: 0, warnings: [] },
  };
}

function sampleProcessLive(
  pid: number,
  nowMs: number,
  overrides: Partial<RuntimeProcessLive> = {},
): RuntimeProcessLive {
  return {
    pid,
    startedAt: nowMs - 60_000,
    ts: nowMs,
    intervalMs: 1000,
    host: 'desktop',
    version: '0.0.21',
    port: 8765,
    formFactor: 'desktop',
    persistPagedCache: true,
    coldCapture: null,
    health: 'ok',
    mem: { active: 1024, peak: 2048, cache: 512, wiredLimit: 8192, rss: 4096 },
    governor: null,
    work: { ms: { loading: 1000, waiting: 0, prepare: 10, prefill: 100, decode: 500, running: 0 } },
    rates: { windowMs: 10_000, outputTps: 50, prefillTps: 1200 },
    loading: [],
    counters: { ok: 1, error: 0, cancelled: 0, outputTokens: 100, loads: 1, rejected: 0 },
    models: [],
    turns: [],
    status: 'running',
    ageMs: 0,
    ...overrides,
  };
}

function sampleRuntimeLive(nowMs: number, pid = 7001, procOverrides: Partial<RuntimeProcessLive> = {}): RuntimeLive {
  return {
    now: nowMs,
    status: 'running',
    supervisor: null,
    processes: [sampleProcessLive(pid, nowMs, procOverrides)],
  };
}

function writeLocalLiveHeartbeat(
  runtimeDir: string,
  pid: number,
  nowMs: number,
  procOverrides: Partial<RuntimeProcessLive> = {},
): void {
  mkdirSync(runtimeDir, { recursive: true });
  const proc = sampleProcessLive(pid, nowMs, procOverrides);
  const { status: _status, ageMs: _ageMs, ...fileFields } = proc;
  const path = join(runtimeDir, `live-${pid}.json`);
  writeFileSync(path, JSON.stringify({ v: 3, ...fileFields }));
  const t = (Date.now() + Math.random() * 1000) / 1000;
  utimesSync(path, t, t);
}

function sampleRemoteEngineState(status: RemoteConnectionStatus = 'connected', hostId = 'host-studio-1'): RemoteState {
  return sampleRemoteState({
    active: {
      mode: 'remote-engine',
      status,
      hostId,
      hostName: 'Mac Studio',
      hostAddress: '192.168.1.42:8443',
      pqGroup: 'X25519MLKEM768',
      error: null,
      localProxyUrl: 'http://127.0.0.1:59001',
    },
  });
}

async function waitFor(check: () => boolean, timeoutMs = 3000): Promise<void> {
  const deadline = performance.now() + timeoutMs;
  while (!check()) {
    if (performance.now() > deadline) throw new Error('timed out waiting');
    await new Promise((resolve) => setImmediate(resolve));
  }
}

/** Fires due fake timers and runs real I/O turns until `check` holds; the fake clock does not move. */
async function settle(check: () => boolean): Promise<void> {
  const deadline = performance.now() + 3_000;
  while (!check()) {
    if (performance.now() > deadline) throw new Error('timed out settling');
    await vi.advanceTimersByTimeAsync(0);
    await new Promise((resolve) => setImmediate(resolve));
  }
}

describe('LiveWatcher external source', () => {
  let base: string;
  let runtimeDir: string;
  let supervisorPath: string;
  let watcher: LiveWatcher | undefined;

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'dash-live-ext-'));
    runtimeDir = join(base, 'runtime');
    mkdirSync(runtimeDir, { recursive: true });
    supervisorPath = join(base, 'supervisor.json');
  });

  afterEach(() => {
    vi.useRealTimers();
    watcher?.close();
    watcher = undefined;
    rmSync(base, { recursive: true, force: true });
  });

  it('replays a clock-skewed remote snapshot whose host now is 30s behind local clock', async () => {
    const localBase = 1_700_000_030_000;
    let clock = localBase;
    const skewedSnapshot = sampleRuntimeLive(localBase - 30_000, 8101);

    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => emptyIngestSummary(),
      readExternal: async () => skewedSnapshot,
      now: () => clock,
      pollMs: 25,
    });

    const first: LiveEvent[] = [];
    const stopFirst = watcher.subscribe((e) => first.push(e));
    await waitFor(() => first.some((e) => e.type === 'runtime'));

    // Host `now` is 30s behind local `clock`, yet local receive age is only 5ms (<= 2 * pollMs).
    clock = localBase + 5;
    const late: LiveEvent[] = [];
    const stopLate = watcher.subscribe((e) => late.push(e));
    expect(late).toEqual([{ type: 'runtime', snapshot: skewedSnapshot }]);

    stopFirst();
    stopLate();

    // Once local receive age exceeds 2 * pollMs after all listeners leave, the stale cache is not replayed.
    clock = localBase + 10_000;
    const afterGap: LiveEvent[] = [];
    const stopAfterGap = watcher.subscribe((e) => afterGap.push(e));
    expect(afterGap).toEqual([]);
    await waitFor(() => afterGap.some((e) => e.type === 'runtime'));
    stopAfterGap();
  });

  it('discards stale in-flight async reads on invalidate() and re-polls immediately without waiting pollMs', async () => {
    const t = 1_700_000_000_000;
    let resolveSlow!: (value: RuntimeLive | null) => void;
    const slowPromise = new Promise<RuntimeLive | null>((r) => {
      resolveSlow = r;
    });

    let callCount = 0;
    let currentSource: 'host-a' | 'host-b' = 'host-a';
    const hostASnapshot = sampleRuntimeLive(t, 111);
    const hostBSnapshot = sampleRuntimeLive(t + 1000, 222);

    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => emptyIngestSummary(),
      readExternal: async () => {
        callCount += 1;
        if (currentSource === 'host-a') return slowPromise;
        return hostBSnapshot;
      },
      now: () => t,
      pollMs: 60_000,
    });

    const events: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => events.push(e));
    await waitFor(() => callCount === 1);

    // Switch source while the first readExternal() is still in flight.
    currentSource = 'host-b';
    watcher.invalidate();

    expect(events).toEqual([{ type: 'data', version: 1, traces: false, runtime: true }]);

    // Resolve the stale host-a read: it must be discarded and trigger an immediate re-poll for host-b.
    resolveSlow(hostASnapshot);

    await waitFor(() => events.some((e) => e.type === 'runtime'));
    const runtimePids = events
      .filter((e): e is Extract<LiveEvent, { type: 'runtime' }> => e.type === 'runtime')
      .map((e) => e.snapshot.processes[0]?.pid);
    expect(runtimePids).toEqual([222]);
    expect(callCount).toBe(2);
    stop();

    // Concurrent readNow() whose generation moved must not poison latest for subsequent subscribers.
    let resolveStaleReadNow!: (value: RuntimeLive | null) => void;
    const staleReadNowPromise = new Promise<RuntimeLive | null>((r) => {
      resolveStaleReadNow = r;
    });
    const hostCSnapshot = sampleRuntimeLive(t + 2000, 333);
    let readNowStage: 'stale' | 'fresh' = 'stale';
    watcher.close();
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => emptyIngestSummary(),
      readExternal: async () => (readNowStage === 'stale' ? staleReadNowPromise : hostCSnapshot),
      now: () => t,
      pollMs: 60_000,
    });

    const pendingRead = watcher.readNow();
    readNowStage = 'fresh';
    watcher.invalidate();
    resolveStaleReadNow(hostASnapshot);
    expect((await pendingRead).processes[0]?.pid).toBe(111);

    // Because `pendingRead` belonged to the pre-invalidate generation, it was NOT cached into `latest`.
    const replayCheck: LiveEvent[] = [];
    const stopReplayCheck = watcher.subscribe((e) => replayCheck.push(e));
    expect(replayCheck).toEqual([]);
    await waitFor(() => replayCheck.some((e) => e.type === 'runtime'));
    expect(replayCheck.find((e) => e.type === 'runtime')).toEqual({ type: 'runtime', snapshot: hostCSnapshot });
    stopReplayCheck();
  });

  it('emits { type: "data" } directly when remote counters or processes move without invoking local ingest()', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const t = 1_700_000_000_000;
    let ingestCalls = 0;
    let okCount = 1;
    let includeProcess = true;

    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => {
        ingestCalls += 1;
        return emptyIngestSummary();
      },
      readExternal: async (): Promise<RuntimeLive> => ({
        now: t,
        status: includeProcess ? 'running' : 'stopped',
        supervisor: null,
        processes: includeProcess
          ? [
              sampleProcessLive(9001, t, {
                counters: { ok: okCount, error: 0, cancelled: 0, outputTokens: okCount * 50, loads: 1, rejected: 0 },
              }),
            ]
          : [],
      }),
      now: () => t,
      pollMs: 10,
    });

    const events: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => events.push(e));
    await settle(() => events.some((e) => e.type === 'runtime'));
    expect(events.filter((e) => e.type === 'data')).toEqual([]);
    expect(ingestCalls).toBe(0);

    // Remote turn finishes -> counters.ok increments -> emits { type: 'data' } directly, no local ingest.
    okCount = 2;
    await vi.advanceTimersByTimeAsync(10);
    await settle(() => events.filter((e) => e.type === 'data').length === 1);
    expect(events.filter((e) => e.type === 'data')).toEqual([
      { type: 'data', version: 1, traces: false, runtime: true },
    ]);
    expect(ingestCalls).toBe(0);

    // Remote process exits -> process list changes -> emits another { type: 'data' }, still no local ingest.
    includeProcess = false;
    await vi.advanceTimersByTimeAsync(10);
    await settle(() => events.filter((e) => e.type === 'data').length === 2);
    expect(events.filter((e) => e.type === 'data')[1]).toEqual({
      type: 'data',
      version: 2,
      traces: false,
      runtime: true,
    });
    expect(ingestCalls).toBe(0);
    stop();
  });

  it('emits { type: "data" } when a remote model pool.at timestamp settles without invoking local ingest()', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const t = 1_700_000_000_000;
    let ingestCalls = 0;
    let poolAt = t - 5000;

    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => {
        ingestCalls += 1;
        return emptyIngestSummary();
      },
      readExternal: async (): Promise<RuntimeLive> => ({
        now: t,
        status: 'running',
        supervisor: null,
        processes: [
          sampleProcessLive(9002, t, {
            models: [
              {
                name: 'Qwen3.6-35B-A3B-4bit',
                modelType: 'qwen3_5_moe',
                ctxWindow: 262_144,
                paged: true,
                maxConcurrent: 4,
                loadedAt: t - 30_000,
                loadMs: 2000,
                inFlight: 0,
                queued: 0,
                queueLimit: 32,
                pool: { at: poolAt, blockCapacity: 100, allocatedBlocks: 20, freeBlocks: 70, reclaimableBlocks: 10 },
                experts: null,
                images: true,
              },
            ],
          }),
        ],
      }),
      now: () => t,
      pollMs: 10,
    });

    const events: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => events.push(e));
    await settle(() => events.some((e) => e.type === 'runtime'));
    expect(events.filter((e) => e.type === 'data')).toEqual([]);
    expect(ingestCalls).toBe(0);

    // Idle block-pool settle snapshot moves `pool.at` while counters & process statuses stay unchanged.
    poolAt = t;
    await vi.advanceTimersByTimeAsync(10);
    await settle(() => events.filter((e) => e.type === 'data').length === 1);
    expect(events.filter((e) => e.type === 'data')).toEqual([
      { type: 'data', version: 1, traces: false, runtime: true },
    ]);
    expect(ingestCalls).toBe(0);
    stop();
  });

  it('readLocalNow() reads local heartbeat files directly without calling readExternal or overwriting external cache', async () => {
    const t = 1_700_000_000_000;
    writeLocalLiveHeartbeat(runtimeDir, process.pid, t);
    const externalSnapshot = sampleRuntimeLive(t, 8888);
    let externalCalls = 0;

    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => emptyIngestSummary(),
      readExternal: async () => {
        externalCalls += 1;
        return externalSnapshot;
      },
      now: () => t,
      pollMs: 60_000,
    });

    // Populate external `latest` cache via readNow().
    expect((await watcher.readNow()).processes.map((p) => p.pid)).toEqual([8888]);
    expect(externalCalls).toBe(1);

    // readLocalNow() returns local disk heartbeat without invoking readExternal.
    const localSnapshot = await watcher.readLocalNow();
    expect(localSnapshot.processes.map((p) => p.pid)).toEqual([process.pid]);
    expect(externalCalls).toBe(1);

    // External `latest` cache is preserved for subscribers (not overwritten by readLocalNow()).
    const replayed: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => replayed.push(e));
    expect(replayed).toEqual([{ type: 'runtime', snapshot: externalSnapshot }]);
    stop();
  });
});

describe('remote-engine live telemetry and series routing', () => {
  let base: string;
  let runtime: DashboardRuntime | undefined;

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'dash-remote-engine-'));
    mkdirSync(join(base, 'models'), { recursive: true });
    mkdirSync(join(base, 'traces'), { recursive: true });
    mkdirSync(join(base, 'runtime'), { recursive: true });
  });

  afterEach(async () => {
    vi.useRealTimers();
    await runtime?.close();
    runtime = undefined;
    rmSync(base, { recursive: true, force: true });
  });

  function start(remoteControl?: RemoteControlHandler): DashboardRuntime {
    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir: join(base, 'models'),
      tracesDir: join(base, 'traces'),
      runtimeDir: join(base, 'runtime'),
      supervisorPath: join(base, 'supervisor.json'),
      agentHome: join(base, 'agent-home'),
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        homeDir: join(base, 'home'),
        secrets: new MemorySecretStore(),
        gmail: { secrets: new MemoryGmailSecretStore() },
      },
      probeHostGpu: async () => undefined,
      remoteControl,
    });
    return runtime;
  }

  it('routes GET /api/runtime/live and watchLive to remoteControl in remote-engine mode and never falls back to local files on error', async () => {
    const nowMs = Date.now();
    writeLocalLiveHeartbeat(join(base, 'runtime'), process.pid, nowMs);

    const remoteSnapshot = sampleRuntimeLive(nowMs - 25_000, 7001);
    let liveOutcome: 'ok' | 'fail' | 'conflict' | 'malformed' | 'throw' = 'ok';
    const actions: RemoteActionRequest[] = [];

    const rt = start(async (request): Promise<ApiResponse> => {
      actions.push(request);
      if (request.action === 'remote-engine-live') {
        if (liveOutcome === 'fail') return failure('E_UNAVAILABLE', 'Remote host unreachable');
        if (liveOutcome === 'conflict') return failure('E_CONFLICT', 'Target host changed');
        if (liveOutcome === 'malformed') return { ok: true, status: 200, body: { invalid: true } };
        if (liveOutcome === 'throw') throw new Error('transport disconnected');
        return { ok: true, status: 200, body: remoteSnapshot };
      }
      return { ok: true, status: 200, body: {} };
    });

    // Local mode initially reads the local heartbeat file.
    const localLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(localLive.ok).toBe(true);
    expect(localLive.ok ? (localLive.body as RuntimeLive).processes.map((p) => p.pid) : []).toEqual([process.pid]);
    expect(actions).toEqual([]);

    // Attach watchLive and switch to remote-engine mode.
    const watched: LiveEvent[] = [];
    const stopWatch = rt.watchLive((e) => watched.push(e));
    await waitFor(() => watched.some((e) => e.type === 'runtime' && e.snapshot.processes[0]?.pid === process.pid));

    expect(rt.setRemoteState(sampleRemoteEngineState('connected'))).toBe(true);

    // watchLive emits { type: 'data' } invalidation + remote snapshot from remoteControl.
    await waitFor(() => watched.some((e) => e.type === 'runtime' && e.snapshot.processes[0]?.pid === 7001));
    expect(watched.some((e) => e.type === 'data' && e.runtime)).toBe(true);

    // GET /api/runtime/live also returns the remote engine snapshot and forwards observed hostId.
    const remoteLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(remoteLive).toEqual({ ok: true, status: 200, body: remoteSnapshot });
    expect(actions).toContainEqual({ action: 'remote-engine-live', hostId: 'host-studio-1' });

    // On E_CONFLICT (target switched in MAIN ahead of feed update), report 'starting' — never 'unresponsive' or local files.
    liveOutcome = 'conflict';
    const conflictLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(conflictLive.ok).toBe(true);
    expect(conflictLive.ok ? conflictLive.body : null).toMatchObject({
      status: 'starting',
      supervisor: null,
      processes: [],
    });

    // On remoteControl error, return unresponsive offline snapshot — never leak the local live-<pid>.json!
    liveOutcome = 'fail';
    const failLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(failLive.ok).toBe(true);
    expect(failLive.ok ? failLive.body : null).toMatchObject({
      status: 'unresponsive',
      supervisor: null,
      processes: [],
    });

    // While active.status === 'connecting', offline snapshot reports 'starting'.
    expect(rt.setRemoteState(sampleRemoteEngineState('connecting'))).toBe(true);
    const connectingLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(connectingLive.ok).toBe(true);
    expect(connectingLive.ok ? connectingLive.body : null).toMatchObject({
      status: 'starting',
      supervisor: null,
      processes: [],
    });

    // Malformed body or thrown error in remote-engine mode also degrades to unresponsive, never local files.
    expect(rt.setRemoteState(sampleRemoteEngineState('connected'))).toBe(true);
    liveOutcome = 'malformed';
    const malformedLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(malformedLive.ok ? malformedLive.body : null).toMatchObject({
      status: 'unresponsive',
      supervisor: null,
      processes: [],
    });

    liveOutcome = 'throw';
    const thrownLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(thrownLive.ok ? thrownLive.body : null).toMatchObject({
      status: 'unresponsive',
      supervisor: null,
      processes: [],
    });

    stopWatch();
  });

  it('forwards GET /api/runtime/series to remoteControl in remote-engine mode and rejects invalid query params with 400', async () => {
    const actions: RemoteActionRequest[] = [];
    const remoteSeries: RuntimeSeries = {
      range: { from: 1_000_000, to: 1_060_000 },
      bucketMs: 5000,
      points: [],
      procs: [
        {
          procKey: 'remote-studio-7001',
          pid: 7001,
          startedAt: 900_000,
          host: 'desktop',
          version: '0.0.21',
          port: 8765,
          chip: 'Apple M3 Ultra',
          wiredLimitBytes: 128_000_000_000,
          totalMemBytes: 192_000_000_000,
          firstTs: 1_000_000,
          lastTs: 1_060_000,
          exitTs: null,
        },
      ],
      loads: [],
      sched: [],
    };
    let failRemoteSeries = false;

    const rt = start(async (request): Promise<ApiResponse> => {
      actions.push(request);
      if (request.action === 'remote-engine-series') {
        if (failRemoteSeries) return failure('E_UNAVAILABLE', 'Remote series unavailable');
        return { ok: true, status: 200, body: remoteSeries };
      }
      return { ok: true, status: 200, body: {} };
    });

    expect(rt.setRemoteState(sampleRemoteEngineState('connected'))).toBe(true);

    // Invalid query params return 400 E_BAD_REQUEST without invoking remoteControl.
    const invalidPaths = [
      '/api/runtime/series',
      '/api/runtime/series?from=1000&to=2000',
      '/api/runtime/series?from=abc&to=2000&bucketMs=5000',
      '/api/runtime/series?from=2000&to=1000&bucketMs=5000',
      '/api/runtime/series?from=1000&to=2000&bucketMs=1234',
      '/api/runtime/series?from=0&to=10005000&bucketMs=5000',
    ];
    for (const path of invalidPaths) {
      expect(await rt.call({ method: 'GET', path })).toMatchObject({
        ok: false,
        code: 'E_BAD_REQUEST',
        status: 400,
      });
    }
    expect(actions).toEqual([]);

    // Valid call forwards exact parsed integers and observed hostId to remoteControl.
    const okRes = await rt.call({
      method: 'GET',
      path: '/api/runtime/series?from=1000000&to=1060000&bucketMs=5000',
    });
    expect(okRes).toEqual({ ok: true, status: 200, body: remoteSeries });
    expect(actions).toEqual([
      { action: 'remote-engine-series', from: 1_000_000, to: 1_060_000, bucketMs: 5000, hostId: 'host-studio-1' },
    ]);

    // Errors from remoteControl propagate as structured failure envelopes.
    failRemoteSeries = true;
    const errRes = await rt.call({
      method: 'GET',
      path: '/api/runtime/series?from=1000000&to=1060000&bucketMs=5000',
    });
    expect(errRes).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Remote series unavailable',
    });
  });

  it('invalidates and immediately resumes local live and SQLite series when switching setRemoteState back to local', async () => {
    const nowMs = Date.now();
    writeLocalLiveHeartbeat(join(base, 'runtime'), process.pid, nowMs);

    const remoteSnapshot = sampleRuntimeLive(nowMs, 7001);
    const remoteSeries: RuntimeSeries = {
      range: { from: 1_000_000, to: 1_060_000 },
      bucketMs: 5000,
      points: [],
      procs: [
        {
          procKey: 'remote-proc-1',
          pid: 7001,
          startedAt: 900_000,
          host: 'desktop',
          version: '0.0.21',
          port: 8765,
          chip: null,
          wiredLimitBytes: null,
          totalMemBytes: null,
          firstTs: 1_000_000,
          lastTs: 1_060_000,
          exitTs: null,
        },
      ],
      loads: [],
      sched: [],
    };
    const actions: RemoteActionRequest[] = [];

    const rt = start(async (request): Promise<ApiResponse> => {
      actions.push(request);
      if (request.action === 'remote-engine-live') return { ok: true, status: 200, body: remoteSnapshot };
      if (request.action === 'remote-engine-series') return { ok: true, status: 200, body: remoteSeries };
      return { ok: true, status: 200, body: {} };
    });

    const watched: LiveEvent[] = [];
    const stopWatch = rt.watchLive((e) => watched.push(e));

    // Switch to remote-engine and verify remote live + series are active.
    expect(rt.setRemoteState(sampleRemoteEngineState('connected'))).toBe(true);
    await waitFor(() => watched.some((e) => e.type === 'runtime' && e.snapshot.processes[0]?.pid === 7001));
    const remoteSeriesRes = await rt.call({
      method: 'GET',
      path: '/api/runtime/series?from=1000000&to=1060000&bucketMs=5000',
    });
    expect(remoteSeriesRes).toEqual({ ok: true, status: 200, body: remoteSeries });

    // Switch back to local mode: clear action log and watch count.
    actions.length = 0;
    const dataEventsBefore = watched.filter((e) => e.type === 'data').length;
    expect(rt.setRemoteState(sampleRemoteState())).toBe(true);

    // Invalidation emits { type: 'data' } and immediately pushes local live snapshot (pid: process.pid).
    expect(watched.filter((e) => e.type === 'data').length).toBe(dataEventsBefore + 1);
    await waitFor(() => {
      const runtimeEvents = watched.filter((e): e is Extract<LiveEvent, { type: 'runtime' }> => e.type === 'runtime');
      const last = runtimeEvents[runtimeEvents.length - 1];
      return last?.snapshot.processes[0]?.pid === process.pid;
    });

    // GET /api/runtime/live and GET /api/runtime/series now serve local files / local SQLite without calling remoteControl.
    const localLiveRes = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(localLiveRes.ok).toBe(true);
    expect(localLiveRes.ok ? (localLiveRes.body as RuntimeLive).processes.map((p) => p.pid) : []).toEqual([
      process.pid,
    ]);

    const localSeriesRes = await rt.call({
      method: 'GET',
      path: '/api/runtime/series?from=1000000&to=1060000&bucketMs=5000',
    });
    expect(localSeriesRes).toEqual({
      ok: true,
      status: 200,
      body: {
        range: { from: 1_000_000, to: 1_060_000 },
        bucketMs: 5000,
        points: [],
        procs: [],
        loads: [],
        sched: [],
      },
    });
    expect(actions).toEqual([]);

    stopWatch();
  });

  it('createRemoteScopedRuntime serves only local live, local series, and local watchLive even when this Mac is in remote-engine mode', async () => {
    const nowMs = Date.now();
    const t0 = Math.floor(nowMs / 5000) * 5000 - 30_000;
    writeLocalLiveHeartbeat(join(base, 'runtime'), process.pid, nowMs);
    writeFileSync(
      join(base, 'runtime', `2026-11-10-${process.pid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: t0,
          pid: process.pid,
          startedAt: t0 - 1000,
          host: 'desktop',
          version: '0.0.21',
          port: 8765,
          wiredLimitBytes: 64_000_000_000,
          totalMemBytes: 96_000_000_000,
          chip: 'Apple M4 Max',
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: t0 + 5000,
          pid: process.pid,
          startedAt: t0 - 1000,
          dtMs: 5000,
          busy: true,
          busyMs: 2500,
          health: 'ok',
          memActive: 100,
          memPeak: 120,
          memCache: 40,
          rss: 250,
          inFlight: 1,
          queued: 0,
          resident: 1,
          dOk: 2,
          dError: 0,
          dCancelled: 0,
          dOutTokens: 120,
          dRejected: 0,
        }),
      ].join('\n') + '\n',
    );

    const upstreamSnapshot = sampleRuntimeLive(nowMs, 7777);
    const upstreamSeries: RuntimeSeries = {
      range: { from: t0, to: t0 + 60_000 },
      bucketMs: 5000,
      points: [],
      procs: [
        {
          procKey: 'upstream-host-c-7777',
          pid: 7777,
          startedAt: t0 - 5000,
          host: 'desktop',
          version: '0.0.21',
          port: 8765,
          chip: 'Apple M3 Ultra',
          wiredLimitBytes: 128_000_000_000,
          totalMemBytes: 192_000_000_000,
          firstTs: t0,
          lastTs: t0 + 60_000,
          exitTs: null,
        },
      ],
      loads: [],
      sched: [],
    };
    const actions: RemoteActionRequest[] = [];

    const rt = start(async (request): Promise<ApiResponse> => {
      actions.push(request);
      if (request.action === 'remote-engine-live') return { ok: true, status: 200, body: upstreamSnapshot };
      if (request.action === 'remote-engine-series') return { ok: true, status: 200, body: upstreamSeries };
      return { ok: true, status: 200, body: {} };
    });

    // Put this Mac (host B) into Mode 2 (`remote-engine` -> upstream host C).
    expect(rt.setRemoteState(sampleRemoteEngineState('connected', 'host-c'))).toBe(true);

    // Host B's own dashboard calls see upstream host C.
    const ownLive = await rt.call({ method: 'GET', path: '/api/runtime/live' });
    expect(ownLive.ok && (ownLive.body as RuntimeLive).processes.map((p) => p.pid)).toEqual([7777]);
    const ownSeries = await rt.call({
      method: 'GET',
      path: `/api/runtime/series?from=${t0}&to=${t0 + 60_000}&bucketMs=5000`,
    });
    expect(ownSeries).toEqual({ ok: true, status: 200, body: upstreamSeries });

    // Incoming remote peers (via createRemoteScopedRuntime) must ONLY see host B's local telemetry and SQLite DB.
    actions.length = 0;
    const scoped = createRemoteScopedRuntime(rt);

    const peerLive = await scoped.call({ method: 'GET', path: '/api/runtime/live' });
    expect(peerLive.ok).toBe(true);
    expect(peerLive.ok ? (peerLive.body as RuntimeLive).processes.map((p) => p.pid) : []).toEqual([process.pid]);

    const peerSeries = await scoped.call({
      method: 'GET',
      path: `/api/runtime/series?from=${t0}&to=${t0 + 60_000}&bucketMs=5000`,
    });
    expect(peerSeries.ok).toBe(true);
    const body = peerSeries.ok ? (peerSeries.body as RuntimeSeries) : null;
    expect(body?.procs.map((p) => p.pid)).toEqual([process.pid]);
    expect(body?.points).toHaveLength(1);
    expect(body?.points[0]?.okTurns).toBe(2);

    // Mode 1 scoped watchLive also streams only host B's local heartbeat, never host C.
    const peerEvents: LiveEvent[] = [];
    const stopPeerWatch = scoped.watchLive((e) => peerEvents.push(e));
    await waitFor(() => peerEvents.some((e) => e.type === 'runtime'));
    const peerRuntimePids = peerEvents
      .filter((e): e is Extract<LiveEvent, { type: 'runtime' }> => e.type === 'runtime')
      .map((e) => e.snapshot.processes[0]?.pid);
    expect(peerRuntimePids).toEqual([process.pid]);
    expect(peerEvents.some((e) => e.type === 'remote')).toBe(false);
    stopPeerWatch();

    // Zero upstream remoteControl calls were issued on behalf of the incoming remote peer.
    expect(actions).toEqual([]);
  });

  it('createRemoteScopedRuntime ingests freshly written local runtime JSONL samples before returning GET /api/runtime/series even without watchLive', async () => {
    const nowMs = Date.now();
    const t0 = Math.floor(nowMs / 5000) * 5000 - 20_000;
    const rt = start();
    const scoped = createRemoteScopedRuntime(rt);
    const seriesPath = `/api/runtime/series?from=${t0}&to=${t0 + 60_000}&bucketMs=5000`;

    // Wait for boot ingest to settle on the empty directory without consuming scoped's throttle window.
    const emptyBefore = await rt.call({ method: 'GET', path: seriesPath });
    expect(emptyBefore.ok).toBe(true);
    expect(emptyBefore.ok ? (emptyBefore.body as RuntimeSeries).points : null).toEqual([]);

    // Simulate RuntimeSampler writing fresh proc + sample + sched JSONL lines on a headless host.
    const pid = 5151;
    const startedAt = t0 - 2000;
    writeFileSync(
      join(base, 'runtime', `2026-11-10-${pid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: t0,
          pid,
          startedAt,
          host: 'desktop',
          version: '0.0.21',
          port: 8765,
          wiredLimitBytes: 100_000_000_000,
          totalMemBytes: 128_000_000_000,
          chip: 'Apple M4 Max',
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: t0 + 5000,
          pid,
          startedAt,
          dtMs: 5000,
          busy: true,
          busyMs: 3000,
          health: 'ok',
          memActive: 512,
          memPeak: 1024,
          memCache: 256,
          rss: 2048,
          inFlight: 1,
          queued: 0,
          resident: 1,
          dOk: 4,
          dError: 0,
          dCancelled: 0,
          dOutTokens: 320,
          dRejected: 0,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: t0 + 6000,
          pid,
          startedAt,
          model: 'Qwen3.6-35B-A3B-4bit',
          turns: 4,
          blockCapacity: 1000,
          allocatedBlocks: 25,
          freeBlocks: 925,
          reclaimableBlocks: 50,
          watermarkBlocks: 40,
          reservedBlocks: 0,
          memoryCapacityBytes: 8_000_000_000,
          memoryWatermarkBytes: 320_000_000,
          reservedBlockBytes: 0,
          reservedStateBytes: 0,
          globalSteps: 120,
          admitted: 4,
          completed: 4,
          maxBatchOccupancy: 2,
          fusedGreedyEpilogueSteps: 0,
          admissionDeferredBlocks: 0,
          admissionDeferredState: 0,
          rowsAllocEvicted: 0,
          preemptions: 0,
          preemptionsRecompute: 0,
          preemptionsSsd: 0,
          ssdRestoreWaiting: 0,
          ssdRestoreBytes: 0,
          ssdRestoreWaitMs: 0,
          occHist: [[1, 120]],
        }),
      ].join('\n') + '\n',
    );

    // Local SQLite still has nothing yet (no watchLive subscriber, no periodic ingest fired yet).
    const before = await rt.call({ method: 'GET', path: seriesPath });
    expect(before.ok).toBe(true);
    expect(before.ok ? (before.body as RuntimeSeries).points : null).toEqual([]);
    expect(before.ok ? (before.body as RuntimeSeries).procs : null).toEqual([]);

    // Calling scoped GET /api/runtime/series immediately ingests the fresh JSONL file before querying SQLite.
    const after = await scoped.call({ method: 'GET', path: seriesPath });
    expect(after.ok).toBe(true);
    const series = after.ok ? (after.body as RuntimeSeries) : null;
    expect(series?.procs.map((p) => p.pid)).toEqual([pid]);
    expect(series?.points).toHaveLength(1);
    expect(series?.points[0]).toMatchObject({ okTurns: 4, outTokens: 320 });
    expect(series?.sched).toHaveLength(1);
    expect(series?.sched[0]?.model).toBe('Qwen3.6-35B-A3B-4bit');
    expect(series?.sched[0]?.latest.allocatedBlocks).toBe(25);
  });

  it('coalesces concurrent scoped GET /api/runtime/series ingests and enforces the 1s throttle window', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    const nowMs = Date.now();
    const t0 = Math.floor(nowMs / 5000) * 5000 - 20_000;
    const rt = start();
    const scoped = createRemoteScopedRuntime(rt);
    const seriesPath = `/api/runtime/series?from=${t0}&to=${t0 + 60_000}&bucketMs=5000`;

    const writeSampleFile = (pid: number, okTurns: number): void => {
      const startedAt = t0 - 2000;
      writeFileSync(
        join(base, 'runtime', `2026-11-10-${pid}.jsonl`),
        [
          JSON.stringify({
            v: 1,
            k: 'proc',
            ts: t0,
            pid,
            startedAt,
            host: 'desktop',
            version: '0.0.21',
            port: 8765,
            wiredLimitBytes: 100_000_000_000,
            totalMemBytes: 128_000_000_000,
            chip: 'Apple M4 Max',
          }),
          JSON.stringify({
            v: 1,
            k: 'sample',
            ts: t0 + 5000,
            pid,
            startedAt,
            dtMs: 5000,
            busy: true,
            busyMs: 1000,
            health: 'ok',
            memActive: 100,
            memPeak: 200,
            memCache: 50,
            rss: 300,
            inFlight: 1,
            queued: 0,
            resident: 1,
            dOk: okTurns,
            dError: 0,
            dCancelled: 0,
            dOutTokens: okTurns * 100,
            dRejected: 0,
          }),
        ].join('\n') + '\n',
      );
    };

    // Let boot ingest settle on the empty directory first, then verify fresh file is uningested before scoped.call.
    expect((await rt.call({ method: 'GET', path: seriesPath })).ok).toBe(true);

    // Write first file and issue 3 concurrent scoped calls: all 3 coalesce onto the single ingest and see the data.
    writeSampleFile(6101, 3);
    const uningested = await rt.call({ method: 'GET', path: seriesPath });
    expect(uningested.ok ? (uningested.body as RuntimeSeries).procs : null).toEqual([]);
    const concurrent = await Promise.all([
      scoped.call({ method: 'GET', path: seriesPath }),
      scoped.call({ method: 'GET', path: seriesPath }),
      scoped.call({ method: 'GET', path: seriesPath }),
    ]);
    for (const res of concurrent) {
      expect(res.ok).toBe(true);
      const body = res.ok ? (res.body as RuntimeSeries) : null;
      expect(body?.procs.map((p) => p.pid)).toEqual([6101]);
      expect(body?.points[0]?.okTurns).toBe(3);
    }

    // Write a second file immediately (within the 1s throttle window): next call skips ingest and returns only [6101].
    writeSampleFile(6202, 5);
    const throttled = await scoped.call({ method: 'GET', path: seriesPath });
    expect(throttled.ok).toBe(true);
    expect(throttled.ok ? (throttled.body as RuntimeSeries).procs.map((p) => p.pid) : []).toEqual([6101]);

    vi.advanceTimersByTime(999);
    const stillThrottled = await scoped.call({ method: 'GET', path: seriesPath });
    expect(stillThrottled.ok ? (stillThrottled.body as RuntimeSeries).procs.map((p) => p.pid) : []).toEqual([6101]);

    // After the 1s throttle window expires, the next scoped call runs a fresh ingest and picks up [6101, 6202].
    vi.advanceTimersByTime(1);
    const refreshed = await scoped.call({ method: 'GET', path: seriesPath });
    expect(refreshed.ok).toBe(true);
    const refreshedPids = refreshed.ok
      ? (refreshed.body as RuntimeSeries).procs.map((p) => p.pid).sort((a, b) => a - b)
      : [];
    expect(refreshedPids).toEqual([6101, 6202]);
  });

  it('chat.state() and systemone.state() in remote-engine mode read local telemetry and do not invoke remote-engine-live', async () => {
    const nowMs = Date.now();
    const remoteSnapshot = sampleRuntimeLive(nowMs, 7001);
    const actions: RemoteActionRequest[] = [];

    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir: join(base, 'models'),
      tracesDir: join(base, 'traces'),
      runtimeDir: join(base, 'runtime'),
      supervisorPath: join(base, 'supervisor.json'),
      agentHome: join(base, 'agent-home'),
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        homeDir: join(base, 'home'),
        readEndpoint: async () => null,
        secrets: new MemorySecretStore(),
        gmail: { secrets: new MemoryGmailSecretStore() },
      },
      probeHostGpu: async () => undefined,
      remoteControl: async (request): Promise<ApiResponse> => {
        actions.push(request);
        if (request.action === 'remote-engine-live') return { ok: true, status: 200, body: remoteSnapshot };
        return { ok: true, status: 200, body: {} };
      },
    });

    expect(runtime.setRemoteState(sampleRemoteEngineState('connected'))).toBe(true);
    actions.length = 0;

    // Neither GET /api/chat/state nor GET /api/systemone/state triggers a LAN remote-engine-live call.
    const chatStateRes = await runtime.call({ method: 'GET', path: '/api/chat/state' });
    expect(chatStateRes.ok).toBe(true);
    const sysOneRes = await runtime.call({ method: 'GET', path: '/api/systemone/state' });
    expect(sysOneRes.ok).toBe(true);
    expect(actions).toEqual([]);

    // GET /api/runtime/live still uses remoteControl as intended.
    const liveRes = await runtime.call({ method: 'GET', path: '/api/runtime/live' });
    expect(liveRes).toEqual({ ok: true, status: 200, body: remoteSnapshot });
    expect(actions).toEqual([{ action: 'remote-engine-live', hostId: 'host-studio-1' }]);
  });

  it('broadcasts watcher-triggered ingests so simultaneous watchLive and scoped watchLive subscribers both receive one data event', async () => {
    const nowMs = Date.now();
    const t0 = Math.floor(nowMs / 5000) * 5000 - 20_000;
    writeLocalLiveHeartbeat(join(base, 'runtime'), process.pid, nowMs, {
      counters: { ok: 1, error: 0, cancelled: 0, outputTokens: 100, loads: 1, rejected: 0 },
    });

    const rt = start();
    const scoped = createRemoteScopedRuntime(rt);
    const seriesPath = `/api/runtime/series?from=${t0}&to=${t0 + 60_000}&bucketMs=5000`;

    // Let boot ingest settle on the empty JSONL directory.
    expect((await rt.call({ method: 'GET', path: seriesPath })).ok).toBe(true);

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const localEvents: LiveEvent[] = [];
    const peerEvents: LiveEvent[] = [];
    const stopLocal = rt.watchLive((e) => localEvents.push(e));
    const stopPeer = scoped.watchLive((e) => peerEvents.push(e));

    await settle(() => localEvents.some((e) => e.type === 'runtime'));
    await settle(() => peerEvents.some((e) => e.type === 'runtime'));
    expect(localEvents.filter((e) => e.type === 'data')).toEqual([]);
    expect(peerEvents.filter((e) => e.type === 'data')).toEqual([]);

    // Write a single batch of new runtime JSONL records and bump the heartbeat turn counter so watchers trigger ingest.
    const startedAt = t0 - 1000;
    writeFileSync(
      join(base, 'runtime', `2026-11-10-${process.pid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: t0,
          pid: process.pid,
          startedAt,
          host: 'desktop',
          version: '0.0.21',
          port: 8765,
          wiredLimitBytes: 100_000_000_000,
          totalMemBytes: 128_000_000_000,
          chip: 'Apple M4 Max',
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: t0 + 5000,
          pid: process.pid,
          startedAt,
          dtMs: 5000,
          busy: true,
          busyMs: 1500,
          health: 'ok',
          memActive: 100,
          memPeak: 200,
          memCache: 50,
          rss: 300,
          inFlight: 1,
          queued: 0,
          resident: 1,
          dOk: 1,
          dError: 0,
          dCancelled: 0,
          dOutTokens: 80,
          dRejected: 0,
        }),
      ].join('\n') + '\n',
    );
    const beatAt = Date.now();
    writeLocalLiveHeartbeat(join(base, 'runtime'), process.pid, beatAt, {
      counters: { ok: 2, error: 0, cancelled: 0, outputTokens: 180, loads: 1, rejected: 0 },
    });

    await vi.advanceTimersByTimeAsync(LIVE_POLL_MS);
    await settle(() => localEvents.some((e) => e.type === 'data') && peerEvents.some((e) => e.type === 'data'));
    // Both watchers poll once more over the same counters (a fresh heartbeat time marks each tick): neither double-emits.
    const runtimeEventsBefore = [localEvents, peerEvents].map(
      (events) => events.filter((e) => e.type === 'runtime').length,
    );
    writeLocalLiveHeartbeat(join(base, 'runtime'), process.pid, beatAt + 1, {
      startedAt: beatAt - 60_000,
      counters: { ok: 2, error: 0, cancelled: 0, outputTokens: 180, loads: 1, rejected: 0 },
    });
    await vi.advanceTimersByTimeAsync(LIVE_POLL_MS);
    await settle(() =>
      [localEvents, peerEvents].every(
        (events, i) => events.filter((e) => e.type === 'runtime').length > runtimeEventsBefore[i]!,
      ),
    );

    expect(localEvents.filter((e) => e.type === 'data')).toEqual([
      { type: 'data', version: 1, traces: false, runtime: true },
    ]);
    expect(peerEvents.filter((e) => e.type === 'data')).toEqual([
      { type: 'data', version: 1, traces: false, runtime: true },
    ]);

    stopLocal();
    stopPeer();
  });
});
