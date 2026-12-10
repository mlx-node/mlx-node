import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile, mkdir } from 'node:fs/promises';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  CLOUDFLARE_REVOKE_ENDPOINT,
  CLOUDFLARE_TOKEN_ENDPOINT,
  startCloudflareLoopback,
  type CloudflareLoopback,
} from '../src/remote/cloudflare/oauth.js';
import {
  BROWSER_WAIT_MS,
  createCloudflareCredentials,
  createCloudflareRelay,
  DELETE_FAILED_TEXT,
  DISPOSE_DRAIN_MS,
  nextUtcMidnight,
  NO_OAUTH_TEXT,
  NOT_PICKING_TEXT,
  RELAY_COMPATIBILITY_DATE,
  relayKeyRefusedText,
  RELAY_VERSION,
  relayScriptName,
  ROTATION_DRAIN_MS,
  SHARING_OFF_TEXT,
  SIGN_IN_TIMED_OUT_TEXT,
  UNKNOWN_ACCOUNT_TEXT,
  WARMING_LIMIT_MS,
  type CloudflareRelay,
} from '../src/remote/cloudflare/setup.js';
import { newRelayKey, parseCloudflareAddress } from '../src/remote/relay/address.js';
import { connectRelaySocket } from '../src/remote/relay/connect.js';
import { RELAY_SOURCE } from '../src/remote/relay/worker/relay-source.js';
import {
  atomicWritePrivateFile,
  createPlainSecretBox,
  createSafeStorageSecretBox,
  encodePairingCode,
  openRemoteStore,
  parsePairingCode,
  type CloudflareRelayConfig,
  type CloudflareSecrets,
  type PairingCodePayload,
  type PrivateFileWriter,
  type RemoteStore,
  type SecretBox,
} from '../src/remote/store.js';
import type { WsOptions } from '../src/remote/ws.js';
import { createFakeCloudflare, FAKE_ACCOUNT, FAKE_API_BASE, type FakeCloudflare } from './fixtures/cloudflare-api.js';
import { startFakeRelay, type FakeRelay } from './fixtures/relay-harness.js';

const NO_KEEPALIVE: WsOptions = { pingIntervalMs: 0, pongTimeoutMs: 0 };
const HOST_ID = 'a1b2c3d4'.padEnd(32, '0');
const SCRIPT = relayScriptName(HOST_ID);
const NOW = Date.UTC(2026, 11, 8, 15, 30);
const SIGN_IN_TO_TURN_OFF = 'Sign in to Cloudflare again to turn off the relay.';
const KEYCHAIN_TEXT = 'Portato needs the system keychain to keep your Cloudflare sign-in safe.';
const BUSY_TEXT = 'Cloudflare setup is already running.';
const SIGN_IN_TO_ALICE = "Sign in to the Cloudflare account that holds this relay (Alice's account).";
const KEYS_UNREADABLE = "Portato cannot read the relay's keys from the keychain. Unlock it, then try again.";

const cleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  vi.useRealTimers();
  while (cleanups.length > 0) {
    try {
      await cleanups.pop()?.();
    } catch {
      // Already closed.
    }
  }
});

/** Encrypts by reversing the bytes, so a test can tell sealed text from plain text on disk. */
function reversingSecretBox(): SecretBox {
  return {
    isAvailable: () => true,
    isOsBacked: () => true,
    encrypt: (plaintext: string) => Buffer.from(plaintext, 'utf8').reverse(),
    decrypt: (ciphertext: Buffer) => Buffer.from(ciphertext).reverse().toString('utf8'),
  };
}

function sha256(value: string): string {
  return createHash('sha256').update(value, 'utf8').digest('hex');
}

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'portato-cf-'));
  cleanups.push(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

interface Rig {
  store: RemoteStore;
  storeDir: string;
  api: FakeCloudflare;
  relay: FakeRelay;
  cf: CloudflareRelay;
  sharing: { on: boolean };
  opened: string[];
  focused: { count: number };
  /** Relay connections the host connector opened. */
  dials: { count: number };
  /** The state at each change the relay published, with `recordStates`. */
  published: Array<ReturnType<CloudflareRelay['getState']>>;
}

async function startRig(
  opts: {
    clientId?: string | null;
    seed?: { config: CloudflareRelayConfig; secrets: CloudflareSecrets };
    loopbackPort?: number;
    now?: () => number;
    secretBox?: SecretBox;
    /** Answers instead of the rig's one account, for example to send another token to another account. */
    fetch?: (api: FakeCloudflare) => typeof fetch;
    /** A later run of Portato: the same disk, Cloudflare account and relay. */
    after?: Rig;
    /** With `after`: the store is read again from its files. */
    reopen?: boolean;
    writePrivateFile?: PrivateFileWriter;
    /** The rig's one account, when not {@link FAKE_ACCOUNT}. */
    account?: { id: string; name: string };
    startLoopback?: typeof startCloudflareLoopback;
    /** Opens the sign-in page instead of the rig, which only records it in `opened`. */
    openExternal?: (url: string, opened: string[]) => Promise<void>;
    /** Keeps the state at each change in `published`. */
    recordStates?: boolean;
  } = {},
): Promise<Rig> {
  let store: RemoteStore;
  let storeDir: string;
  let api: FakeCloudflare;
  let relay: FakeRelay;
  if (opts.after !== undefined) {
    ({ store, storeDir, api, relay } = opts.after);
    if (opts.reopen === true) {
      const reopened = await openRemoteStore({ dir: storeDir, secretBox: opts.secretBox ?? reversingSecretBox() });
      store = reopened;
      cleanups.push(() => reopened.flush());
    }
  } else {
    storeDir = join(await tempDir(), 'remote');
    const opened = await openRemoteStore({
      dir: storeDir,
      secretBox: opts.secretBox ?? reversingSecretBox(),
      ...(opts.writePrivateFile !== undefined ? { writePrivateFile: opts.writePrivateFile } : {}),
    });
    store = opened;
    cleanups.push(() => opened.flush());
    if (opts.seed !== undefined) await store.setCloudflare(opts.seed.config, opts.seed.secrets);
    api = createFakeCloudflare(opts.account);
    const started = await startFakeRelay(opts.seed?.secrets ?? { hostKey: newRelayKey(), accessKey: newRelayKey() });
    relay = started;
    cleanups.push(() => started.close());
    api.onUpload = (upload) => started.setKeyHashes(upload);
  }
  const sharing = { on: true };
  const opened: string[] = [];
  const focused = { count: 0 };
  const dials = { count: 0 };
  const published: Rig['published'] = [];
  let recorded: CloudflareRelay | null = null;
  const cf = createCloudflareRelay({
    store,
    hostId: () => HOST_ID,
    sharingOn: () => sharing.on,
    acceptConnection: (stream) => stream.destroy(),
    openExternal:
      opts.openExternal !== undefined
        ? (url) => opts.openExternal!(url, opened)
        : async (url) => {
            opened.push(url);
          },
    focusApp: () => {
      focused.count += 1;
    },
    clientId: opts.clientId === undefined ? 'portato-client' : opts.clientId,
    onChange: () => {
      if (opts.recordStates === true && recorded !== null) published.push(recorded.getState());
    },
    deviceKind: 'rtx-spark',
    fetch: opts.fetch?.(api) ?? api.fetch,
    apiBaseUrl: FAKE_API_BASE,
    now: opts.now ?? (() => NOW),
    env: {},
    connectSocket: (o) => {
      dials.count += 1;
      return connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE });
    },
    ...(opts.loopbackPort !== undefined ? { loopbackPort: opts.loopbackPort } : {}),
    ...(opts.startLoopback !== undefined ? { startLoopback: opts.startLoopback } : {}),
  });
  recorded = cf;
  cleanups.push(() => cf.dispose());
  return { store, storeDir, api, relay, cf, sharing, opened, focused, dials, published };
}

/** `bob-token` reaches only Bob's account; every other token reaches the rig's own. */
function bobTokenTo(bob: FakeCloudflare): (api: FakeCloudflare) => typeof fetch {
  return (alice) => (input, init) =>
    ((init?.headers as Record<string, string> | undefined)?.Authorization === 'Bearer bob-token' ? bob : alice).fetch(
      input,
      init,
    );
}

/** The callback URL the last sign-in page names: the loopback listener's own port (tests bind port 0). */
function callbackOf(rig: Rig): string {
  return new URL(rig.opened[rig.opened.length - 1]!).searchParams.get('redirect_uri')!;
}

/** Signs in in the browser and answers Cloudflare's callback with a code; resolves once the callback page is sent. */
async function browserSignIn(rig: Rig): Promise<void> {
  const opened = rig.opened.length;
  await rig.cf.signIn();
  const state = new URL(rig.opened[opened]!).searchParams.get('state')!;
  const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
  await page.text();
}

/** The refresh tokens (or access tokens) sent to Cloudflare's revoke endpoint, in order. */
function revoked(rig: Rig): Array<string | null | undefined> {
  return rig.api.calls
    .filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT)
    .map((call) => call.form?.get('token'));
}

/** The deletes (by the token they carry) and the revokes, in the order they went out. */
function deletesThenRevokes(rig: Rig): Array<string | null> {
  return rig.api.calls
    .filter((call) => call.method === 'DELETE' || call.path === CLOUDFLARE_REVOKE_ENDPOINT)
    .map((call) => (call.method === 'DELETE' ? call.authorization : 'revoke'));
}

/** Calls made inside one account (its workers.dev name, scripts): none may run before the account is picked. */
function accountCalls(rig: Rig): string[] {
  return rig.api.calls
    .filter((call) => call.path.startsWith('/accounts/'))
    .map((call) => `${call.method} ${call.path}`);
}

function seeded(overrides: Partial<CloudflareRelayConfig> = {}, secrets: Partial<CloudflareSecrets> = {}) {
  const config: CloudflareRelayConfig = {
    accountId: FAKE_ACCOUNT.id,
    accountName: FAKE_ACCOUNT.name,
    scriptName: SCRIPT,
    subdomain: 'alice',
    url: `https://${SCRIPT}.alice.workers.dev`,
    deployedVersion: RELAY_VERSION,
    auth: 'token',
    ...overrides,
  };
  return {
    config,
    secrets: {
      hostKey: newRelayKey(),
      accessKey: newRelayKey(),
      oauth: null,
      apiToken: 'cf-api-token',
      ...secrets,
    },
  };
}

/** True while something accepts TCP connections on this 127.0.0.1 port. */
function listening(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = connect({ host: '127.0.0.1', port });
    socket.once('connect', () => {
      socket.destroy();
      resolve(true);
    });
    socket.once('error', () => resolve(false));
  });
}

/** The sign-in listeners, each bound where the relay asks (port 0 in tests); `holdNext` holds the next bind's answer. */
function loopbacks(): {
  start: typeof startCloudflareLoopback;
  bound: CloudflareLoopback[];
  holdNext: () => { reached: Promise<void>; release: () => void };
} {
  const bound: CloudflareLoopback[] = [];
  let hold: { arrive: () => void; released: Promise<void> } | null = null;
  return {
    bound,
    start: async (state, onAnswer, opts) => {
      const held = hold;
      hold = null;
      const server = await startCloudflareLoopback(state, onAnswer, opts);
      bound.push(server);
      cleanups.push(() => server.close());
      if (held !== null) {
        held.arrive();
        await held.released;
      }
      return server;
    },
    holdNext: () => {
      let arrive!: () => void;
      let release!: () => void;
      const reached = new Promise<void>((resolve) => (arrive = resolve));
      const released = new Promise<void>((resolve) => (release = resolve));
      hold = { arrive, released };
      cleanups.push(() => release());
      return { reached, release };
    },
  };
}

/** Lets the fake network, the store's writes and the timers they start run, with only `setTimeout` faked. */
async function settle(): Promise<void> {
  for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
}

/**
 * A relay whose turn off deleted it and wrote config.json without it, then failed to write secrets.json: its OAuth
 * sign-in (`old-refresh`) is left on disk with no relay beside it. `holdConfigWrite` holds the next config.json write.
 */
async function leftBehind(opts: { loopbackPort?: number } = {}): Promise<{
  rig: Rig;
  holdConfigWrite: () => { reached: Promise<void>; release: () => void };
}> {
  const writes: { fail: boolean; hold: { arrive: () => void; released: Promise<void> } | null } = {
    fail: false,
    hold: null,
  };
  const rig = await startRig({
    seed: seeded(
      { auth: 'oauth' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 } },
    ),
    ...(opts.loopbackPort !== undefined ? { loopbackPort: opts.loopbackPort } : {}),
    writePrivateFile: async (file, content) => {
      const hold = writes.hold;
      if (hold !== null && file.endsWith('config.json')) {
        writes.hold = null;
        hold.arrive();
        await hold.released;
      }
      if (writes.fail && file.endsWith('secrets.json')) throw new Error('disk full');
      await atomicWritePrivateFile(file, content);
    },
  });
  rig.api.scripts.set(SCRIPT, true);
  writes.fail = true;
  await expect(rig.cf.turnOff()).rejects.toThrow('disk full');
  writes.fail = false;
  expect(rig.api.scripts.has(SCRIPT)).toBe(false);
  expect(rig.store.getCloudflareConfig()).toBeNull();
  expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('old-refresh');
  expect(revoked(rig)).toEqual([]);
  const holdConfigWrite = (): { reached: Promise<void>; release: () => void } => {
    let arrive!: () => void;
    let release!: () => void;
    const reached = new Promise<void>((resolve) => (arrive = resolve));
    const released = new Promise<void>((resolve) => (release = resolve));
    writes.hold = { arrive, released };
    cleanups.push(() => release());
    return { reached, release };
  };
  return { rig, holdConfigWrite };
}

describe('Cloudflare relay setup', () => {
  it('deploys with an API token: names the account, uploads with the migration, serves it, and connects', async () => {
    const rig = await startRig();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, oauthAvailable: true });

    await rig.cf.setUpWithToken('  cf-api-token  ');
    const subdomain = `portato-${HOST_ID.slice(0, 8)}`;
    expect(rig.api.subdomain).toBe(subdomain);
    expect(rig.api.uploads).toHaveLength(1);
    expect(rig.api.uploads[0]).toMatchObject({
      scriptName: SCRIPT,
      withMigration: true,
      compatibilityDate: RELAY_COMPATIBILITY_DATE,
      source: RELAY_SOURCE,
    });
    expect(rig.api.enabled.has(SCRIPT)).toBe(true);
    expect(rig.api.calls.every((call) => call.authorization === 'Bearer cf-api-token')).toBe(true);

    const config = rig.store.getCloudflareConfig();
    expect(config).toEqual({
      accountId: FAKE_ACCOUNT.id,
      accountName: FAKE_ACCOUNT.name,
      scriptName: SCRIPT,
      subdomain,
      url: `https://${SCRIPT}.${subdomain}.workers.dev`,
      deployedVersion: RELAY_VERSION,
      auth: 'token',
    });
    const secrets = rig.store.getCloudflareSecrets()!;
    expect(secrets.apiToken).toBe('cf-api-token');
    const onDisk = await readFile(join(rig.storeDir, 'secrets.json'), 'utf8');
    expect(onDisk).not.toContain(secrets.hostKey);
    expect(onDisk).not.toContain('cf-api-token');

    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    expect(rig.cf.getState()).toMatchObject({
      setUp: true,
      progress: null,
      hostName: `${SCRIPT}.${subdomain}.workers.dev`,
      accountName: FAKE_ACCOUNT.name,
      auth: 'token',
      error: null,
    });
    expect(rig.relay.socketCount('host')).toBe(1);
    const address = rig.cf.getAddress()!;
    expect(parseCloudflareAddress(address, false)).toEqual({ url: config!.url, accessKey: secrets.accessKey });
    expect(rig.cf.getRelay()).toEqual({ url: config!.url, accessKey: secrets.accessKey });
  });

  it('Cancel stops a token setup at each step before its upload: no upload, no token saved, and the row is not set up', async () => {
    const account = `/accounts/${FAKE_ACCOUNT.id}`;
    const steps = [
      'GET /accounts?',
      `GET ${account}/workers/subdomain`,
      `PUT ${account}/workers/subdomain`,
      `GET ${account}/workers/scripts/${SCRIPT}/settings`,
    ];
    for (const step of steps) {
      const rig = await startRig();
      const held = rig.api.holdNext(step);
      cleanups.push(() => held.release());
      const setUp = rig.cf.setUpWithToken('cf-api-token');
      await held.reached;
      expect([step, rig.cf.getState().status]).toEqual([step, 'deploying']);
      rig.cf.cancel();
      expect([step, rig.cf.getState()]).toMatchObject([step, { status: 'not-set-up', setUp: false, error: null }]);
      held.release();
      await setUp;
      await settle();
      expect([step, rig.api.uploads, rig.api.scripts.has(SCRIPT)]).toEqual([step, [], false]);
      expect([step, rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([step, null, null]);
      expect([step, rig.cf.getState()]).toMatchObject([step, { status: 'not-set-up', setUp: false, error: null }]);
      expect([step, rig.dials.count]).toEqual([step, 0]);
      await rig.cf.dispose();
    }
  });

  it('Cancel once a token setup uploads: the first setup removes the Worker it created; once its save started, it saves and connects', async () => {
    for (const stop of ['upload', 'save'] as const) {
      const writes: { hold: { arrive: () => void; released: Promise<void> } | null } = { hold: null };
      const rig = await startRig({
        writePrivateFile: async (file, content) => {
          const hold = writes.hold;
          if (hold !== null && file.endsWith('secrets.json')) {
            writes.hold = null;
            hold.arrive();
            await hold.released;
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      let release!: () => void;
      let reached: Promise<void>;
      if (stop === 'upload') {
        const held = rig.api.holdNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`);
        ({ reached, release } = held);
      } else {
        let arrive!: () => void;
        reached = new Promise<void>((resolve) => (arrive = resolve));
        const released = new Promise<void>((resolve) => (release = resolve));
        writes.hold = { arrive, released };
      }
      cleanups.push(() => release());
      const setUp = rig.cf.setUpWithToken('cf-api-token');
      await reached;
      rig.cf.cancel();
      release();
      await setUp;
      if (stop === 'upload') {
        await settle();
        expect(rig.api.uploads).toHaveLength(1);
        expect(rig.api.calls.filter((call) => call.method === 'DELETE')).toHaveLength(1);
        expect(rig.api.scripts.has(SCRIPT)).toBe(false);
        expect(rig.store.getCloudflareConfig()).toBeNull();
        expect(rig.store.getCloudflareSecrets()).toBeNull();
        expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
        expect(rig.dials.count).toBe(0);
      } else {
        expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION);
        expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('cf-api-token');
        await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'ready', setUp: true, error: null }));
        expect(rig.relay.socketCount('host')).toBe(1);
        expect(rig.api.calls.filter((call) => call.method === 'DELETE')).toEqual([]);
      }
      await rig.cf.dispose();
    }
  });

  it('Cancel or sharing off during a token sign-in that updates the saved relay keeps asking to sign in, also when the step then fails: the saved sign-in is still the refused one', async () => {
    const account = `/accounts/${FAKE_ACCOUNT.id}`;
    const steps = [
      'GET /accounts?',
      `GET ${account}/workers/subdomain`,
      `GET ${account}/workers/scripts/${SCRIPT}/settings`,
      `PUT ${account}/workers/scripts/${SCRIPT}`,
      `POST ${account}/workers/scripts/${SCRIPT}/subdomain`,
    ];
    const cases = steps.flatMap((step) => [
      { step, stop: 'cancel', answer: 'ok' },
      { step, stop: 'cancel', answer: 'fails' },
      { step, stop: 'sharing-off', answer: 'ok' },
    ]);
    for (const { step, stop, answer } of cases) {
      const at = `${step} / ${stop} / ${answer}`;
      const seed = seeded({ deployedVersion: 'older' });
      const rig = await startRig({ seed });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      rig.api.failNext('GET /accounts?', 401, [10000]);
      rig.cf.sync();
      await vi.waitFor(() => expect(rig.cf.getState().status).toBe('needs-sign-in'));
      const held = rig.api.holdNext(step);
      cleanups.push(() => held.release());
      const signIn = rig.cf.setUpWithToken('new-token');
      await held.reached;
      if (stop === 'cancel') {
        rig.cf.cancel();
        expect([at, rig.cf.getState()]).toMatchObject([at, { status: 'needs-sign-in', setUp: true, error: null }]);
      } else {
        rig.sharing.on = false;
      }
      if (answer === 'fails') rig.api.failNext(step, 500, [10013]);
      held.release();
      if (answer === 'fails') await expect(signIn).rejects.toThrow('code 10013');
      else await signIn;
      if (stop === 'sharing-off') {
        expect([at, rig.cf.getState().status]).toEqual([at, 'sharing-off']);
        rig.sharing.on = true;
        rig.cf.sync();
      }
      await settle();
      expect([at, rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([
        at,
        seed.config,
        seed.secrets,
      ]);
      expect([at, rig.cf.getState()]).toMatchObject([at, { status: 'needs-sign-in', setUp: true, error: null }]);
      await rig.cf.dispose();
    }
  });

  it('saves an account name the store reads back: none as the account id, no control characters, at most 256', async () => {
    const names: Array<[string, string]> = [
      ['', FAKE_ACCOUNT.id],
      ['Al\u0007ice\n', 'Alice'],
      ['x'.repeat(300), 'x'.repeat(256)],
      [`${'x'.repeat(255)}\u{1F600}`, 'x'.repeat(255)],
    ];
    for (const [name, kept] of names) {
      const rig = await startRig({ account: { id: FAKE_ACCOUNT.id, name } });
      await rig.cf.setUpWithToken('cf-api-token');
      await rig.cf.dispose();
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([name, reopened.getCloudflareConfig()?.accountName]).toEqual([name, kept]);
      expect([name, rig.store.getCloudflareConfig()?.accountName]).toEqual([name, kept]);
    }
  });

  it('redeploys a relay of an older version without the migration and keeps its keys', async () => {
    const seed = seeded({ deployedVersion: 'older' });
    const rig = await startRig({ seed });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION));
    expect(rig.api.uploads).toHaveLength(1);
    expect(rig.api.uploads[0]!.withMigration).toBe(false);
    const secrets = rig.store.getCloudflareSecrets()!;
    expect(secrets.hostKey).toBe(seed.secrets.hostKey);
    expect(secrets.accessKey).toBe(seed.secrets.accessKey);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));

    rig.cf.sync();
    expect(rig.api.uploads).toHaveLength(1);
  });

  it('redeploys over a Worker deleted in Cloudflare with the migration and the same keys, and over one still there without it', async () => {
    const scripts = `/accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
    const cases = [
      { via: 'redeploy', worker: 'deleted' },
      { via: 'retry', worker: 'deleted' },
      { via: 'redeploy', worker: 'present' },
    ] as const;
    for (const { via, worker } of cases) {
      const label = `${via}, ${worker}`;
      const seed = seeded({ deployedVersion: via === 'redeploy' ? 'older' : RELAY_VERSION });
      const rig = await startRig({ seed });
      rig.api.subdomain = 'alice';
      if (worker === 'present') rig.api.scripts.set(SCRIPT, true);
      if (via === 'redeploy') {
        rig.cf.sync();
        await vi.waitFor(() => expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION));
      } else {
        await rig.cf.retry();
      }
      const uploads = rig.api.uploads.map(({ withMigration, hostKeySha256, accessKeySha256 }) => ({
        withMigration,
        hostKeySha256,
        accessKeySha256,
      }));
      const migration = worker === 'deleted';
      const keys = { hostKeySha256: sha256(seed.secrets.hostKey), accessKeySha256: sha256(seed.secrets.accessKey) };
      expect([label, uploads]).toEqual([label, [{ withMigration: migration, ...keys }]]);
      const calls = rig.api.calls.map((call) => `${call.method} ${call.path}`).filter((call) => call.includes(scripts));
      expect([label, calls]).toEqual([
        label,
        [`GET ${scripts}/settings`, `PUT ${scripts}`, `POST ${scripts}/subdomain`],
      ]);
      expect([label, rig.api.scripts.get(SCRIPT)]).toEqual([label, true]);
      expect([label, rig.store.getCloudflareSecrets()]).toEqual([label, seed.secrets]);
      await vi.waitFor(() =>
        expect([label, rig.cf.getState()]).toMatchObject([label, { status: 'ready', error: null }]),
      );
      await rig.cf.dispose();
    }
  });

  it('redeploys and tries again into the saved Worker name when the host id now names another, keeps that name, and turns off that Worker', async () => {
    const saved = relayScriptName('ffee0011'.padEnd(32, '0'));
    const scripts = `/accounts/${FAKE_ACCOUNT.id}/workers/scripts/${saved}`;
    const cases = [
      { via: 'redeploy', worker: 'present' },
      { via: 'redeploy', worker: 'deleted' },
      { via: 'retry', worker: 'present' },
    ] as const;
    for (const { via, worker } of cases) {
      const label = `${via}, ${worker}`;
      const seed = seeded({
        scriptName: saved,
        url: `https://${saved}.alice.workers.dev`,
        deployedVersion: via === 'redeploy' ? 'older' : RELAY_VERSION,
      });
      const rig = await startRig({ seed });
      rig.api.subdomain = 'alice';
      if (worker === 'present') rig.api.scripts.set(saved, true);
      if (via === 'redeploy') {
        rig.cf.sync();
        await vi.waitFor(() =>
          expect([label, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([label, RELAY_VERSION]),
        );
      } else {
        await rig.cf.retry();
      }
      const keys = { hostKeySha256: sha256(seed.secrets.hostKey), accessKeySha256: sha256(seed.secrets.accessKey) };
      const uploads = rig.api.uploads.map(({ scriptName, withMigration, hostKeySha256, accessKeySha256 }) => ({
        scriptName,
        withMigration,
        hostKeySha256,
        accessKeySha256,
      }));
      expect([label, uploads]).toEqual([label, [{ scriptName: saved, withMigration: worker === 'deleted', ...keys }]]);
      expect([label, rig.api.calls.filter((call) => call.path.includes(SCRIPT))]).toEqual([label, []]);
      expect([label, [...rig.api.scripts.keys()]]).toEqual([label, [saved]]);
      expect([label, rig.store.getCloudflareConfig()]).toEqual([
        label,
        { ...seed.config, deployedVersion: RELAY_VERSION },
      ]);

      await rig.cf.turnOff();
      const deletes = rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.path);
      expect([label, deletes]).toEqual([label, [`${scripts}?force=true`]]);
      expect([label, rig.api.scripts.size, rig.store.getCloudflareConfig()]).toEqual([label, 0, null]);
      await rig.cf.dispose();
    }
  });

  it('ends a redeploy whose check for the Worker gets no answer or a 5xx with that error, and uploads nothing', async () => {
    const lookup = `GET /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}/settings`;
    const cases = [
      { via: 'redeploy', answer: 'none', error: 'Portato could not reach Cloudflare.' },
      { via: 'retry', answer: '503', error: 'Cloudflare refused the request (HTTP 503).' },
    ] as const;
    for (const { via, answer, error } of cases) {
      const label = `${via}, ${answer}`;
      const seed = seeded({ deployedVersion: 'older' });
      const rig = await startRig({ seed });
      rig.api.subdomain = 'alice';
      if (answer === 'none') rig.api.dropNext(lookup);
      else rig.api.failNext(lookup, 503, []);
      if (via === 'redeploy') {
        rig.cf.sync();
        await vi.waitFor(() => expect([label, rig.cf.getState().status]).toEqual([label, 'error']));
      } else {
        await expect(rig.cf.retry()).rejects.toThrow(error);
      }
      expect([label, rig.cf.getState()]).toMatchObject([label, { status: 'error', setUp: true, error }]);
      expect([label, rig.api.calls.filter((call) => call.method === 'PUT' || call.method === 'DELETE')]).toEqual([
        label,
        [],
      ]);
      expect([label, rig.store.getCloudflareConfig()]).toEqual([label, seed.config]);
      expect([label, rig.store.getCloudflareSecrets()]).toEqual([label, seed.secrets]);
      await rig.cf.dispose();
    }
  });

  it('stops the redeploy when sharing turns off before it writes, and runs it again once sharing is back', async () => {
    for (const released of ['after sharing is back', 'while sharing is off'] as const) {
      const rig = await startRig({ seed: seeded({ deployedVersion: 'older' }) });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      const sharingAtUpload: boolean[] = [];
      const setKeys = rig.api.onUpload;
      rig.api.onUpload = (upload) => {
        sharingAtUpload.push(rig.sharing.on);
        return setKeys?.(upload);
      };
      const lookup = rig.api.holdNext('GET /accounts?');
      rig.cf.sync();
      await lookup.reached;
      rig.sharing.on = false;
      rig.cf.sync();
      expect(rig.cf.getState().status).toBe('sharing-off');
      if (released === 'while sharing is off') lookup.release();

      rig.sharing.on = true;
      rig.cf.sync();
      if (released === 'after sharing is back') lookup.release();
      await vi.waitFor(() => expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION));
      expect(sharingAtUpload).toEqual([true]);
      expect(rig.api.calls.filter((call) => call.path.startsWith('/accounts?'))).toHaveLength(2);
    }
  });

  it('uploads nothing when sharing turns off or quit begins while the redeploy checks the Worker is still there', async () => {
    const scripts = `/accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
    for (const stop of ['sharing off', 'quit'] as const) {
      const rig = await startRig({ seed: seeded({ deployedVersion: 'older' }) });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      const sharingAtUpload: boolean[] = [];
      rig.api.onUpload = () => {
        sharingAtUpload.push(rig.sharing.on);
      };
      const lookup = rig.api.holdNext(`GET ${scripts}/settings`);
      rig.cf.sync();
      await lookup.reached;
      if (stop === 'sharing off') {
        rig.sharing.on = false;
        rig.cf.sync();
      } else {
        rig.cf.beginQuit();
      }
      lookup.release();
      await settle();

      expect([stop, sharingAtUpload]).toEqual([stop, []]);
      expect([stop, rig.api.calls.filter((call) => call.method === 'PUT')]).toEqual([stop, []]);
      expect([stop, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([stop, 'older']);
      await rig.cf.dispose();
    }
  });

  it('uploads again without the migration when the account already has the script (code 10079)', async () => {
    const rig = await startRig();
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    await rig.cf.setUpWithToken('cf-api-token');
    expect(
      rig.api.calls.filter((call) => call.method === 'PUT' && call.path.includes('/workers/scripts/')),
    ).toHaveLength(2);
    expect(rig.api.uploads.map((upload) => upload.withMigration)).toEqual([false]);
    expect(rig.store.getCloudflareConfig()?.url).toBe(`https://${SCRIPT}.alice.workers.dev`);
  });

  it('stops a first setup when sharing turns off while an upload finds the script there: no upload without the migration', async () => {
    for (const told of ['sync', 'not yet'] as const) {
      const rig = await startRig();
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      const put = `PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
      const upload = rig.api.holdNext(put);
      const setUp = rig.cf.setUpWithToken('cf-api-token');
      await upload.reached;
      rig.sharing.on = false;
      if (told === 'sync') rig.cf.sync();
      upload.release();
      await setUp;
      expect(rig.api.calls.filter((call) => `${call.method} ${call.path}`.startsWith(put))).toHaveLength(1);
      expect(rig.api.uploads).toEqual([]);
      expect(rig.api.calls.some((call) => call.method === 'DELETE')).toBe(false);
      expect(rig.store.getCloudflareConfig()).toBeNull();
      expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', error: null });
    }
  });

  it('takes over the Worker a first setup left behind when Portato quit while turning on workers.dev', async () => {
    const first = await startRig();
    const enable = first.api.holdNext(`POST /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}/subdomain`);
    const cut = first.cf.setUpWithToken('cf-api-token');
    await enable.reached;
    void first.cf.dispose();
    enable.release();
    await cut;
    expect(first.api.scripts.get(SCRIPT)).toBe(true);
    expect(first.store.getCloudflareConfig()).toBeNull();

    const next = await startRig({ after: first });
    await next.cf.setUpWithToken('cf-api-token');
    expect(next.api.uploads.map((upload) => upload.withMigration)).toEqual([true, false]);
    expect(next.api.calls.some((call) => call.method === 'DELETE')).toBe(false);
    expect(next.store.getCloudflareConfig()).toMatchObject({ accountId: FAKE_ACCOUNT.id, scriptName: SCRIPT });
    await vi.waitFor(() => expect(next.cf.getState().status).toBe('ready'));
  });

  it('holds a new sign-in that reaches the relay account: a later failure shows its own error, and Try again uses it', async () => {
    // The saved token has expired: Cloudflare refuses every call made with it.
    const rig = await startRig({
      seed: seeded({ deployedVersion: 'older' }),
      fetch: (api) => (input, init) => {
        const auth = (init?.headers as Record<string, string> | undefined)?.Authorization;
        if (auth === 'Bearer cf-api-token') api.failNext('', 401, [10000]);
        return api.fetch(input, init);
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: null }));

    const refused = 'Cloudflare refused the request (code 10013).';
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await expect(rig.cf.setUpWithToken('new-token')).rejects.toThrow(refused);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', setUp: true, error: refused });
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('cf-api-token');

    await rig.cf.retry();
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('new-token');
    expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
  });

  it('saves a sign-in only once the relay is deployed: one refused on upload keeps and never ends the saved one', async () => {
    const seed = seeded(
      { auth: 'oauth' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 } },
    );
    const rig = await startRig({ seed });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    const upload = `PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
    rig.api.failNext(upload, 403, [10000]);
    await expect(rig.cf.setUpWithToken('list-only-token')).rejects.toThrow();
    expect(rig.store.getCloudflareConfig()?.auth).toBe('oauth');
    expect(rig.store.getCloudflareSecrets()).toMatchObject({ apiToken: null, oauth: { refreshToken: 'old-refresh' } });
    expect(rig.api.calls.filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT)).toEqual([]);

    await rig.cf.retry();
    const uploads = rig.api.calls.filter((call) => `${call.method} ${call.path}`.startsWith(upload));
    expect(uploads.map((call) => call.authorization)).toEqual(['Bearer list-only-token', 'Bearer old-access']);
  });

  it('ends the replaced sign-in once the secrets that drop it are on disk; a failed write leaves a pair that works', async () => {
    for (const failing of ['secrets.json', 'config.json'] as const) {
      const writes = { fail: null as string | null };
      const seed = seeded(
        { auth: 'oauth' },
        {
          apiToken: null,
          oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
        },
      );
      const rig = await startRig({
        seed,
        writePrivateFile: async (file, content) => {
          if (writes.fail !== null && file.endsWith(writes.fail)) throw new Error('disk full');
          await atomicWritePrivateFile(file, content);
        },
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      writes.fail = failing;
      await expect(rig.cf.setUpWithToken('new-token')).rejects.toThrow('disk full');
      writes.fail = null;
      await rig.store.flush();
      await rig.cf.dispose();
      expect(revoked(rig)).toEqual(failing === 'secrets.json' ? [] : ['old-refresh']);

      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect(reopened.getCloudflareConfig()).toEqual(seed.config);
      const saved = createCloudflareCredentials({
        store: reopened,
        clientId: 'portato-client',
        fetch: rig.api.fetch,
        now: () => NOW,
      });
      expect(await saved.get()).toEqual(
        failing === 'secrets.json'
          ? { auth: 'oauth', oauth: seed.secrets.oauth }
          : { auth: 'token', apiToken: 'new-token' },
      );
      expect(rig.store.getCloudflareConfig()).toEqual(reopened.getCloudflareConfig());
      expect(rig.store.getCloudflareSecrets()).toEqual(reopened.getCloudflareSecrets());
    }
  });

  it('tries the revoke of the replaced sign-in again after a 503', async () => {
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        {
          apiToken: null,
          oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
        },
      ),
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`, 503, []);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await rig.cf.setUpWithToken('new-token');
    for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
    expect(revoked(rig)).toEqual(['old-refresh']);
    await vi.advanceTimersByTimeAsync(999);
    expect(revoked(rig)).toEqual(['old-refresh']);
    await vi.advanceTimersByTimeAsync(1);
    for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
    expect(revoked(rig)).toEqual(['old-refresh', 'old-refresh']);
    await vi.advanceTimersByTimeAsync(5_000);
    vi.useRealTimers();
    expect(revoked(rig)).toEqual(['old-refresh', 'old-refresh']);
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('new-token');
  });

  it('picks another workers.dev name when the first is taken', async () => {
    const rig = await startRig();
    rig.api.takenSubdomains.add(`portato-${HOST_ID.slice(0, 8)}`);
    await rig.cf.setUpWithToken('cf-api-token');
    const name = rig.api.subdomain!;
    expect(name.startsWith('portato-')).toBe(true);
    expect(name).toHaveLength('portato-'.length + 10);
    expect(name).not.toBe(`portato-${HOST_ID.slice(0, 8)}`);
  });

  it('shows a refused token as an error, and a refused sign-in on a redeploy as needs-sign-in', async () => {
    const first = await startRig();
    first.api.failNext('GET /accounts?', 403, [10000]);
    await expect(first.cf.setUpWithToken('bad-token')).rejects.toThrow("Cloudflare did not accept Portato's access");
    expect(first.cf.getState()).toMatchObject({ status: 'error', setUp: false });
    expect(first.cf.getState().error).toContain('code 10000');
    expect(first.store.getCloudflareConfig()).toBeNull();

    const second = await startRig({ seed: seeded({ deployedVersion: 'older' }) });
    second.api.failNext('GET /accounts?', 401, [10000]);
    second.cf.sync();
    await vi.waitFor(() => expect(second.cf.getState().status).toBe('needs-sign-in'));
    expect(second.cf.getState().setUp).toBe(true);
  });

  it("never moves the relay to another account: a sign-in that cannot see the relay's account changes nothing", async () => {
    const bob = createFakeCloudflare({ id: 'acc4567', name: "Bob's account" });
    const seed = seeded({ deployedVersion: 'older' });
    const rig = await startRig({ seed, fetch: bobTokenTo(bob) });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext('GET /accounts?', 401, [10000]);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('needs-sign-in'));

    await expect(rig.cf.setUpWithToken('bob-token')).rejects.toThrow(SIGN_IN_TO_ALICE);
    expect(bob.calls.map((call) => `${call.method} ${call.path}`)).toEqual(['GET /accounts?page=1&per_page=50']);
    expect(bob.uploads).toEqual([]);
    expect(rig.api.uploads).toEqual([]);
    expect(rig.store.getCloudflareConfig()).toEqual(seed.config);
    expect(rig.store.getCloudflareSecrets()).toEqual(seed.secrets);
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', setUp: true, error: SIGN_IN_TO_ALICE });

    await rig.cf.setUpWithToken('cf-api-token');
    expect(rig.store.getCloudflareConfig()).toMatchObject({
      accountId: FAKE_ACCOUNT.id,
      deployedVersion: RELAY_VERSION,
    });
    expect(rig.api.uploads.map((upload) => upload.withMigration)).toEqual([false]);
    await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'ready', error: null }));
  });

  it("finds the relay's account past the first page of accounts, and deploys only there", async () => {
    const rig = await startRig({ seed: seeded({ deployedVersion: 'older' }) });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.moreAccounts = Array.from({ length: 50 }, (_, i) => ({ id: `other${i}`, name: `Other ${i}` }));
    await rig.cf.retry();
    expect(rig.api.calls.filter((call) => call.path.startsWith('/accounts?')).map((call) => call.path)).toEqual([
      '/accounts?page=1&per_page=50',
      '/accounts?page=2&per_page=50',
    ]);
    expect(rig.api.uploads.map((upload) => upload.scriptName)).toEqual([SCRIPT]);
    expect(rig.store.getCloudflareConfig()).toMatchObject({
      accountId: FAKE_ACCOUNT.id,
      deployedVersion: RELAY_VERSION,
    });
  });

  it("shows a later failure's own error once a sign-in sees the relay's account", async () => {
    const bob = createFakeCloudflare({ id: 'acc4567', name: "Bob's account" });
    const rig = await startRig({ seed: seeded(), fetch: bobTokenTo(bob) });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    await expect(rig.cf.setUpWithToken('bob-token')).rejects.toThrow(SIGN_IN_TO_ALICE);
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_ALICE });

    const refused = 'Cloudflare refused the request (code 10013).';
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await expect(rig.cf.setUpWithToken('cf-api-token')).rejects.toThrow(refused);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', setUp: true, error: refused });
  });

  it('turns a relay that refuses this Mac into an error, but waits while a fresh deploy spreads', async () => {
    const seed = seeded();
    const clock = { t: NOW };
    const rig = await startRig({ seed, now: () => clock.t });
    rig.relay.setKeyHashes({ hostKeySha256: '0'.repeat(64), accessKeySha256: '0'.repeat(64) });
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));
    expect(rig.cf.getState().error).toBe('The relay turned down this RTX Spark. Try again to update it.');

    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.onUpload = null;
    await rig.cf.retry();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('warming'));
    expect(rig.cf.getState()).toMatchObject({ progress: 0.9, error: null });

    clock.t += WARMING_LIMIT_MS;
    expect(rig.cf.getState()).toMatchObject({ status: 'error', error: relayKeyRefusedText('rtx-spark') });
  });

  it("reports Cloudflare's daily limit with the next 00:00 UTC", async () => {
    const rig = await startRig({ seed: seeded() });
    rig.relay.failUpgradesWith(429, 'daily-limit');
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('limit'));
    expect(rig.cf.getState().limitResetsAt).toBe(Date.UTC(2026, 11, 9));
    expect(nextUtcMidnight(Date.UTC(2026, 11, 31, 23, 59))).toBe(Date.UTC(2027, 0, 1));
  });

  it('stops the relay connection while sharing is off and refuses to set up', async () => {
    const rig = await startRig({ seed: seeded() });
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    rig.sharing.on = false;
    rig.cf.sync();
    expect(rig.cf.getState().status).toBe('sharing-off');
    await vi.waitFor(() => expect(rig.relay.socketCount('host')).toBe(0));
    await expect(rig.cf.setUpWithToken('cf-api-token')).rejects.toThrow(SHARING_OFF_TEXT);
    await expect(rig.cf.setUp()).rejects.toThrow(SHARING_OFF_TEXT);
  });

  it('names the relay Worker with 16 hex characters of the host id: a device whose id shares the first 8 keeps its own Worker', async () => {
    const twin = relayScriptName('A1B2C3D4'.padEnd(32, 'F'));
    expect(SCRIPT).toBe(`portato-relay-${HOST_ID.slice(0, 16)}`);
    expect(twin).toBe('portato-relay-a1b2c3d4ffffffff');

    const rig = await startRig();
    rig.api.scripts.set(twin, true);
    await rig.cf.setUpWithToken('cf-api-token');
    expect(rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration])).toEqual([[SCRIPT, true]]);
    expect(rig.store.getCloudflareConfig()?.url).toBe(`https://${SCRIPT}.${rig.api.subdomain}.workers.dev`);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    await rig.cf.turnOff();
    expect([...rig.api.scripts.keys()]).toEqual([twin]);
  });

  it('turns off: deletes the script with its Durable Objects, revokes the sign-in, and forgets the relay', async () => {
    const seed = seeded(
      { auth: 'oauth' },
      {
        apiToken: null,
        oauth: { accessToken: 'oauth-access-0', refreshToken: 'oauth-refresh-0', expiresAt: NOW + 3_600_000 },
      },
    );
    const rig = await startRig({ seed });
    rig.api.scripts.set(SCRIPT, true);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));

    await rig.cf.turnOff();
    const del = rig.api.calls.find((call) => call.method === 'DELETE');
    expect(del).toMatchObject({
      path: `/accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}?force=true`,
      authorization: 'Bearer oauth-access-0',
    });
    const revoke = rig.api.calls.find((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT);
    expect(revoke?.form?.get('token')).toBe('oauth-refresh-0');
    expect(revoke?.form?.get('client_id')).toBe('portato-client');
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, hostName: null });
    expect(rig.cf.getRelay()).toBeNull();
    await vi.waitFor(() => expect(rig.relay.socketCount('host')).toBe(0));
  });

  it('turns off before the revoke answers, and tries the revoke again only after no answer, 429 or 5xx, at most 3 times', async () => {
    const revoke = `POST ${CLOUDFLARE_REVOKE_ENDPOINT}`;
    const oauthRig = async (): Promise<Rig> => {
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth' },
          { apiToken: null, oauth: { accessToken: 'a', refreshToken: 'oauth-refresh-0', expiresAt: NOW + 3_600_000 } },
        ),
      });
      rig.api.scripts.set(SCRIPT, true);
      return rig;
    };
    const revokes = (rig: Rig): number =>
      rig.api.calls.filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT).length;
    const waitOut = async (): Promise<void> => {
      for (let i = 0; i < 10; i++) await vi.advanceTimersByTimeAsync(500);
    };
    const turnOff = async (prepare: (api: FakeCloudflare) => void, after?: (rig: Rig) => void): Promise<Rig> => {
      const rig = await oauthRig();
      prepare(rig.api);
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      await rig.cf.turnOff();
      expect(rig.api.scripts.has(SCRIPT)).toBe(false);
      expect(rig.store.getCloudflareConfig()).toBeNull();
      after?.(rig);
      await waitOut();
      vi.useRealTimers();
      return rig;
    };

    const waiting = await oauthRig();
    const held = waiting.api.holdNext(revoke);
    waiting.api.failNext(revoke, 503, []);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const off = waiting.cf.turnOff();
    await held.reached;
    expect(waiting.store.getCloudflareConfig()).toBeNull();
    expect(waiting.store.getCloudflareSecrets()).toBeNull();
    expect(waiting.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false });
    await off;
    held.release();
    await waitOut();
    vi.useRealTimers();
    expect(revokes(waiting)).toBe(2);

    expect(revokes(await turnOff((api) => api.failNext(revoke, 400, [])))).toBe(1);
    const offline = (api: FakeCloudflare): void => {
      for (let i = 0; i < 3; i++) api.dropNext(revoke);
    };
    expect(revokes(await turnOff(offline))).toBe(3);
    expect(revokes(await turnOff(offline, (rig) => rig.cf.dispose()))).toBe(1);
  });

  it('keeps the relay when Cloudflare cannot delete it', async () => {
    const rig = await startRig({ seed: seeded() });
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext('DELETE ', 500, [10013]);
    await expect(rig.cf.turnOff()).rejects.toThrow(DELETE_FAILED_TEXT);
    expect(rig.store.getCloudflareConfig()).not.toBeNull();
  });

  it('stops a relay connection a sync starts while turn off forgets the relay: after a delete, a 404, or a sign-in for that turn off', async () => {
    for (const path of ['deleted', 'gone', 'signed in'] as const) {
      let hold: { arrive: () => void; released: Promise<void> } | null = null;
      const rig = await startRig({
        seed:
          path === 'signed in'
            ? seeded(
                { auth: 'oauth' },
                { apiToken: null, oauth: { accessToken: 'a', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
              )
            : seeded(),
        writePrivateFile: async (file, content) => {
          const held = hold;
          if (held !== null && file.endsWith('config.json')) {
            hold = null;
            held.arrive();
            await held.released;
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      if (path !== 'gone') rig.api.scripts.set(SCRIPT, true);
      rig.cf.sync();
      await vi.waitFor(() => expect(rig.relay.socketCount('host')).toBe(1));
      if (path === 'signed in') {
        rig.api.failNextToken('invalid_grant');
        await expect(rig.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
      }
      let arrive!: () => void;
      let release!: () => void;
      const reached = new Promise<void>((resolve) => (arrive = resolve));
      hold = { arrive, released: new Promise<void>((resolve) => (release = resolve)) };
      cleanups.push(() => release());
      const off = path === 'signed in' ? rig.cf.setUpWithToken('cf-new-token') : rig.cf.turnOff();
      await reached;
      await vi.waitFor(() => expect(rig.relay.socketCount('host')).toBe(0));
      const dials = rig.dials.count;
      rig.cf.sync();
      expect(rig.dials.count).toBe(dials + 1);
      await vi.waitFor(() => expect(rig.relay.socketCount('host')).toBe(1));

      release();
      await off;
      expect(rig.store.getCloudflareConfig()).toBeNull();
      expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
      await vi.waitFor(() => expect([path, rig.relay.socketCount('host')]).toEqual([path, 0]));
      await settle();
      expect([path, rig.relay.socketCount('host')]).toEqual([path, 0]);
    }
  });

  it('uploads no older relay a turn off deleted: not the redeploy a sync held during the delete, nor a later sync, also when the forget fails; turn off again forgets it, Try again and Set up still deploy', async () => {
    const scripts = `/accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
    for (const { forget, next } of [
      { forget: 'fails', next: 'turn off' },
      { forget: 'fails', next: 'try again' },
      { forget: 'succeeds', next: 'set up' },
    ] as const) {
      const label = `${forget}, ${next}`;
      const writes = { failConfig: false };
      const seed = seeded({ deployedVersion: 'older' });
      const rig = await startRig({
        seed,
        writePrivateFile: async (file, content) => {
          if (writes.failConfig && file.endsWith('config.json')) throw new Error('disk full');
          await atomicWritePrivateFile(file, content);
        },
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      rig.sharing.on = false;
      rig.cf.sync();
      const deleting = rig.api.holdNext('DELETE ');
      cleanups.push(() => deleting.release());
      const off = rig.cf.turnOff();
      await deleting.reached;
      rig.sharing.on = true;
      rig.cf.sync();
      const dials = rig.dials.count;
      writes.failConfig = forget === 'fails';
      deleting.release();
      if (forget === 'fails') await expect(off).rejects.toThrow('disk full');
      else await off;
      writes.failConfig = false;
      await settle();
      await settle();
      expect([label, rig.api.uploads, rig.api.scripts.has(SCRIPT), rig.dials.count]).toEqual([label, [], false, dials]);
      expect([label, rig.store.getCloudflareConfig()]).toEqual([label, forget === 'fails' ? seed.config : null]);
      expect([label, rig.cf.getState().setUp]).toEqual([label, forget === 'fails']);
      rig.cf.sync();
      await settle();
      await settle();
      expect([label, rig.api.uploads]).toEqual([label, []]);

      const keys = { hostKeySha256: sha256(seed.secrets.hostKey), accessKeySha256: sha256(seed.secrets.accessKey) };
      if (next === 'try again') {
        rig.api.failNext(`POST ${scripts}/subdomain`, 500, [10013]);
        await expect(rig.cf.retry()).rejects.toThrow();
        expect([label, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([label, 'older']);
        rig.cf.sync();
        await vi.waitFor(() =>
          expect([label, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([label, RELAY_VERSION]),
        );
        const uploads = rig.api.uploads.map(({ withMigration, hostKeySha256, accessKeySha256 }) => ({
          withMigration,
          hostKeySha256,
          accessKeySha256,
        }));
        expect([label, uploads]).toEqual([
          label,
          [
            { withMigration: true, ...keys },
            { withMigration: false, ...keys },
          ],
        ]);
        expect([label, rig.api.scripts.get(SCRIPT)]).toEqual([label, true]);
        await rig.cf.dispose();
        continue;
      }
      if (next === 'turn off') {
        await rig.cf.turnOff();
        const deletes = rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization);
        expect([label, deletes]).toEqual([label, ['Bearer cf-api-token', 'Bearer cf-api-token']]);
        expect([label, rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([label, null, null]);
        rig.cf.sync();
        await settle();
        expect([label, rig.api.uploads]).toEqual([label, []]);
      }
      expect([label, rig.cf.getState()]).toMatchObject([label, { status: 'not-set-up', setUp: false, error: null }]);
      await rig.cf.setUpWithToken('cf-api-token');
      expect([label, rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration])]).toEqual([
        label,
        [[SCRIPT, true]],
      ]);
      expect([label, rig.store.getCloudflareConfig()?.deployedVersion, rig.api.scripts.get(SCRIPT)]).toEqual([
        label,
        RELAY_VERSION,
        true,
      ]);
      await rig.cf.dispose();
    }
  });

  it('uploads no older relay a turn off delete whose answer was lost or unreadable may have removed, not even the redeploy a sync held during it; a delete Cloudflare answers with an HTTP error still redeploys, and turn off again forgets it', async () => {
    for (const { answer, held } of [
      { answer: 'lost', held: true },
      { answer: 'lost', held: false },
      { answer: 'unreadable', held: true },
      { answer: 'unreadable', held: false },
      { answer: 'failed', held: true },
      { answer: 'failed', held: false },
    ] as const) {
      const label = `${answer}${held ? ', held' : ''}`;
      const seed = seeded({ deployedVersion: 'older' });
      const rig = await startRig({ seed });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      rig.sharing.on = false;
      rig.cf.sync();
      if (answer === 'lost') rig.api.loseAnswerNext('DELETE ');
      else if (answer === 'unreadable') rig.api.unreadableAnswerNext('DELETE ');
      else rig.api.failNext('DELETE ', 500, []);
      const deleting = rig.api.holdNext('DELETE ');
      cleanups.push(() => deleting.release());
      const off = rig.cf.turnOff();
      await deleting.reached;
      rig.sharing.on = held;
      rig.cf.sync();
      deleting.release();
      await expect(off).rejects.toThrow(DELETE_FAILED_TEXT);
      rig.sharing.on = true;
      rig.cf.sync();
      await settle();
      await settle();
      const uploaded = answer === 'failed' ? [[SCRIPT, false]] : [];
      if (answer === 'failed') {
        await vi.waitFor(() =>
          expect([label, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([label, RELAY_VERSION]),
        );
      } else {
        expect([label, rig.store.getCloudflareConfig()]).toEqual([label, seed.config]);
      }
      const uploads = (): unknown[] => rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration]);
      expect([label, uploads(), rig.api.scripts.has(SCRIPT)]).toEqual([label, uploaded, answer === 'failed']);

      await rig.cf.turnOff();
      expect([label, rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([label, null, null]);
      expect([label, rig.api.scripts.has(SCRIPT)]).toEqual([label, false]);
      expect([label, rig.api.calls.filter((call) => call.method === 'DELETE').length]).toEqual([label, 2]);
      rig.cf.sync();
      await settle();
      expect([label, uploads()]).toEqual([label, uploaded]);
      await rig.cf.dispose();
    }
  });

  it('ends, then forgets, a saved sign-in a failed forget left without its relay: at launch, at sync, or on turn off again', async () => {
    for (const next of ['launch', 'sync', 'turn off'] as const) {
      const { rig } = await leftBehind();
      const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
      cleanups.push(() => revoke.release());
      let current = rig;
      let off: Promise<void> | null = null;
      if (next === 'launch') {
        await rig.cf.dispose();
        current = await startRig({ after: rig, reopen: true });
      } else if (next === 'sync') {
        rig.cf.sync();
        rig.cf.sync();
      } else {
        off = rig.cf.turnOff();
      }
      await vi.waitFor(() => expect([next, revoked(rig)]).toEqual([next, ['old-refresh']]));
      expect(current.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('old-refresh');
      revoke.release();
      await off;
      await vi.waitFor(() => expect(current.store.getCloudflareSecrets()).toBeNull());
      current.cf.sync();
      await current.cf.dispose();
      expect(revoked(rig)).toEqual(['old-refresh']);
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([null, null]);
    }
  });

  it('never ends a first setup sign-in as left behind while its save writes the config after the secrets', async () => {
    let hold: { reached: () => void; release: Promise<void> } | null = null;
    const rig = await startRig({
      loopbackPort: 0,
      writePrivateFile: async (file, content) => {
        const current = hold;
        if (current !== null && file.endsWith('config.json')) {
          hold = null;
          current.reached();
          await current.release;
        }
        await atomicWritePrivateFile(file, content);
      },
    });
    let release!: () => void;
    const reached = new Promise<void>((resolve) => {
      hold = { reached: resolve, release: new Promise<void>((done) => (release = done)) };
    });
    cleanups.push(() => release());
    await browserSignIn(rig);
    await reached;
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');
    rig.cf.sync();
    release();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    rig.cf.sync();
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual([]);
    expect(rig.store.getCloudflareConfig()?.auth).toBe('oauth');
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');
  });

  it('keeps a left-behind sign-in on disk until Cloudflare has ended it: offline at launch, quit during a retry wait, or turn off offline', async () => {
    const revokeCall = `POST ${CLOUDFLARE_REVOKE_ENDPOINT}`;
    for (const when of ['offline at launch', 'quit while waiting', 'turn off offline'] as const) {
      const { rig } = await leftBehind();
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      if (when === 'quit while waiting') rig.api.failNext(revokeCall, 503, []);
      else for (let i = 0; i < 3; i++) rig.api.dropNext(revokeCall);
      let current = rig;
      let off: Promise<void> | null = null;
      if (when === 'turn off offline') {
        off = rig.cf.turnOff();
      } else {
        await rig.cf.dispose();
        current = await startRig({ after: rig, reopen: true });
      }
      await settle();
      expect([when, revoked(rig)]).toEqual([when, ['old-refresh']]);
      if (when === 'quit while waiting') {
        const drained = current.cf.dispose();
        await vi.advanceTimersByTimeAsync(1_000);
        await drained;
      } else {
        await vi.advanceTimersByTimeAsync(1_000);
        await settle();
        await vi.advanceTimersByTimeAsync(3_000);
        await settle();
        await off;
        expect([when, revoked(rig)]).toEqual([when, ['old-refresh', 'old-refresh', 'old-refresh']]);
      }
      vi.useRealTimers();
      await settle();
      const kept = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, kept.getCloudflareConfig(), kept.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([
        when,
        null,
        'old-refresh',
      ]);

      let last = current;
      if (when === 'turn off offline') await current.cf.turnOff();
      else if (when === 'offline at launch') current.cf.sync();
      else last = await startRig({ after: rig, reopen: true });
      await vi.waitFor(() => expect([when, last.store.getCloudflareSecrets()]).toEqual([when, null]));
      await last.cf.dispose();
      expect([when, revoked(rig)]).toEqual([
        when,
        when === 'quit while waiting' ? ['old-refresh', 'old-refresh'] : Array(4).fill('old-refresh'),
      ]);
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([when, null, null]);
    }
  });

  it('lets a setup, a browser sign-in or turn off run while a left-behind sign-in is ended, and keeps what they save', async () => {
    for (const action of ['token setup', 'browser sign-in', 'turn off'] as const) {
      const { rig } = await leftBehind();
      const hostKey = rig.store.getCloudflareSecrets()!.hostKey;
      await rig.cf.dispose();
      const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
      cleanups.push(() => revoke.release());
      const current = await startRig({ after: rig, reopen: true, loopbackPort: 0 });
      await revoke.reached;
      expect([action, current.cf.getState().status]).toEqual([action, 'not-set-up']);
      if (action === 'token setup') {
        await current.cf.setUpWithToken('cf-api-token');
      } else if (action === 'turn off') {
        await current.cf.turnOff();
      } else {
        rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
        await browserSignIn(current);
        await vi.waitFor(() => expect([action, current.store.getCloudflareConfig()?.auth]).toEqual([action, 'oauth']));
      }
      revoke.release();
      await settle();
      current.cf.sync();
      await current.cf.dispose();
      expect([action, revoked(rig)]).toEqual([action, ['old-refresh', 'old-refresh']]);
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      const secrets = reopened.getCloudflareSecrets();
      expect([
        action,
        reopened.getCloudflareConfig()?.auth ?? null,
        secrets?.apiToken ?? secrets?.oauth?.refreshToken ?? null,
        secrets === null || secrets.hostKey === hostKey,
      ]).toEqual([
        action,
        ...{
          'token setup': ['token', 'cf-api-token'],
          'browser sign-in': ['oauth', 'oauth-refresh-2'],
          'turn off': [null, null],
        }[action],
        true,
      ]);
    }
  });

  it('ends a browser sign-in whose answer comes while a left-behind sign-in is forgotten, and says why', async () => {
    const { rig, holdConfigWrite } = await leftBehind({ loopbackPort: 0 });
    await rig.cf.signIn();
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    const write = holdConfigWrite();
    rig.cf.sync();
    await write.reached;
    expect(revoked(rig)).toEqual(['old-refresh']);
    rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
    const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
    expect(await page.text()).toContain('Cloudflare was not connected');
    expect(rig.cf.getState()).toMatchObject({ status: 'error', error: BUSY_TEXT });
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['old-refresh', 'oauth-refresh-2']));
    write.release();
    await vi.waitFor(() => expect(rig.store.getCloudflareSecrets()).toBeNull());
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual(['old-refresh', 'oauth-refresh-2']);
    expect(rig.store.getCloudflareConfig()).toBeNull();
  });

  it('turns off only once Cloudflare deleted the relay or no longer has it', async () => {
    const gone = await startRig({ seed: seeded() });
    await gone.cf.turnOff();
    expect(gone.api.calls.filter((call) => call.method === 'DELETE')).toHaveLength(1);
    expect(gone.store.getCloudflareConfig()).toBeNull();

    const refused = await startRig({ seed: seeded() });
    refused.api.scripts.set(SCRIPT, true);
    refused.cf.sync();
    await vi.waitFor(() => expect(refused.cf.getState().status).toBe('ready'));
    refused.api.failNext('DELETE ', 403, [10000]);
    await expect(refused.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(refused.api.scripts.has(SCRIPT)).toBe(true);
    expect(refused.store.getCloudflareConfig()).not.toBeNull();
    expect(refused.store.getCloudflareSecrets()).not.toBeNull();
    expect(refused.cf.getState()).toMatchObject({ status: 'needs-sign-in', setUp: true });
  });

  it('keeps the relay and asks to sign in when turn off has no sign-in that still works', async () => {
    const oauth = (refreshToken: string | null) =>
      seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken, expiresAt: NOW + 30_000 } },
      );
    const expired = await startRig({ seed: oauth('old-refresh') });
    expired.api.scripts.set(SCRIPT, true);
    expired.api.failNextToken('invalid_grant');
    await expect(expired.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(expired.api.calls.some((call) => call.method === 'DELETE')).toBe(false);
    expect(expired.api.scripts.has(SCRIPT)).toBe(true);
    expect(expired.store.getCloudflareConfig()).not.toBeNull();
    expect(expired.cf.getState()).toMatchObject({ status: 'needs-sign-in', setUp: true });

    const noRefresh = await startRig({ seed: oauth(null) });
    noRefresh.api.scripts.set(SCRIPT, true);
    await expect(noRefresh.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(noRefresh.api.calls).toEqual([]);
    expect(noRefresh.store.getCloudflareConfig()).not.toBeNull();
    expect(noRefresh.cf.getState().status).toBe('needs-sign-in');
  });

  it('deletes the Worker a first deploy uploaded when a later step fails, but never a relay already in use', async () => {
    const enable = `POST /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}/subdomain`;
    const first = await startRig();
    first.api.failNext(enable, 500, [10013]);
    await expect(first.cf.setUpWithToken('cf-api-token')).rejects.toThrow('Cloudflare refused the request');
    expect(first.api.uploads).toHaveLength(1);
    expect(first.api.calls.filter((call) => call.method === 'DELETE')).toHaveLength(1);
    expect(first.api.scripts.has(SCRIPT)).toBe(false);
    expect(first.store.getCloudflareConfig()).toBeNull();

    const redeploy = await startRig({ seed: seeded({ deployedVersion: 'older' }) });
    redeploy.api.subdomain = 'alice';
    redeploy.api.scripts.set(SCRIPT, true);
    redeploy.api.failNext(enable, 500, [10013]);
    await expect(redeploy.cf.retry()).rejects.toThrow('Cloudflare refused the request');
    expect(redeploy.api.calls.some((call) => call.method === 'DELETE')).toBe(false);
    expect(redeploy.api.scripts.has(SCRIPT)).toBe(true);
  });

  it('runs turn off alone: setup, retry and the redeploy cannot start while it works, and one refresh is spent', async () => {
    const seed = seeded(
      { auth: 'oauth', deployedVersion: 'older' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
    );
    const rig = await startRig({ seed });
    rig.api.scripts.set(SCRIPT, true);
    const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const off = rig.cf.turnOff();
    await refresh.reached;
    const outcome = (p: Promise<void>): Promise<string> =>
      p.then(
        () => 'ran',
        (err: unknown) => (err instanceof Error ? err.message : String(err)),
      );
    const retry = outcome(rig.cf.retry());
    const setUp = outcome(rig.cf.setUpWithToken('cf-api-token'));
    rig.cf.sync();
    refresh.release();
    await off;
    expect(await retry).toBe(BUSY_TEXT);
    expect(await setUp).toBe(BUSY_TEXT);
    expect(rig.api.calls.filter((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT)).toHaveLength(1);
    expect(rig.api.uploads).toHaveLength(0);
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
  });

  it('refuses Cloudflare without the system keychain, and writes no Cloudflare secret', async () => {
    const reversing = {
      isEncryptionAvailable: () => true,
      encryptString: (text: string) => Buffer.from(text, 'utf8').reverse(),
      decryptString: (data: Buffer) => Buffer.from(data).reverse().toString('utf8'),
    };
    const linuxText = createSafeStorageSecretBox(
      { ...reversing, getSelectedStorageBackend: () => 'basic_text' },
      'linux',
    );
    for (const secretBox of [createPlainSecretBox(), linuxText]) {
      const rig = await startRig({ secretBox });
      await expect(rig.cf.setUpWithToken('cf-api-token')).rejects.toThrow(KEYCHAIN_TEXT);
      await expect(rig.cf.setUp()).rejects.toThrow(KEYCHAIN_TEXT);
      expect(rig.opened).toEqual([]);
      expect(rig.api.calls).toEqual([]);
      expect(rig.store.getCloudflareConfig()).toBeNull();
      const { config, secrets } = seeded();
      await expect(rig.store.setCloudflare(config, secrets)).rejects.toThrow(KEYCHAIN_TEXT);
      expect(rig.store.getCloudflareConfig()).toBeNull();
      await rig.store.flush();
      const onDisk = await readFile(join(rig.storeDir, 'secrets.json'), 'utf8').catch(() => '');
      expect(onDisk).not.toContain('cf-api-token');
      expect(onDisk).not.toContain(secrets.hostKey);
    }
  });

  it('counts only an OS keychain as safe: not Linux basic_text, nor a store before the app is ready', () => {
    const base = {
      isEncryptionAvailable: () => true,
      encryptString: (text: string) => Buffer.from(text, 'utf8'),
      decryptString: (data: Buffer) => data.toString('utf8'),
    };
    const box = (backend: string, platform: NodeJS.Platform, available = true) =>
      createSafeStorageSecretBox(
        { ...base, isEncryptionAvailable: () => available, getSelectedStorageBackend: () => backend },
        platform,
      );
    expect(box('unknown', 'darwin').isOsBacked()).toBe(true);
    expect(box('unknown', 'win32').isOsBacked()).toBe(true);
    expect(box('gnome_libsecret', 'linux').isOsBacked()).toBe(true);
    expect(box('kwallet6', 'linux').isOsBacked()).toBe(true);
    expect(box('basic_text', 'linux').isOsBacked()).toBe(false);
    expect(box('unknown', 'linux').isOsBacked()).toBe(false);
    expect(box('gnome_libsecret', 'linux', false).isOsBacked()).toBe(false);
    expect(createSafeStorageSecretBox(base, 'linux').isOsBacked()).toBe(false);
    expect(createPlainSecretBox().isOsBacked()).toBe(false);
  });

  it('shares one OAuth refresh between callers, and never saves it over newer tokens or a turn off', async () => {
    const expiring = (refreshToken: string) =>
      seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken, expiresAt: NOW + 30_000 } },
      );
    const rig = await startRig();
    const tokenCalls = () => rig.api.calls.filter((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT).length;
    const credentials = createCloudflareCredentials({
      store: rig.store,
      clientId: 'portato-client',
      fetch: rig.api.fetch,
      now: () => NOW,
    });
    const first = expiring('refresh-a');
    await rig.store.setCloudflare(first.config, first.secrets);
    const shared = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const a = credentials.get();
    const b = credentials.get();
    await shared.reached;
    shared.release();
    const fresh = { accessToken: 'oauth-access-1', refreshToken: 'oauth-refresh-1', expiresAt: NOW + 3_600_000 };
    expect(await a).toEqual({ auth: 'oauth', oauth: fresh });
    expect(await b).toEqual({ auth: 'oauth', oauth: fresh });
    expect(tokenCalls()).toBe(1);
    expect(rig.store.getCloudflareSecrets()?.oauth).toEqual(fresh);

    const second = expiring('refresh-b');
    await rig.store.setCloudflare(second.config, second.secrets);
    const overtaken = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const stale = credentials.get();
    await overtaken.reached;
    const newer = { accessToken: 'newer-access', refreshToken: 'newer-refresh', expiresAt: NOW + 3_600_000 };
    await rig.store.setCloudflare(second.config, { ...second.secrets, oauth: newer });
    overtaken.release();
    expect(await stale).toEqual({ auth: 'oauth', oauth: newer });
    expect(rig.store.getCloudflareSecrets()?.oauth).toEqual(newer);

    const third = expiring('refresh-c');
    await rig.store.setCloudflare(third.config, third.secrets);
    const turnedOff = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const late = credentials.get();
    await turnedOff.reached;
    await rig.store.setCloudflare(null, null);
    turnedOff.release();
    expect(await late).toBeNull();
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
  });

  it('saves a refresh the keychain cannot read back, and writes a refresh whose write failed at the next get, never spending it again', async () => {
    const keychain = { reads: true };
    const box = reversingSecretBox();
    const writes = { fail: 0, secrets: 0 };
    const expiring = (refreshToken: string) =>
      seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken, expiresAt: NOW + 30_000 } },
      );
    const rig = await startRig({
      seed: expiring('refresh-a'),
      secretBox: {
        ...box,
        decrypt: (ciphertext) => {
          if (!keychain.reads) throw new Error('keychain locked');
          return box.decrypt(ciphertext);
        },
      },
      writePrivateFile: async (file, content) => {
        if (file.endsWith('secrets.json')) {
          writes.secrets += 1;
          if (writes.fail > 0) {
            writes.fail -= 1;
            throw new Error('disk full');
          }
        }
        await atomicWritePrivateFile(file, content);
      },
    });
    const credentials = createCloudflareCredentials({
      store: rig.store,
      clientId: 'portato-client',
      fetch: rig.api.fetch,
      now: () => NOW,
    });
    const refreshes = () =>
      rig.api.calls
        .filter((call) => call.form?.get('grant_type') === 'refresh_token')
        .map((call) => call.form?.get('refresh_token'));
    const onDisk = async () =>
      (await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() })).getCloudflareSecrets()?.oauth;
    const tokens = (n: number) => ({
      accessToken: `oauth-access-${n}`,
      refreshToken: `oauth-refresh-${n}`,
      expiresAt: NOW + 3_600_000,
    });

    const answer = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const locked = credentials.get();
    await answer.reached;
    keychain.reads = false;
    answer.release();
    expect(await locked).toEqual({ auth: 'oauth', oauth: tokens(1) });
    expect(await onDisk()).toEqual(tokens(1));
    keychain.reads = true;

    const second = expiring('refresh-b');
    await rig.store.setCloudflare(second.config, second.secrets);
    rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
    writes.fail = 2;
    const before = writes.secrets;
    await expect(credentials.get()).rejects.toThrow('disk full');
    expect([writes.secrets - before, (await onDisk())?.refreshToken]).toEqual([1, 'refresh-b']);
    await expect(credentials.get()).rejects.toThrow('disk full');
    expect([writes.secrets - before, (await onDisk())?.refreshToken]).toEqual([2, 'refresh-b']);
    expect(await credentials.get()).toEqual({ auth: 'oauth', oauth: tokens(2) });
    expect([writes.secrets - before, await onDisk()]).toEqual([3, tokens(2)]);
    expect(refreshes()).toEqual(['refresh-a', 'refresh-b']);

    const third = expiring('refresh-c');
    await rig.store.setCloudflare(third.config, third.secrets);
    const overtaken = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const stale = credentials.get();
    await overtaken.reached;
    const newer = { accessToken: 'newer-access', refreshToken: 'newer-refresh', expiresAt: NOW + 3_600_000 };
    await rig.store.setCloudflare(third.config, { ...third.secrets, oauth: newer });
    keychain.reads = false;
    overtaken.release();
    expect(await stale).toBeNull();
    expect(await onDisk()).toEqual(newer);
  });

  it('refreshes an OAuth sign-in near its end before a redeploy, and saves the new tokens', async () => {
    const seed = seeded(
      { auth: 'oauth', deployedVersion: 'older' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
    );
    const rig = await startRig({ seed });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION));
    const refresh = rig.api.calls.find((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT);
    expect(refresh?.form?.get('grant_type')).toBe('refresh_token');
    expect(refresh?.form?.get('refresh_token')).toBe('old-refresh');
    expect(rig.store.getCloudflareSecrets()?.oauth).toEqual({
      accessToken: 'oauth-access-1',
      refreshToken: 'oauth-refresh-1',
      expiresAt: NOW + 3_600_000,
    });
    expect(rig.api.uploads[0]).toBeDefined();
    expect(
      rig.api.calls
        .filter((call) => call.path.startsWith('/accounts'))
        .every((c) => c.authorization === 'Bearer oauth-access-1'),
    ).toBe(true);
  });
});

describe('Cloudflare sign-in in the browser', () => {
  it('opens the browser with PKCE and deploys from the callback', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    await rig.cf.setUp();
    expect(rig.cf.getState()).toMatchObject({ status: 'browser', progress: null });
    const auth = new URL(rig.opened[0]!);
    expect(auth.searchParams.get('client_id')).toBe('portato-client');
    expect(auth.searchParams.get('code_challenge_method')).toBe('S256');
    const redirect = new URL(auth.searchParams.get('redirect_uri')!);
    expect(`${redirect.protocol}//${redirect.hostname}${redirect.pathname}`).toBe(
      'http://127.0.0.1/cloudflare/callback',
    );
    expect(Number(redirect.port)).toBeGreaterThan(0);
    const state = auth.searchParams.get('state')!;
    expect(rig.focused.count).toBe(0);

    const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
    expect(await page.text()).toContain('Cloudflare is connected to Portato');
    expect(rig.focused.count).toBe(1);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    const exchange = rig.api.calls.find((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT);
    expect(exchange?.form?.get('code')).toBe('the-code');
    expect(exchange?.form?.get('code_verifier')?.length).toBeGreaterThanOrEqual(43);
    expect(exchange?.form?.get('redirect_uri')).toBe(auth.searchParams.get('redirect_uri'));
    expect(rig.store.getCloudflareConfig()?.auth).toBe('oauth');
    expect(rig.cf.getState().auth).toBe('oauth');
  });

  it('signing in again ends the sign-in it replaces, once', async () => {
    const seed = seeded(
      { auth: 'oauth' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 } },
    );
    const rig = await startRig({ seed, loopbackPort: 0 });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    await rig.cf.signIn();
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');
    const revoked = rig.api.calls.filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT);
    expect(revoked.map((call) => call.form?.get('token'))).toEqual(['old-refresh']);
  });

  it('frees the port at once on Cancel during the token exchange, and ignores the late answer', async () => {
    let exchanged!: () => void;
    const lateAnswer = new Promise<void>((resolve) => (exchanged = resolve));
    const rig = await startRig({
      loopbackPort: 0,
      fetch: (api) => async (input, init) => {
        try {
          return await api.fetch(input, init);
        } finally {
          if (input === CLOUDFLARE_TOKEN_ENDPOINT) exchanged();
        }
      },
    });
    await rig.cf.setUp();
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    const exchange = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    rig.api.failNextToken('invalid_grant');
    const page = fetch(`${callbackOf(rig)}?code=the-code&state=${state}`).then(
      (res) => res.text(),
      () => 'cut',
    );
    await exchange.reached;
    rig.cf.cancel();

    await rig.cf.setUp();
    expect(rig.cf.getState()).toMatchObject({ status: 'browser', error: null });
    expect(await page).toBe('cut');
    exchange.release();
    await lateAnswer;
    await new Promise((resolve) => setImmediate(resolve));
    expect(rig.cf.getState()).toMatchObject({ status: 'browser', error: null });
    expect(rig.api.uploads).toHaveLength(0);
  });

  it('cancels the wait, and times out after ten minutes', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    await rig.cf.setUp();
    rig.cf.cancel();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null });
    await expect(fetch(`${callbackOf(rig)}?code=x&state=y`)).rejects.toThrow();

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await rig.cf.setUp();
    vi.advanceTimersByTime(BROWSER_WAIT_MS);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', error: SIGN_IN_TIMED_OUT_TEXT });
  });

  it('a sign-in whose listener binds after Turn off or Cancel ended it opens no browser, closes the listener and keeps the row', async () => {
    const offLoop = loopbacks();
    const off = await startRig({ seed: seeded(), loopbackPort: 0, startLoopback: offLoop.start });
    off.api.scripts.set(SCRIPT, true);
    off.cf.sync();
    await vi.waitFor(() => expect(off.cf.getState().status).toBe('ready'));
    const offBind = offLoop.holdNext();
    const offSignIn = off.cf.signIn();
    await offBind.reached;
    await off.cf.turnOff();
    expect(off.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
    offBind.release();
    await offSignIn;
    expect(off.opened).toEqual([]);
    expect(off.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
    expect(await listening(offLoop.bound[0]!.port)).toBe(false);

    const cancelLoop = loopbacks();
    const cancel = await startRig({ loopbackPort: 0, startLoopback: cancelLoop.start });
    await cancel.cf.setUp();
    const cancelBind = cancelLoop.holdNext();
    const again = cancel.cf.setUp();
    await cancelBind.reached;
    expect(cancel.cf.getState().status).toBe('browser');
    cancel.cf.cancel();
    expect(cancel.cf.getState()).toMatchObject({ status: 'not-set-up', error: null });
    cancelBind.release();
    await again;
    expect(cancel.opened).toHaveLength(1);
    expect(cancel.cf.getState()).toMatchObject({ status: 'not-set-up', error: null });
    expect(await listening(cancelLoop.bound[0]!.port)).toBe(false);
    expect(await listening(cancelLoop.bound[1]!.port)).toBe(false);
  });

  it('a sign-in whose listener binds after a newer one opened the browser closes it, and the newer one still times out and closes its own', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const loop = loopbacks();
    const rig = await startRig({ loopbackPort: 0, startLoopback: loop.start });
    const bind = loop.holdNext();
    const stale = rig.cf.setUp();
    await bind.reached;
    await rig.cf.setUp();
    expect(rig.opened).toHaveLength(1);
    bind.release();
    await stale;
    expect(rig.opened).toHaveLength(1);
    expect(rig.cf.getState()).toMatchObject({ status: 'browser', error: null });
    const [first, newer] = loop.bound;
    expect(Number(new URL(callbackOf(rig)).port)).toBe(newer!.port);
    expect(await listening(first!.port)).toBe(false);
    expect(await listening(newer!.port)).toBe(true);

    vi.advanceTimersByTime(BROWSER_WAIT_MS);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', error: SIGN_IN_TIMED_OUT_TEXT });
    expect(await listening(newer!.port)).toBe(false);
  });

  it("a sign-in's wait that ends after Try again took over closes its own listener and leaves the row alone", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const loop = loopbacks();
    const rig = await startRig({ seed: seeded(), loopbackPort: 0, startLoopback: loop.start });
    rig.api.scripts.set(SCRIPT, true);
    await rig.cf.signIn();
    expect(rig.cf.getState().status).toBe('browser');
    await rig.cf.retry();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    expect(await listening(loop.bound[0]!.port)).toBe(true);

    vi.advanceTimersByTime(BROWSER_WAIT_MS);
    expect(await listening(loop.bound[0]!.port)).toBe(false);
    expect(rig.cf.getState()).toMatchObject({ status: 'ready', error: null });
  });

  it("a sign-in whose browser fails to open after a newer one opened leaves the newer one's listener, wait and row alone", async () => {
    for (const end of ['callback', 'timeout'] as const) {
      if (end === 'timeout') vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      const first: { fail: ((err: Error) => void) | null } = { fail: null };
      let opens = 0;
      const loop = loopbacks();
      const rig = await startRig({
        loopbackPort: 0,
        startLoopback: loop.start,
        openExternal: (url, opened) => {
          opens += 1;
          if (opens === 1) return new Promise<void>((_, reject) => (first.fail = reject));
          opened.push(url);
          return Promise.resolve();
        },
      });
      const stale = rig.cf.setUp();
      await vi.waitFor(() => expect(first.fail).not.toBeNull());
      await rig.cf.setUp();
      expect([end, rig.opened]).toEqual([end, [expect.any(String)]]);
      first.fail!(new Error('no browser'));
      await expect(stale).rejects.toThrow('no browser');
      expect([end, rig.cf.getState()]).toMatchObject([end, { status: 'browser', error: null }]);
      const [staleLoop, newer] = loop.bound;
      expect([end, await listening(staleLoop!.port), await listening(newer!.port)]).toEqual([end, false, true]);

      if (end === 'timeout') {
        vi.advanceTimersByTime(BROWSER_WAIT_MS);
        vi.useRealTimers();
        expect([end, rig.cf.getState()]).toMatchObject([end, { status: 'error', error: SIGN_IN_TIMED_OUT_TEXT }]);
        expect([end, await listening(newer!.port)]).toEqual([end, false]);
        continue;
      }
      const state = new URL(rig.opened[0]!).searchParams.get('state')!;
      const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
      expect(await page.text()).toContain('Cloudflare is connected to Portato');
      await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    }
  });

  it('needs an API token in a build without an OAuth client', async () => {
    const rig = await startRig({ clientId: null });
    expect(rig.cf.getState().oauthAvailable).toBe(false);
    await expect(rig.cf.setUp()).rejects.toThrow(NO_OAUTH_TEXT);
    expect(rig.cf.getState().tokenTemplateUrl.startsWith('https://dash.cloudflare.com/')).toBe(true);
  });
});

describe('Cloudflare turn off while sharing is off', () => {
  /** A saved OAuth relay whose sign-in Cloudflare no longer refreshes: Turn off with sharing off asks for a sign-in. */
  async function offNeedsSignIn(
    opts: {
      fetch?: (api: FakeCloudflare) => typeof fetch;
      writePrivateFile?: PrivateFileWriter;
      recordStates?: boolean;
    } = {},
  ): Promise<Rig> {
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
      ),
      loopbackPort: 0,
      ...opts,
    });
    rig.api.scripts.set(SCRIPT, true);
    rig.sharing.on = false;
    rig.cf.sync();
    expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', setUp: true });
    rig.api.failNextToken('invalid_grant');
    await expect(rig.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', setUp: true, error: SIGN_IN_TO_TURN_OFF });
    expect(rig.api.scripts.has(SCRIPT)).toBe(true);
    return rig;
  }

  /** The relay is deleted and forgotten, and nothing was deployed or connected on the way. */
  function expectTurnedOff(rig: Rig, deletedWith: string): void {
    expect(rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization)).toEqual([
      deletedWith,
    ]);
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
    expect(rig.api.uploads).toEqual([]);
    expect(accountCalls(rig).filter((call) => !call.startsWith('GET ') && !call.startsWith('DELETE '))).toEqual([]);
    expect(rig.dials.count).toBe(0);
    expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', setUp: false, error: null });
  }

  it('finishes the turn off with a browser sign-in: deletes the Worker, forgets the relay, ends both sign-ins, never deploys or connects', async () => {
    const rig = await offNeedsSignIn();
    await rig.cf.signIn();
    rig.cf.sync();
    expect(rig.cf.getState().status).toBe('browser');
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
    expect(await page.text()).toContain('Cloudflare is connected to Portato');
    // The relay is forgotten in two writes, config.json then secrets.json: wait for both.
    await vi.waitFor(() => expectTurnedOff(rig, 'Bearer oauth-access-1'));
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['old-refresh', 'oauth-refresh-1']));
    rig.cf.sync();
    await settle();
    expect(rig.dials.count).toBe(0);
  });

  it('finishes the turn off with an API token, and never saves the token', async () => {
    const rig = await offNeedsSignIn();
    await rig.cf.setUpWithToken('  cf-new-token  ');
    expectTurnedOff(rig, 'Bearer cf-new-token');
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['old-refresh']));
  });

  it('publishes a turn off that removed the relay but not its sign-in from this device as off, from the browser, a token or Turn off, and the cleanup later ends the sign-in', async () => {
    for (const via of ['browser', 'token', 'turn off'] as const) {
      const writes = { failRemoval: false };
      const writePrivateFile: PrivateFileWriter = async (file, content) => {
        if (writes.failRemoval && file.endsWith('secrets.json') && !content.includes('"cloudflare"')) {
          throw new Error('disk full');
        }
        await atomicWritePrivateFile(file, content);
      };
      const rig =
        via === 'turn off'
          ? await startRig({
              seed: seeded(
                { auth: 'oauth' },
                {
                  apiToken: null,
                  oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
                },
              ),
              writePrivateFile,
              recordStates: true,
            })
          : await offNeedsSignIn({ writePrivateFile, recordStates: true });
      rig.api.scripts.set(SCRIPT, true);
      writes.failRemoval = true;
      if (via === 'browser') {
        await rig.cf.signIn();
        expect(rig.published.at(-1)?.status).toBe('browser');
        const state = new URL(rig.opened[0]!).searchParams.get('state')!;
        await (await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`)).text();
      } else if (via === 'token') {
        await expect(rig.cf.setUpWithToken('cf-new-token')).rejects.toThrow('disk full');
      } else {
        await expect(rig.cf.turnOff()).rejects.toThrow('disk full');
      }
      const left = { status: via === 'turn off' ? 'not-set-up' : 'sharing-off', setUp: false, error: null };
      await vi.waitFor(() => expect([via, rig.published.at(-1)]).toMatchObject([via, left]));
      expect([via, rig.cf.getState()]).toMatchObject([via, left]);
      expect([via, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([via, false, null]);
      expect([via, rig.store.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([via, 'old-refresh']);
      expect([via, rig.api.uploads, rig.dials.count]).toEqual([via, [], 0]);
      const signedIn = via === 'browser' ? ['oauth-refresh-1'] : [];
      await vi.waitFor(() => expect([via, revoked(rig)]).toEqual([via, signedIn]));

      writes.failRemoval = false;
      rig.cf.sync();
      await vi.waitFor(() => expect([via, rig.store.getCloudflareSecrets()]).toEqual([via, null]));
      expect([via, revoked(rig)]).toEqual([via, [...signedIn, 'old-refresh']]);
      const off = { status: via === 'turn off' ? 'not-set-up' : 'sharing-off', setUp: false, error: null };
      await vi.waitFor(() => expect([via, rig.published.at(-1)]).toMatchObject([via, off]));
      expect([via, rig.cf.getState()]).toMatchObject([via, off]);
      await rig.cf.dispose();
      expect([via, revoked(rig)]).toEqual([via, [...signedIn, 'old-refresh']]);
    }
  });

  it('with sharing on, a sign-in for that turn off also only turns the relay off', async () => {
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
      ),
    });
    rig.api.scripts.set(SCRIPT, true);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    rig.api.failNextToken('invalid_grant');
    await expect(rig.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_TURN_OFF });

    await rig.cf.setUpWithToken('cf-new-token');
    expect(rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization)).toEqual([
      'Bearer cf-new-token',
    ]);
    expect(rig.api.uploads).toEqual([]);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
    await vi.waitFor(() => expect(rig.relay.socketCount('host')).toBe(0));
  });

  it('keeps the relay and asks again when the sign-in cannot see its account, and Cancel keeps the ask', async () => {
    const bob = createFakeCloudflare({ id: 'bob0123', name: "Bob's account" });
    const rig = await offNeedsSignIn({
      fetch: (alice) => (input, init) =>
        ((init?.headers as Record<string, string> | undefined)?.Authorization === 'Bearer oauth-access-1'
          ? bob
          : alice
        ).fetch(input, init),
    });
    await browserSignIn(rig);
    await vi.waitFor(() =>
      expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_ALICE }),
    );
    expect(rig.api.calls.concat(bob.calls).some((call) => call.method === 'DELETE')).toBe(false);
    expect(rig.api.scripts.has(SCRIPT)).toBe(true);
    expect(rig.store.getCloudflareConfig()).not.toBeNull();
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));

    await rig.cf.signIn();
    expect(rig.cf.getState().status).toBe('browser');
    rig.cf.cancel();
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_ALICE });
    expect(rig.dials.count).toBe(0);
    expect(rig.api.uploads).toEqual([]);
  });

  /**
   * A relay of an older version whose turn off with sharing off asks for a sign-in: its saved sign-in cannot be
   * refreshed, or its saved API token is refused the delete but could still update the Worker.
   */
  async function olderOffNeedsSignIn(
    saved: 'unusable' | 'refused',
    opts: { fetch?: (api: FakeCloudflare) => typeof fetch; startLoopback?: typeof startCloudflareLoopback } = {},
  ): Promise<Rig> {
    const rig = await startRig({
      seed: seeded(
        { auth: saved === 'unusable' ? 'oauth' : 'token', deployedVersion: 'older' },
        saved === 'unusable'
          ? { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: null, expiresAt: NOW + 30_000 } }
          : {},
      ),
      loopbackPort: 0,
      ...opts,
    });
    rig.api.scripts.set(SCRIPT, true);
    rig.sharing.on = false;
    rig.cf.sync();
    if (saved === 'refused') rig.api.failNext('DELETE /accounts/', 401, [10000]);
    await expect(rig.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_TURN_OFF });
    return rig;
  }

  it('a sign-in for that turn off still finishes it when sharing comes back on while the browser is open: no redeploy of the older relay', async () => {
    for (const saved of ['unusable', 'refused'] as const) {
      const rig = await olderOffNeedsSignIn(saved);
      await rig.cf.signIn();
      rig.sharing.on = true;
      rig.cf.sync();
      await settle();
      expect([saved, rig.cf.getState().status, rig.api.uploads]).toEqual([saved, 'browser', []]);

      const state = new URL(rig.opened[0]!).searchParams.get('state')!;
      const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
      expect(await page.text()).toContain('Cloudflare is connected to Portato');
      await vi.waitFor(() => expect([saved, rig.store.getCloudflareSecrets()]).toEqual([saved, null]));
      const deletes = rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization);
      expect([saved, deletes]).toEqual([
        saved,
        saved === 'refused' ? ['Bearer cf-api-token', 'Bearer oauth-access-1'] : ['Bearer oauth-access-1'],
      ]);
      expect([saved, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig(), rig.api.uploads]).toEqual([
        saved,
        false,
        null,
        [],
      ]);
      expect([saved, rig.cf.getState()]).toMatchObject([saved, { status: 'not-set-up', setUp: false, error: null }]);
      await vi.waitFor(() =>
        expect([saved, revoked(rig)]).toEqual([
          saved,
          saved === 'refused' ? ['oauth-refresh-1'] : ['old-access', 'oauth-refresh-1'],
        ]),
      );
    }
  });

  it('redeploys the older relay, with no further sync, once a sign-in for its turn off ends without turning it off while sharing is back on', async () => {
    for (const end of ['cancel', 'timeout', 'denied', 'exchange fails', 'other account'] as const) {
      const bob = createFakeCloudflare({ id: 'bob0123', name: "Bob's account" });
      const toBob: (api: FakeCloudflare) => typeof fetch = (alice) => (input, init) =>
        ((init?.headers as Record<string, string> | undefined)?.Authorization === 'Bearer oauth-access-1'
          ? bob
          : alice
        ).fetch(input, init);
      const rig = await olderOffNeedsSignIn('refused', end === 'other account' ? { fetch: toBob } : {});
      if (end === 'timeout') vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      await rig.cf.signIn();
      rig.sharing.on = true;
      rig.cf.sync();
      await settle();
      expect([end, rig.cf.getState().status, rig.api.uploads]).toEqual([end, 'browser', []]);

      const state = new URL(rig.opened[0]!).searchParams.get('state')!;
      if (end === 'cancel') rig.cf.cancel();
      if (end === 'timeout') {
        vi.advanceTimersByTime(BROWSER_WAIT_MS);
        vi.useRealTimers();
      }
      if (end === 'denied') await (await fetch(`${callbackOf(rig)}?error=access_denied&state=${state}`)).text();
      if (end === 'exchange fails') rig.api.failNextToken('invalid_grant');
      if (end === 'exchange fails' || end === 'other account') {
        await (await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`)).text();
      }

      await vi.waitFor(() =>
        expect([end, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([end, RELAY_VERSION]),
      );
      expect([end, rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration])]).toEqual([
        end,
        [[SCRIPT, false]],
      ]);
      expect([end, rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization)]).toEqual(
        [end, ['Bearer cf-api-token']],
      );
      expect([end, bob.calls.some((call) => call.method === 'DELETE'), rig.api.scripts.has(SCRIPT)]).toEqual([
        end,
        false,
        true,
      ]);
      expect([end, rig.cf.getState().error]).toEqual([end, null]);
      expect(['connecting', 'warming', 'ready']).toContain(rig.cf.getState().status);
    }
  });

  it('holds the older relay redeploy while a sign-in for its turn off binds its listener: the browser opens once it binds and the turn off finishes; a failed bind runs the held redeploy', async () => {
    for (const bind of ['binds', 'fails'] as const) {
      const loop = loopbacks();
      const failing: { fail: ((err: Error) => void) | null } = { fail: null };
      const start: typeof startCloudflareLoopback =
        bind === 'binds'
          ? loop.start
          : () =>
              new Promise<CloudflareLoopback>((_, reject) => {
                failing.fail = reject;
              });
      const rig = await olderOffNeedsSignIn('refused', { startLoopback: start });
      const held = bind === 'binds' ? loop.holdNext() : null;
      const signIn = rig.cf.signIn();
      if (held !== null) await held.reached;
      else await vi.waitFor(() => expect(failing.fail).not.toBeNull());
      rig.sharing.on = true;
      rig.cf.sync();
      await settle();
      await settle();
      const uploads = (): unknown[] => rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration]);
      expect([bind, uploads()]).toEqual([bind, []]);

      if (held === null) {
        failing.fail!(new Error('address in use'));
        await expect(signIn).rejects.toThrow('address in use');
        await vi.waitFor(() =>
          expect([bind, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([bind, RELAY_VERSION]),
        );
        expect([bind, uploads(), rig.api.scripts.has(SCRIPT), rig.opened]).toEqual([bind, [[SCRIPT, false]], true, []]);
        await rig.cf.dispose();
        continue;
      }
      held.release();
      await signIn;
      expect([bind, rig.opened.length, rig.cf.getState().status, uploads()]).toEqual([bind, 1, 'browser', []]);
      const state = new URL(rig.opened[0]!).searchParams.get('state')!;
      const page = await fetch(`${callbackOf(rig)}?code=the-code&state=${state}`);
      expect(await page.text()).toContain('Cloudflare is connected to Portato');
      await vi.waitFor(() => expect([bind, rig.store.getCloudflareSecrets()]).toEqual([bind, null]));
      await settle();
      const deletes = rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization);
      expect([bind, deletes]).toEqual([bind, ['Bearer cf-api-token', 'Bearer oauth-access-1']]);
      expect([bind, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig(), uploads()]).toEqual([
        bind,
        false,
        null,
        [],
      ]);
      expect([bind, rig.cf.getState()]).toMatchObject([bind, { status: 'not-set-up', setUp: false, error: null }]);
      await rig.cf.dispose();
    }
  });

  it('redeploys the older relay once when sharing comes back on while a sign-in for its turn off looks up the account or deletes, and Cloudflare refuses the delete; never when it deletes', async () => {
    for (const held of ['lookup', 'delete'] as const) {
      for (const answer of ['refused', 'deleted'] as const) {
        const label = `${held}, ${answer}`;
        const rig = await olderOffNeedsSignIn('refused');
        const hold = rig.api.holdNext(held === 'lookup' ? 'GET /accounts?' : 'DELETE /accounts/');
        cleanups.push(() => hold.release());
        if (answer === 'refused') rig.api.failNext('DELETE /accounts/', 500, []);
        await browserSignIn(rig);
        await hold.reached;
        rig.sharing.on = true;
        rig.cf.sync();
        await settle();
        expect([label, rig.api.uploads]).toEqual([label, []]);
        hold.release();

        const deletes = ['Bearer cf-api-token', 'Bearer oauth-access-1'];
        if (answer === 'refused') {
          await vi.waitFor(() =>
            expect([label, rig.store.getCloudflareConfig()?.deployedVersion]).toEqual([label, RELAY_VERSION]),
          );
          expect([label, rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration])]).toEqual([
            label,
            [[SCRIPT, false]],
          ]);
          expect([label, rig.api.scripts.has(SCRIPT)]).toEqual([label, true]);
          expect([label, rig.cf.getState().error]).toEqual([label, null]);
          expect(['connecting', 'warming', 'ready']).toContain(rig.cf.getState().status);
        } else {
          await vi.waitFor(() => expect([label, rig.store.getCloudflareSecrets()]).toEqual([label, null]));
          await settle();
          expect([label, rig.store.getCloudflareConfig(), rig.api.uploads]).toEqual([label, null, []]);
          expect([label, rig.cf.getState()]).toMatchObject([label, { status: 'not-set-up', error: null }]);
        }
        expect([
          label,
          rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization),
        ]).toEqual([label, deletes]);
        await vi.waitFor(() => expect([label, revoked(rig)]).toEqual([label, ['oauth-refresh-1']]));
        await rig.cf.dispose();
      }
    }
  });

  it('on quit while a sign-in for that turn off looks for the relay account: sends no delete, keeps the relay, and ends the new sign-in before the drain resolves', async () => {
    for (const quit of ['beginQuit', 'dispose'] as const) {
      const rig = await offNeedsSignIn();
      const config = rig.store.getCloudflareConfig();
      const secrets = rig.store.getCloudflareSecrets();
      const lookup = rig.api.holdNext('GET /accounts?');
      cleanups.push(() => lookup.release());
      await browserSignIn(rig);
      await lookup.reached;
      const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
      cleanups.push(() => revoke.release());
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      if (quit === 'beginQuit') {
        rig.cf.beginQuit();
        await settle();
        expect([quit, revoked(rig)]).toEqual([quit, ['oauth-refresh-1']]);
      }
      let done = false;
      const drained = rig.cf.dispose().then(() => {
        done = true;
      });
      await settle();
      expect([quit, revoked(rig), done]).toEqual([quit, ['oauth-refresh-1'], false]);
      revoke.release();
      await drained;
      lookup.release();
      await settle();
      vi.useRealTimers();
      expect([quit, rig.api.calls.filter((call) => call.method === 'DELETE')]).toEqual([quit, []]);
      expect([quit, rig.api.scripts.has(SCRIPT)]).toEqual([quit, true]);
      expect([quit, rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([
        quit,
        config,
        secrets,
      ]);
      expect([quit, revoked(rig)]).toEqual([quit, ['oauth-refresh-1']]);
    }
  });

  it('still refuses a setup sign-in while sharing is off: no relay, or a relay whose turn off waits for nothing', async () => {
    const none = await startRig({ loopbackPort: 0 });
    none.sharing.on = false;
    await expect(none.cf.signIn()).rejects.toThrow(SHARING_OFF_TEXT);
    await expect(none.cf.setUpWithToken('cf-api-token')).rejects.toThrow(SHARING_OFF_TEXT);

    const redeploy = await startRig({
      seed: seeded(
        { auth: 'oauth', deployedVersion: 'older' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: null, expiresAt: NOW + 30_000 } },
      ),
      loopbackPort: 0,
    });
    redeploy.cf.sync();
    await vi.waitFor(() => expect(redeploy.cf.getState().status).toBe('needs-sign-in'));
    redeploy.sharing.on = false;
    redeploy.cf.sync();
    expect(redeploy.cf.getState()).toMatchObject({ status: 'sharing-off', setUp: true });
    await expect(redeploy.cf.signIn()).rejects.toThrow(SHARING_OFF_TEXT);
    await expect(redeploy.cf.setUpWithToken('cf-api-token')).rejects.toThrow(SHARING_OFF_TEXT);

    expect(none.opened.concat(redeploy.opened)).toEqual([]);
    expect(none.api.calls.concat(redeploy.api.calls)).toEqual([]);
  });

  /**
   * A Turn off whose delete Cloudflare refused asks for a sign-in; the user keeps the relay and shares again, and the
   * redeploy Cloudflare refuses then asks for a sign-in to update the relay.
   */
  async function offGivenUpThenRedeployRefused(auth: 'token' | 'oauth'): Promise<Rig> {
    const rig = await startRig({
      seed: seeded(
        { auth, deployedVersion: 'older' },
        auth === 'oauth'
          ? {
              apiToken: null,
              oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
            }
          : {},
      ),
      loopbackPort: 0,
    });
    rig.api.scripts.set(SCRIPT, true);
    rig.sharing.on = false;
    rig.cf.sync();
    rig.api.failNext('DELETE /accounts/', 401, [10000]);
    await expect(rig.cf.turnOff()).rejects.toThrow(SIGN_IN_TO_TURN_OFF);
    expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_TURN_OFF });

    rig.sharing.on = true;
    rig.api.failNext('GET /accounts?', 401, [10000]);
    rig.cf.sync();
    await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: null }));
    return rig;
  }

  /** The new sign-in redeployed into the kept Worker, and the one delete is the refused one. */
  async function expectUpdated(rig: Rig, refusedDelete: string): Promise<void> {
    await vi.waitFor(() => expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION));
    expect(rig.api.calls.filter((call) => call.method === 'DELETE').map((call) => call.authorization)).toEqual([
      refusedDelete,
    ]);
    expect(rig.api.scripts.has(SCRIPT)).toBe(true);
    expect(rig.api.uploads.map((upload) => [upload.scriptName, upload.withMigration])).toEqual([[SCRIPT, false]]);
  }

  it('a sign-in that a refused redeploy asked for after a given-up Turn off updates the relay and never deletes it', async () => {
    const token = await offGivenUpThenRedeployRefused('token');
    await token.cf.setUpWithToken('cf-new-token');
    await expectUpdated(token, 'Bearer cf-api-token');
    expect(token.store.getCloudflareSecrets()?.apiToken).toBe('cf-new-token');

    const browser = await offGivenUpThenRedeployRefused('oauth');
    await browserSignIn(browser);
    await expectUpdated(browser, 'Bearer old-access');
    expect(browser.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');

    const off = await offGivenUpThenRedeployRefused('token');
    off.sharing.on = false;
    off.cf.sync();
    expect(off.cf.getState()).toMatchObject({ status: 'sharing-off', setUp: true });
    await expect(off.cf.setUpWithToken('cf-new-token')).rejects.toThrow(SHARING_OFF_TEXT);
    expect(off.api.calls.filter((call) => call.method === 'DELETE')).toHaveLength(1);
    expect(off.api.scripts.has(SCRIPT)).toBe(true);
  });
});

describe('Cloudflare account picker', () => {
  const OTHER = { id: 'acc-other', name: 'Other team' };

  it('pauses a first setup whose sign-in reaches two accounts before any call into one, and deploys into the pick', async () => {
    const rig = await startRig();
    rig.api.moreAccounts = [OTHER];
    await rig.cf.setUpWithToken('cf-api-token');
    expect(rig.cf.getState()).toMatchObject({
      status: 'pick-account',
      setUp: false,
      progress: null,
      error: null,
      accounts: [OTHER, FAKE_ACCOUNT],
    });
    expect(accountCalls(rig)).toEqual([]);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();

    await rig.cf.pickAccount(FAKE_ACCOUNT.id);
    expect(rig.api.uploads.map((upload) => upload.scriptName)).toEqual([SCRIPT]);
    expect(rig.store.getCloudflareConfig()).toMatchObject({
      accountId: FAKE_ACCOUNT.id,
      accountName: FAKE_ACCOUNT.name,
      auth: 'token',
    });
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('cf-api-token');
    expect(rig.cf.getState().accounts).toEqual([]);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
  });

  it('turns down a pick of an account it did not list, or with nothing to pick, and changes nothing', async () => {
    const rig = await startRig();
    await expect(rig.cf.pickAccount(FAKE_ACCOUNT.id)).rejects.toThrow(NOT_PICKING_TEXT);
    rig.api.moreAccounts = [OTHER];
    await rig.cf.setUpWithToken('cf-api-token');
    const before = rig.cf.getState();
    const calls = rig.api.calls.length;
    await expect(rig.cf.pickAccount('acc-unknown')).rejects.toThrow(UNKNOWN_ACCOUNT_TEXT);
    expect(rig.cf.getState()).toEqual(before);
    expect(rig.api.calls).toHaveLength(calls);
    expect(rig.store.getCloudflareConfig()).toBeNull();
  });

  it('lists the accounts of every page, and deploys into one past the first page', async () => {
    const rig = await startRig();
    rig.api.moreAccounts = Array.from({ length: 60 }, (_, i) => ({ id: `other${i}`, name: `Other ${i}` }));
    await rig.cf.setUpWithToken('cf-api-token');
    expect(rig.api.calls.map((call) => call.path)).toEqual([
      '/accounts?page=1&per_page=50',
      '/accounts?page=2&per_page=50',
    ]);
    expect(rig.cf.getState().accounts).toEqual([...rig.api.moreAccounts, FAKE_ACCOUNT]);
    await rig.cf.pickAccount(FAKE_ACCOUNT.id);
    expect(rig.store.getCloudflareConfig()?.accountId).toBe(FAKE_ACCOUNT.id);
  });

  it('never asks for an account when a relay exists: it keeps to the saved one', async () => {
    const rig = await startRig({ seed: seeded({ deployedVersion: 'older' }) });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.moreAccounts = [OTHER];
    await rig.cf.setUpWithToken('cf-api-token');
    expect(rig.api.uploads.map((upload) => upload.scriptName)).toEqual([SCRIPT]);
    expect(rig.store.getCloudflareConfig()).toMatchObject({
      accountId: FAKE_ACCOUNT.id,
      deployedVersion: RELAY_VERSION,
    });
    await expect(rig.cf.pickAccount(OTHER.id)).rejects.toThrow(NOT_PICKING_TEXT);
  });

  it('Cancel while picking forgets the browser sign-in and ends it once, with nothing saved', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    rig.api.moreAccounts = [OTHER];
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('pick-account'));
    expect(revoked(rig)).toEqual([]);

    rig.cf.cancel();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null, accounts: [] });
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    await expect(rig.cf.pickAccount(FAKE_ACCOUNT.id)).rejects.toThrow(NOT_PICKING_TEXT);
    expect(accountCalls(rig)).toEqual([]);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
  });

  it('Cancel after the pick, while it deploys, ends the browser sign-in once with nothing saved', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    rig.api.moreAccounts = [OTHER];
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('pick-account'));
    const subdomain = rig.api.holdNext(`GET /accounts/${FAKE_ACCOUNT.id}/workers/subdomain`);
    const pick = rig.cf.pickAccount(FAKE_ACCOUNT.id);
    await subdomain.reached;
    expect(rig.cf.getState().status).toBe('deploying');

    rig.cf.cancel();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null, accounts: [] });
    subdomain.release();
    await pick;
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    expect(rig.api.uploads).toEqual([]);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.store.getCloudflareSecrets()).toBeNull();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null, accounts: [] });
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
  });

  it('drops the pick and ends the browser sign-in once when sharing turns off while it waits', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    rig.api.moreAccounts = [OTHER];
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('pick-account'));

    rig.sharing.on = false;
    rig.cf.sync();
    expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', accounts: [] });
    await expect(rig.cf.pickAccount(FAKE_ACCOUNT.id)).rejects.toThrow(SHARING_OFF_TEXT);
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    expect(accountCalls(rig)).toEqual([]);
    expect(rig.api.uploads).toEqual([]);
    expect(rig.store.getCloudflareConfig()).toBeNull();

    rig.sharing.on = true;
    rig.cf.sync();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', accounts: [] });
    await expect(rig.cf.pickAccount(FAKE_ACCOUNT.id)).rejects.toThrow(NOT_PICKING_TEXT);
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
  });

  it('stops a first setup when sharing turns off while the accounts load: no picker, and the sign-in ends once', async () => {
    for (const told of ['sync', 'not yet'] as const) {
      const rig = await startRig({ loopbackPort: 0 });
      rig.api.moreAccounts = [OTHER];
      const listing = rig.api.holdNext('GET /accounts?');
      await browserSignIn(rig);
      await listing.reached;

      rig.sharing.on = false;
      if (told === 'sync') {
        rig.cf.sync();
        expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', accounts: [] });
      }
      listing.release();
      await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
      expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', error: null, accounts: [] });
      expect(accountCalls(rig)).toEqual([]);
      expect(rig.store.getCloudflareSecrets()).toBeNull();

      rig.sharing.on = true;
      rig.cf.sync();
      expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null, accounts: [] });
      await expect(rig.cf.pickAccount(OTHER.id)).rejects.toThrow(NOT_PICKING_TEXT);
      expect(revoked(rig)).toEqual(['oauth-refresh-1']);
    }
  });

  it('stops a one-account setup when sharing turns off before it writes into the account', async () => {
    for (const told of ['sync', 'not yet'] as const) {
      const rig = await startRig({ loopbackPort: 0 });
      const subdomain = `GET /accounts/${FAKE_ACCOUNT.id}/workers/subdomain`;
      const lookup = rig.api.holdNext(subdomain);
      await browserSignIn(rig);
      await lookup.reached;

      rig.sharing.on = false;
      if (told === 'sync') rig.cf.sync();
      lookup.release();
      await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
      expect(accountCalls(rig)).toEqual([subdomain]);
      expect(rig.api.uploads).toEqual([]);
      expect(rig.store.getCloudflareConfig()).toBeNull();
      expect(rig.store.getCloudflareSecrets()).toBeNull();
      expect(rig.cf.getState()).toMatchObject({ status: 'sharing-off', error: null });
    }
  });

  it('ends the browser sign-in once when Portato quits while it waits for a pick', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    rig.api.moreAccounts = [OTHER];
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('pick-account'));
    void rig.cf.dispose();
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    expect(rig.store.getCloudflareSecrets()).toBeNull();
  });

  /**
   * A relay whose saved token Cloudflare refuses, and a browser sign-in held after its upload failed. Cloudflare also
   * refuses the sign-in's first access token once `clock` passes its end.
   */
  async function heldSignIn(clock = { t: NOW }): Promise<{ rig: Rig }> {
    const rig = await startRig({
      seed: seeded({ deployedVersion: 'older' }),
      loopbackPort: 0,
      now: () => clock.t,
      fetch: (api) => (input, init) => {
        const auth = (init?.headers as Record<string, string> | undefined)?.Authorization;
        const expired = auth === 'Bearer oauth-access-1' && clock.t >= NOW + 3_600_000;
        if (auth === 'Bearer cf-api-token' || expired) api.failNext('', 401, [10000]);
        return api.fetch(input, init);
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('cf-api-token');
    expect(revoked(rig)).toEqual([]);
    return { rig };
  }

  it('turns off with the held sign-in, then ends it once', async () => {
    const { rig } = await heldSignIn();
    await rig.cf.turnOff();
    const deletes = rig.api.calls.filter((call) => call.method === 'DELETE');
    expect(deletes.map((call) => call.authorization)).toEqual(['Bearer oauth-access-1']);
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
  });

  it('turns off with a held sign-in past its end: refreshes it, deletes with the new token, then ends it once', async () => {
    const clock = { t: NOW };
    const { rig } = await heldSignIn(clock);
    clock.t = NOW + 2 * 3_600_000;
    rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
    await rig.cf.turnOff();
    const refresh = rig.api.calls.filter((call) => call.form?.get('grant_type') === 'refresh_token');
    expect(refresh.map((call) => call.form?.get('refresh_token'))).toEqual(['oauth-refresh-1']);
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-2']));
    expect(deletesThenRevokes(rig)).toEqual(['Bearer oauth-access-2', 'revoke']);
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
  });

  it('on quit while turn off refreshes the held sign-in, sends no delete, keeps the relay, and ends the new tokens once before the drain resolves', async () => {
    const clock = { t: NOW };
    const { rig } = await heldSignIn(clock);
    clock.t = NOW + 2 * 3_600_000;
    rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
    const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    cleanups.push(() => refresh.release());
    const off = rig.cf.turnOff().then(
      () => 'off',
      (err: Error) => err.message,
    );
    await refresh.reached;
    const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
    cleanups.push(() => revoke.release());
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let done = false;
    const drained = rig.cf.dispose().then(() => {
      done = true;
    });
    expect(revoked(rig)).toEqual([]);
    refresh.release();
    await Promise.race([revoke.reached, drained]);
    expect(deletesThenRevokes(rig)).toEqual(['revoke']);
    await vi.advanceTimersByTimeAsync(0);
    expect(done).toBe(false);
    revoke.release();
    await drained;
    expect(await off).toBe('cancelled');
    vi.useRealTimers();
    expect(revoked(rig)).toEqual(['oauth-refresh-2']);
    expect(rig.api.scripts.has(SCRIPT)).toBe(true);
    expect(rig.store.getCloudflareConfig()).toMatchObject({ scriptName: SCRIPT });
  });

  it('once quit begins, before dispose, turn off sends no delete when the refresh of a held or saved sign-in answers', async () => {
    for (const via of ['held', 'saved'] as const) {
      const clock = { t: NOW };
      const rig =
        via === 'held'
          ? (await heldSignIn(clock)).rig
          : await startRig({
              seed: seeded(
                { auth: 'oauth' },
                {
                  apiToken: null,
                  oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 },
                },
              ),
              now: () => clock.t,
            });
      clock.t = via === 'held' ? NOW + 2 * 3_600_000 : NOW;
      rig.api.scripts.set(SCRIPT, true);
      rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
      const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
      cleanups.push(() => refresh.release());
      const off = rig.cf.turnOff().then(
        () => 'off',
        (err: Error) => err.message,
      );
      await refresh.reached;
      rig.cf.beginQuit();
      refresh.release();
      expect([via, await off]).toEqual([via, 'cancelled']);
      await settle();
      expect([via, rig.api.calls.filter((call) => call.method === 'DELETE')]).toEqual([via, []]);
      expect([via, rig.api.scripts.has(SCRIPT)]).toEqual([via, true]);
      expect([via, rig.store.getCloudflareConfig()]).toMatchObject([via, { scriptName: SCRIPT }]);
      await rig.cf.dispose();
      expect([via, revoked(rig)]).toEqual([via, via === 'held' ? ['oauth-refresh-2'] : []]);
      if (via === 'saved') expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-2');
    }
  });

  it('once quit begins, turn off whose held refresh fails does not refresh the saved sign-in it can no longer delete with', async () => {
    const clock = { t: NOW };
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        {
          apiToken: null,
          oauth: { accessToken: 'saved-access', refreshToken: 'saved-refresh', expiresAt: NOW + 3_600_000 },
        },
      ),
      loopbackPort: 0,
      now: () => clock.t,
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));
    clock.t = NOW + 2 * 3_600_000;
    rig.api.tokens = { access_token: 'saved-access-2', refresh_token: 'saved-refresh-2', expires_in: 3600 };
    const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    cleanups.push(() => refresh.release());
    const off = rig.cf.turnOff().then(
      () => 'off',
      (err: Error) => err.message,
    );
    await refresh.reached;
    rig.cf.beginQuit();
    rig.api.failNextToken('server_error');
    refresh.release();
    expect(await off).toBe('cancelled');
    await settle();
    const tokenCalls = rig.api.calls.filter((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT);
    expect(tokenCalls.map((call) => call.form?.get('refresh_token') ?? call.form?.get('grant_type'))).toEqual([
      'authorization_code',
      'oauth-refresh-1',
    ]);
    expect(rig.api.calls.filter((call) => call.method === 'DELETE')).toEqual([]);
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('saved-refresh');
    expect(rig.store.getCloudflareConfig()).toMatchObject({ scriptName: SCRIPT });
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
  });

  it('on quit after turn off sent its delete, waits for the revoke it ends with, saved or held, at most ROTATION_DRAIN_MS', async () => {
    for (const ending of ['saved', 'held'] as const) {
      const rig =
        ending === 'held'
          ? (await heldSignIn()).rig
          : await startRig({
              seed: seeded(
                { auth: 'oauth' },
                {
                  apiToken: null,
                  oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
                },
              ),
            });
      rig.api.scripts.set(SCRIPT, true);
      const remove = rig.api.holdNext('DELETE ');
      cleanups.push(() => remove.release());
      const off = rig.cf.turnOff();
      await remove.reached;
      const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
      cleanups.push(() => revoke.release());
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      let done = false;
      const drained = rig.cf.dispose().then(() => {
        done = true;
      });
      await vi.advanceTimersByTimeAsync(6_000);
      remove.release();
      await revoke.reached;
      await settle();
      expect([ending, done, rig.store.getCloudflareConfig()]).toEqual([ending, false, null]);
      await vi.advanceTimersByTimeAsync(ROTATION_DRAIN_MS - 6_001);
      expect([ending, done]).toEqual([ending, false]);
      await vi.advanceTimersByTimeAsync(1);
      expect([ending, done]).toEqual([ending, true]);
      revoke.release();
      await drained;
      await off;
      vi.useRealTimers();
      expect([ending, revoked(rig)]).toEqual([ending, [ending === 'held' ? 'oauth-refresh-1' : 'old-refresh']]);
    }
  });

  it('turns off with the saved sign-in when Cloudflare refuses the held one, then ends the held one once', async () => {
    const rig = await startRig({ seed: seeded(), loopbackPort: 0 });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));

    rig.api.failNext('DELETE ', 403, [10000]);
    await rig.cf.turnOff();
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    expect(deletesThenRevokes(rig)).toEqual(['Bearer oauth-access-1', 'Bearer cf-api-token', 'revoke']);
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
  });

  it('a new sign-in ends the held one once, and never the saved one', async () => {
    const { rig } = await heldSignIn();
    await rig.cf.signIn();
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('cf-api-token');
    rig.cf.cancel();
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
  });

  it('refreshes a held sign-in past its end before Try again or the redeploy, and saves the new tokens', async () => {
    for (const resume of ['retry', 'redeploy'] as const) {
      const clock = { t: NOW };
      const { rig } = await heldSignIn(clock);
      clock.t = NOW + 2 * 3_600_000;
      rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
      if (resume === 'retry') await rig.cf.retry();
      else rig.cf.sync();
      await vi.waitFor(() => expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION));
      const refresh = rig.api.calls.filter((call) => call.form?.get('grant_type') === 'refresh_token');
      expect(refresh.map((call) => call.form?.get('refresh_token'))).toEqual(['oauth-refresh-1']);
      expect(rig.store.getCloudflareSecrets()?.oauth).toEqual({
        accessToken: 'oauth-access-2',
        refreshToken: 'oauth-refresh-2',
        expiresAt: clock.t + 3_600_000,
      });
      expect(revoked(rig)).toEqual([]);
    }
  });

  it('refreshes the held sign-in when the pick comes after its end, and deploys with the new tokens', async () => {
    const clock = { t: NOW };
    const rig = await startRig({
      loopbackPort: 0,
      now: () => clock.t,
      fetch: (api) => (input, init) => {
        const auth = (init?.headers as Record<string, string> | undefined)?.Authorization;
        if (auth === 'Bearer oauth-access-1' && clock.t >= NOW + 3_600_000) api.failNext('', 401, [10000]);
        return api.fetch(input, init);
      },
    });
    rig.api.moreAccounts = [OTHER];
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('pick-account'));
    clock.t = NOW + 2 * 3_600_000;
    rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };

    await rig.cf.pickAccount(FAKE_ACCOUNT.id);
    const grants = rig.api.calls.filter((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT);
    expect(grants.map((call) => call.form?.get('grant_type'))).toEqual(['authorization_code', 'refresh_token']);
    expect(grants[1]?.form?.get('refresh_token')).toBe('oauth-refresh-1');
    expect(rig.store.getCloudflareSecrets()?.oauth).toEqual({
      accessToken: 'oauth-access-2',
      refreshToken: 'oauth-refresh-2',
      expiresAt: clock.t + 3_600_000,
    });
    const scoped = rig.api.calls.filter((call) => call.path.startsWith('/accounts/'));
    expect(scoped.length).toBeGreaterThan(0);
    expect(scoped.every((call) => call.authorization === 'Bearer oauth-access-2')).toBe(true);
    expect(revoked(rig)).toEqual([]);
  });
});

describe('Cloudflare sign-in that is never saved', () => {
  const OTHER = { id: 'acc-other', name: 'Other team' };

  it('ends a browser sign-in Cloudflare refuses, or one that cannot see the relay account, and never the saved one', async () => {
    const first = await startRig({ loopbackPort: 0 });
    first.api.failNext('GET /accounts?', 403, [10000]);
    await browserSignIn(first);
    await vi.waitFor(() => expect(first.cf.getState()).toMatchObject({ status: 'error', setUp: false }));
    await vi.waitFor(() => expect(revoked(first)).toEqual(['oauth-refresh-1']));

    const bob = createFakeCloudflare({ id: 'acc4567', name: "Bob's account" });
    const seed = seeded();
    const rig = await startRig({ seed, loopbackPort: 0, fetch: bobTokenTo(bob) });
    rig.api.tokens = { access_token: 'bob-token', refresh_token: 'bob-refresh', expires_in: 3600 };
    await browserSignIn(rig);
    await vi.waitFor(() =>
      expect(rig.cf.getState()).toMatchObject({ status: 'needs-sign-in', error: SIGN_IN_TO_ALICE }),
    );
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['bob-refresh']));
    expect(rig.store.getCloudflareSecrets()).toEqual(seed.secrets);
  });

  it('ends a browser sign-in once on Cancel or quit while the accounts are listed', async () => {
    for (const stop of ['cancel', 'quit'] as const) {
      const rig = await startRig({ loopbackPort: 0 });
      rig.api.moreAccounts = [OTHER];
      const listing = rig.api.holdNext('GET /accounts?');
      await browserSignIn(rig);
      await listing.reached;
      expect(rig.cf.getState().status).toBe('deploying');
      if (stop === 'cancel') {
        rig.cf.cancel();
        expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null });
      } else {
        void rig.cf.dispose();
      }
      listing.release();
      await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
      expect(accountCalls(rig)).toEqual([]);
      expect(rig.store.getCloudflareSecrets()).toBeNull();
      expect(revoked(rig)).toEqual(['oauth-refresh-1']);
    }
  });

  it('ends a new sign-in the relay account lookup never reached, so turn off deletes with the saved one', async () => {
    const rig = await startRig({ seed: seeded(), loopbackPort: 0 });
    rig.api.scripts.set(SCRIPT, true);
    rig.api.dropNext('GET /accounts?');
    await browserSignIn(rig);
    await vi.waitFor(() =>
      expect(rig.cf.getState()).toMatchObject({ status: 'error', error: 'Portato could not reach Cloudflare.' }),
    );
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));

    await rig.cf.turnOff();
    const deletes = rig.api.calls.filter((call) => call.method === 'DELETE');
    expect(deletes.map((call) => call.authorization)).toEqual(['Bearer cf-api-token']);
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
  });

  it('ends the sign-in whose token exchange answers after Cancel', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    await rig.cf.setUp();
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    const exchange = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const page = fetch(`${callbackOf(rig)}?code=the-code&state=${state}`).then(
      (res) => res.text(),
      () => 'cut',
    );
    await exchange.reached;
    rig.cf.cancel();
    expect(await page).toBe('cut');
    exchange.release();
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null });
    expect(rig.api.calls.filter((call) => call.path.startsWith('/accounts'))).toEqual([]);
  });

  it('on quit, waits for the revoke of a held sign-in to be answered, or for the drain limit', async () => {
    for (const answered of [true, false]) {
      const rig = await startRig({ loopbackPort: 0 });
      rig.api.moreAccounts = [OTHER];
      await browserSignIn(rig);
      await vi.waitFor(() => expect(rig.cf.getState().status).toBe('pick-account'));
      const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      let done = false;
      const drained = rig.cf.dispose().then(() => {
        done = true;
      });
      await revoke.reached;
      await vi.advanceTimersByTimeAsync(DISPOSE_DRAIN_MS - 1);
      expect(done).toBe(false);
      if (answered) revoke.release();
      else await vi.advanceTimersByTimeAsync(1);
      await drained;
      vi.useRealTimers();
      expect(revoked(rig)).toEqual(['oauth-refresh-1']);
    }
  });

  it('on quit while the new sign-in is saved, keeps it, and waits for the save and the revoke of the one it replaces', async () => {
    const writes: { hold: Promise<void> | null; reached: () => void } = { hold: null, reached: () => {} };
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        {
          apiToken: null,
          oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
        },
      ),
      loopbackPort: 0,
      writePrivateFile: async (file, content) => {
        if (writes.hold !== null && file.endsWith('secrets.json')) {
          writes.reached();
          await writes.hold;
        }
        await atomicWritePrivateFile(file, content);
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    let release!: () => void;
    writes.hold = new Promise<void>((resolve) => (release = resolve));
    cleanups.push(() => release());
    const reached = new Promise<void>((resolve) => (writes.reached = resolve));
    await browserSignIn(rig);
    await reached;

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let done = false;
    const drained = rig.cf.dispose().then(() => {
      done = true;
    });
    await vi.advanceTimersByTimeAsync(DISPOSE_DRAIN_MS - 1);
    expect(done).toBe(false);
    expect(revoked(rig)).toEqual([]);
    const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
    writes.hold = null;
    release();
    await revoke.reached;
    await vi.advanceTimersByTimeAsync(0);
    expect(done).toBe(false);
    revoke.release();
    await drained;
    vi.useRealTimers();
    expect(revoked(rig)).toEqual(['old-refresh']);
    await rig.store.flush();
    const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
    expect(reopened.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');
  });

  it('ends a first setup sign-in once when its secrets write fails, also on quit while the write runs, before the drain resolves', async () => {
    for (const stop of ['none', 'quit'] as const) {
      const writes: { hold: Promise<void> | null; reached: () => void } = { hold: null, reached: () => {} };
      const rig = await startRig({
        loopbackPort: 0,
        writePrivateFile: async (file, content) => {
          const hold = writes.hold;
          if (hold !== null && file.endsWith('secrets.json')) {
            writes.hold = null;
            writes.reached();
            await hold;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      let release!: () => void;
      writes.hold = new Promise<void>((resolve) => (release = resolve));
      cleanups.push(() => release());
      const reached = new Promise<void>((resolve) => (writes.reached = resolve));
      await browserSignIn(rig);
      await reached;
      expect(revoked(rig)).toEqual([]);
      if (stop === 'none') {
        release();
        await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'error', error: 'disk full' }));
        await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
        await rig.cf.dispose();
      } else {
        const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
        cleanups.push(() => revoke.release());
        vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
        let done = false;
        const drained = rig.cf.dispose().then(() => {
          done = true;
        });
        expect(revoked(rig)).toEqual([]);
        release();
        await Promise.race([revoke.reached, drained]);
        expect(revoked(rig)).toEqual(['oauth-refresh-1']);
        await vi.advanceTimersByTimeAsync(0);
        expect(done).toBe(false);
        revoke.release();
        await drained;
        vi.useRealTimers();
      }
      expect([stop, revoked(rig)]).toEqual([stop, ['oauth-refresh-1']]);
      expect(rig.store.getCloudflareSecrets()).toBeNull();
    }
  });

  it('on quit while the redeploy or Try again refreshes the saved sign-in, waits until the new tokens are on disk', async () => {
    for (const run of ['redeploy', 'retry'] as const) {
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth', deployedVersion: 'older' },
          {
            apiToken: null,
            oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 },
          },
        ),
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
      cleanups.push(() => refresh.release());
      const retried = run === 'retry' ? rig.cf.retry() : null;
      if (run === 'redeploy') rig.cf.sync();
      await refresh.reached;
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      let done = false;
      const drained = rig.cf.dispose().then(() => {
        done = true;
      });
      await vi.advanceTimersByTimeAsync(DISPOSE_DRAIN_MS - 1);
      expect([run, done]).toEqual([run, false]);
      refresh.release();
      await drained;
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([run, reopened.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([run, 'oauth-refresh-1']);
      await retried;
      vi.useRealTimers();
      expect(rig.api.uploads).toEqual([]);
    }
  });

  it('on quit during a turn off, waits for the delete, the forget and the revoke of the saved sign-in', async () => {
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        {
          apiToken: null,
          oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
        },
      ),
    });
    rig.api.scripts.set(SCRIPT, true);
    const remove = rig.api.holdNext('DELETE ');
    const off = rig.cf.turnOff();
    await remove.reached;
    const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let done = false;
    const drained = rig.cf.dispose().then(() => {
      done = true;
    });
    await vi.advanceTimersByTimeAsync(DISPOSE_DRAIN_MS - 1);
    expect(done).toBe(false);
    remove.release();
    await revoke.reached;
    await vi.advanceTimersByTimeAsync(0);
    expect(done).toBe(false);
    expect(rig.store.getCloudflareSecrets()).toBeNull();
    revoke.release();
    await drained;
    await off;
    vi.useRealTimers();
    expect(revoked(rig)).toEqual(['old-refresh']);
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
    expect([reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([null, null]);
  });

  it('on quit, turn off sends no delete it has not sent: a saved sign-in refreshed after the short limit keeps the relay', async () => {
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        {
          apiToken: null,
          oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 },
        },
      ),
    });
    rig.api.scripts.set(SCRIPT, true);
    const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    cleanups.push(() => refresh.release());
    const off = rig.cf.turnOff().then(
      () => 'off',
      (err: Error) => err.message,
    );
    await refresh.reached;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let done = false;
    const drained = rig.cf.dispose().then(() => {
      done = true;
    });
    await vi.advanceTimersByTimeAsync(5_000);
    expect(done).toBe(false);
    refresh.release();
    await drained;
    expect(await off).toBe('cancelled');
    await settle();
    vi.useRealTimers();
    expect(rig.api.calls.filter((call) => call.method === 'DELETE')).toEqual([]);
    expect(rig.api.scripts.has(SCRIPT)).toBe(true);
    expect(revoked(rig)).toEqual([]);
    await rig.store.flush();
    const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
    expect(reopened.getCloudflareConfig()).toMatchObject({ scriptName: SCRIPT });
    expect(reopened.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');
  });

  it('on quit after turn off sent its delete, waits for the answer and the forget, at most ROTATION_DRAIN_MS', async () => {
    for (const answerAt of [6_000, 12_000]) {
      const rig = await startRig({ seed: seeded() });
      rig.api.scripts.set(SCRIPT, true);
      const remove = rig.api.holdNext('DELETE ');
      cleanups.push(() => remove.release());
      const off = rig.cf.turnOff().then(
        () => 'off',
        (err: Error) => err.message,
      );
      await remove.reached;
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      let atDrain: unknown = 'pending';
      const drained = rig.cf.dispose().then(() => {
        atDrain = rig.store.getCloudflareConfig();
      });
      if (answerAt < ROTATION_DRAIN_MS) {
        await vi.advanceTimersByTimeAsync(answerAt);
        expect([answerAt, atDrain]).toEqual([answerAt, 'pending']);
        remove.release();
        await drained;
        expect([answerAt, atDrain]).toEqual([answerAt, null]);
      } else {
        await vi.advanceTimersByTimeAsync(ROTATION_DRAIN_MS - 1);
        expect([answerAt, atDrain]).toEqual([answerAt, 'pending']);
        await vi.advanceTimersByTimeAsync(1);
        expect([answerAt, atDrain]).toMatchObject([answerAt, { scriptName: SCRIPT }]);
        await vi.advanceTimersByTimeAsync(answerAt - ROTATION_DRAIN_MS);
        remove.release();
      }
      expect([answerAt, await off]).toEqual([answerAt, 'off']);
      vi.useRealTimers();
      expect([answerAt, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([answerAt, false, null]);
    }
  });

  it('on quit during the token exchange, ends the sign-in it answers with before the drain resolves', async () => {
    const rig = await startRig({ loopbackPort: 0 });
    await rig.cf.setUp();
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    const exchange = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
    const page = fetch(`${callbackOf(rig)}?code=the-code&state=${state}`).then(
      (res) => res.text(),
      () => 'cut',
    );
    await exchange.reached;
    const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let done = false;
    const drained = rig.cf.dispose().then(() => {
      done = true;
    });
    expect(await page).toBe('cut');
    exchange.release();
    await revoke.reached;
    await vi.advanceTimersByTimeAsync(DISPOSE_DRAIN_MS - 1);
    expect(done).toBe(false);
    revoke.release();
    await drained;
    vi.useRealTimers();
    expect(revoked(rig)).toEqual(['oauth-refresh-1']);
    expect(rig.api.calls.filter((call) => call.path.startsWith('/accounts'))).toEqual([]);
  });

  it('once quit begins, closes the browser sign-in listener so no callback starts a token exchange, and a listener bound after quit began opens no browser', async () => {
    const open = await startRig({ loopbackPort: 0 });
    await open.cf.setUp();
    const state = new URL(open.opened[0]!).searchParams.get('state')!;
    open.cf.beginQuit();
    const page = await fetch(`${callbackOf(open)}?code=the-code&state=${state}`).then(
      (res) => res.text(),
      () => 'cut',
    );
    expect(page).toBe('cut');
    await settle();
    await open.cf.dispose();
    expect(open.api.calls).toEqual([]);

    const late = await startRig({ loopbackPort: 0 });
    const signIn = late.cf.setUp();
    late.cf.beginQuit();
    await signIn;
    expect(late.opened).toEqual([]);
    await late.cf.dispose();
    expect(late.api.calls).toEqual([]);
  });

  it('on quit while a new sign-in is saved, keeps it when the keychain cannot read the secrets back', async () => {
    for (const before of ['nothing', 'a saved sign-in'] as const) {
      const keychain = { reads: true };
      const box = reversingSecretBox();
      const writes: { hold: Promise<void> | null; reached: () => void } = { hold: null, reached: () => {} };
      const rig = await startRig({
        ...(before === 'a saved sign-in'
          ? {
              seed: seeded(
                { auth: 'oauth' },
                {
                  apiToken: null,
                  oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
                },
              ),
            }
          : {}),
        loopbackPort: 0,
        secretBox: {
          ...box,
          decrypt: (ciphertext) => {
            if (!keychain.reads) throw new Error('keychain locked');
            return box.decrypt(ciphertext);
          },
        },
        writePrivateFile: async (file, content) => {
          const hold = writes.hold;
          if (hold !== null && file.endsWith('secrets.json')) {
            writes.hold = null;
            writes.reached();
            await hold;
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      rig.api.subdomain = 'alice';
      if (before === 'a saved sign-in') rig.api.scripts.set(SCRIPT, true);
      let release!: () => void;
      writes.hold = new Promise<void>((resolve) => (release = resolve));
      cleanups.push(() => release());
      const reached = new Promise<void>((resolve) => (writes.reached = resolve));
      await browserSignIn(rig);
      await reached;
      keychain.reads = false;
      const drained = rig.cf.dispose();
      release();
      await drained;
      expect(rig.store.getCloudflareSecrets()).toBeNull();
      expect([before, revoked(rig)]).toEqual([before, before === 'nothing' ? [] : ['old-refresh']]);
      await rig.store.flush();
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([before, reopened.getCloudflareConfig()?.auth, reopened.getCloudflareSecrets()?.oauth]).toEqual([
        before,
        'oauth',
        { accessToken: 'oauth-access-1', refreshToken: 'oauth-refresh-1', expiresAt: NOW + 3_600_000 },
      ]);
    }
  });

  it('on quit while the saved sign-in is refreshed, waits for its new tokens on disk, at most ROTATION_DRAIN_MS', async () => {
    for (const answerAt of [8_000, 12_000]) {
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth', deployedVersion: 'older' },
          {
            apiToken: null,
            oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 },
          },
        ),
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      const refresh = rig.api.holdNext(`POST ${CLOUDFLARE_TOKEN_ENDPOINT}`);
      cleanups.push(() => refresh.release());
      rig.cf.sync();
      await refresh.reached;
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      let onDisk: string | null | undefined;
      const drained = rig.cf.dispose().then(() => {
        onDisk = rig.store.getCloudflareSecrets()?.oauth?.refreshToken;
      });
      if (answerAt < ROTATION_DRAIN_MS) {
        await vi.advanceTimersByTimeAsync(answerAt);
        expect([answerAt, onDisk]).toEqual([answerAt, undefined]);
        refresh.release();
        await drained;
        expect([answerAt, onDisk]).toEqual([answerAt, 'oauth-refresh-1']);
      } else {
        await vi.advanceTimersByTimeAsync(ROTATION_DRAIN_MS - 1);
        expect([answerAt, onDisk]).toEqual([answerAt, undefined]);
        await vi.advanceTimersByTimeAsync(1);
        expect([answerAt, onDisk]).toEqual([answerAt, 'old-refresh']);
        await vi.advanceTimersByTimeAsync(answerAt - ROTATION_DRAIN_MS);
        refresh.release();
      }
      vi.useRealTimers();
      await vi.waitFor(() => expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1'));
      expect(rig.api.uploads).toEqual([]);
    }
  });

  it('rolls back a first setup whose save fails: deletes the Worker, ends the sign-in, then shows the error', async () => {
    for (const failing of ['config.json', 'secrets.json'] as const) {
      const writes = { fail: null as string | null };
      const rig = await startRig({
        loopbackPort: 0,
        writePrivateFile: async (file, content) => {
          if (writes.fail !== null && file.endsWith(writes.fail)) {
            writes.fail = null;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      const revoke = rig.api.holdNext(`POST ${CLOUDFLARE_REVOKE_ENDPOINT}`);
      cleanups.push(() => revoke.release());
      writes.fail = failing;
      await browserSignIn(rig);
      await vi.waitFor(() =>
        expect([failing, deletesThenRevokes(rig)]).toEqual([failing, ['Bearer oauth-access-1', 'revoke']]),
      );
      expect([failing, rig.cf.getState().status]).toEqual([failing, 'deploying']);
      expect(rig.api.scripts.has(SCRIPT)).toBe(false);
      revoke.release();
      await vi.waitFor(() =>
        expect([failing, rig.cf.getState()]).toMatchObject([failing, { status: 'error', error: 'disk full' }]),
      );
      rig.cf.sync();
      await rig.cf.dispose();
      expect([failing, revoked(rig)]).toEqual([failing, ['oauth-refresh-1']]);
      await rig.store.flush();
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([failing, reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([failing, null, null]);
    }
  });

  it('keeps the Worker when quit comes while a first setup is saved; the next launch ends what it left', async () => {
    for (const failing of ['config.json', 'secrets.json'] as const) {
      const writes: { fail: string | null; reached: () => void; hold: Promise<void> | null } = {
        fail: null,
        reached: () => {},
        hold: null,
      };
      const rig = await startRig({
        loopbackPort: 0,
        writePrivateFile: async (file, content) => {
          const hold = writes.hold;
          if (hold !== null && writes.fail !== null && file.endsWith(writes.fail)) {
            writes.fail = null;
            writes.hold = null;
            writes.reached();
            await hold;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      let release!: () => void;
      writes.hold = new Promise<void>((resolve) => (release = resolve));
      cleanups.push(() => release());
      writes.fail = failing;
      const reached = new Promise<void>((resolve) => (writes.reached = resolve));
      await browserSignIn(rig);
      await reached;
      const drained = rig.cf.dispose();
      release();
      await drained;
      expect([failing, deletesThenRevokes(rig)]).toEqual([failing, failing === 'config.json' ? [] : ['revoke']]);
      expect(rig.api.scripts.get(SCRIPT)).toBe(true);

      const next = await startRig({ after: rig, reopen: true });
      await vi.waitFor(() => expect([failing, next.store.getCloudflareSecrets()]).toEqual([failing, null]));
      expect([failing, revoked(rig)]).toEqual([failing, ['oauth-refresh-1']]);
      await next.cf.setUpWithToken('cf-api-token');
      expect([failing, rig.api.calls.some((call) => call.method === 'DELETE')]).toEqual([failing, false]);
      expect(next.store.getCloudflareConfig()).toMatchObject({ accountId: FAKE_ACCOUNT.id, scriptName: SCRIPT });
    }
  });

  it('treats a new sign-in whose secrets were saved before a failed config write as the saved one: quit keeps it, Try again saves its refresh', async () => {
    for (const next of ['quit', 'retry'] as const) {
      const clock = { t: NOW };
      const keychain = { reads: true };
      const box = reversingSecretBox();
      const writes = { fail: null as string | null };
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth' },
          {
            apiToken: null,
            oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
          },
        ),
        loopbackPort: 0,
        now: () => clock.t,
        secretBox: {
          ...box,
          decrypt: (ciphertext) => {
            if (!keychain.reads) throw new Error('keychain locked');
            return box.decrypt(ciphertext);
          },
        },
        writePrivateFile: async (file, content) => {
          if (writes.fail !== null && file.endsWith(writes.fail)) {
            writes.fail = null;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      writes.fail = 'config.json';
      await browserSignIn(rig);
      await vi.waitFor(() =>
        expect([next, rig.cf.getState()]).toMatchObject([next, { status: 'error', error: 'disk full' }]),
      );
      expect([next, rig.store.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([next, 'oauth-refresh-1']);
      await vi.waitFor(() => expect([next, revoked(rig)]).toEqual([next, ['old-refresh']]));

      if (next === 'quit') {
        keychain.reads = false;
        await rig.cf.dispose();
        expect([next, revoked(rig)]).toEqual([next, ['old-refresh']]);
        continue;
      }
      clock.t = NOW + 2 * 3_600_000;
      rig.api.tokens = { access_token: 'oauth-access-2', refresh_token: 'oauth-refresh-2', expires_in: 3600 };
      rig.api.failNext(`GET /accounts/${FAKE_ACCOUNT.id}/workers/subdomain`, 500, [10013]);
      await expect(rig.cf.retry()).rejects.toThrow();
      expect([next, rig.store.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([next, 'oauth-refresh-2']);
      await rig.cf.dispose();
      expect([next, revoked(rig)]).toEqual([next, ['old-refresh']]);
    }
  });

  it("changes nothing in Cloudflare when the keychain cannot read the relay's keys; Try again deploys with the same keys once it can", async () => {
    const keychain = { reads: true };
    const box = reversingSecretBox();
    const seed = seeded(
      { auth: 'oauth' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 } },
    );
    const rig = await startRig({
      seed,
      loopbackPort: 0,
      secretBox: {
        ...box,
        decrypt: (ciphertext) => {
          if (!keychain.reads) throw new Error('keychain locked');
          return box.decrypt(ciphertext);
        },
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    keychain.reads = false;
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'error', error: KEYS_UNREADABLE }));
    expect(rig.api.calls.filter((call) => call.method !== 'GET' && call.path.startsWith('/accounts'))).toEqual([]);
    expect(revoked(rig)).toEqual([]);

    keychain.reads = true;
    expect(rig.store.getCloudflareSecrets()).toEqual(seed.secrets);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', setUp: true });
    await rig.cf.retry();
    expect(rig.api.uploads.map((upload) => [upload.hostKeySha256, upload.accessKeySha256])).toEqual([
      [sha256(seed.secrets.hostKey), sha256(seed.secrets.accessKey)],
    ]);
    expect(rig.store.getCloudflareSecrets()).toEqual({
      ...seed.secrets,
      oauth: { accessToken: 'oauth-access-1', refreshToken: 'oauth-refresh-1', expiresAt: NOW + 3_600_000 },
    });
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['old-refresh']));
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual(['old-refresh']);
  });

  it('shows a relay whose keys the keychain lost, and a new sign-in can turn it off so a new setup starts clean', async () => {
    const seed = seeded(
      { auth: 'oauth' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 } },
    );
    const box = reversingSecretBox();
    const rig = await startRig({
      seed,
      loopbackPort: 0,
      secretBox: {
        ...box,
        decrypt: () => {
          throw new Error('the keychain key is gone');
        },
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', setUp: true, error: KEYS_UNREADABLE });

    await rig.cf.retry();
    expect(rig.cf.getState().status).toBe('needs-sign-in');
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'error', error: KEYS_UNREADABLE }));
    expect(rig.api.calls.filter((call) => call.method !== 'GET' && call.path.startsWith('/accounts'))).toEqual([]);

    await rig.cf.turnOff();
    expect(rig.api.scripts.has(SCRIPT)).toBe(false);
    expect(rig.store.getCloudflareConfig()).toBeNull();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', setUp: false, error: null });
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));
    await rig.cf.dispose();
  });

  it('ends the saved sign-in it read before the delete when the keychain locks while the delete runs: saved, refreshed by turn off, or held', async () => {
    for (const via of ['saved', 'refreshed', 'held'] as const) {
      const keychain = { reads: true };
      const box = reversingSecretBox();
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth' },
          {
            apiToken: null,
            oauth: {
              accessToken: 'old-access',
              refreshToken: 'old-refresh',
              expiresAt: NOW + (via === 'refreshed' ? 30_000 : 3_600_000),
            },
          },
        ),
        loopbackPort: 0,
        secretBox: {
          ...box,
          decrypt: (ciphertext) => {
            if (!keychain.reads) throw new Error('keychain locked');
            return box.decrypt(ciphertext);
          },
        },
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      if (via === 'held') {
        rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
        await browserSignIn(rig);
        await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));
      }
      const remove = rig.api.holdNext('DELETE ');
      cleanups.push(() => remove.release());
      const off = rig.cf.turnOff();
      await remove.reached;
      keychain.reads = false;
      remove.release();
      await off;
      const ends = { saved: ['old-refresh'], refreshed: ['oauth-refresh-1'], held: ['old-refresh', 'oauth-refresh-1'] }[
        via
      ];
      await vi.waitFor(() => expect([via, revoked(rig)]).toEqual([via, ends]));
      expect([via, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([via, false, null]);
      keychain.reads = true;
      expect([via, rig.store.getCloudflareSecrets()]).toEqual([via, null]);
      await rig.cf.dispose();
      expect([via, revoked(rig)]).toEqual([via, ends]);
    }
  });

  it('keeps a saved sign-in the keychain cannot read on disk when a new sign-in turns the relay off, then ends and removes it once the keychain reads it: at sync or at launch', async () => {
    for (const when of ['sync', 'launch'] as const) {
      const keychain = { reads: false };
      const box = reversingSecretBox();
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth' },
          {
            apiToken: null,
            oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 },
          },
        ),
        loopbackPort: 0,
        secretBox: {
          ...box,
          decrypt: (ciphertext) => {
            if (!keychain.reads) throw new Error('keychain locked');
            return box.decrypt(ciphertext);
          },
        },
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      await browserSignIn(rig);
      await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'error', error: KEYS_UNREADABLE }));

      await rig.cf.turnOff();
      await vi.waitFor(() => expect([when, revoked(rig)]).toEqual([when, ['oauth-refresh-1']]));
      expect([when, deletesThenRevokes(rig)]).toEqual([when, ['Bearer oauth-access-1', 'revoke']]);
      expect([when, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([when, false, null]);
      expect([when, rig.cf.getState()]).toMatchObject([when, { status: 'not-set-up', setUp: false, error: null }]);
      await rig.cf.turnOff();
      rig.cf.sync();
      await settle();
      await rig.store.flush();
      const sealed = JSON.parse(await readFile(join(rig.storeDir, 'secrets.json'), 'utf8')) as {
        cloudflare?: { data: string };
      };
      const grant = JSON.parse(box.decrypt(Buffer.from(sealed.cloudflare?.data ?? '', 'base64'))) as CloudflareSecrets;
      expect([when, grant.oauth?.refreshToken, revoked(rig)]).toEqual([when, 'old-refresh', ['oauth-refresh-1']]);

      keychain.reads = true;
      let store = rig.store;
      if (when === 'sync') {
        rig.cf.sync();
      } else {
        await rig.cf.dispose();
        store = (await startRig({ after: rig, reopen: true })).store;
      }
      await vi.waitFor(() => expect([when, store.getCloudflareSecrets()]).toEqual([when, null]));
      expect([when, revoked(rig)]).toEqual([when, ['oauth-refresh-1', 'old-refresh']]);
      await store.flush();
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([when, null, null]);
    }
  });

  it('removes a saved API token the keychain could not read when a new sign-in turned the relay off, once the keychain reads it: at sync or at launch', async () => {
    for (const when of ['sync', 'launch'] as const) {
      const keychain = { reads: false };
      const box = reversingSecretBox();
      const rig = await startRig({
        seed: seeded(),
        loopbackPort: 0,
        secretBox: {
          ...box,
          decrypt: (ciphertext) => {
            if (!keychain.reads) throw new Error('keychain locked');
            return box.decrypt(ciphertext);
          },
        },
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      await browserSignIn(rig);
      await vi.waitFor(() => expect(rig.cf.getState()).toMatchObject({ status: 'error', error: KEYS_UNREADABLE }));
      await rig.cf.turnOff();
      expect([when, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([when, false, null]);
      await vi.waitFor(() => expect([when, revoked(rig)]).toEqual([when, ['oauth-refresh-1']]));

      keychain.reads = true;
      expect([when, rig.store.getCloudflareSecrets()?.apiToken]).toEqual([when, 'cf-api-token']);
      let store = rig.store;
      if (when === 'sync') {
        rig.cf.sync();
      } else {
        await rig.cf.dispose();
        store = (await startRig({ after: rig, reopen: true })).store;
      }
      await vi.waitFor(() => expect([when, store.getCloudflareSecrets()]).toEqual([when, null]));
      await store.flush();
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([when, null, null]);
      expect([when, revoked(rig)]).toEqual([when, ['oauth-refresh-1']]);
    }
  });

  it('ends the refreshed saved sign-in whose write failed, not the spent one on disk, when a new sign-in replaces it', async () => {
    const writes = { fail: 0 };
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
      ),
      loopbackPort: 0,
      writePrivateFile: async (file, content) => {
        if (writes.fail > 0 && file.endsWith('secrets.json')) {
          writes.fail -= 1;
          throw new Error('disk full');
        }
        await atomicWritePrivateFile(file, content);
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.tokens = { access_token: 'rot-access', refresh_token: 'rot-refresh', expires_in: 3600 };
    writes.fail = 1;
    await expect(rig.cf.retry()).rejects.toThrow('disk full');
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('old-refresh');

    rig.api.tokens = { access_token: 'oauth-access-1', refresh_token: 'oauth-refresh-1', expires_in: 3600 };
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1'));
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['rot-refresh']));
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual(['rot-refresh']);
  });

  it('ends the refreshed saved sign-in whose write failed, not the spent one on disk, when a held sign-in turns the relay off', async () => {
    const writes = { fail: 0 };
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
      ),
      loopbackPort: 0,
      writePrivateFile: async (file, content) => {
        if (writes.fail > 0 && file.endsWith('secrets.json')) {
          writes.fail -= 1;
          throw new Error('disk full');
        }
        await atomicWritePrivateFile(file, content);
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.tokens = { access_token: 'rot-access', refresh_token: 'rot-refresh', expires_in: 3600 };
    writes.fail = 1;
    await expect(rig.cf.retry()).rejects.toThrow('disk full');
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('old-refresh');

    rig.api.tokens = { access_token: 'oauth-access-1', refresh_token: 'oauth-refresh-1', expires_in: 3600 };
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));
    await rig.cf.turnOff();
    expect(deletesThenRevokes(rig)).toEqual(['Bearer oauth-access-1', 'revoke', 'revoke']);
    expect([rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([
      false,
      null,
      null,
    ]);
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['rot-refresh', 'oauth-refresh-1']));
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual(['rot-refresh', 'oauth-refresh-1']);
  });

  /**
   * A saved relay whose refresh (`rot-refresh`) failed its secrets write, so disk still holds the spent `old-refresh`,
   * and a held browser sign-in (`oauth-refresh-1`) whose redeploy Cloudflare refused. `writes.fail` fails that many
   * next secrets.json writes, and `writes.failRemoval` each one that drops the relay's secrets.
   */
  async function heldOverUnwrittenRotation(): Promise<{ rig: Rig; writes: { fail: number; failRemoval: boolean } }> {
    const writes = { fail: 0, failRemoval: false };
    const rig = await startRig({
      seed: seeded(
        { auth: 'oauth' },
        { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 30_000 } },
      ),
      loopbackPort: 0,
      writePrivateFile: async (file, content) => {
        if (file.endsWith('secrets.json')) {
          if (writes.failRemoval && !content.includes('"cloudflare"')) throw new Error('disk full');
          if (writes.fail > 0) {
            writes.fail -= 1;
            throw new Error('disk full');
          }
        }
        await atomicWritePrivateFile(file, content);
      },
    });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    rig.api.tokens = { access_token: 'rot-access', refresh_token: 'rot-refresh', expires_in: 3600 };
    writes.fail = 1;
    await expect(rig.cf.retry()).rejects.toThrow('disk full');
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('old-refresh');
    rig.api.tokens = { access_token: 'oauth-access-1', refresh_token: 'oauth-refresh-1', expires_in: 3600 };
    rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
    await browserSignIn(rig);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('error'));
    return { rig, writes };
  }

  it('writes the refreshed saved sign-in whose write failed before a held sign-in deletes the relay, so a forget that removes only the relay leaves that sign-in for the cleanup: at sync or at launch', async () => {
    for (const when of ['sync', 'launch'] as const) {
      const { rig, writes } = await heldOverUnwrittenRotation();
      writes.failRemoval = true;
      await expect(rig.cf.turnOff()).rejects.toThrow('disk full');
      writes.failRemoval = false;
      await vi.waitFor(() => expect([when, revoked(rig)]).toEqual([when, ['oauth-refresh-1']]));
      expect([when, deletesThenRevokes(rig)]).toEqual([when, ['Bearer oauth-access-1', 'revoke']]);
      expect([when, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([when, false, null]);
      await rig.store.flush();
      const onDisk = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, onDisk.getCloudflareConfig(), onDisk.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([
        when,
        null,
        'rot-refresh',
      ]);

      let store = rig.store;
      if (when === 'sync') {
        rig.cf.sync();
      } else {
        await rig.cf.dispose();
        store = (await startRig({ after: rig, reopen: true })).store;
      }
      await vi.waitFor(() => expect([when, store.getCloudflareSecrets()]).toEqual([when, null]));
      expect([when, revoked(rig)]).toEqual([when, ['oauth-refresh-1', 'rot-refresh']]);
    }
  });

  it('sends no delete and keeps the relay when the refreshed saved sign-in whose write failed cannot be written before a held sign-in turns it off', async () => {
    const { rig, writes } = await heldOverUnwrittenRotation();
    writes.fail = 1;
    await expect(rig.cf.turnOff()).rejects.toThrow('disk full');
    expect(rig.api.calls.filter((call) => call.method === 'DELETE')).toEqual([]);
    expect([
      rig.api.scripts.has(SCRIPT),
      rig.store.getCloudflareConfig()?.scriptName,
      rig.store.getCloudflareSecrets()?.oauth?.refreshToken,
    ]).toEqual([true, SCRIPT, 'old-refresh']);
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1']));

    await rig.cf.turnOff();
    expect(deletesThenRevokes(rig)).toEqual(['revoke', 'Bearer rot-access', 'revoke']);
    expect([rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig(), rig.store.getCloudflareSecrets()]).toEqual([
      false,
      null,
      null,
    ]);
    await vi.waitFor(() => expect(revoked(rig)).toEqual(['oauth-refresh-1', 'rot-refresh']));
    await rig.cf.dispose();
    expect(revoked(rig)).toEqual(['oauth-refresh-1', 'rot-refresh']);
  });

  it('tries the delete of a first setup Worker again after a 503, and names the Worker it could not delete', async () => {
    for (const fails of [1, 3]) {
      const writes: { hold: Promise<void> | null; reached: () => void } = { hold: null, reached: () => {} };
      const rig = await startRig({
        loopbackPort: 0,
        writePrivateFile: async (file, content) => {
          const hold = writes.hold;
          if (hold !== null && file.endsWith('config.json')) {
            writes.hold = null;
            writes.reached();
            await hold;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      let release!: () => void;
      writes.hold = new Promise<void>((resolve) => (release = resolve));
      cleanups.push(() => release());
      const reached = new Promise<void>((resolve) => (writes.reached = resolve));
      for (let i = 0; i < fails; i++) rig.api.failNext('DELETE ', 503, []);
      const deletes = () => rig.api.calls.filter((call) => call.method === 'DELETE').length;
      await browserSignIn(rig);
      await reached;
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      release();
      await settle();
      expect([fails, deletes()]).toEqual([fails, 1]);
      await vi.advanceTimersByTimeAsync(999);
      await settle();
      expect([fails, deletes()]).toEqual([fails, 1]);
      await vi.advanceTimersByTimeAsync(1);
      await settle();
      expect([fails, deletes()]).toEqual([fails, 2]);
      await vi.advanceTimersByTimeAsync(3_000);
      await settle();
      expect([fails, deletes()]).toEqual([fails, fails === 1 ? 2 : 3]);
      vi.useRealTimers();
      await vi.waitFor(() => expect([fails, rig.cf.getState().status]).toEqual([fails, 'error']));
      expect([fails, rig.cf.getState().error]).toEqual([
        fails,
        fails === 1
          ? 'disk full'
          : `Portato could not save the relay or remove its Worker, so delete ${SCRIPT} from your Cloudflare account (Alice's account).`,
      ]);
      expect([fails, rig.api.scripts.has(SCRIPT)]).toEqual([fails, fails === 3]);
      await rig.cf.dispose();
      expect([fails, revoked(rig)]).toEqual([fails, ['oauth-refresh-1']]);
      await rig.store.flush();
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([fails, reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([fails, null, null]);
    }
  });

  it('names the first setup Worker it could not delete after a refused enable, and after Cancel during the upload or the rollback', async () => {
    const left = `Portato could not save the relay or remove its Worker, so delete ${SCRIPT} from your Cloudflare account (Alice's account).`;
    for (const stop of ['enable', 'cancel-upload', 'cancel-rollback'] as const) {
      const writes = { failConfig: stop === 'cancel-rollback' };
      const rig = await startRig({
        writePrivateFile: async (file, content) => {
          if (writes.failConfig && file.endsWith('config.json')) {
            writes.failConfig = false;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      if (stop === 'enable') {
        rig.api.failNext(`POST /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}/subdomain`, 500, [10013]);
      }
      const upload = rig.api.holdNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`);
      cleanups.push(() => upload.release());
      const remove = rig.api.holdNext('DELETE ');
      cleanups.push(() => remove.release());
      for (let i = 0; i < 3; i++) rig.api.failNext('DELETE ', 503, []);
      const setUp = rig.cf.setUpWithToken('cf-api-token').then(
        () => 'set up',
        (err: Error) => err.message,
      );
      await upload.reached;
      if (stop === 'cancel-upload') rig.cf.cancel();
      upload.release();
      await remove.reached;
      if (stop === 'cancel-rollback') rig.cf.cancel();
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      remove.release();
      await settle();
      await vi.advanceTimersByTimeAsync(1_000);
      await settle();
      await vi.advanceTimersByTimeAsync(3_000);
      await settle();
      vi.useRealTimers();
      expect([stop, await setUp]).toEqual([stop, left]);
      expect([stop, rig.api.calls.filter((call) => call.method === 'DELETE').length]).toEqual([stop, 3]);
      expect([stop, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([stop, true, null]);
      expect([stop, rig.cf.getState()]).toMatchObject([stop, { status: 'error', setUp: false, error: left }]);
    }
  });

  it('deletes the Worker of a first setup upload whose answer is lost or a 5xx, names it when the delete fails, and deletes nothing after a clear refusal', async () => {
    const left = `Portato could not save the relay or remove its Worker, so delete ${SCRIPT} from your Cloudflare account (Alice's account).`;
    const cases = [
      { answer: 'lost', error: 'Portato could not reach Cloudflare.', deletes: 1, kept: false },
      { answer: '502', error: 'Cloudflare refused the request (HTTP 502).', deletes: 1, kept: false },
      { answer: '400', error: 'Cloudflare refused the request (code 10021).', deletes: 0, kept: false },
      { answer: 'lost, delete fails', error: left, deletes: 3, kept: true },
    ] as const;
    for (const { answer, error, deletes, kept } of cases) {
      const rig = await startRig();
      const put = `PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
      if (answer === '502') rig.api.failNext(put, 502, []);
      else if (answer === '400') rig.api.failNext(put, 400, [10021]);
      else rig.api.loseAnswerNext(put);
      if (answer === 'lost, delete fails') for (let i = 0; i < 3; i++) rig.api.failNext('DELETE ', 503, []);
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      const setUp = rig.cf.setUpWithToken('cf-api-token').then(
        () => 'set up',
        (err: Error) => err.message,
      );
      await settle();
      await vi.advanceTimersByTimeAsync(1_000);
      await settle();
      await vi.advanceTimersByTimeAsync(3_000);
      await settle();
      vi.useRealTimers();
      expect([answer, await setUp]).toEqual([answer, error]);
      expect([answer, rig.api.calls.filter((call) => call.method === 'DELETE').length]).toEqual([answer, deletes]);
      expect([answer, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([answer, kept, null]);
      expect([answer, rig.cf.getState()]).toMatchObject([answer, { status: 'error', setUp: false, error }]);
    }
  });

  it('deletes no Worker a stopped first setup cannot tell it created, and names it once the upload may have reached it', async () => {
    const scripts = `/accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`;
    const put = `PUT ${scripts}`;
    const lookup = `GET ${scripts}/settings`;
    const enable = `POST ${scripts}/subdomain`;
    const left = `Portato could not save the relay or remove its Worker, so delete ${SCRIPT} from your Cloudflare account (Alice's account).`;
    const cases = [
      { stop: 'upload refused', before: true, error: 'Cloudflare refused the request (code 10021).' },
      { stop: 'upload dropped', before: true, error: left },
      { stop: 'retry after code 10079 answers 502', before: true, error: left },
      { stop: 'code 10079 the lookup missed, retry answers 502', before: true, error: left },
      { stop: 'enable refused', before: true, error: left },
      { stop: 'lookup dropped, enable refused', before: true, error: left },
      { stop: 'save fails', before: true, error: left },
      { stop: 'lookup dropped, enable refused', before: false, error: left },
      { stop: 'lookup dropped, upload answer lost', before: false, error: left },
      { stop: 'lookup dropped, save fails', before: false, error: left },
    ] as const;
    for (const { stop: name, before, error } of cases) {
      const stop: string = name;
      const label = `${stop}${before ? '' : ', no Worker before'}`;
      const writes = { failConfig: stop.includes('save fails') };
      const rig = await startRig({
        writePrivateFile: async (file, content) => {
          if (writes.failConfig && file.endsWith('config.json')) {
            writes.failConfig = false;
            throw new Error('disk full');
          }
          await atomicWritePrivateFile(file, content);
        },
      });
      rig.api.subdomain = 'alice';
      // Without the migration, an upload that carries it goes through: only the lookup tells this Worker was there.
      if (before) rig.api.scripts.set(SCRIPT, stop.includes('10079'));
      if (stop === 'upload refused') rig.api.failNext(put, 400, [10021]);
      if (stop === 'upload dropped') rig.api.dropNext(put);
      if (stop.includes('upload answer lost')) rig.api.loseAnswerNext(put);
      if (stop === 'code 10079 the lookup missed, retry answers 502') rig.api.failNext(lookup, 404, [10007]);
      if (stop.includes('10079')) {
        rig.api.failNext(put, 412, [10079]);
        rig.api.failNext(put, 502, []);
      }
      if (stop.startsWith('lookup dropped')) rig.api.dropNext(lookup);
      if (stop.includes('enable refused')) rig.api.failNext(enable, 500, [10013]);
      const setUp = rig.cf.setUpWithToken('cf-api-token').then(
        () => 'set up',
        (err: Error) => err.message,
      );
      expect([label, await setUp]).toEqual([label, error]);
      expect([label, rig.api.calls.filter((call) => call.method === 'DELETE').length]).toEqual([label, 0]);
      expect([label, rig.api.scripts.has(SCRIPT), rig.store.getCloudflareConfig()]).toEqual([label, true, null]);
      expect([label, rig.cf.getState()]).toMatchObject([label, { status: 'error', setUp: false, error }]);
      const calls = rig.api.calls.map((call) => `${call.method} ${call.path}`);
      expect([label, calls.find((call) => call.includes(scripts))]).toEqual([label, lookup]);
      await rig.cf.dispose();
    }
  });

  it('keeps a left-behind sign-in sealed on disk when Cloudflare refuses its revoke, and removes it once a later launch ends it: at launch, on turn off, or after a failed first save', async () => {
    const revokeCall = `POST ${CLOUDFLARE_REVOKE_ENDPOINT}`;
    for (const when of ['launch', 'turn off', 'first save'] as const) {
      let rig: Rig;
      let current: Rig;
      let token: string;
      if (when === 'first save') {
        const writes = { failConfig: true };
        rig = await startRig({
          loopbackPort: 0,
          writePrivateFile: async (file, content) => {
            if (writes.failConfig && file.endsWith('config.json')) {
              writes.failConfig = false;
              throw new Error('disk full');
            }
            await atomicWritePrivateFile(file, content);
          },
        });
        current = rig;
        token = 'oauth-refresh-1';
        rig.api.failNext(revokeCall, 401, []);
        await browserSignIn(rig);
        await vi.waitFor(() => expect([when, rig.cf.getState()]).toMatchObject([when, { error: 'disk full' }]));
      } else {
        ({ rig } = await leftBehind());
        current = rig;
        token = 'old-refresh';
        rig.api.failNext(revokeCall, 401, []);
        if (when === 'turn off') {
          await rig.cf.turnOff();
        } else {
          await rig.cf.dispose();
          current = await startRig({ after: rig, reopen: true });
        }
      }
      await vi.waitFor(() => expect([when, revoked(rig)]).toEqual([when, [token]]));
      await settle();
      expect([when, current.store.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([when, token]);
      await current.cf.dispose();
      await current.store.flush();
      const kept = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, kept.getCloudflareConfig(), kept.getCloudflareSecrets()?.oauth?.refreshToken]).toEqual([
        when,
        null,
        token,
      ]);

      const next = await startRig({ after: rig, reopen: true });
      await vi.waitFor(() => expect([when, next.store.getCloudflareSecrets()]).toEqual([when, null]));
      await next.cf.dispose();
      await next.store.flush();
      expect([when, revoked(rig)]).toEqual([when, [token, token]]);
      const reopened = await openRemoteStore({ dir: rig.storeDir, secretBox: reversingSecretBox() });
      expect([when, reopened.getCloudflareConfig(), reopened.getCloudflareSecrets()]).toEqual([when, null, null]);
    }
  });

  it('ends a saved sign-in that has no refresh token by its access token: on turn off, saved or held, and when a new sign-in replaces it', async () => {
    const revokes = (rig: Rig): Array<[string | null | undefined, string | null | undefined]> =>
      rig.api.calls
        .filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT)
        .map((call) => [call.form?.get('token'), call.form?.get('token_type_hint')]);
    for (const via of ['turn off', 'turn off with a held sign-in', 'replaced'] as const) {
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth' },
          { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: null, expiresAt: NOW + 3_600_000 } },
        ),
        loopbackPort: 0,
      });
      rig.api.subdomain = 'alice';
      rig.api.scripts.set(SCRIPT, true);
      if (via === 'turn off with a held sign-in') {
        rig.api.failNext(`PUT /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}`, 500, [10013]);
      }
      if (via !== 'turn off') {
        await browserSignIn(rig);
        await vi.waitFor(() =>
          expect([via, rig.cf.getState().status]).toEqual([via, via === 'replaced' ? 'ready' : 'error']),
        );
      }
      if (via !== 'replaced') await rig.cf.turnOff();
      const ends: Array<[string, string]> = [['old-access', 'access_token']];
      if (via === 'turn off with a held sign-in') ends.push(['oauth-refresh-1', 'refresh_token']);
      await vi.waitFor(() => expect([via, revokes(rig)]).toEqual([via, ends]));
      expect([via, rig.store.getCloudflareSecrets()?.oauth?.refreshToken ?? null]).toEqual([
        via,
        via === 'replaced' ? 'oauth-refresh-1' : null,
      ]);
      await rig.cf.dispose();
      expect([via, revokes(rig)]).toEqual([via, ends]);
    }
  });
});

describe('Cloudflare relay in the store and the pairing code', () => {
  const RELAY_URL = 'https://portato-relay-a1b2c3d4e5f6a7b8.alice.workers.dev';

  it('loads config.json and secrets.json written before Cloudflare existed', async () => {
    const dir = join(await tempDir(), 'remote');
    await mkdir(dir, { recursive: true });
    const hostId = 'c'.repeat(32);
    await writeFile(
      join(dir, 'config.json'),
      JSON.stringify({
        version: 1,
        host: { mode: 'off', port: 8443, hostName: 'Studio', advertiseMdns: true },
        savedHosts: [
          {
            hostId,
            name: 'Studio',
            kind: 'portato',
            host: '192.168.1.20',
            port: 8443,
            addresses: ['192.168.1.20'],
            certFingerprint256: 'AA'.repeat(32),
            scope: 'control',
            pqVerified: true,
            lastConnectedAt: null,
            addedAt: 1,
          },
        ],
        activePreference: { mode: 'local', hostId: null },
      }),
    );
    await writeFile(join(dir, 'secrets.json'), JSON.stringify({ version: 1, tokens: {}, devices: {} }));
    const store = await openRemoteStore({ dir, secretBox: reversingSecretBox() });
    expect(store.getCloudflareConfig()).toBeNull();
    expect(store.getCloudflareSecrets()).toBeNull();
    expect(store.getSavedHost(hostId)?.host).toBe('192.168.1.20');
    expect(store.getSavedHost(hostId)?.relay).toBeUndefined();
    expect(store.getHostRelay(hostId)).toBeNull();
  });

  it('keeps a host change made while a relay save or forget is written, on disk as in memory', async () => {
    for (const forget of [false, true]) {
      for (const held of ['secrets.json', 'config.json'] as const) {
        const dir = join(await tempDir(), 'remote');
        let hold: { file: string; reached: () => void; release: Promise<void> } | null = null;
        const store = await openRemoteStore({
          dir,
          secretBox: reversingSecretBox(),
          writePrivateFile: async (file, content) => {
            const current = hold;
            if (current !== null && file.endsWith(current.file)) {
              hold = null;
              current.reached();
              await current.release;
            }
            await atomicWritePrivateFile(file, content);
          },
        });
        const seed = seeded();
        await store.updateHostConfig({ mode: 'control', hostName: 'Mac' });
        if (forget) await store.setCloudflare(seed.config, seed.secrets);

        let release!: () => void;
        const reached = new Promise<void>((resolve) => {
          hold = { file: held, reached: resolve, release: new Promise<void>((done) => (release = done)) };
        });
        cleanups.push(() => release());
        const saved = forget ? store.setCloudflare(null, null) : store.setCloudflare(seed.config, seed.secrets);
        await reached;
        const renamed = store.updateHostConfig({ mode: 'off', hostName: 'Renamed Mac' });
        release();
        await Promise.all([saved, renamed]);
        await store.flush();

        expect(store.getHostConfig()).toMatchObject({ mode: 'off', hostName: 'Renamed Mac' });
        expect(store.getCloudflareConfig()).toEqual(forget ? null : seed.config);
        const reopened = await openRemoteStore({ dir, secretBox: reversingSecretBox() });
        expect([forget, held, reopened.getHostConfig()]).toEqual([forget, held, store.getHostConfig()]);
        expect(reopened.getCloudflareConfig()).toEqual(store.getCloudflareConfig());
        expect(reopened.getCloudflareSecrets()).toEqual(store.getCloudflareSecrets());
      }
    }
  });

  it('keeps a saved host relay URL in config.json and its access key sealed in secrets.json', async () => {
    const dir = join(await tempDir(), 'remote');
    const store = await openRemoteStore({ dir, secretBox: reversingSecretBox() });
    const hostId = 'd'.repeat(32);
    await store.upsertSavedHost(
      {
        hostId,
        name: 'Studio',
        kind: 'portato',
        host: '',
        port: 0,
        addresses: [],
        certFingerprint256: 'AB'.repeat(32),
        scope: 'control',
        pqVerified: true,
        lastConnectedAt: null,
        addedAt: 1,
        tokenLink: null,
      },
      'device-token',
    );
    const accessKey = newRelayKey();
    expect(await store.setHostRelay(hostId, { url: RELAY_URL, accessKey })).toBe(true);
    expect(await store.setHostRelay(hostId, { url: RELAY_URL, accessKey })).toBe(false);
    expect(await store.setHostRelay(hostId, { url: 'https://evil.example.com', accessKey })).toBe(false);
    await store.flush();
    expect(await readFile(join(dir, 'config.json'), 'utf8')).toContain(RELAY_URL);
    expect(await readFile(join(dir, 'secrets.json'), 'utf8')).not.toContain(accessKey);

    const reopened = await openRemoteStore({ dir, secretBox: reversingSecretBox() });
    expect(reopened.getSavedHost(hostId)).toMatchObject({ host: '', port: 0, relay: { url: RELAY_URL } });
    expect(reopened.getHostRelay(hostId)).toEqual({ url: RELAY_URL, accessKey });

    expect(await reopened.setHostRelay(hostId, null)).toBe(true);
    expect(reopened.getHostRelay(hostId)).toBeNull();
    expect(reopened.getSavedHost(hostId)?.relay).toBeUndefined();
    await reopened.setHostRelay(hostId, { url: RELAY_URL, accessKey });
    await reopened.removeSavedHost(hostId);
    await reopened.flush();
    expect(await readFile(join(dir, 'secrets.json'), 'utf8')).not.toContain(hostId);
  });

  it('carries the relay in the pairing code, and still reads a code without one', async () => {
    const base: PairingCodePayload = {
      version: 1,
      hostId: 'e'.repeat(32),
      hostName: 'Studio',
      addresses: ['192.168.1.20'],
      port: 8443,
      certFingerprint256: 'AC'.repeat(32),
      shortCode: 'ABCD-EF01',
      pin: '123456',
      scope: 'control',
      expiresAt: NOW + 60_000,
    };
    const relay = { url: RELAY_URL, accessKey: newRelayKey() };
    expect(parsePairingCode(encodePairingCode(base))?.relay).toBeUndefined();
    expect(parsePairingCode(encodePairingCode({ ...base, relay }))?.relay).toEqual(relay);
    expect(parsePairingCode(encodePairingCode({ ...base, relay: { url: RELAY_URL, accessKey: 'short' } }))).toBeNull();
    expect(
      parsePairingCode(
        encodePairingCode({ ...base, relay: { url: 'https://example.com', accessKey: relay.accessKey } }),
      ),
    ).toBeNull();
  });
});
