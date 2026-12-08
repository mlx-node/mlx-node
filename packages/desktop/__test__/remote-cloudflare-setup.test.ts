import { mkdtemp, readFile, rm, writeFile, mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { CLOUDFLARE_REVOKE_ENDPOINT, CLOUDFLARE_TOKEN_ENDPOINT } from '../src/remote/cloudflare/oauth.js';
import {
  BROWSER_WAIT_MS,
  createCloudflareCredentials,
  createCloudflareRelay,
  DELETE_FAILED_TEXT,
  nextUtcMidnight,
  NO_OAUTH_TEXT,
  RELAY_COMPATIBILITY_DATE,
  relayKeyRefusedText,
  RELAY_VERSION,
  relayScriptName,
  SHARING_OFF_TEXT,
  SIGN_IN_TIMED_OUT_TEXT,
  WARMING_LIMIT_MS,
  type CloudflareRelay,
} from '../src/remote/cloudflare/setup.js';
import { newRelayKey, parseCloudflareAddress } from '../src/remote/relay/address.js';
import { connectRelaySocket } from '../src/remote/relay/connect.js';
import { RELAY_SOURCE } from '../src/remote/relay/worker/relay-source.js';
import {
  createPlainSecretBox,
  createSafeStorageSecretBox,
  encodePairingCode,
  openRemoteStore,
  parsePairingCode,
  type CloudflareRelayConfig,
  type CloudflareSecrets,
  type PairingCodePayload,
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
const SIGN_IN_TO_TURN_OFF = 'Sign in to Cloudflare again, then turn off.';
const KEYCHAIN_TEXT = 'Portato needs the system keychain to keep your Cloudflare sign-in safe.';
const BUSY_TEXT = 'Cloudflare setup is already running.';
const SIGN_IN_TO_ALICE = "Sign in to the Cloudflare account that holds this relay (Alice's account).";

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
  } = {},
): Promise<Rig> {
  let store: RemoteStore;
  let storeDir: string;
  let api: FakeCloudflare;
  let relay: FakeRelay;
  if (opts.after !== undefined) {
    ({ store, storeDir, api, relay } = opts.after);
  } else {
    storeDir = join(await tempDir(), 'remote');
    const opened = await openRemoteStore({ dir: storeDir, secretBox: opts.secretBox ?? reversingSecretBox() });
    store = opened;
    cleanups.push(() => opened.flush());
    if (opts.seed !== undefined) await store.setCloudflare(opts.seed.config, opts.seed.secrets);
    api = createFakeCloudflare();
    const started = await startFakeRelay(opts.seed?.secrets ?? { hostKey: newRelayKey(), accessKey: newRelayKey() });
    relay = started;
    cleanups.push(() => started.close());
    api.onUpload = (upload) => started.setKeyHashes(upload);
  }
  const sharing = { on: true };
  const opened: string[] = [];
  const focused = { count: 0 };
  const cf = createCloudflareRelay({
    store,
    hostId: () => HOST_ID,
    sharingOn: () => sharing.on,
    acceptConnection: (stream) => stream.destroy(),
    openExternal: async (url) => {
      opened.push(url);
    },
    focusApp: () => {
      focused.count += 1;
    },
    clientId: opts.clientId === undefined ? 'portato-client' : opts.clientId,
    onChange: () => {},
    deviceKind: 'rtx-spark',
    fetch: opts.fetch?.(api) ?? api.fetch,
    apiBaseUrl: FAKE_API_BASE,
    now: opts.now ?? (() => NOW),
    env: {},
    connectSocket: (o) => connectRelaySocket({ ...o, url: relay.url, allowInsecure: true, wsOptions: NO_KEEPALIVE }),
    ...(opts.loopbackPort !== undefined ? { loopbackPort: opts.loopbackPort } : {}),
  });
  cleanups.push(() => cf.dispose());
  return { store, storeDir, api, relay, cf, sharing, opened, focused };
}

/** `bob-token` reaches only Bob's account; every other token reaches the rig's own. */
function bobTokenTo(bob: FakeCloudflare): (api: FakeCloudflare) => typeof fetch {
  return (alice) => (input, init) =>
    ((init?.headers as Record<string, string> | undefined)?.Authorization === 'Bearer bob-token' ? bob : alice).fetch(
      input,
      init,
    );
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

  it('takes over the Worker a first setup left behind when Portato quit while turning on workers.dev', async () => {
    const first = await startRig();
    const enable = first.api.holdNext(`POST /accounts/${FAKE_ACCOUNT.id}/workers/scripts/${SCRIPT}/subdomain`);
    const cut = first.cf.setUpWithToken('cf-api-token');
    await enable.reached;
    first.cf.dispose();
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

  it('keeps a new sign-in that reaches the relay account: a later failure shows its own error, and Try again works', async () => {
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
    expect(rig.store.getCloudflareSecrets()?.apiToken).toBe('new-token');

    await rig.cf.retry();
    expect(rig.store.getCloudflareConfig()?.deployedVersion).toBe(RELAY_VERSION);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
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

  it('tries the revoke of a turn off again only after no answer, 429 or 5xx, at most 3 times, and still turns off', async () => {
    const revoke = `POST ${CLOUDFLARE_REVOKE_ENDPOINT}`;
    const turnOff = async (prepare: (api: FakeCloudflare) => void): Promise<Rig> => {
      const rig = await startRig({
        seed: seeded(
          { auth: 'oauth' },
          { apiToken: null, oauth: { accessToken: 'a', refreshToken: 'oauth-refresh-0', expiresAt: NOW + 3_600_000 } },
        ),
      });
      rig.api.scripts.set(SCRIPT, true);
      prepare(rig.api);
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      let done = false;
      const off = rig.cf.turnOff().finally(() => (done = true));
      while (!done) await vi.advanceTimersByTimeAsync(500);
      await off;
      vi.useRealTimers();
      expect(rig.api.scripts.has(SCRIPT)).toBe(false);
      expect(rig.store.getCloudflareConfig()).toBeNull();
      expect(rig.store.getCloudflareSecrets()).toBeNull();
      return rig;
    };
    const revokes = (rig: Rig): number =>
      rig.api.calls.filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT).length;

    expect(revokes(await turnOff((api) => api.failNext(revoke, 503, [])))).toBe(2);
    expect(revokes(await turnOff((api) => api.failNext(revoke, 400, [])))).toBe(1);
    const offline = await turnOff((api) => {
      for (let i = 0; i < 3; i++) api.dropNext(revoke);
    });
    expect(revokes(offline)).toBe(3);
  });

  it('keeps the relay when Cloudflare cannot delete it', async () => {
    const rig = await startRig({ seed: seeded() });
    rig.api.scripts.set(SCRIPT, true);
    rig.api.failNext('DELETE ', 500, [10013]);
    await expect(rig.cf.turnOff()).rejects.toThrow(DELETE_FAILED_TEXT);
    expect(rig.store.getCloudflareConfig()).not.toBeNull();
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
  async function freePort(): Promise<number> {
    const net = await import('node:net');
    return await new Promise((resolve) => {
      const server = net.createServer();
      server.listen(0, '127.0.0.1', () => {
        const port = (server.address() as { port: number }).port;
        server.close(() => resolve(port));
      });
    });
  }

  it('opens the browser with PKCE and deploys from the callback', async () => {
    const port = await freePort();
    const rig = await startRig({ loopbackPort: port });
    await rig.cf.setUp();
    expect(rig.cf.getState()).toMatchObject({ status: 'browser', progress: null });
    const auth = new URL(rig.opened[0]!);
    expect(auth.searchParams.get('client_id')).toBe('portato-client');
    expect(auth.searchParams.get('code_challenge_method')).toBe('S256');
    expect(auth.searchParams.get('redirect_uri')).toBe('http://127.0.0.1:47615/cloudflare/callback');
    const state = auth.searchParams.get('state')!;
    expect(rig.focused.count).toBe(0);

    const page = await fetch(`http://127.0.0.1:${port}/cloudflare/callback?code=the-code&state=${state}`);
    expect(await page.text()).toContain('Cloudflare is connected to Portato');
    expect(rig.focused.count).toBe(1);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    const exchange = rig.api.calls.find((call) => call.path === CLOUDFLARE_TOKEN_ENDPOINT);
    expect(exchange?.form?.get('code')).toBe('the-code');
    expect(exchange?.form?.get('code_verifier')?.length).toBeGreaterThanOrEqual(43);
    expect(rig.store.getCloudflareConfig()?.auth).toBe('oauth');
    expect(rig.cf.getState().auth).toBe('oauth');
  });

  it('signing in again ends the sign-in it replaces, once', async () => {
    const port = await freePort();
    const seed = seeded(
      { auth: 'oauth' },
      { apiToken: null, oauth: { accessToken: 'old-access', refreshToken: 'old-refresh', expiresAt: NOW + 3_600_000 } },
    );
    const rig = await startRig({ seed, loopbackPort: port });
    rig.api.subdomain = 'alice';
    rig.api.scripts.set(SCRIPT, true);
    await rig.cf.signIn();
    const state = new URL(rig.opened[0]!).searchParams.get('state')!;
    await fetch(`http://127.0.0.1:${port}/cloudflare/callback?code=the-code&state=${state}`);
    await vi.waitFor(() => expect(rig.cf.getState().status).toBe('ready'));
    expect(rig.store.getCloudflareSecrets()?.oauth?.refreshToken).toBe('oauth-refresh-1');
    const revoked = rig.api.calls.filter((call) => call.path === CLOUDFLARE_REVOKE_ENDPOINT);
    expect(revoked.map((call) => call.form?.get('token'))).toEqual(['old-refresh']);
  });

  it('cancels the wait, and times out after ten minutes', async () => {
    const port = await freePort();
    const rig = await startRig({ loopbackPort: port });
    await rig.cf.setUp();
    rig.cf.cancel();
    expect(rig.cf.getState()).toMatchObject({ status: 'not-set-up', error: null });
    await expect(fetch(`http://127.0.0.1:${port}/cloudflare/callback?code=x&state=y`)).rejects.toThrow();

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    await rig.cf.setUp();
    vi.advanceTimersByTime(BROWSER_WAIT_MS);
    expect(rig.cf.getState()).toMatchObject({ status: 'error', error: SIGN_IN_TIMED_OUT_TEXT });
  });

  it('needs an API token in a build without an OAuth client', async () => {
    const rig = await startRig({ clientId: null });
    expect(rig.cf.getState().oauthAvailable).toBe(false);
    await expect(rig.cf.setUp()).rejects.toThrow(NO_OAUTH_TEXT);
    expect(rig.cf.getState().tokenTemplateUrl.startsWith('https://dash.cloudflare.com/')).toBe(true);
  });
});

describe('Cloudflare relay in the store and the pairing code', () => {
  const RELAY_URL = 'https://portato-relay-a1b2c3d4.alice.workers.dev';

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
