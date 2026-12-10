/**
 * An mlx serve server's bearer token kept in 1Password: the link reader, the reply reader, the 2-minute wait and its
 * failure lines, the store's `tokenLink`, and the manager's `set-token-link` and connect. The 1Password helper is a
 * fake call here; the real `@1password/sdk` is never loaded.
 */

import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  REMOTE_CONNECT_CALL_MS,
  REMOTE_ENGINE_START_WAIT_MS,
  REMOTE_HOST_API_MS,
  REMOTE_TOKEN_LINK_WAIT_MS,
  type ApiResponse,
  type RemoteState,
  type RemoteTokenLink,
  type SavedRemoteHost,
} from '@mlx-node/dashboard';
import { afterEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test';

import { isRemoteState, isRemoteTokenLink } from '../../dashboard/src/remote/types.js';
import { readRemoteCallMessage, REMOTE_CALL_MESSAGE } from '../src/control-panel/liveness.js';
import { createRemoteManager, type RemoteManager, type RemoteManagerOptions } from '../src/remote/manager.js';
import { openRemoteStore, type SecretBox } from '../src/remote/store.js';
import {
  readLinkedToken,
  readRemoteTokenLink,
  readTokenReply,
  TOKEN_LINK_TEXT,
  TOKEN_LINK_WAIT_MS,
  tokenLinkFailure,
  tokenLinkRequest,
} from '../src/remote/token-link.js';

const LINKED = 'linked-bearer-7f3a9c';
const TYPED = 'typed-bearer-0b1d';

const LINK: RemoteTokenLink = {
  account: 'Personal',
  vaultId: 'v1',
  itemId: 'lab',
  sectionId: null,
  fieldId: 'credential',
};

const cleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  vi.useRealTimers();
  for (const fn of cleanups.splice(0).reverse()) {
    try {
      await fn();
    } catch {
      // A cleanup that fails leaves nothing a later test reads.
    }
  }
});

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'portato-token-link-'));
  cleanups.push(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

function xorBox(): SecretBox {
  const flip = (bytes: Buffer): Buffer => Buffer.from(bytes.map((byte) => byte ^ 0x5a));
  return {
    isAvailable: () => true,
    isOsBacked: () => true,
    encrypt: (plaintext) => flip(Buffer.from(plaintext, 'utf8')),
    decrypt: (ciphertext) => flip(ciphertext).toString('utf8'),
  };
}

/** Every file under `dir`, as text. */
async function filesUnder(dir: string): Promise<string> {
  let text = '';
  for (const name of await readdir(dir, { recursive: true })) {
    try {
      text += await readFile(join(dir, String(name)), 'latin1');
    } catch {
      // A folder.
    }
  }
  return text;
}

describe('the token link reader', () => {
  it('reads a link with exactly its five fields, null for null, and nothing else', () => {
    expect(readRemoteTokenLink(LINK)).toEqual(LINK);
    expect(readRemoteTokenLink({ ...LINK, sectionId: 'details' })).toEqual({ ...LINK, sectionId: 'details' });
    expect(readRemoteTokenLink(null)).toBeNull();
    const { fieldId: _fieldId, ...short } = LINK;
    for (const bad of [
      undefined,
      'op://Personal/lab/credential',
      [LINK],
      short,
      { ...LINK, value: LINKED },
      { ...LINK, account: '' },
      { ...LINK, vaultId: '' },
      { ...LINK, itemId: 7 },
      { ...LINK, sectionId: '' },
      { ...LINK, fieldId: 'a\nb' },
    ]) {
      expect(readRemoteTokenLink(bad)).toBe('invalid');
    }
  });

  it("takes exactly the links the page's reader takes", () => {
    const { fieldId: _fieldId, ...short } = LINK;
    for (const value of [
      LINK,
      { ...LINK, sectionId: 'details' },
      { ...LINK, account: 'a'.repeat(128) },
      { ...LINK, account: 'a'.repeat(129) },
      { ...LINK, itemId: 'x\u007f' },
      { ...LINK, value: LINKED },
      short,
      [],
      'op://Personal/lab/credential',
    ]) {
      expect(isRemoteTokenLink(value)).toBe(readRemoteTokenLink(value) !== 'invalid');
    }
  });

  it('is the dashboard type, and waits as long as the dashboard says, inside the connect call', () => {
    expectTypeOf<Exclude<ReturnType<typeof readRemoteTokenLink>, 'invalid'>>().toEqualTypeOf<RemoteTokenLink | null>();
    expect(TOKEN_LINK_WAIT_MS).toBe(REMOTE_TOKEN_LINK_WAIT_MS);
    expect(REMOTE_CONNECT_CALL_MS).toBeGreaterThan(TOKEN_LINK_WAIT_MS);
    // A connect that starts the engine first: the start call, then the wait for it to serve.
    expect(REMOTE_CONNECT_CALL_MS).toBeGreaterThan(REMOTE_HOST_API_MS + REMOTE_ENGINE_START_WAIT_MS);
  });

  it('asks the helper for that field with one resolve-key', () => {
    expect(tokenLinkRequest(LINK)).toEqual({ op: 'resolve-key', ...LINK });
  });
});

describe('the token reply reader', () => {
  it('takes a key trimmed when it is printable ASCII with no space', () => {
    expect(readTokenReply({ kind: 'key-secret', value: `  ${LINKED}\n` })).toEqual({ token: LINKED });
  });

  it('refuses a value that is no bearer token', () => {
    for (const value of ['two words', 'tab\there', 'café', ' \n ']) {
      expect(readTokenReply({ kind: 'key-secret', value })).toEqual({ code: 'not-allowed' });
    }
  });

  it("passes 1Password's code, and makes anything else failed", () => {
    expect(readTokenReply({ kind: 'code', code: 'link-off' })).toEqual({ code: 'link-off' });
    for (const reply of [
      { kind: 'code', code: 'no such code' },
      { kind: 'key-secret', value: LINKED, extra: 1 },
      { kind: 'key-secret', value: '' },
      { kind: 'secret', value: LINKED },
      { kind: 'stopped' },
      null,
      LINKED,
      [],
    ]) {
      expect(readTokenReply(reply)).toEqual({ code: 'failed' });
    }
  });
});

describe('the 2-minute wait', () => {
  it('answers timed-out at 2 minutes, not before, and drops the late answer', async () => {
    vi.useFakeTimers();
    let answer: (reply: unknown) => void = () => {};
    const call = vi.fn(() => new Promise<unknown>((resolve) => (answer = resolve)));
    let read: unknown;
    void readLinkedToken(call, LINK).then((value) => (read = value));
    await vi.advanceTimersByTimeAsync(TOKEN_LINK_WAIT_MS - 1);
    expect(read).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    expect(read).toEqual({ code: 'timed-out' });
    answer({ kind: 'key-secret', value: LINKED });
    await vi.advanceTimersByTimeAsync(0);
    expect(read).toEqual({ code: 'timed-out' });
    expect(call).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  // Mutation: the timer or the caller's stop does not abort the call's signal → the helper keeps its Touch ID prompt
  // and reads the vault for a token nobody waits for.
  it("aborts the call's signal at 2 minutes or when the caller stops it, and asks nothing once stopped", async () => {
    vi.useFakeTimers();
    const signals: AbortSignal[] = [];
    const call = (_request: unknown, cancel: AbortSignal): Promise<unknown> => {
      signals.push(cancel);
      return new Promise<unknown>(() => {});
    };
    let read: unknown;
    void readLinkedToken(call, LINK).then((value) => (read = value));
    await vi.advanceTimersByTimeAsync(TOKEN_LINK_WAIT_MS - 1);
    expect(signals.map((signal) => signal.aborted)).toEqual([false]);
    await vi.advanceTimersByTimeAsync(1);
    expect(read).toEqual({ code: 'timed-out' });
    expect(signals[0]!.aborted).toBe(true);

    const stop = new AbortController();
    const stopped = readLinkedToken(call, LINK, TOKEN_LINK_WAIT_MS, stop.signal);
    expect(signals[1]!.aborted).toBe(false);
    stop.abort();
    expect(signals[1]!.aborted).toBe(true);
    expect(await stopped).toEqual({ code: 'timed-out' });
    expect(vi.getTimerCount()).toBe(0);
    expect(await readLinkedToken(call, LINK, TOKEN_LINK_WAIT_MS, stop.signal)).toEqual({ code: 'timed-out' });
    expect(signals).toHaveLength(2);

    const answered: AbortSignal[] = [];
    const kept = await readLinkedToken((_request, cancel) => {
      answered.push(cancel);
      return Promise.resolve({ kind: 'key-secret', value: LINKED });
    }, LINK);
    expect(kept).toEqual({ token: LINKED });
    await vi.advanceTimersByTimeAsync(TOKEN_LINK_WAIT_MS);
    expect(answered.map((signal) => signal.aborted)).toEqual([false]);
  });

  it('drops an answer MAIN handles past the 2 minutes, though its timer has not run yet', async () => {
    vi.useFakeTimers({ toFake: ['performance'] });
    for (const [late, read] of [
      [TOKEN_LINK_WAIT_MS - 1, { token: LINKED }],
      [TOKEN_LINK_WAIT_MS, { code: 'timed-out' }],
    ] as const) {
      const answer = (): Promise<unknown> => {
        // MAIN was busy this long: the answer and the timer are both due, and the answer runs first.
        vi.advanceTimersByTime(late);
        return Promise.resolve({ kind: 'key-secret', value: LINKED });
      };
      expect(await readLinkedToken(answer, LINK)).toEqual(read);
    }
  });

  it('answers the token at once, and makes a throw or a rejection failed', async () => {
    vi.useFakeTimers();
    await expect(readLinkedToken(() => Promise.resolve({ kind: 'key-secret', value: LINKED }), LINK)).resolves.toEqual({
      token: LINKED,
    });
    expect(vi.getTimerCount()).toBe(0);
    await expect(readLinkedToken(() => Promise.reject(new Error(LINKED)), LINK)).resolves.toEqual({ code: 'failed' });
    await expect(
      readLinkedToken(() => {
        throw new Error('the helper is gone');
      }, LINK),
    ).resolves.toEqual({ code: 'failed' });
    expect(vi.getTimerCount()).toBe(0);
  });

  it('says one fixed line per code, and never the code text alone', () => {
    expect(tokenLinkFailure('timed-out')).toEqual({
      code: 'E_TIMEOUT',
      message: '1Password did not answer in 2 minutes. Nothing was sent to the server.',
      reason: 'timed-out',
    });
    expect(tokenLinkFailure('link-off')).toMatchObject({ code: 'E_UNAVAILABLE', message: TOKEN_LINK_TEXT.linkOff });
    expect(tokenLinkFailure('not-found').message).toBe(TOKEN_LINK_TEXT.gone);
    expect(tokenLinkFailure('no-field').message).toBe(TOKEN_LINK_TEXT.gone);
    expect(tokenLinkFailure('not-allowed').message).toBe(TOKEN_LINK_TEXT.notToken);
    expect(tokenLinkFailure('refused')).toMatchObject({ code: 'E_UNAVAILABLE', message: TOKEN_LINK_TEXT.failed });
    expect(tokenLinkFailure('failed').message).toBe(TOKEN_LINK_TEXT.failed);
    for (const line of Object.values(TOKEN_LINK_TEXT)) {
      expect(line).not.toContain('—');
      expect(line.endsWith('.')).toBe(true);
    }
  });
});

function mlxServeHost(change: Partial<SavedRemoteHost> = {}): SavedRemoteHost {
  return {
    hostId: 'lab-host',
    name: 'Lab',
    kind: 'mlx-serve',
    host: '127.0.0.1',
    port: 8080,
    addresses: ['127.0.0.1'],
    baseUrl: 'http://127.0.0.1:8080',
    scope: 'inference',
    pqVerified: false,
    lastConnectedAt: null,
    addedAt: 1,
    tokenLink: null,
    ...change,
  };
}

describe("the store's token link", () => {
  it('keeps the link across a reopen, hands out copies, and keeps the typed token beside it', async () => {
    const dir = await tempDir();
    const store = await openRemoteStore({ dir, secretBox: xorBox() });
    await store.upsertSavedHost(mlxServeHost(), TYPED);
    expect(await store.setSavedHostTokenLink('lab-host', LINK)).toBe(true);
    expect(await store.setSavedHostTokenLink('gone', LINK)).toBe(false);
    const read = store.getSavedHost('lab-host')!;
    read.tokenLink!.itemId = 'changed';
    expect(store.getSavedHost('lab-host')?.tokenLink).toEqual(LINK);
    await store.flush();

    const reopened = await openRemoteStore({ dir, secretBox: xorBox() });
    expect(reopened.getSavedHost('lab-host')?.tokenLink).toEqual(LINK);
    expect(reopened.getHostToken('lab-host')).toBe(TYPED);
    await reopened.setSavedHostTokenLink('lab-host', null);
    await reopened.flush();
    expect((await openRemoteStore({ dir, secretBox: xorBox() })).getSavedHost('lab-host')?.tokenLink).toBeNull();
  });

  it('keeps no link in memory when config.json could not be written, so no later write saves it', async () => {
    const dir = await tempDir();
    let failNext = false;
    const store = await openRemoteStore({
      dir,
      secretBox: xorBox(),
      writePrivateFile: async (path, text) => {
        if (failNext && path.endsWith('config.json')) {
          failNext = false;
          throw new Error('disk full');
        }
        await writeFile(path, text, { mode: 0o600 });
      },
    });
    await store.upsertSavedHost(mlxServeHost(), TYPED);
    failNext = true;
    await expect(store.setSavedHostTokenLink('lab-host', LINK)).rejects.toThrow('disk full');
    expect(store.getSavedHost('lab-host')?.tokenLink).toBeNull();
    await store.renameSavedHost('lab-host', 'Lab two');
    await store.flush();
    expect((await openRemoteStore({ dir, secretBox: xorBox() })).getSavedHost('lab-host')).toMatchObject({
      name: 'Lab two',
      tokenLink: null,
    });
  });

  it('keeps a sharing change queued before the link write on disk, and the link too', async () => {
    const dir = await tempDir();
    const store = await openRemoteStore({ dir, secretBox: xorBox() });
    await store.upsertSavedHost(mlxServeHost(), TYPED);
    await store.updateHostConfig({ mode: 'control' });
    const lowered = store.updateHostConfig({ mode: 'off' });
    const linked = store.setSavedHostTokenLink('lab-host', LINK);
    await Promise.all([lowered, linked]);
    await store.flush();

    const reopened = await openRemoteStore({ dir, secretBox: xorBox() });
    expect(reopened.getHostConfig().mode).toBe('off');
    expect(reopened.getSavedHost('lab-host')?.tokenLink).toEqual(LINK);
  });

  it('reads a host saved before links as having none, and drops a host whose link is bad', async () => {
    const dir = await tempDir();
    const store = await openRemoteStore({ dir, secretBox: xorBox() });
    await store.upsertSavedHost(mlxServeHost(), TYPED);
    await store.upsertSavedHost(mlxServeHost({ hostId: 'bad-host', name: 'Bad' }), TYPED);
    await store.flush();
    const path = join(dir, 'config.json');
    const config = JSON.parse(await readFile(path, 'utf8')) as { savedHosts: Array<Record<string, unknown>> };
    delete config.savedHosts[0]!.tokenLink;
    config.savedHosts[1]!.tokenLink = { ...LINK, value: LINKED };
    await writeFile(path, JSON.stringify(config));

    const reopened = await openRemoteStore({ dir, secretBox: xorBox() });
    expect(reopened.getSavedHost('lab-host')?.tokenLink).toBeNull();
    expect(reopened.getSavedHost('bad-host')).toBeUndefined();
  });
});

interface MockServer {
  url: string;
  port: number;
  /** The authorization header of each request past `/health`. */
  bearers: Array<string | undefined>;
}

/** An mlx serve that answers `/v1/models` only with `Bearer <token>`, and nothing at all until `held` settles. */
async function mockMlxServe(token: string, held: Promise<void> = Promise.resolve()): Promise<MockServer> {
  const bearers: Array<string | undefined> = [];
  const answer = (req: http.IncomingMessage, res: http.ServerResponse): void => {
    if (req.url === '/health' || req.url === '/v1/health') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    bearers.push(req.headers.authorization);
    if (req.headers.authorization !== `Bearer ${token}`) {
      res.writeHead(401, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Unauthorized' } }));
      return;
    }
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: 'Qwen3-8B-4bit' }] }));
      return;
    }
    res.writeHead(404);
    res.end();
  };
  const server = http.createServer((req, res) => void held.then(() => answer(req, res)));
  const port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve((server.address() as AddressInfo).port));
  });
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  );
  return { url: `http://127.0.0.1:${String(port)}`, port, bearers };
}

interface ManagerRig {
  manager: RemoteManager;
  dir: string;
  /** Each request MAIN sent the 1Password helper. */
  asked: unknown[];
  /** The cancel signal of each request in `asked`. */
  cancels: Array<AbortSignal | undefined>;
  states: RemoteState[];
}

async function managerRig(
  answer: (request: unknown) => Promise<unknown>,
  options: { dir?: string; init?: boolean; extra?: Partial<RemoteManagerOptions> } = {},
): Promise<ManagerRig> {
  const dir = options.dir ?? (await tempDir());
  const asked: unknown[] = [];
  const cancels: Array<AbortSignal | undefined> = [];
  const states: RemoteState[] = [];
  const manager = createRemoteManager({
    remoteDir: dir,
    secretBox: xorBox(),
    bindHost: '127.0.0.1',
    gatewayPortOverride: 0,
    mdnsSocketFactory: () => Promise.reject(new Error('no mDNS in this test')),
    getLanAddresses: () => ({ ipv4: ['127.0.0.1'], ipv6: [] }),
    mdnsGoodbyeDelayMs: 0,
    mdnsQueryIntervalMs: 0,
    mdnsSweepIntervalMs: 0,
    healthIntervalMs: 0,
    getInferenceTarget: () => null,
    openHostControlPort: () => Promise.resolve(null),
    attachRemoteControlRenderer: () => {},
    restoreLocalRenderer: () => {},
    publishEndpoint: () => Promise.resolve(() => Promise.resolve()),
    onStateChange: (state) => states.push(state),
    onePassword: (request, cancel) => {
      asked.push(structuredClone(request));
      cancels.push(cancel);
      return answer(request);
    },
    ...options.extra,
  });
  cleanups.push(() => manager.dispose());
  if (options.init !== false) await manager.init();
  return { manager, dir, asked, cancels, states };
}

async function addServer(rig: ManagerRig, url: string, token?: string): Promise<SavedRemoteHost> {
  const added = await rig.manager.handleAction({
    action: 'add-manual-host',
    payload: token === undefined ? { name: 'Lab', url } : { name: 'Lab', url, token },
  });
  if (!added.ok) throw new Error(added.message);
  return added.body as SavedRemoteHost;
}

function connect(rig: ManagerRig, hostId: string): Promise<ApiResponse> {
  return rig.manager.handleAction({ action: 'connect', payload: { mode: 'remote-engine', hostId } });
}

const keyReply = (): Promise<unknown> => Promise.resolve({ kind: 'key-secret', value: LINKED });

describe("the manager's token link", () => {
  it('connects with the token read once from 1Password, kept nowhere on disk', async () => {
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(keyReply);
    const host = await addServer(rig, server.url, TYPED);
    expect(host.tokenLink).toBeNull();

    const set = await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    expect(set).toMatchObject({ ok: true, status: 200 });
    expect((set as { body: RemoteState }).body.savedHosts[0]?.tokenLink).toEqual(LINK);
    expect(rig.states.at(-1)?.savedHosts[0]?.tokenLink).toEqual(LINK);
    expect(rig.asked).toEqual([]);

    const connected = await connect(rig, host.hostId);
    expect(connected).toMatchObject({ ok: true });
    expect(rig.asked).toEqual([{ op: 'resolve-key', ...LINK }]);
    expect(server.bearers.every((bearer) => bearer === `Bearer ${LINKED}`)).toBe(true);
    expect(server.bearers.length).toBeGreaterThan(0);
    expect(rig.manager.getRemoteEngineSnapshot()).toMatchObject({ status: 'connected' });

    expect(await filesUnder(rig.dir)).not.toContain(LINKED);
    expect(JSON.stringify([connected, rig.states])).not.toContain(LINKED);

    // The page reads the state MAIN sends, and refuses a host whose link carries more than ids.
    const state = structuredClone(rig.manager.getState());
    expect(isRemoteState(state)).toBe(true);
    expect(
      isRemoteState({ ...state, savedHosts: [{ ...state.savedHosts[0], tokenLink: { ...LINK, value: 'x' } }] }),
    ).toBe(false);
    const { tokenLink: _tokenLink, ...unlinked } = state.savedHosts[0]!;
    expect(isRemoteState({ ...state, savedHosts: [unlinked] })).toBe(false);
  });

  it('connects with the typed token again once the link is cleared, asking 1Password nothing', async () => {
    const server = await mockMlxServe(TYPED);
    const rig = await managerRig(keyReply);
    const host = await addServer(rig, server.url, TYPED);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    expect(await connect(rig, host.hostId)).toMatchObject({ ok: false });
    expect(rig.asked).toHaveLength(1);

    const cleared = await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: null });
    expect((cleared as { body: RemoteState }).body.savedHosts[0]?.tokenLink).toBeNull();
    expect(await connect(rig, host.hostId)).toMatchObject({ ok: true });
    expect(rig.asked).toHaveLength(1);
    expect(server.bearers.at(-1)).toBe(`Bearer ${TYPED}`);
  });

  it("says what 1Password answered, sends the server nothing, and keeps 1Password's text out", async () => {
    const server = await mockMlxServe(LINKED);
    const cases: Array<[unknown, { code: string; status: number; reason: string; message: string }]> = [
      [
        { kind: 'code', code: 'link-off' },
        { code: 'E_UNAVAILABLE', status: 503, reason: 'link-off', message: TOKEN_LINK_TEXT.linkOff },
      ],
      [
        { kind: 'code', code: 'not-found' },
        { code: 'E_UNAVAILABLE', status: 503, reason: 'not-found', message: TOKEN_LINK_TEXT.gone },
      ],
      [
        { kind: 'key-secret', value: 'has a space' },
        { code: 'E_UNAVAILABLE', status: 503, reason: 'not-allowed', message: TOKEN_LINK_TEXT.notToken },
      ],
      [{ kind: 'stopped' }, { code: 'E_UNAVAILABLE', status: 503, reason: 'failed', message: TOKEN_LINK_TEXT.failed }],
    ];
    for (const [reply, failure] of cases) {
      const rig = await managerRig(() => Promise.resolve(reply));
      const host = await addServer(rig, server.url);
      await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
      const res = await connect(rig, host.hostId);
      expect(res).toEqual({ ok: false, ...failure });
      expect(JSON.stringify(res)).not.toContain('has a space');
      expect(rig.manager.getState().active.mode).toBe('local');
    }
    expect(server.bearers).toEqual([]);
  });

  it('answers E_TIMEOUT after 2 minutes with no answer, and sends the server nothing', async () => {
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(() => new Promise<unknown>(() => {}));
    const host = await addServer(rig, server.url, TYPED);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    let res: ApiResponse | undefined;
    void connect(rig, host.hostId).then((value) => (res = value));
    await vi.advanceTimersByTimeAsync(TOKEN_LINK_WAIT_MS - 1);
    expect(res).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    expect(res).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      reason: 'timed-out',
      message: TOKEN_LINK_TEXT.timedOut,
    });
    expect(server.bearers).toEqual([]);
  });

  it('sends the server nothing when 1Password answered past the 2 minutes, before the wait ended', async () => {
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(() => {
      vi.advanceTimersByTime(TOKEN_LINK_WAIT_MS);
      return keyReply();
    });
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    vi.useFakeTimers({ toFake: ['performance'] });
    expect(await connect(rig, host.hostId)).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      reason: 'timed-out',
      message: TOKEN_LINK_TEXT.timedOut,
    });
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.mode).toBe('local');
  });

  it('answers failed with no 1Password helper at all', async () => {
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(keyReply, { extra: { onePassword: undefined } });
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    expect(await connect(rig, host.hostId)).toMatchObject({ ok: false, reason: 'failed' });
    expect(server.bearers).toEqual([]);
  });

  it('refuses a link for a server it does not have, a paired Mac, or a bad link', async () => {
    const dir = await tempDir();
    const store = await openRemoteStore({ dir, secretBox: xorBox() });
    await store.upsertSavedHost(
      mlxServeHost({
        hostId: 'studio',
        name: 'Mac Studio',
        kind: 'portato',
        baseUrl: undefined,
        scope: 'control',
        certFingerprint256: `${'AB:'.repeat(31)}AB`,
      }),
      'device-token',
    );
    await store.upsertSavedHost(mlxServeHost(), TYPED);
    await store.flush();
    const rig = await managerRig(keyReply, { dir });
    expect(await rig.manager.handleAction({ action: 'set-token-link', hostId: 'gone', link: LINK })).toMatchObject({
      ok: false,
      code: 'E_NOT_FOUND',
    });
    expect(await rig.manager.handleAction({ action: 'set-token-link', hostId: 'studio', link: LINK })).toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
      message: 'Only an mlx serve server takes a token from 1Password.',
    });
    expect(
      await rig.manager.handleAction({
        action: 'set-token-link',
        hostId: 'lab-host',
        link: { ...LINK, value: LINKED } as RemoteTokenLink,
      }),
    ).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
    expect(await rig.manager.handleAction({ action: 'set-token-link', hostId: '', link: null })).toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
    });
    expect(rig.manager.getState().savedHosts.map((host) => host.tokenLink)).toEqual([null, null]);
  });

  it('does not resume a linked server at app start, so 1Password never asks at launch', async () => {
    const server = await mockMlxServe(LINKED);
    const dir = await tempDir();
    const store = await openRemoteStore({ dir, secretBox: xorBox() });
    await store.upsertSavedHost(mlxServeHost({ baseUrl: server.url, port: server.port, tokenLink: LINK }), TYPED);
    await store.setActivePreference({ mode: 'remote-engine', hostId: 'lab-host' });
    await store.flush();

    const rig = await managerRig(keyReply, { dir });
    expect(rig.asked).toEqual([]);
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.mode).toBe('local');
    expect(rig.manager.getRemoteEngineSnapshot()).toBeNull();
  });
});

describe('a connect waiting for its linked token', () => {
  /** A helper whose every answer waits until the test gives it. */
  function heldHelper() {
    const held: Array<(reply: unknown) => void> = [];
    return {
      held,
      answer: () => new Promise<unknown>((resolve) => held.push(resolve)),
      give(reply: unknown = { kind: 'key-secret', value: LINKED }): void {
        held.shift()?.(reply);
      },
    };
  }

  /**
   * Real time a call that does not wait on the helper gets for its file writes, a loaded machine included; a call held
   * behind the helper's answer never settles before `give`, however long this is.
   */
  const SETTLE_MS = 2_000;

  /** Whether `promise` settles before {@link SETTLE_MS} passes. */
  async function settlesSoon<T>(promise: Promise<T>): Promise<T | 'pending'> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const pending = new Promise<'pending'>((resolve) => {
      timer = setTimeout(() => resolve('pending'), SETTLE_MS);
    });
    try {
      return await Promise.race([promise, pending]);
    } finally {
      clearTimeout(timer);
    }
  }

  /** Waits until the helper has been asked `count` times: a connect reached its wait. */
  async function askedTimes(rig: ManagerRig, count: number): Promise<void> {
    const deadline = Date.now() + SETTLE_MS;
    while (rig.asked.length < count && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 1));
    expect(rig.asked).toHaveLength(count);
  }

  it('holds no Forget behind it, and then finds its server gone', async () => {
    const server = await mockMlxServe(LINKED);
    const helper = heldHelper();
    const rig = await managerRig(helper.answer);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    const connecting = connect(rig, host.hostId);
    await askedTimes(rig, 1);
    const forgot = await settlesSoon(rig.manager.handleAction({ action: 'forget-host', hostId: host.hostId }));
    expect(forgot).toMatchObject({ ok: true });
    helper.give();
    expect(await connecting).toMatchObject({ ok: false, code: 'E_NOT_FOUND' });
    expect(server.bearers).toEqual([]);
  });

  it('is superseded by a Disconnect that arrives meanwhile, which answers at once, and sends the server nothing', async () => {
    const server = await mockMlxServe(LINKED);
    const helper = heldHelper();
    const rig = await managerRig(helper.answer);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    const connecting = connect(rig, host.hostId);
    await askedTimes(rig, 1);
    const local = await settlesSoon(rig.manager.handleAction({ action: 'connect', payload: { mode: 'local' } }));
    expect(local).toMatchObject({ ok: true });
    helper.give();
    expect(await connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.mode).toBe('local');
  });

  it('reads the token again when the link changed while it waited', async () => {
    const server = await mockMlxServe(LINKED);
    const helper = heldHelper();
    const rig = await managerRig(helper.answer);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    const connecting = connect(rig, host.hostId);
    await askedTimes(rig, 1);
    const moved: RemoteTokenLink = { ...LINK, fieldId: 'token' };
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: moved });
    helper.give({ kind: 'key-secret', value: 'old-field-bearer' });
    await askedTimes(rig, 2);
    helper.give();
    expect(await connecting).toMatchObject({ ok: true });
    expect(rig.asked).toEqual([
      { op: 'resolve-key', ...LINK },
      { op: 'resolve-key', ...moved },
    ]);
    expect(server.bearers.every((bearer) => bearer === `Bearer ${LINKED}`)).toBe(true);
  });

  it('reads a moved link before it queues too, so a Disconnect during that read answers at once and the server gets nothing', async () => {
    const server = await mockMlxServe(LINKED);
    const helper = heldHelper();
    const rig = await managerRig(helper.answer);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    const connecting = connect(rig, host.hostId);
    await askedTimes(rig, 1);
    await rig.manager.handleAction({
      action: 'set-token-link',
      hostId: host.hostId,
      link: { ...LINK, fieldId: 'token' },
    });
    helper.give({ kind: 'key-secret', value: 'old-field-bearer' });
    await askedTimes(rig, 2);
    const local = await settlesSoon(rig.manager.handleAction({ action: 'connect', payload: { mode: 'local' } }));
    expect(local).toMatchObject({ ok: true });
    helper.give();
    expect(await connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.mode).toBe('local');
  });

  it('leaves the queue to read a link set while it waited there, so a Disconnect during that read answers at once', async () => {
    let release: () => void = () => {};
    const slow = await mockMlxServe(TYPED, new Promise<void>((resolve) => (release = resolve)));
    const server = await mockMlxServe(LINKED);
    const helper = heldHelper();
    const rig = await managerRig(helper.answer);
    const first = await addServer(rig, slow.url, TYPED);
    const host = await addServer(rig, server.url);
    // The first connect holds the queue on its server's answer; the second queues behind it with no link to read.
    const firstConnect = connect(rig, first.hostId);
    const connecting = connect(rig, host.hostId);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    expect(rig.asked).toEqual([]);
    release();
    expect(await firstConnect).toMatchObject({ ok: true });
    await askedTimes(rig, 1);
    const local = await settlesSoon(rig.manager.handleAction({ action: 'connect', payload: { mode: 'local' } }));
    expect(local).toMatchObject({ ok: true });
    helper.give();
    expect(await connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.mode).toBe('local');
  });

  it('is superseded by a Disconnect that arrives while it waits in the queue with its token, and sends the server nothing', async () => {
    let release: () => void = () => {};
    const slow = await mockMlxServe(TYPED, new Promise<void>((resolve) => (release = resolve)));
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(keyReply);
    const first = await addServer(rig, slow.url, TYPED);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    const firstConnect = connect(rig, first.hostId);
    const connecting = connect(rig, host.hostId);
    // The token is read at once; the connect then waits in the queue behind the first one.
    await new Promise((resolve) => setImmediate(resolve));
    expect(rig.asked).toHaveLength(1);
    const local = rig.manager.handleAction({ action: 'connect', payload: { mode: 'local' } });
    release();
    expect(await firstConnect).toMatchObject({ ok: true });
    expect(await connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(await local).toMatchObject({ ok: true });
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.mode).toBe('local');
  });

  it('sends the server nothing when it waited in the queue with its token past the 2 minutes', async () => {
    let release: () => void = () => {};
    const slow = await mockMlxServe(TYPED, new Promise<void>((resolve) => (release = resolve)));
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(keyReply);
    const first = await addServer(rig, slow.url, TYPED);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    vi.useFakeTimers({ toFake: ['performance'] });
    const firstConnect = connect(rig, first.hostId);
    const connecting = connect(rig, host.hostId);
    // The token is read at once; the connect then waits in the queue behind the first one, past its 2 minutes.
    await new Promise((resolve) => setImmediate(resolve));
    expect(rig.asked).toHaveLength(1);
    vi.advanceTimersByTime(TOKEN_LINK_WAIT_MS);
    release();
    expect(await firstConnect).toMatchObject({ ok: true });
    expect(await connecting).toEqual({
      ok: false,
      code: 'E_TIMEOUT',
      status: 504,
      reason: 'timed-out',
      message: TOKEN_LINK_TEXT.late,
    });
    expect(server.bearers).toEqual([]);
    expect(rig.manager.getState().active.hostId).toBe(first.hostId);
  });

  it('waits 2 minutes in all for its token, however often the link moves', async () => {
    const server = await mockMlxServe(LINKED);
    const helper = heldHelper();
    const rig = await managerRig(helper.answer);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    let res: ApiResponse | undefined;
    void connect(rig, host.hostId).then((value) => (res = value));
    await vi.advanceTimersByTimeAsync(TOKEN_LINK_WAIT_MS - 30_000);
    await rig.manager.handleAction({
      action: 'set-token-link',
      hostId: host.hostId,
      link: { ...LINK, fieldId: 'token' },
    });
    helper.give({ kind: 'key-secret', value: 'old-field-bearer' });
    await vi.advanceTimersByTimeAsync(29_999);
    expect(rig.asked).toHaveLength(2);
    expect(res).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    expect(res).toMatchObject({ ok: false, code: 'E_TIMEOUT', reason: 'timed-out' });
    expect(server.bearers).toEqual([]);
  });
});

describe("a connect's 1Password read nobody waits for", () => {
  /** A helper that never answers: the read waits on Touch ID. */
  const neverAnswers = (): Promise<unknown> => new Promise<unknown>(() => {});

  async function waitingConnect(server: MockServer, typed?: string) {
    const rig = await managerRig(neverAnswers);
    const host = await addServer(rig, server.url, typed);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    const connecting = connect(rig, host.hostId);
    for (let tries = 0; rig.cancels.length === 0 && tries < 1_000; tries += 1) {
      await new Promise((resolve) => setImmediate(resolve));
    }
    expect(rig.cancels.map((signal) => signal?.aborted)).toEqual([false]);
    return { rig, host, connecting };
  }

  // Mutation: the manager hands the helper no cancel signal, or never aborts it → the Touch ID prompt stays up after the
  // connect gave up, and approving it reads the vault for nothing while it holds the helper's one-call queue.
  it('is stopped when the connect gives up at 2 minutes', async () => {
    const server = await mockMlxServe(LINKED);
    const rig = await managerRig(neverAnswers);
    const host = await addServer(rig, server.url);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: LINK });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    let res: ApiResponse | undefined;
    void connect(rig, host.hostId).then((value) => (res = value));
    await vi.advanceTimersByTimeAsync(TOKEN_LINK_WAIT_MS - 1);
    expect(rig.cancels.map((signal) => signal?.aborted)).toEqual([false]);
    await vi.advanceTimersByTimeAsync(1);
    expect(res).toMatchObject({ ok: false, code: 'E_TIMEOUT', reason: 'timed-out' });
    expect(rig.cancels.map((signal) => signal?.aborted)).toEqual([true]);
  });

  it('is stopped by a later connect request (Back to this Mac) and by the manager stopping', async () => {
    const server = await mockMlxServe(LINKED);
    const first = await waitingConnect(server);
    expect(await first.rig.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).toMatchObject({
      ok: true,
    });
    expect(first.rig.cancels[0]!.aborted).toBe(true);
    expect(await first.connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });

    const second = await waitingConnect(server);
    await second.rig.manager.dispose();
    expect(second.rig.cancels[0]!.aborted).toBe(true);
    expect(await second.connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(server.bearers).toEqual([]);
  });

  it('is stopped when its server is forgotten, and the connect finds the server gone', async () => {
    const server = await mockMlxServe(LINKED);
    const { rig, host, connecting } = await waitingConnect(server);
    expect(await rig.manager.handleAction({ action: 'forget-host', hostId: host.hostId })).toMatchObject({ ok: true });
    expect(rig.cancels[0]!.aborted).toBe(true);
    expect(await connecting).toMatchObject({ ok: false, code: 'E_NOT_FOUND' });
    expect(server.bearers).toEqual([]);
  });

  it('is stopped when the link is cleared, and the connect goes on with the token typed on this Mac', async () => {
    const server = await mockMlxServe(TYPED);
    const { rig, host, connecting } = await waitingConnect(server, TYPED);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: null });
    expect(rig.cancels[0]!.aborted).toBe(true);
    expect(await connecting).toMatchObject({ ok: true });
    expect(rig.asked).toHaveLength(1);
    expect(server.bearers.every((bearer) => bearer === `Bearer ${TYPED}`)).toBe(true);
  });

  it('is stopped when the link moves, and the new link is read at once; the same link again keeps the read', async () => {
    const server = await mockMlxServe(LINKED);
    const { rig, host, connecting } = await waitingConnect(server);
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: { ...LINK } });
    expect(rig.cancels.map((signal) => signal?.aborted)).toEqual([false]);
    const moved: RemoteTokenLink = { ...LINK, fieldId: 'token' };
    await rig.manager.handleAction({ action: 'set-token-link', hostId: host.hostId, link: moved });
    for (let tries = 0; rig.cancels.length < 2 && tries < 1_000; tries += 1) {
      await new Promise((resolve) => setImmediate(resolve));
    }
    expect(rig.asked).toEqual([
      { op: 'resolve-key', ...LINK },
      { op: 'resolve-key', ...moved },
    ]);
    expect(rig.cancels.map((signal) => signal?.aborted)).toEqual([true, false]);
    expect(await rig.manager.handleAction({ action: 'connect', payload: { mode: 'local' } })).toMatchObject({
      ok: true,
    });
    expect(rig.cancels.map((signal) => signal?.aborted)).toEqual([true, true]);
    expect(await connecting).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(server.bearers).toEqual([]);
  });

  it('is wired: MAIN hands the remote manager the 1Password host with its cancel', async () => {
    const index = await readFile(new URL('../src/main/index.ts', import.meta.url), 'utf8');
    const start = index.indexOf('remoteManager = createRemoteManager({');
    const block = index.slice(start, index.indexOf('\n  });\n', start));
    expect(start).toBeGreaterThan(-1);
    expect(block).toContain('onePassword: (request, cancel) => onePasswordHost.call(request, cancel),');
  });
});

describe('the set-token-link message', () => {
  const message = (request: unknown): unknown => ({ type: REMOTE_CALL_MESSAGE, id: '1', request });

  it('passes MAIN a link or null with exactly its keys', () => {
    expect(readRemoteCallMessage(message({ action: 'set-token-link', hostId: 'h', link: LINK }))).toMatchObject({
      request: { action: 'set-token-link', hostId: 'h', link: LINK },
    });
    expect(readRemoteCallMessage(message({ action: 'set-token-link', hostId: 'h', link: null }))).not.toBe('invalid');
  });

  it('drops a message with a missing or extra key, or a link carrying more than ids', () => {
    for (const request of [
      { action: 'set-token-link', hostId: 'h' },
      { action: 'set-token-link', link: LINK },
      { action: 'set-token-link', hostId: '', link: LINK },
      { action: 'set-token-link', hostId: 'h', link: LINK, token: LINKED },
      { action: 'set-token-link', hostId: 'h', link: { ...LINK, value: LINKED } },
      { action: 'set-token-link', hostId: 'h', link: 'op://Personal/lab/credential' },
    ]) {
      expect(readRemoteCallMessage(message(request))).toBe('invalid');
    }
  });
});
