/**
 * An mlx serve server's bearer token kept in 1Password, end to end in one process: the dashboard's real
 * `PasswordBookService` adds the key and posts `set-token-link` as the Control Panel does; MAIN's real broker checks the
 * message and hands it to the real `RemoteManager`, which keeps the link. A connect then reads the token through the real
 * 1Password host, which runs the real helper over a fake SDK, and sends it to a local mlx serve. The token is in the
 * server's request and nowhere else: not in a file, a route answer, the panel's port, a log or a broker event. Every hop
 * between processes crosses a `structuredClone`. The real `@1password/sdk` is never loaded here.
 */

import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  PasswordBookService,
  type ApiResponse,
  type RemoteActionRequest,
  type RemoteState,
  type SavedRemoteHost,
} from '@mlx-node/dashboard';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { chatPaths } from '../../dashboard/src/chat/paths.js';
import { hostTokenNote, keyRemoveNote, keyRowModel } from '../../dashboard/ui/src/lib/password-book-view.js';
import {
  ONEPASSWORD_CALL_MESSAGE,
  ONEPASSWORD_REPLY_MESSAGE,
  readOnePasswordReplyPost,
  readRemoteReplyPost,
  REMOTE_CALL_MESSAGE,
  REMOTE_REPLY_MESSAGE,
} from '../src/control-panel/liveness.js';
import { createControlPanelBroker, type BrokerEvent, type BrokerPort } from '../src/main/broker.js';
import { createOnePasswordHost } from '../src/main/onepassword-host.js';
import { createOnePasswordHelper, type HelperClient, type HelperSdk } from '../src/onepassword/helper.js';
import { readHelperCall } from '../src/onepassword/protocol.js';
import { createRemoteManager } from '../src/remote/manager.js';
import type { SecretBox } from '../src/remote/store.js';

const TOKEN = 'S3CRET-serve-bearer-41d7';

class DesktopSessionExpiredError extends Error {}
class RateLimitExceededError extends Error {}
class AuthExpiredError extends Error {}
class FakeAuth {
  constructor(readonly accountName: string) {}
}

const VAULTS = [{ id: 'v1', title: 'Personal', vaultType: 'personal', description: '', activeItemCount: 1 }];

const ITEMS = [
  {
    id: 'lab',
    title: 'Lab server',
    category: 'ApiCredentials',
    vaultId: 'v1',
    websites: [],
    fields: [{ id: 'credential', title: 'credential', fieldType: 'Concealed', value: TOKEN }],
  },
];

function fakeHelper() {
  const sdkCalls: string[] = [];
  const clientOf = (account: string): HelperClient => ({
    vaults: {
      list: () => {
        sdkCalls.push(`vaults.list ${account}`);
        return Promise.resolve(structuredClone(VAULTS));
      },
    },
    items: {
      list: (vaultId) => {
        sdkCalls.push(`items.list ${account}`);
        return Promise.resolve(
          ITEMS.filter((item) => item.vaultId === vaultId).map(({ fields: _fields, ...overview }) => ({
            ...structuredClone(overview),
            tags: [],
            state: 'active',
          })),
        );
      },
      get: (vaultId, itemId) => {
        sdkCalls.push(`items.get ${account} ${itemId}`);
        const item = ITEMS.find((one) => one.vaultId === vaultId && one.id === itemId);
        if (item === undefined) return Promise.reject(new Error('item not found'));
        return Promise.resolve({ ...structuredClone(item), sections: [], notes: '', tags: [], version: 1, files: [] });
      },
      getAll: (vaultId, itemIds) => {
        sdkCalls.push(`items.getAll ${account} ${itemIds.join(',')}`);
        const individualResponses = itemIds.map((itemId) => {
          const item = ITEMS.find((one) => one.vaultId === vaultId && one.id === itemId);
          if (item === undefined) return { error: { type: 'itemNotFound' } };
          return { content: { ...structuredClone(item), sections: [], notes: '', tags: [], version: 1, files: [] } };
        });
        return Promise.resolve({ individualResponses });
      },
      create: () => Promise.reject(new Error('no create here')),
      put: () => Promise.reject(new Error('no put here')),
    },
  });
  const sdk: HelperSdk<FakeAuth> = {
    createClient: (config) => Promise.resolve(clientOf(config.auth.accountName)),
    DesktopAuth: FakeAuth,
    DesktopSessionExpiredError,
    RateLimitExceededError,
    AuthExpiredError,
    Secrets: {
      generatePassword: () => {
        throw new Error('no password here');
      },
    },
  };
  const helper = createOnePasswordHelper({
    loadSdk: () => Promise.resolve(sdk),
    integrationVersion: '0.0.32',
    now: Date.now,
  });
  return { helper, sdkCalls };
}

const cleanups: Array<() => Promise<void> | void> = [];
afterEach(async () => {
  for (const fn of cleanups.splice(0).reverse()) await fn();
});

/** An mlx serve that answers `/v1/models` only with `Bearer <TOKEN>`; each request's header past `/health`. */
async function mlxServe(): Promise<{ url: string; bearers: Array<string | undefined> }> {
  const bearers: Array<string | undefined> = [];
  const server = http.createServer((req, res) => {
    if (req.url === '/health') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"status":"ok"}');
      return;
    }
    bearers.push(req.headers.authorization);
    if (req.headers.authorization !== `Bearer ${TOKEN}`) {
      res.writeHead(401);
      res.end();
      return;
    }
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ object: 'list', data: [{ id: 'Qwen3-8B-4bit' }] }));
  });
  const port = await new Promise<number>((resolve) =>
    server.listen(0, '127.0.0.1', () => resolve((server.address() as AddressInfo).port)),
  );
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  );
  return { url: `http://127.0.0.1:${String(port)}`, bearers };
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

async function seam() {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-token-link-seam-'));
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
  const paths = chatPaths(join(dir, 'chat'));
  const { helper, sdkCalls } = fakeHelper();
  const hostLogs: string[] = [];
  const host = createOnePasswordHost({
    spawn: (events) => ({
      postMessage(message: unknown): void {
        const call = readHelperCall(structuredClone(message));
        if (call === null) return;
        void helper.handle(call.request, call.deadline).then((reply) => {
          events.onMessage(structuredClone({ id: call.id, reply }));
        });
      },
      kill(): void {},
    }),
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    log: (line) => hostLogs.push(line),
  });

  /** The local endpoint each connect publishes for this Mac's clients: its URL and the token they send it. */
  const endpoints: Array<{ url: string; token: string }> = [];
  // MAIN's remote manager, as `main/index.ts` wires it.
  const manager = createRemoteManager({
    remoteDir: join(dir, 'remote'),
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
    publishEndpoint: (endpoint) => {
      endpoints.push({ url: endpoint.url, token: endpoint.token });
      return Promise.resolve(() => Promise.resolve());
    },
    onePassword: (request, cancel) => host.call(request, cancel),
  });
  cleanups.push(() => manager.dispose());
  await manager.init();

  // The Control Panel's end of the parent port.
  const toPanel: unknown[] = [];
  const pending = new Map<string, (reply: unknown) => void>();
  let sayToMain: (message: unknown) => void = () => {
    throw new Error('the broker spawned no Control Panel');
  };
  const events: BrokerEvent[] = [];
  const port = (): BrokerPort => ({ close(): void {} });
  const settle = (id: string, reply: unknown): void => {
    pending.get(id)?.(reply);
    pending.delete(id);
  };
  const broker = createControlPanelBroker<object>({
    spawn(handlers) {
      sayToMain = (message) => handlers.onMessage(structuredClone(message));
      return {
        sendPort(): void {},
        kill(): void {},
        forceKill(): void {},
        ping(): void {},
        sendAppUpdate(): void {},
        sendOnePasswordReply: (id, reply) => {
          const copy = structuredClone({ type: ONEPASSWORD_REPLY_MESSAGE, id, reply });
          toPanel.push(copy);
          const read = readOnePasswordReplyPost(copy);
          if (read === undefined || read === 'invalid') throw new Error('the panel got a message it cannot read');
          settle(read.id, read.reply);
        },
        sendRemoteReply: (id, response) => {
          const copy = structuredClone({ type: REMOTE_REPLY_MESSAGE, id, response });
          toPanel.push(copy);
          const read = readRemoteReplyPost(copy);
          if (read === undefined || read === 'invalid') throw new Error('the panel got a message it cannot read');
          settle(read.id, read.response);
        },
        sendPeekReply: () => {
          throw new Error('no Peek here');
        },
        pid: () => 1,
      };
    },
    createChannel: () => ({ port1: port(), port2: port() }),
    sendToRenderer(): void {},
    isRendererAlive: () => true,
    report: (event) => {
      events.push(event);
      // A message MAIN drops gets no reply: fail its call now rather than at the panel's timeout.
      if (event.type === 'remote-call-message-ignored' || event.type === 'onepassword-message-ignored') {
        for (const id of pending.keys())
          settle(id, { ok: false, status: 400, code: 'E_BAD_REQUEST', message: event.type });
      }
    },
    engine(): void {},
    appUpdate(): void {},
    remoteCall: (request) => manager.handleAction(request as RemoteActionRequest),
    onePassword: (request) => host.call(request),
    peek: () => Promise.reject(new Error('no Peek here')),
    record: () => null,
    now: () => Date.now(),
    delay: () => () => {},
  });
  broker.attach({});
  let calls = 0;
  const post = (type: string, request: unknown): Promise<unknown> =>
    new Promise((resolve) => {
      calls += 1;
      const id = String(calls);
      pending.set(id, resolve);
      sayToMain({ type, id, request });
    });
  const remote = async (request: RemoteActionRequest): Promise<ApiResponse> =>
    (await post(REMOTE_CALL_MESSAGE, request)) as ApiResponse;

  // As `runtime.ts` wires it.
  const book = new PasswordBookService({
    storePath: paths.passwordBook,
    control: (request) => post(ONEPASSWORD_CALL_MESSAGE, request),
    accounts: () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]),
    remoteControl: remote,
  });
  return { dir, manager, book, remote, sdkCalls, hostLogs, events, toPanel, endpoints };
}

/** Every file under `dir`, as text. */
function filesUnder(dir: string): string {
  let text = '';
  for (const name of readdirSync(dir, { recursive: true }).map(String)) {
    try {
      text += readFileSync(join(dir, name), 'latin1');
    } catch {
      // A folder.
    }
  }
  return text;
}

const gets = (calls: readonly string[]): string[] => calls.filter((call) => call.startsWith('items.get'));

describe("an mlx serve server's bearer token from 1Password", () => {
  it('is read by MAIN on each connect and sent only to the server', async () => {
    const server = await mlxServe();
    const s = await seam();
    const added = await s.remote({ action: 'add-manual-host', payload: { name: 'Lab', url: server.url } });
    expect(added.ok).toBe(true);
    const hostId = (added as { body: SavedRemoteHost }).body.hostId;

    const state = await s.book.addKey({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'lab',
      sectionId: null,
      fieldId: 'credential',
      use: { kind: 'remote', hostId },
    });
    // The row names the server and where it is, from MAIN's saved servers.
    expect(state.keys.map((key) => keyRowModel(key, s.manager.getState().savedHosts))).toEqual([
      {
        label: 'Remote bearer token',
        server: ' · Lab',
        line: `${server.url} · Personal › Lab server › credential`,
        group: 'Remote',
        name: `Remote bearer token for Lab (${server.url})`,
      },
    ]);
    const linked = s.manager.getState().savedHosts.find((one) => one.hostId === hostId)!;
    expect(linked.tokenLink).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'lab',
      sectionId: null,
      fieldId: 'credential',
    });
    expect(hostTokenNote(linked)).toBe('From 1Password');
    const config = readFileSync(join(s.dir, 'remote', 'config.json'), 'utf8');
    expect((JSON.parse(config) as { savedHosts: Array<{ tokenLink: unknown }> }).savedHosts[0]?.tokenLink).toEqual(
      linked.tokenLink,
    );
    // The Add read the item's fields once; no value yet.
    expect(gets(s.sdkCalls)).toEqual(['items.get Personal lab']);
    expect(filesUnder(s.dir)).not.toContain(TOKEN);

    const connected = await s.remote({ action: 'connect', payload: { mode: 'remote-engine', hostId } });
    expect(connected).toMatchObject({ ok: true });
    expect((connected as { body: RemoteState }).body.active).toMatchObject({ mode: 'remote-engine', hostId });
    expect(gets(s.sdkCalls)).toEqual(['items.get Personal lab', 'items.get Personal lab']);
    expect(server.bearers.length).toBeGreaterThan(0);
    expect(server.bearers.every((bearer) => bearer === `Bearer ${TOKEN}`)).toBe(true);

    expect(filesUnder(s.dir)).not.toContain(TOKEN);
    expect(JSON.stringify([s.toPanel, connected, await s.book.state(), s.manager.getState()])).not.toContain(TOKEN);
    expect(JSON.stringify([s.hostLogs, s.events])).not.toContain(TOKEN);
  });

  it('is no longer read once Remove from book clears the link', async () => {
    const server = await mlxServe();
    const s = await seam();
    const added = await s.remote({ action: 'add-manual-host', payload: { name: 'Lab', url: server.url } });
    const hostId = (added as { body: SavedRemoteHost }).body.hostId;
    const [key] = (
      await s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'lab',
        sectionId: null,
        fieldId: 'credential',
        use: { kind: 'remote', hostId },
      })
    ).keys;

    expect((await s.book.removeKey(key!.id)).keys).toEqual([]);
    expect(s.manager.getState().savedHosts.find((one) => one.hostId === hostId)?.tokenLink).toBeNull();
    const config = JSON.parse(readFileSync(join(s.dir, 'remote', 'config.json'), 'utf8')) as {
      savedHosts: Array<{ hostId: string; tokenLink: unknown }>;
    };
    expect(config.savedHosts.find((one) => one.hostId === hostId)?.tokenLink).toBeNull();
    const asked = gets(s.sdkCalls).length;
    const connected = await s.remote({ action: 'connect', payload: { mode: 'remote-engine', hostId } });
    expect(connected).toMatchObject({ ok: false });
    expect(gets(s.sdkCalls)).toHaveLength(asked);
    expect(server.bearers.includes(`Bearer ${TOKEN}`)).toBe(false);
  });

  it('stays with a connection that is up when Remove clears the link, as Remove says, until it disconnects', async () => {
    const server = await mlxServe();
    const s = await seam();
    const added = await s.remote({ action: 'add-manual-host', payload: { name: 'Lab', url: server.url } });
    const hostId = (added as { body: SavedRemoteHost }).body.hostId;
    const [key] = (
      await s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'lab',
        sectionId: null,
        fieldId: 'credential',
        use: { kind: 'remote', hostId },
      })
    ).keys;
    if (key === undefined) throw new Error('the book kept no key');
    expect(await s.remote({ action: 'connect', payload: { mode: 'remote-engine', hostId } })).toMatchObject({
      ok: true,
    });
    expect(keyRemoveNote(key, s.manager.getState().active)).toBe(
      '1Password keeps it. The connection that is up keeps sending it to the server until you disconnect.',
    );

    expect((await s.book.removeKey(key.id)).keys).toEqual([]);
    const endpoint = s.endpoints.at(-1);
    if (endpoint === undefined) throw new Error('the connection published no local endpoint');
    const before = server.bearers.length;
    const asClient = await fetch(`${endpoint.url}/v1/models`, {
      headers: { authorization: `Bearer ${endpoint.token}` },
    });
    expect(asClient.status).toBe(200);
    expect(server.bearers.slice(before)).toEqual([`Bearer ${TOKEN}`]);

    // After a disconnect the next connect reads nothing from 1Password, so the token is not sent again.
    expect(await s.remote({ action: 'connect', payload: { mode: 'local' } })).toMatchObject({ ok: true });
    expect(keyRemoveNote(key, s.manager.getState().active)).toBe(
      '1Password keeps it. Portato stops sending it to the server.',
    );
    const asked = gets(s.sdkCalls).length;
    const sent = server.bearers.length;
    expect(await s.remote({ action: 'connect', payload: { mode: 'remote-engine', hostId } })).toMatchObject({
      ok: false,
    });
    expect(gets(s.sdkCalls)).toHaveLength(asked);
    expect(server.bearers.slice(sent)).not.toContain(`Bearer ${TOKEN}`);
  });

  it('adds nothing for a server MAIN no longer has, and asks 1Password for no value', async () => {
    const s = await seam();
    await expect(
      s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'lab',
        sectionId: null,
        fieldId: 'credential',
        use: { kind: 'remote', hostId: 'forgotten-host' },
      }),
    ).rejects.toMatchObject({ code: 'E_NOT_FOUND', reason: 'onepassword-host-gone' });
    expect((await s.book.state()).keys).toEqual([]);
    expect(JSON.stringify(s.toPanel)).not.toContain(TOKEN);
  });
});
