/**
 * A web search key linked from 1Password, end to end in one process: the dashboard's real `PasswordBookService` links
 * an Exa key and posts its calls as the Control Panel does; MAIN's real broker reads them and hands them to the real
 * 1Password host, which runs the real helper over a fake SDK; the replies come back through MAIN's relay check and the
 * Control Panel's reply reader. The real `ProvidersService`, told by the book's `onKeysChanged`, reads the value only
 * when a session would start (`resolveLinked`). The value then is in `chatWeb()` and the needles, and nowhere else: not
 * in a route answer, not in the book file, not in the provider settings, not in a log or broker event. Every hop
 * between processes crosses a `structuredClone`. The real `@1password/sdk` is never loaded here.
 */

import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { PasswordBookService } from '@mlx-node/dashboard';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { chatPaths } from '../../dashboard/src/chat/paths.js';
import { MemorySecretStore } from '../../dashboard/src/chat/providers/secrets.js';
import { ProvidersService } from '../../dashboard/src/chat/providers/service.js';
import { keyRowModel } from '../../dashboard/ui/src/lib/password-book-view.js';
import { linkedPaths } from '../../dashboard/ui/src/lib/password-book-view.js';
import { linkedKeyText } from '../../dashboard/ui/src/lib/providers-view.js';
import {
  ONEPASSWORD_CALL_MESSAGE,
  ONEPASSWORD_REPLY_MESSAGE,
  readOnePasswordReplyPost,
} from '../src/control-panel/liveness.js';
import { createControlPanelBroker, type BrokerEvent, type BrokerPort } from '../src/main/broker.js';
import { createOnePasswordHost } from '../src/main/onepassword-host.js';
import { createOnePasswordHelper, type HelperClient, type HelperSdk } from '../src/onepassword/helper.js';
import { readHelperCall } from '../src/onepassword/protocol.js';

const KEY = 'S3CRET-exa-linked-9c2e';
const PASSWORD = 'S3CRET-login-password';

class DesktopSessionExpiredError extends Error {}
class RateLimitExceededError extends Error {}
class AuthExpiredError extends Error {}
class FakeAuth {
  constructor(readonly accountName: string) {}
}

const VAULTS = [{ id: 'v1', title: 'Personal', vaultType: 'personal', description: '', activeItemCount: 2 }];

const ITEMS = [
  {
    id: 'exa',
    title: 'Exa API',
    category: 'ApiCredentials',
    vaultId: 'v1',
    websites: [],
    fields: [{ id: 'credential', title: 'credential', fieldType: 'Concealed', value: KEY }],
  },
  {
    id: 'github',
    title: 'GitHub',
    category: 'Login',
    vaultId: 'v1',
    websites: [{ url: 'https://github.com', label: 'website', autofillBehavior: 'AnywhereOnWebsite' }],
    fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: PASSWORD }],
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

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function seam() {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-linked-key-seam-'));
  dirs.push(dir);
  const paths = chatPaths(join(dir, 'chat'));
  const { helper, sdkCalls } = fakeHelper();
  const delay = (fn: () => void, ms: number): (() => void) => {
    const timer = setTimeout(fn, ms);
    return () => clearTimeout(timer);
  };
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
    delay,
    log: (line) => hostLogs.push(line),
  });

  // The Control Panel's end of the parent port.
  const toPanel: unknown[] = [];
  const pending = new Map<string, (reply: unknown) => void>();
  let sayToMain: (message: unknown) => void = () => {
    throw new Error('the broker spawned no Control Panel');
  };
  const events: BrokerEvent[] = [];
  const port = (): BrokerPort => ({ close(): void {} });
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
          pending.get(read.id)?.(read.reply);
          pending.delete(read.id);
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
    report: (event) => events.push(event),
    engine(): void {},
    appUpdate(): void {},
    onePassword: (request) => host.call(request),
    peek: () => Promise.reject(new Error('no Peek here')),
    record: () => null,
    now: () => Date.now(),
    delay: () => () => {},
  });
  broker.attach({});
  let calls = 0;
  const callMain = (request: unknown): Promise<unknown> =>
    new Promise((resolve) => {
      calls += 1;
      const id = String(calls);
      pending.set(id, resolve);
      sayToMain({ type: ONEPASSWORD_CALL_MESSAGE, id, request });
    });

  // As `runtime.ts` wires them.
  const book: PasswordBookService = new PasswordBookService({
    storePath: paths.passwordBook,
    control: (request) => callMain(request),
    accounts: () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]),
    onKeysChanged: (added) => void providers.linksChanged(added?.kind === 'provider' ? added.provider : null),
  });
  const providers = new ProvidersService({
    paths,
    secrets: new MemorySecretStore(),
    fetch: () => Promise.reject(new Error('no network')),
    links: { linked: () => book.providerLinks(), resolve: (id) => book.resolveKey(id) },
  });
  const changed: string[] = [];
  providers.attach({
    changed: () => changed.push('changed'),
    keysChanged: () => changed.push('keys'),
    applyPending: () => false,
  });
  return { dir, paths, book, providers, sdkCalls, hostLogs, events, toPanel, changed };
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

describe('a web search key linked from 1Password', () => {
  it('is read only at a session start, through the real relay, and is kept only in the providers memory', async () => {
    const s = seam();
    // The Web Search page opens first: nothing asks 1Password.
    expect((await s.providers.list()).search).toBeNull();

    const state = await s.book.addKey({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      sectionId: null,
      fieldId: 'credential',
      use: { kind: 'provider', provider: 'exa' },
    });
    expect(state.keys.map((key) => keyRowModel(key))).toEqual([
      {
        label: 'Exa search key',
        server: null,
        line: 'Personal › Exa API › credential',
        group: 'Web search',
        name: 'Exa search key',
      },
    ]);
    expect(linkedKeyText(linkedPaths(structuredClone(state)).get('exa') ?? null)).toBe(
      'From 1Password: Personal › Exa API › credential',
    );

    await s.providers.settled();
    const listed = await s.providers.list();
    expect(listed.search).toBe('exa');
    expect(listed.providers.find((p) => p.id === 'exa')).toMatchObject({ linked: true, configured: true });
    expect(s.providers.chatWeb().searchKey).toBe('');
    // The link asked 1Password for the item's fields once, never for a value.
    const reads = s.sdkCalls.filter((call) => call.startsWith('items.get'));
    expect(reads).toEqual(['items.get Personal exa']);

    await s.providers.resolveLinked();
    expect(s.providers.chatWeb()).toEqual({
      searchProvider: 'exa',
      searchKey: KEY,
      fetchProvider: 'exa',
      fetchKey: KEY,
    });
    expect(s.providers.secretNeedles()).toContain(KEY);
    expect(s.providers.keyNeedles()).toContainEqual({ provider: 'exa', key: KEY });
    expect(s.sdkCalls.filter((call) => call.startsWith('items.get'))).toEqual([
      'items.get Personal exa',
      'items.get Personal exa',
    ]);
    // In time for the session that waits for it: no restart needed.
    expect(s.changed).toEqual(['changed', 'keys']);

    const answers = [
      JSON.stringify(state),
      JSON.stringify(await s.book.state()),
      JSON.stringify(await s.providers.list()),
      JSON.stringify(s.providers.summary()),
    ];
    for (const text of answers) expect(text).not.toContain(KEY);
    expect(filesUnder(s.dir)).not.toContain(KEY);
    expect(filesUnder(s.dir)).not.toContain('op://');
    expect(JSON.stringify([s.hostLogs, s.events])).not.toContain(KEY);
    // The value crossed the panel's port once, to `resolveKey`, and to nothing else.
    expect(s.toPanel.filter((message) => JSON.stringify(message).includes(KEY))).toHaveLength(1);
  });

  it('never lets a login password through: a link to a login field is refused before any value is read', async () => {
    const s = seam();
    await expect(
      s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'github',
        sectionId: null,
        fieldId: 'password',
        use: { kind: 'provider', provider: 'exa' },
      }),
    ).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    await s.providers.resolveLinked();
    expect(s.providers.chatWeb().searchKey).toBe('');
    expect(JSON.stringify(s.toPanel)).not.toContain(PASSWORD);
  });

  it('unlinking drops the value from use and keeps it a needle; Remove of the account does the same', async () => {
    const s = seam();
    const [key] = (
      await s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'exa',
        sectionId: null,
        fieldId: 'credential',
        use: { kind: 'provider', provider: 'exa' },
      })
    ).keys;
    await s.providers.settled();
    await s.providers.resolveLinked();
    expect(s.providers.chatWeb().searchKey).toBe(KEY);
    await s.book.removeKey(key!.id);
    await s.providers.settled();
    expect(s.providers.chatWeb()).toEqual({
      searchProvider: 'none',
      searchKey: '',
      fetchProvider: 'none',
      fetchKey: '',
    });
    expect(s.providers.secretNeedles()).toContain(KEY);
    expect((await s.providers.list()).providers.find((p) => p.id === 'exa')).toMatchObject({ linked: false });
  });
});
