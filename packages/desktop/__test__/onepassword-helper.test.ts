/**
 * The 1Password helper's rules (`src/onepassword/helper.ts`), its error codes (`src/onepassword/codes.ts`) and its
 * calls (`src/onepassword/protocol.ts`), with a fake SDK whose every call waits until the test lets it go: one queue
 * for every SDK call, stale and surplus ops answered without the SDK, one client per account, Connect joins, Forget,
 * the metadata ops, the two reveal ops only MAIN may send (a value only for a site the item lists), and codes in place
 * of SDK text. Every reply also goes through the dashboard's own reader, which takes no value. The real
 * `@1password/sdk` is never loaded here.
 */

import {
  readHelperReply,
  readKeyReply,
  type OnePasswordHelperCode,
  type OnePasswordHelperReply,
  type OnePasswordHelperRequest,
} from '@mlx-node/dashboard';
import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import { helperCode, ipcFailureCode } from '../src/onepassword/codes.js';
import {
  createOnePasswordHelper,
  GET_ALL_MAX,
  helperPort,
  INTEGRATION_NAME,
  ITEMS_MAX,
  loginParts,
  newLoginParams,
  NOTES_FIELD,
  QUEUE_MAX,
  TITLE_MAX,
  URL_MAX,
  USERNAMES_BUDGET_MS,
  WEBSITES_MAX,
  type HelperClient,
  type HelperItemListFilter,
  type HelperSdk,
  type LoginField,
} from '../src/onepassword/helper.js';
import {
  MAKE_RECIPE,
  PASSWORD_UPDATE_ENABLED,
  readHelperAnswer,
  readHelperCall,
  readHelperCancel,
  readHelperRequest,
  readRelayRequest,
  relayReply,
  type HelperCode,
  type HelperReply,
  type HelperRequest,
  type MainOnlyReply,
  type MainOnlyRequest,
  type RelayReply,
  type RelayRequest,
  USERNAMES_MAX,
} from '../src/onepassword/protocol.js';

class DesktopSessionExpiredError extends Error {}
class RateLimitExceededError extends Error {}
class AuthExpiredError extends Error {}
class FakeAuth {
  constructor(readonly accountName: string) {}
}

const ERRORS = { DesktopSessionExpiredError, RateLimitExceededError, AuthExpiredError };

interface FakeField {
  id: string;
  title: string;
  sectionId?: string;
  fieldType: string;
  value: string;
  details?: unknown;
}

interface FakeItem {
  id: string;
  title: string;
  category: string;
  vaultId: string;
  websites: Array<{ url: string; label: string; autofillBehavior: string }>;
  fields: FakeField[];
  /** The SDK's `notes`, kept apart from the fields; a Secure Note's text. */
  notes?: string;
  archived?: boolean;
}

const site = (url: string, autofillBehavior = 'AnywhereOnWebsite') => ({ url, label: 'website', autofillBehavior });

function vaultsFixture() {
  return [
    { id: 'v1', title: 'Personal', vaultType: 'personal', description: '', activeItemCount: 3 },
    { id: 'v2', title: 'Shared', vaultType: 'userCreated', description: '', activeItemCount: 3 },
  ];
}

function itemsFixture(): FakeItem[] {
  return [
    {
      id: 'github',
      title: 'GitHub',
      category: 'Login',
      vaultId: 'v1',
      websites: [site('https://github.com')],
      fields: [
        { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-password' },
        {
          id: 'otp1',
          title: 'one-time password',
          sectionId: 'add more',
          fieldType: 'Totp',
          value: 'S3CRET-totp',
          details: { type: 'Otp', content: { code: 'S3CRET-482913' } },
        },
      ],
      notes: 'S3CRET-notes',
    },
    {
      id: 'exa',
      title: 'Exa API',
      category: 'ApiCredentials',
      vaultId: 'v1',
      websites: [],
      fields: [
        { id: 'credential', title: 'credential', fieldType: 'Concealed', value: 'S3CRET-key' },
        { id: 'host', title: 'host', sectionId: 'details', fieldType: 'Url', value: 'https://api.exa.ai' },
        { id: 'otp2', title: 'otp', fieldType: 'Totp', value: 'S3CRET-totp2' },
      ],
    },
    { id: 'card', title: 'Visa', category: 'CreditCard', vaultId: 'v1', websites: [], fields: [] },
    {
      id: 'linear',
      title: 'Linear',
      category: 'Login',
      vaultId: 'v2',
      websites: [site('https://linear.app', 'ExactDomain'), site('https://old.linear.app', 'Never')],
      fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-linear' }],
    },
    {
      id: 'wifi',
      title: 'Wi-Fi',
      category: 'SecureNote',
      vaultId: 'v2',
      websites: [],
      fields: [],
      notes: 'S3CRET-note',
    },
    {
      id: 'old',
      title: 'Archived login',
      category: 'Login',
      vaultId: 'v2',
      websites: [site('https://old.test')],
      fields: [],
      archived: true,
    },
  ];
}

interface Held {
  name: string;
  release(): void;
}

/**
 * A fake SDK: every call waits in `held` until the test lets it go, so the queue's order can be watched.
 * `passwordUpdate` turns Update on, as the owner will once it is checked live.
 */
function fakeSdk(options: { passwordUpdate?: boolean } = {}) {
  const clock = { now: 1_000_000 };
  const calls: string[] = [];
  const filters: HelperItemListFilter[] = [];
  const held: Held[] = [];
  const failures = new Map<string, unknown>();
  const created: Array<{ auth: FakeAuth; integrationName: string; integrationVersion: string }> = [];
  const vaults = vaultsFixture();
  /** What `items.create` and `items.put` were given, and the recipes `Secrets.generatePassword` was asked for. */
  const creates: unknown[] = [];
  const puts: unknown[] = [];
  const recipes: unknown[] = [];
  let generated: unknown = { password: 'S3CRET-made-password' };
  /** What `items.create` answers once it saved; undefined: the new item. */
  let createAnswer: unknown;
  let items = itemsFixture();
  let most = 0;
  let loads = 0;
  /** The ids each `items.getAll` was asked for, and the items it answers with an error. */
  const getAlls: string[][] = [];
  const unreadable = new Set<string>();
  /** What `items.getAll` answers, from the responses it would give for `itemIds`. */
  let getAllAnswer = (_vaultId: string, _itemIds: string[], responses: unknown[]): unknown => ({
    individualResponses: responses,
  });

  /** An item as `items.get` and `items.getAll` answer it: every field with its value. */
  const whole = (item: FakeItem) => ({
    ...structuredClone(item),
    sections: [],
    notes: item.notes ?? '',
    tags: [],
    version: 1,
    files: [],
  });

  const sdkCall = <T>(name: string, answer: () => T): Promise<T> => {
    calls.push(name);
    return new Promise<T>((resolve, reject) => {
      held.push({
        name,
        release: () => {
          if (failures.has(name)) {
            const error = failures.get(name);
            failures.delete(name);
            reject(error);
            return;
          }
          try {
            resolve(answer());
          } catch (error) {
            reject(error);
          }
        },
      });
      most = Math.max(most, held.length);
    });
  };

  const clientOf = (account: string): HelperClient => ({
    vaults: { list: () => sdkCall(`vaults.list ${account}`, () => structuredClone(vaults)) },
    items: {
      list: (vaultId, filter) => {
        filters.push(filter);
        return sdkCall(`items.list ${account} ${vaultId}`, () =>
          items
            .filter((item) => item.vaultId === vaultId && (filter.content.archived || item.archived !== true))
            .map(({ fields: _fields, notes: _notes, archived: _archived, ...overview }) => ({
              ...structuredClone(overview),
              tags: [],
              state: 'active',
            })),
        );
      },
      get: (vaultId, itemId) =>
        sdkCall(`items.get ${account} ${vaultId} ${itemId}`, () => {
          const item = items.find((one) => one.vaultId === vaultId && one.id === itemId);
          if (item === undefined) throw new Error('item not found');
          return whole(item);
        }),
      getAll: (vaultId, itemIds) => {
        getAlls.push([...itemIds]);
        return sdkCall(`items.getAll ${account} ${vaultId}`, () =>
          getAllAnswer(
            vaultId,
            itemIds,
            itemIds.map((itemId) => {
              const item = items.find((one) => one.vaultId === vaultId && one.id === itemId);
              if (item === undefined) return { error: { type: 'itemNotFound' } };
              if (unreadable.has(itemId)) return { error: { type: 'internal', message: 'S3CRET-internal' } };
              return { content: whole(item) };
            }),
          ),
        );
      },
      create: (params) =>
        sdkCall(`items.create ${account}`, () => {
          creates.push(structuredClone(params));
          if (createAnswer !== undefined) return structuredClone(createAnswer);
          const { vaultId, title } = params as { vaultId: string; title: string };
          return { id: 'new-item', title, category: 'Login', vaultId, fields: [], websites: [], version: 1 };
        }),
      put: (item) =>
        sdkCall(`items.put ${account}`, () => {
          puts.push(structuredClone(item));
          return structuredClone(item);
        }),
    },
  });

  const sdk: HelperSdk<FakeAuth> = {
    createClient: (config) =>
      sdkCall(`createClient ${config.auth.accountName}`, () => {
        created.push(config);
        return clientOf(config.auth.accountName);
      }),
    DesktopAuth: FakeAuth,
    ...ERRORS,
    Secrets: {
      generatePassword: (recipe) => {
        recipes.push(structuredClone(recipe));
        return generated as { password: string };
      },
    },
  };
  const helper = createOnePasswordHelper({
    loadSdk: () => {
      loads += 1;
      return Promise.resolve(sdk);
    },
    integrationVersion: '0.0.32',
    now: () => clock.now,
    ...(options.passwordUpdate === undefined ? {} : { passwordUpdate: options.passwordUpdate }),
  });
  return {
    helper,
    clock,
    calls,
    filters,
    held,
    created,
    vaults,
    creates,
    puts,
    recipes,
    getAlls,
    /** `items.getAll` answers these items with an error. */
    unreadable,
    /** `items.getAll` answers what `answer` makes of its responses. */
    answerGetAll(answer: (vaultId: string, itemIds: string[], responses: unknown[]) => unknown): void {
      getAllAnswer = answer;
    },
    /** What the next `Secrets.generatePassword` answers. */
    generate(next: unknown): void {
      generated = next;
    },
    /** What `items.create` answers from now on, once it saved the item. */
    answerCreate(next: unknown): void {
      createAnswer = next;
    },
    setItems(next: FakeItem[]): void {
      items = next;
    },
    items: () => items,
    loads: () => loads,
    /** The most SDK calls ever pending at once. */
    most: () => most,
    /** The next SDK call named `name` throws `error`. */
    fail(name: string, error: unknown): void {
      failures.set(name, error);
    },
    /** A deadline one minute from now. */
    deadline: () => clock.now + 60_000,
    /** Lets every SDK call answer, one at a time, until none is left. */
    async drain(): Promise<void> {
      await flush();
      while (held.length > 0) {
        held.shift()?.release();
        await flush();
      }
    },
  };
}

type Fake = ReturnType<typeof fakeSdk>;

const flush = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

async function ask(f: Fake, request: HelperRequest): Promise<HelperReply> {
  const reply = f.helper.handle(request, f.deadline());
  await f.drain();
  return reply;
}

const connect = (account: string): HelperRequest => ({ op: 'connect', account });

describe('Connect', () => {
  it('creates a DesktopAuth client named Portato with the app version, and lists vaults once', async () => {
    const f = fakeSdk();
    expect(await ask(f, connect('Personal'))).toEqual({ kind: 'ok' });
    expect(INTEGRATION_NAME).toBe('Portato');
    expect(f.created).toEqual([
      { auth: new FakeAuth('Personal'), integrationName: 'Portato', integrationVersion: '0.0.32' },
    ]);
    expect(f.calls).toEqual(['createClient Personal', 'vaults.list Personal']);
    expect(f.helper.accounts()).toEqual(['Personal']);
  });

  it('keeps the client: a second Connect probes again with no new client', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    expect(await ask(f, connect('Personal'))).toEqual({ kind: 'ok' });
    expect(f.created).toHaveLength(1);
    expect(f.loads()).toBe(1);
  });

  it('joins presses in a row for one account into one probe; another account waits its turn', async () => {
    const f = fakeSdk();
    const a = f.helper.handle(connect('Personal'), f.deadline());
    const b = f.helper.handle(connect('Personal'), f.deadline());
    const c = f.helper.handle(connect('Work'), f.deadline());
    await f.drain();
    expect(await Promise.all([a, b, c])).toEqual([{ kind: 'ok' }, { kind: 'ok' }, { kind: 'ok' }]);
    expect(f.calls).toEqual(['createClient Personal', 'vaults.list Personal', 'createClient Work', 'vaults.list Work']);
    expect(f.most()).toBe(1);
  });

  it('names the three typed SDK errors and passes other text cut to 300 characters', async () => {
    const cases: Array<[unknown, HelperReply]> = [
      [
        new DesktopSessionExpiredError('expired'),
        { kind: 'sdk-error', name: 'DesktopSessionExpired', message: 'expired' },
      ],
      [new RateLimitExceededError('slow down'), { kind: 'sdk-error', name: 'RateLimitExceeded', message: 'slow down' }],
      [new AuthExpiredError('auth'), { kind: 'sdk-error', name: 'AuthExpired', message: 'auth' }],
      [new Error('something else'), { kind: 'sdk-error', name: null, message: 'something else' }],
      ['a bare string', { kind: 'sdk-error', name: null, message: 'a bare string' }],
      [new Error('x'.repeat(900)), { kind: 'sdk-error', name: null, message: 'x'.repeat(300) }],
    ];
    for (const [error, expected] of cases) {
      const f = fakeSdk();
      f.fail('vaults.list Personal', error);
      expect(await ask(f, connect('Personal'))).toEqual(expected);
    }
  });

  it('drops a client whose probe failed, so the next Connect makes a new one', async () => {
    const f = fakeSdk();
    f.fail('vaults.list Personal', new Error('denied'));
    await ask(f, connect('Personal'));
    expect(f.helper.accounts()).toEqual([]);
    expect(await ask(f, connect('Personal'))).toEqual({ kind: 'ok' });
    expect(f.created).toHaveLength(2);
  });

  it('answers a failed createClient with its text and keeps no client', async () => {
    const f = fakeSdk();
    f.fail('createClient Personal', new Error('1Password desktop application not found'));
    expect(await ask(f, connect('Personal'))).toEqual({
      kind: 'sdk-error',
      name: null,
      message: '1Password desktop application not found',
    });
    expect(f.helper.accounts()).toEqual([]);
  });

  it('answers a failed SDK load, and loads again on the next Connect', async () => {
    let loads = 0;
    const helper = createOnePasswordHelper<FakeAuth>({
      loadSdk: () => {
        loads += 1;
        return Promise.reject(new Error('Cannot find module'));
      },
      integrationVersion: '0.0.32',
      now: () => 0,
    });
    expect(await helper.handle(connect('Personal'), 1)).toEqual({
      kind: 'sdk-error',
      name: null,
      message: 'Cannot find module',
    });
    await helper.handle(connect('Personal'), 1);
    expect(loads).toBe(2);
  });
});

describe('the queue', () => {
  it('runs one SDK call at a time across two accounts and every op, createClient included', async () => {
    const f = fakeSdk();
    const replies = [
      f.helper.handle(connect('Personal'), f.deadline()),
      f.helper.handle({ op: 'items', account: 'Work', kind: 'logins' }, f.deadline()),
      f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline()),
      f.helper.handle({ op: 'describe', account: 'Work', vaultId: 'v1', itemId: 'github' }, f.deadline()),
      f.helper.handle(connect('Work'), f.deadline()),
    ];
    await f.drain();
    const answered = await Promise.all(replies);
    expect(answered.map((reply) => reply.kind)).toEqual(['ok', 'items', 'vaults', 'item', 'ok']);
    expect(f.most()).toBe(1);
    expect(f.calls).toEqual([
      'createClient Personal',
      'vaults.list Personal',
      'createClient Work',
      'vaults.list Work',
      'items.list Work v1',
      'items.list Work v2',
      'vaults.list Personal',
      'items.get Work v1 github',
      'vaults.list Work',
    ]);
  });

  it(`answers busy past ${QUEUE_MAX} ops queued or running, and takes ops again once they end`, async () => {
    const f = fakeSdk();
    const replies = Array.from({ length: QUEUE_MAX + 1 }, () =>
      f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline()),
    );
    expect(await replies[QUEUE_MAX]).toEqual({ kind: 'code', code: 'busy' });
    await f.drain();
    for (const reply of replies.slice(0, QUEUE_MAX)) expect((await reply).kind).toBe('vaults');
    expect((await ask(f, { op: 'vaults', account: 'Personal' })).kind).toBe('vaults');
  });

  it('answers timed-out, with no SDK call, for an op whose deadline passed while it waited', async () => {
    const f = fakeSdk();
    const first = f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline());
    const stale = f.helper.handle({ op: 'items', account: 'Personal', kind: 'logins' }, f.clock.now + 1_000);
    await flush();
    f.clock.now += 2_000;
    await f.drain();
    expect((await first).kind).toBe('vaults');
    expect(await stale).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).toEqual(['createClient Personal', 'vaults.list Personal']);
  });

  it('runs an op whose deadline is exactly now', async () => {
    const f = fakeSdk();
    const reply = f.helper.handle({ op: 'vaults', account: 'Personal' }, f.clock.now);
    await f.drain();
    expect((await reply).kind).toBe('vaults');
  });

  it('a Connect joins the one queued for the account even behind other ops', async () => {
    const f = fakeSdk();
    const before = f.helper.handle({ op: 'vaults', account: 'Work' }, f.deadline());
    const a = f.helper.handle(connect('Personal'), f.deadline());
    const b = f.helper.handle(connect('Personal'), f.deadline());
    expect(b).toBe(a);
    await f.drain();
    expect(await Promise.all([before, a])).toMatchObject([{ kind: 'vaults' }, { kind: 'ok' }]);
    expect(f.calls.filter((name) => name === 'vaults.list Personal')).toHaveLength(1);
  });
});

describe('Forget', () => {
  it('drops the client, and keeps out one a running Connect makes after it, which then probes nothing', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    expect(await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline())).toEqual({ kind: 'ok' });
    expect(f.helper.accounts()).toEqual([]);

    const running = f.helper.handle(connect('Work'), f.deadline());
    await flush();
    expect(f.held.map((call) => call.name)).toEqual(['createClient Work']);
    await f.helper.handle({ op: 'forget', account: 'Work' }, f.deadline());
    await f.drain();
    expect(await running).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).not.toContain('vaults.list Work');
    expect(f.helper.accounts()).toEqual([]);
  });

  it('answers at once while a task holds the queue', async () => {
    const f = fakeSdk();
    const running = f.helper.handle(connect('Personal'), f.deadline());
    await flush();
    expect(f.held).toHaveLength(1);
    let answered: HelperReply | null = null;
    void f.helper.handle({ op: 'forget', account: 'Work' }, f.deadline()).then((reply) => {
      answered = reply;
    });
    await flush();
    expect(answered).toEqual({ kind: 'ok' });
    expect(f.held).toHaveLength(1);
    await f.drain();
    expect(await running).toEqual({ kind: 'ok' });
  });

  it('runs no op of the account asked before the Forget, and leaves other accounts alone', async () => {
    const f = fakeSdk();
    await ask(f, connect('Work'));
    f.calls.length = 0;
    const holder = f.helper.handle({ op: 'vaults', account: 'Work' }, f.deadline());
    const queued: Array<Promise<HelperReply>> = [
      f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline()),
      f.helper.handle({ op: 'items', account: 'Personal', kind: 'logins' }, f.deadline()),
      f.helper.handle(
        { op: 'usernames', account: 'Personal', items: [{ vaultId: 'v1', itemId: 'github' }] },
        f.deadline(),
      ),
      f.helper.handle({ op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' }, f.deadline()),
      f.helper.handle(
        {
          op: 'make-login',
          account: 'Personal',
          vaultId: null,
          title: 'example.com',
          username: 'octo',
          url: 'https://www.example.com',
        },
        f.deadline(),
      ),
      f.helper.handle(
        {
          op: 'create-login',
          account: 'Personal',
          vaultId: null,
          title: 'example.com',
          username: 'octo',
          password: 'S3CRET-typed',
          url: 'https://www.example.com',
        },
        f.deadline(),
      ),
    ];
    await flush();
    await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
    await f.drain();
    expect(await holder).toMatchObject({ kind: 'vaults' });
    for (const reply of await Promise.all(queued)) expect(reply).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).toEqual(['vaults.list Work']);
    expect(f.creates).toEqual([]);
    expect(f.helper.accounts()).toEqual(['Work']);
  });

  it('stops a Make, a Save or an Update whose account is forgotten while it runs, before it writes', async () => {
    const make: HelperRequest = {
      op: 'make-login',
      account: 'Personal',
      vaultId: null,
      title: 'example.com',
      username: 'octo',
      url: 'https://www.example.com',
    };
    const save: HelperRequest = {
      op: 'create-login',
      account: 'Personal',
      vaultId: null,
      title: 'example.com',
      username: 'octo',
      password: 'S3CRET-typed',
      url: 'https://www.example.com',
    };
    const update: HelperRequest = {
      op: 'update-password',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      password: 'S3CRET-new',
      origin: 'https://github.com',
    };
    // Each is forgotten while 1Password answers the SDK call named; none reaches its write.
    const cases: Array<[HelperRequest, string]> = [
      [make, 'createClient Personal'],
      [make, 'vaults.list Personal'],
      [save, 'vaults.list Personal'],
      [update, 'createClient Personal'],
      [update, 'items.get Personal v1 github'],
    ];
    for (const [request, during] of cases) {
      const f = fakeSdk({ passwordUpdate: true });
      const reply = f.helper.handle(request, f.deadline());
      await flush();
      while (f.held.length > 0 && f.held[0]?.name !== during) {
        f.held.shift()?.release();
        await flush();
      }
      expect(f.held[0]?.name).toBe(during);
      await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
      await f.drain();
      expect(await reply).toEqual({ kind: 'code', code: 'timed-out' });
      expect(f.creates).toEqual([]);
      expect(f.puts).toEqual([]);
      expect(f.calls.filter((name) => name.startsWith('items.create') || name.startsWith('items.put'))).toEqual([]);
      expect(f.helper.accounts()).toEqual([]);
    }
  });

  it('stops a usernames read or a list whose account is forgotten while it runs, before its next SDK call', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    f.calls.length = 0;
    const places = Array.from({ length: GET_ALL_MAX + 1 }, (_, at) => ({ vaultId: 'v1', itemId: `id${at}` }));
    const usernames = f.helper.handle({ op: 'usernames', account: 'Personal', items: places }, f.deadline());
    await flush();
    expect(f.held.map((call) => call.name)).toEqual(['items.getAll Personal v1']);
    await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
    await f.drain();
    expect(await usernames).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).toEqual(['items.getAll Personal v1']);

    await ask(f, connect('Personal'));
    f.calls.length = 0;
    const listed = f.helper.handle({ op: 'items', account: 'Personal', kind: 'logins' }, f.deadline());
    await flush();
    expect(f.held.map((call) => call.name)).toEqual(['vaults.list Personal']);
    await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
    await f.drain();
    expect(await listed).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).toEqual(['vaults.list Personal']);

    // A getAll answer it cannot use sends the read on item by item; a failed item read asks whether the item is gone.
    await ask(f, connect('Personal'));
    f.calls.length = 0;
    f.answerGetAll(() => 'not a list');
    const one = f.helper.handle(
      { op: 'usernames', account: 'Personal', items: [{ vaultId: 'v1', itemId: 'github' }] },
      f.deadline(),
    );
    await flush();
    await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
    await f.drain();
    expect(await one).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).toEqual(['items.getAll Personal v1']);

    await ask(f, connect('Personal'));
    f.calls.length = 0;
    f.fail('items.get Personal v1 github', new Error('boom'));
    const described = f.helper.handle(
      { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' },
      f.deadline(),
    );
    await flush();
    await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
    await f.drain();
    expect(await described).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls).toEqual(['items.get Personal v1 github']);
  });

  it('starts its own Connect for a Connect asked after the Forget, never joining one asked before it', async () => {
    const f = fakeSdk();
    const before = f.helper.handle(connect('Personal'), f.deadline());
    await flush();
    await f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline());
    const after = f.helper.handle(connect('Personal'), f.deadline());
    await f.drain();
    expect(await before).toEqual({ kind: 'code', code: 'timed-out' });
    expect(await after).toEqual({ kind: 'ok' });
    expect(f.helper.accounts()).toEqual(['Personal']);
  });
});

describe('vaults', () => {
  it('lists id, title and whether the vault is the personal one', async () => {
    const f = fakeSdk();
    expect(await ask(f, { op: 'vaults', account: 'Personal' })).toEqual({
      kind: 'vaults',
      vaults: [
        { id: 'v1', title: 'Personal', personal: true },
        { id: 'v2', title: 'Shared', personal: false },
      ],
    });
  });

  it('skips a vault whose id could not come back in a call', async () => {
    const f = fakeSdk();
    f.vaults.push({
      id: 'x'.repeat(129),
      title: 'Long',
      vaultType: 'userCreated',
      description: '',
      activeItemCount: 0,
    });
    const reply = await ask(f, { op: 'vaults', account: 'Personal' });
    expect(reply.kind === 'vaults' ? reply.vaults.map((vault) => vault.id) : null).toEqual(['v1', 'v2']);
  });
});

describe('items', () => {
  it('lists active logins in every vault, with their websites and autofill rules', async () => {
    const f = fakeSdk();
    expect(await ask(f, { op: 'items', account: 'Personal', kind: 'logins' })).toEqual({
      kind: 'items',
      items: [
        {
          vaultId: 'v1',
          vault: 'Personal',
          itemId: 'github',
          title: 'GitHub',
          category: 'login',
          websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
          username: null,
        },
        {
          vaultId: 'v2',
          vault: 'Shared',
          itemId: 'linear',
          title: 'Linear',
          category: 'login',
          websites: [
            { url: 'https://linear.app', autofill: 'exact' },
            { url: 'https://old.linear.app', autofill: 'never' },
          ],
          username: null,
        },
      ],
    });
    expect(f.filters).toEqual([
      { type: 'ByState', content: { active: true, archived: false } },
      { type: 'ByState', content: { active: true, archived: false } },
    ]);
  });

  it('lists keys as API credentials, passwords, notes, servers and databases, never logins or cards', async () => {
    const f = fakeSdk();
    f.setItems([
      ...itemsFixture(),
      ...['Password', 'Server', 'Database', 'Identity'].map((category) => ({
        id: category.toLowerCase(),
        title: category,
        category,
        vaultId: 'v2',
        websites: [],
        fields: [],
      })),
    ]);
    const reply = await ask(f, { op: 'items', account: 'Personal', kind: 'keys' });
    expect(reply.kind === 'items' ? reply.items.map((item) => [item.itemId, item.category]) : null).toEqual([
      ['exa', 'api'],
      ['wifi', 'note'],
      ['password', 'password'],
      ['server', 'server'],
      ['database', 'database'],
    ]);
  });

  it('reads an autofill rule it does not know as never, and drops a website too long to keep whole', async () => {
    const f = fakeSdk();
    f.setItems([
      {
        id: 'odd',
        title: 'Odd',
        category: 'Login',
        vaultId: 'v1',
        websites: [site('https://a.test', 'Sometimes'), site(`https://b.test/${'p'.repeat(URL_MAX)}`), site('')],
        fields: [],
      },
    ]);
    const reply = await ask(f, { op: 'items', account: 'Personal', kind: 'logins' });
    expect(reply.kind === 'items' ? reply.items[0]?.websites : null).toEqual([
      { url: 'https://a.test', autofill: 'never' },
    ]);
  });

  it('drops a website that names a user or a password, with or without a scheme, in items and describe', async () => {
    const f = fakeSdk();
    f.setItems([
      {
        id: 'nas',
        title: 'NAS',
        category: 'Login',
        vaultId: 'v1',
        websites: [
          site('https://admin:hunter2@nas.example.com'),
          site('root:hunter3@nas.example.com'),
          site(' https://keeper@nas.example.com'),
          site('ftp://ftpuser:hunter4@nas.example.com'),
          site('https://nas.example.com:5001'),
          site('nas.example.com/login?next=https://other.example.com'),
        ],
        fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-nas' }],
      },
    ]);
    const kept = [
      { url: 'https://nas.example.com:5001', autofill: 'anywhere' },
      { url: 'https://nas.example.com', autofill: 'anywhere' },
    ];
    const listed = await ask(f, { op: 'items', account: 'Personal', kind: 'logins' });
    const described = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'nas' });
    expect(listed.kind === 'items' ? listed.items[0]?.websites : null).toEqual(kept);
    expect(described.kind === 'item' ? described.item.websites : null).toEqual(kept);
    for (const text of [JSON.stringify(listed), JSON.stringify(described)]) {
      for (const word of ['hunter', 'admin', 'root', 'keeper', 'ftpuser', 'S3CRET']) expect(text).not.toContain(word);
    }
  });

  it('gives each website as its origin, never its path, query or fragment, and drops one that is not http(s)', async () => {
    const f = fakeSdk();
    const TOKEN = 'S3CRET-reset-9d1f';
    f.setItems([
      {
        id: 'reset',
        title: 'Reset',
        category: 'Login',
        vaultId: 'v1',
        websites: [
          site(`https://Login.Example.com:443/reset/${TOKEN}?code=${TOKEN}#t=${TOKEN}`, 'ExactDomain'),
          site(`http://localhost:3000/cb?token=${TOKEN}`, 'ExactDomain'),
          site(`bank.example.com:8443/login#${TOKEN}`),
          site(`android://com.example.app/${TOKEN}`),
          site('https://[::1]:8080/x'),
        ],
        fields: [],
      },
    ]);
    const kept = [
      { url: 'https://login.example.com', autofill: 'exact' },
      { url: 'http://localhost:3000', autofill: 'exact' },
      { url: 'https://bank.example.com:8443', autofill: 'anywhere' },
      { url: 'https://[::1]:8080', autofill: 'anywhere' },
    ];
    const listed = await ask(f, { op: 'items', account: 'Personal', kind: 'logins' });
    const described = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'reset' });
    expect(listed.kind === 'items' ? listed.items[0]?.websites : null).toEqual(kept);
    expect(described.kind === 'item' ? described.item.websites : null).toEqual(kept);
    for (const text of [JSON.stringify(listed), JSON.stringify(described)]) expect(text).not.toContain(TOKEN);
  });

  it(`cuts titles at ${TITLE_MAX}, websites at ${WEBSITES_MAX} and the list at ${ITEMS_MAX}`, async () => {
    const f = fakeSdk();
    const many: FakeItem[] = Array.from({ length: ITEMS_MAX + 5 }, (_, i) => ({
      id: `i${i}`,
      title: i === 0 ? 't'.repeat(TITLE_MAX + 50) : `Item ${i}`,
      category: 'Login',
      vaultId: 'v1',
      websites: i === 0 ? Array.from({ length: WEBSITES_MAX + 3 }, (_, n) => site(`https://s${n}.test`)) : [],
      fields: [],
    }));
    f.setItems(many);
    const reply = await ask(f, { op: 'items', account: 'Personal', kind: 'logins' });
    if (reply.kind !== 'items') throw new Error(`not items: ${reply.kind}`);
    expect(reply.items).toHaveLength(ITEMS_MAX);
    expect(reply.items[0]?.title).toHaveLength(TITLE_MAX);
    expect(reply.items[0]?.websites).toHaveLength(WEBSITES_MAX);
    // The list is full after the first vault: the second is never asked.
    expect(f.calls.filter((name) => name.startsWith('items.list'))).toEqual(['items.list Personal v1']);
    expect(f.getAlls).toEqual([]);
  });
});

describe('usernames', () => {
  const login = (id: string, fields: FakeField[], vaultId = 'v1', category = 'Login'): FakeItem => ({
    id,
    title: id,
    category,
    vaultId,
    websites: [site(`https://${id}.test`)],
    fields,
  });
  const user = (value: string): FakeField[] => [
    { id: 'username', title: 'username', fieldType: 'Text', value },
    { id: 'password', title: 'password', fieldType: 'Concealed', value: `S3CRET-${value}` },
    {
      id: 'otp',
      title: 'one-time password',
      sectionId: 'add more',
      fieldType: 'Totp',
      value: `S3CRET-totp-${value}`,
      details: { type: 'Otp', content: { code: `S3CRET-code-${value}` } },
    },
  ];
  const placesOf = (items: FakeItem[]) => items.map((item) => ({ vaultId: item.vaultId, itemId: item.id }));
  const named = (items: FakeItem[]): HelperRequest => ({
    op: 'usernames',
    account: 'Personal',
    items: placesOf(items),
  });
  const pairs = (reply: HelperReply): Array<[string, string | null]> | null =>
    reply.kind === 'usernames' ? reply.usernames.map((one) => [one.itemId, one.username]) : null;
  const gets = (f: Fake): string[] => f.calls.filter((name) => name.startsWith('items.get '));
  /** Every reply of this block goes through the dashboard's reader as sent, and carries no value. */
  const checked = (reply: HelperReply): HelperReply => {
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
    expect(readHelperReply(structuredClone(reply))).toEqual(reply);
    return reply;
  };

  /** {@link ask}, moving the helper's clock by `ms(name)` while each SDK call runs. */
  async function askTimed(f: Fake, request: HelperRequest, ms: (name: string) => number): Promise<HelperReply> {
    const reply = f.helper.handle(request, f.deadline());
    await flush();
    while (f.held.length > 0) {
      const next = f.held.shift();
      if (next === undefined) break;
      f.clock.now += ms(next.name);
      next.release();
      await flush();
    }
    return reply;
  }

  it('items reads no item whole: no getAll, no items.get, and every username null', async () => {
    for (const kind of ['logins', 'keys'] as const) {
      const f = fakeSdk();
      const reply = checked(await ask(f, { op: 'items', account: 'Personal', kind }));
      expect(f.calls.filter((name) => name.startsWith('items.get'))).toEqual([]);
      expect(f.getAlls).toEqual([]);
      expect(reply.kind === 'items' ? reply.items.map((item) => item.username) : null).toEqual([null, null]);
    }
  });

  it('reads the items named with items.getAll by vault, by the reader describe uses, and lets no value out', async () => {
    const f = fakeSdk();
    const items = [
      login('mail', [
        { id: 'a1', title: 'Email', fieldType: 'Email', value: 'me@example.com' },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-mail' },
      ]),
      login('shared', user('team'), 'v2'),
      login('hidden', [{ id: 'username', title: 'username', fieldType: 'Concealed', value: 'S3CRET-hidden' }]),
      login('blank', [{ id: 'username', title: 'username', fieldType: 'Text', value: '' }]),
      login('long', [{ id: 'username', title: 'username', fieldType: 'Text', value: 'u'.repeat(TITLE_MAX + 40) }]),
    ];
    f.setItems([...itemsFixture(), ...items]);
    const github = { vaultId: 'v1', itemId: 'github' };
    const reply = checked(
      await ask(f, { op: 'usernames', account: 'Personal', items: [github, ...placesOf(items), github] }),
    );
    expect(f.getAlls).toEqual([['github', 'mail', 'hidden', 'blank', 'long'], ['shared']]);
    expect(reply).toEqual({
      kind: 'usernames',
      usernames: [
        { vaultId: 'v1', itemId: 'github', username: 'octo' },
        { vaultId: 'v1', itemId: 'mail', username: 'me@example.com' },
        { vaultId: 'v1', itemId: 'hidden', username: null },
        { vaultId: 'v1', itemId: 'blank', username: null },
        { vaultId: 'v1', itemId: 'long', username: 'u'.repeat(TITLE_MAX) },
        { vaultId: 'v2', itemId: 'shared', username: 'team' },
      ],
    });
    for (const { vaultId, itemId, username } of reply.kind === 'usernames' ? reply.usernames : []) {
      const described = await ask(f, { op: 'describe', account: 'Personal', vaultId, itemId });
      expect(described.kind === 'item' ? described.item.username : undefined).toBe(username);
    }
  });

  // Mutations: usernameOf skips the concealed check, or checks the cut username → the password reaches the book.
  it("gives no username that holds the value of one of the login's concealed fields, as an import can leave it", async () => {
    const f = fakeSdk();
    const long = `S3CRET-${'p'.repeat(TITLE_MAX)}`;
    const items = [
      login('same', [
        { id: 'username', title: 'username', fieldType: 'Text', value: 'S3CRET-same' },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-same' },
      ]),
      login('pin', [
        { id: 'username', title: 'username', fieldType: 'Email', value: 'S3CRET-pin' },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-other' },
        { id: 'pin', title: 'pin', sectionId: 'extra', fieldType: 'Concealed', value: 'S3CRET-pin' },
      ]),
      login('cut', [
        { id: 'username', title: 'username', fieldType: 'Text', value: long },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: long },
      ]),
      login('titled', [
        { id: 'a1', title: 'Email', fieldType: 'Email', value: 'S3CRET-mail' },
        { id: 'p1', title: 'password', fieldType: 'Concealed', value: 'S3CRET-mail' },
      ]),
      login('kept', [
        { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-octo' },
      ]),
    ];
    f.setItems(items);
    const reply = checked(await ask(f, named(items)));
    expect(pairs(reply)).toEqual([
      ['same', null],
      ['pin', null],
      ['cut', null],
      ['titled', null],
      ['kept', 'octo'],
    ]);
    for (const item of items) {
      const described = await ask(f, { op: 'describe', account: 'Personal', vaultId: item.vaultId, itemId: item.id });
      expect(JSON.stringify(described)).not.toContain('S3CRET');
      expect(described.kind === 'item' ? described.item.username : undefined).toBe(item.id === 'kept' ? 'octo' : null);
    }
  });

  it(`asks for at most ${GET_ALL_MAX} items a call, in the order named`, async () => {
    const f = fakeSdk();
    const many = Array.from({ length: USERNAMES_MAX }, (_, i) => login(`i${i}`, user(`user${i}`)));
    f.setItems(many);
    const reply = checked(await ask(f, named(many)));
    expect(f.getAlls.map((ids) => ids.length)).toEqual([GET_ALL_MAX, GET_ALL_MAX, GET_ALL_MAX]);
    expect(f.getAlls.flat()).toEqual(many.map((item) => item.id));
    expect(pairs(reply)).toEqual(many.map((item, i) => [item.id, `user${i}`]));
  });

  it(`reads a call of 1 to ${USERNAMES_MAX} items, each with exactly its two ids`, () => {
    const place = { vaultId: 'v1', itemId: 'i1' };
    const most = Array.from({ length: USERNAMES_MAX }, (_, i) => ({ vaultId: 'v1', itemId: `i${i}` }));
    for (const items of [[place], most]) {
      const request = { op: 'usernames', account: 'Personal', items };
      expect(readHelperRequest(request)).toEqual(request);
      expect(readRelayRequest(request)).toEqual(request);
    }
    for (const items of [
      [],
      [...most, place],
      [{ vaultId: 'v1' }],
      [{ ...place, username: 'x' }],
      [{ vaultId: '', itemId: 'i1' }],
      [{ vaultId: 'v1', itemId: 'i\n1' }],
      [{ vaultId: 'v1', itemId: 'x'.repeat(129) }],
      ['v1/i1'],
      null,
      place,
    ]) {
      expect(readHelperRequest({ op: 'usernames', account: 'Personal', items })).toBeNull();
    }
    expect(readHelperRequest({ op: 'usernames', account: 'Personal', items: [place], kind: 'logins' })).toBeNull();
    expect(readHelperRequest({ op: 'usernames', account: 'Personal' })).toBeNull();
  });

  it('gives null to an item that is not a login, one getAll answers with an error, and one it leaves out', async () => {
    const f = fakeSdk();
    f.setItems([
      ...itemsFixture(),
      login('a', user('alice')),
      login('b', user('bob')),
      login('note', user('S3CRET-note-user'), 'v1', 'SecureNote'),
      login('gone', user('gina')),
    ]);
    f.unreadable.add('b');
    const leftOut = (response: unknown): boolean => (response as { content?: { id?: unknown } }).content?.id === 'gone';
    f.answerGetAll((vaultId, _itemIds, responses) => ({
      individualResponses: [
        ...responses.filter((response) => !leftOut(response)).reverse(),
        {
          content: {
            id: 'other',
            category: 'Login',
            vaultId,
            fields: [{ id: 'username', fieldType: 'Text', value: 'eve' }],
          },
        },
        'nonsense',
        { error: 'nonsense' },
      ],
    }));
    const reply = checked(
      await ask(f, {
        op: 'usernames',
        account: 'Personal',
        items: [
          { vaultId: 'v1', itemId: 'exa' },
          { vaultId: 'v1', itemId: 'a' },
          { vaultId: 'v1', itemId: 'b' },
          { vaultId: 'v1', itemId: 'note' },
          { vaultId: 'v1', itemId: 'gone' },
        ],
      }),
    );
    expect(pairs(reply)).toEqual([
      ['exa', null],
      ['a', 'alice'],
      ['b', null],
      ['note', null],
      ['gone', null],
    ]);
    expect(gets(f)).toEqual([]);
  });

  it('answers the code of an error that ends the session, from getAll or items.get, with no SDK text', async () => {
    const cases: Array<[unknown, HelperCode]> = [
      [new Error('IPC operation failed: -3 secret-ish 42'), 'link-off'],
      [new DesktopSessionExpiredError('secret-ish'), 'expired'],
      [new AuthExpiredError('secret-ish'), 'expired'],
      [new Error('IPC operation failed: -4 secret-ish'), 'channel'],
    ];
    const items = [login('a', user('alice')), login('b', user('bob'), 'v2')];
    for (const [error, expected] of cases) {
      const f = fakeSdk();
      f.setItems(items);
      f.fail('items.getAll Personal v2', error);
      const reply = checked(await ask(f, named(items)));
      expect(reply).toEqual({ kind: 'code', code: expected });
      expect(JSON.stringify(reply)).not.toContain('secret-ish');

      const g = fakeSdk();
      g.setItems(items);
      g.fail('items.getAll Personal v1', new Error('secret-ish'));
      g.fail('items.get Personal v2 b', error);
      expect(checked(await ask(g, named(items)))).toEqual({ kind: 'code', code: expected });
    }
    const dropped = fakeSdk();
    dropped.setItems(items);
    await ask(dropped, connect('Personal'));
    dropped.fail('items.getAll Personal v1', new Error('IPC operation failed: -4'));
    await ask(dropped, named(items));
    expect(dropped.helper.accounts()).toEqual([]);
  });

  it('after another getAll error, reads the items left one by one with items.get, each failed one with none', async () => {
    for (const error of [new Error('secret-ish'), 'secret-ish']) {
      const f = fakeSdk();
      const items = [
        login('a', user('alice')),
        login('b', user('bob')),
        login('c', user('carol'), 'v2'),
        login('d', user('dan'), 'v2'),
        login('k', user('S3CRET-key-user'), 'v2', 'ApiCredentials'),
      ];
      f.setItems(items);
      f.fail('items.getAll Personal v2', error);
      f.fail('items.get Personal v2 d', new Error('secret-ish'));
      const reply = checked(await ask(f, named(items)));
      expect(f.getAlls).toEqual([
        ['a', 'b'],
        ['c', 'd', 'k'],
      ]);
      expect(gets(f)).toEqual(['items.get Personal v2 c', 'items.get Personal v2 d', 'items.get Personal v2 k']);
      expect(pairs(reply)).toEqual([
        ['a', 'alice'],
        ['b', 'bob'],
        ['c', 'carol'],
        ['d', null],
        ['k', null],
      ]);
      expect(JSON.stringify(reply)).not.toContain('secret-ish');
    }
  });

  it('reads one by one too when getAll answers something unreadable', async () => {
    for (const answer of [null, [], 'S3CRET', { individualResponses: 'S3CRET' }, { individualResponses: null }]) {
      const f = fakeSdk();
      const items = [login('a', user('alice')), login('b', user('bob'))];
      f.setItems(items);
      f.answerGetAll(() => answer);
      const reply = checked(await ask(f, named(items)));
      expect(f.getAlls).toEqual([['a', 'b']]);
      expect(gets(f)).toEqual(['items.get Personal v1 a', 'items.get Personal v1 b']);
      expect(pairs(reply)).toEqual([
        ['a', 'alice'],
        ['b', 'bob'],
      ]);
    }
  });

  it('stops when asked to slow down, and answers what it read', async () => {
    const items = [login('a', user('alice')), login('b', user('bob')), login('c', user('carol'), 'v2')];
    const f = fakeSdk();
    f.setItems(items);
    f.fail('items.getAll Personal v2', new RateLimitExceededError('secret-ish'));
    expect(pairs(checked(await ask(f, named(items))))).toEqual([
      ['a', 'alice'],
      ['b', 'bob'],
    ]);
    expect(gets(f)).toEqual([]);

    const g = fakeSdk();
    g.setItems(items);
    g.fail('items.getAll Personal v1', new Error('secret-ish'));
    g.fail('items.get Personal v1 b', new RateLimitExceededError('secret-ish'));
    expect(pairs(checked(await ask(g, named(items))))).toEqual([['a', 'alice']]);
    expect(gets(g)).toEqual(['items.get Personal v1 a', 'items.get Personal v1 b']);
  });

  it(`starts no SDK call ${USERNAMES_BUDGET_MS / 1000} s after its first, by the helper's clock`, async () => {
    const f = fakeSdk();
    const many = Array.from({ length: USERNAMES_MAX }, (_, i) => login(`i${i}`, user(`user${i}`)));
    f.setItems(many);
    await ask(f, connect('Personal'));
    // 10 s a call: the second starts at 10 s, the third would start at 20 s.
    const reply = checked(await askTimed(f, named(many), (name) => (name.startsWith('items.getAll') ? 10_000 : 0)));
    expect(f.getAlls.map((ids) => ids.length)).toEqual([GET_ALL_MAX, GET_ALL_MAX]);
    expect(pairs(reply)).toEqual(many.slice(0, 2 * GET_ALL_MAX).map((item, i) => [item.id, `user${i}`]));

    // The reads one by one share the budget: 6 s for the failed getAll, then 6 s each.
    const g = fakeSdk();
    const five = Array.from({ length: 5 }, (_, i) => login(`s${i}`, user(`user${i}`)));
    g.setItems(five);
    g.fail('items.getAll Personal v1', new Error('secret-ish'));
    const fallback = checked(await askTimed(g, named(five), (name) => (name.startsWith('items.get') ? 6_000 : 0)));
    expect(gets(g)).toEqual(['items.get Personal v1 s0', 'items.get Personal v1 s1']);
    expect(pairs(fallback)).toEqual([
      ['s0', 'user0'],
      ['s1', 'user1'],
    ]);

    // A slow approval does not use the budget: it starts with the first read.
    const h = fakeSdk();
    h.setItems(five);
    const approved = checked(await askTimed(h, named(five), (name) => (name.startsWith('createClient') ? 60_000 : 0)));
    expect(pairs(approved)).toHaveLength(5);
  });

  it('runs in the one queue, and answers timed-out with no SDK call once its deadline passed', async () => {
    const f = fakeSdk();
    const items = [login('a', user('alice'))];
    f.setItems(items);
    const first = f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline());
    const late = f.helper.handle(named(items), f.clock.now + 1_000);
    const next = f.helper.handle(named(items), f.deadline());
    await flush();
    f.clock.now += 2_000;
    await f.drain();
    expect((await first).kind).toBe('vaults');
    expect(await late).toEqual({ kind: 'code', code: 'timed-out' });
    expect(pairs(await next)).toEqual([['a', 'alice']]);
    expect(f.most()).toBe(1);
    expect(f.calls).toEqual(['createClient Personal', 'vaults.list Personal', 'items.getAll Personal v1']);
  });
});

describe('describe', () => {
  it('a login: its username and methods, no fields, and no value anywhere', async () => {
    const f = fakeSdk();
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' });
    expect(reply).toEqual({
      kind: 'item',
      item: {
        vaultId: 'v1',
        itemId: 'github',
        title: 'GitHub',
        category: 'login',
        websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
        username: 'octo',
        methods: { password: true, otp: true },
        fields: [],
      },
    });
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
  });

  it('a key item: its fields by place and kind, never a one-time code field, and no value', async () => {
    const f = fakeSdk();
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'exa' });
    expect(reply).toEqual({
      kind: 'item',
      item: {
        vaultId: 'v1',
        itemId: 'exa',
        title: 'Exa API',
        category: 'api',
        websites: [],
        username: null,
        methods: { password: false, otp: true },
        fields: [
          { id: 'credential', sectionId: null, title: 'credential', type: 'concealed' },
          { id: 'host', sectionId: 'details', title: 'host', type: 'url' },
        ],
      },
    });
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
    expect(JSON.stringify(reply)).not.toContain('api.exa.ai');
  });

  it("a Secure Note: the SDK's notes, kept apart from its fields, as one notes field, with no value", async () => {
    const f = fakeSdk();
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v2', itemId: 'wifi' });
    expect(reply.kind === 'item' ? reply.item.fields : null).toEqual([
      { id: NOTES_FIELD.id, sectionId: null, title: 'notes', type: 'concealed' },
    ]);
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
  });

  it('lists the notes of a key item after its fields, none when empty, and a field in their place comes first', async () => {
    const f = fakeSdk();
    const key = (id: string, notes: string, fields: FakeField[] = []): FakeItem => ({
      id,
      title: id,
      category: 'ApiCredentials',
      vaultId: 'v1',
      websites: [],
      fields: [{ id: 'credential', title: 'credential', fieldType: 'Concealed', value: 'S3CRET-key' }, ...fields],
      notes,
    });
    f.setItems([
      key('noted', 'S3CRET-in-notes'),
      key('bare', ''),
      key('taken', 'S3CRET-in-notes', [{ id: NOTES_FIELD.id, title: 'own', fieldType: 'Text', value: 'S3CRET-own' }]),
    ]);
    const fieldsOf = async (itemId: string) => {
      const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId });
      return reply.kind === 'item' ? reply.item.fields.map((field) => `${field.id}:${field.title}`) : null;
    };
    expect(await fieldsOf('noted')).toEqual(['credential:credential', `${NOTES_FIELD.id}:notes`]);
    expect(await fieldsOf('bare')).toEqual(['credential:credential']);
    expect(await fieldsOf('taken')).toEqual(['credential:credential', `${NOTES_FIELD.id}:own`]);
    expect(await ask(f, resolveKey('noted', NOTES_FIELD.id))).toEqual({ kind: 'key-secret', value: 'S3CRET-in-notes' });
    expect(await ask(f, resolveKey('taken', NOTES_FIELD.id))).toEqual({ kind: 'key-secret', value: 'S3CRET-own' });
    expect(await ask(f, resolveKey('bare', NOTES_FIELD.id))).toEqual({ kind: 'code', code: 'no-field' });
    expect(await ask(f, resolveKey('noted', NOTES_FIELD.id, 'details'))).toEqual({ kind: 'code', code: 'no-field' });
  });

  it('a login lists no notes field, and resolve-key refuses its notes', async () => {
    const f = fakeSdk();
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' });
    expect(reply.kind === 'item' ? reply.item.fields : null).toEqual([]);
    expect(await ask(f, resolveKey('github', NOTES_FIELD.id))).toEqual({ kind: 'code', code: 'not-allowed' });
  });

  it('a login with an empty password field or no code has those methods off', async () => {
    const f = fakeSdk();
    f.setItems([
      {
        id: 'bare',
        title: 'Bare',
        category: 'Login',
        vaultId: 'v1',
        websites: [],
        fields: [
          { id: 'username', title: 'username', fieldType: 'Text', value: '' },
          { id: 'password', title: 'password', fieldType: 'Concealed', value: '' },
        ],
      },
    ]);
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'bare' });
    expect(reply.kind === 'item' ? [reply.item.username, reply.item.methods] : null).toEqual([
      null,
      { password: false, otp: false },
    ]);
  });

  it('sends no username from a field with the username id that is not text', async () => {
    const f = fakeSdk();
    f.setItems([
      {
        id: 'hidden',
        title: 'Hidden',
        category: 'Login',
        vaultId: 'v1',
        websites: [],
        fields: [
          { id: 'username', title: 'username', fieldType: 'Concealed', value: 'S3CRET-user' },
          { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-password' },
        ],
      },
    ]);
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'hidden' });
    expect(reply.kind === 'item' ? [reply.item.username, reply.item.methods] : null).toEqual([
      null,
      { password: true, otp: false },
    ]);
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
  });

  it('refuses an item of a category Portato does not use', async () => {
    const f = fakeSdk();
    expect(await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'card' })).toEqual({
      kind: 'code',
      code: 'not-allowed',
    });
  });

  it('after a failed read, asks once whether the vault or the item is gone', async () => {
    const f = fakeSdk();
    const gone = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'nope' });
    expect(gone).toEqual({ kind: 'code', code: 'not-found' });
    expect(f.calls.slice(-3)).toEqual(['items.get Personal v1 nope', 'vaults.list Personal', 'items.list Personal v1']);

    const noVault = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v9', itemId: 'github' });
    expect(noVault).toEqual({ kind: 'code', code: 'not-found' });
    expect(f.calls.slice(-2)).toEqual(['items.get Personal v9 github', 'vaults.list Personal']);

    f.setItems(f.items().map((item) => (item.id === 'github' ? { ...item, archived: true } : item)));
    f.fail('items.get Personal v1 github', new Error('archived'));
    expect(await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' })).toEqual({
      kind: 'code',
      code: 'not-found',
    });

    f.fail('items.get Personal v1 exa', new Error('something odd'));
    expect(await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'exa' })).toEqual({
      kind: 'code',
      code: 'failed',
    });

    f.fail('items.get Personal v1 exa', new Error('something odd'));
    f.fail('vaults.list Personal', new Error('probe broke'));
    expect(await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'exa' })).toEqual({
      kind: 'code',
      code: 'failed',
    });
  });
});

const revealLogin = (itemId: string, origin: string, vaultId = 'v1'): HelperRequest => ({
  op: 'reveal-login',
  account: 'Personal',
  vaultId,
  itemId,
  origin,
});

const revealCode = (itemId: string, origin: string, vaultId = 'v1'): HelperRequest => ({
  op: 'reveal-code',
  account: 'Personal',
  vaultId,
  itemId,
  origin,
});

describe('reveal-login', () => {
  it("gives a login's username and password to an origin one of its websites fills", async () => {
    const f = fakeSdk();
    const login = { kind: 'login-secret', username: 'octo', password: 'S3CRET-password' };
    expect(await ask(f, revealLogin('github', 'https://github.com'))).toEqual(login);
    expect(await ask(f, revealLogin('github', 'https://gist.github.com'))).toEqual(login);
    expect(f.calls.filter((name) => name.startsWith('items.get'))).toEqual([
      'items.get Personal v1 github',
      'items.get Personal v1 github',
    ]);
  });

  it('answers not-for-site, with no value, for an origin the item does not fill', async () => {
    const cases: Array<[string, string, string]> = [
      ['github', 'https://evil.test', 'another site'],
      ['github', 'https://github.com.evil.test', 'a host that only starts with the site'],
      ['github', 'http://github.com', 'plain http'],
      ['github', 'null', 'the opaque origin'],
      ['linear', 'https://www.linear.app', 'a subdomain under an exact rule'],
      ['linear', 'https://linear.app:8443', 'another port under an exact rule'],
      ['linear', 'https://old.linear.app', 'a website set to never'],
    ];
    for (const [itemId, origin, name] of cases) {
      const f = fakeSdk();
      const reply = await ask(f, revealLogin(itemId, origin, itemId === 'linear' ? 'v2' : 'v1'));
      expect(reply, name).toEqual({ kind: 'code', code: 'not-for-site' });
      expect(JSON.stringify(reply)).not.toContain('S3CRET');
    }
  });

  it('gives no username when the login has none, and answers no-field when it has no password', async () => {
    const f = fakeSdk();
    expect(await ask(f, revealLogin('linear', 'https://linear.app', 'v2'))).toEqual({
      kind: 'login-secret',
      username: null,
      password: 'S3CRET-linear',
    });
    f.setItems([
      {
        id: 'bare',
        title: 'Bare',
        category: 'Login',
        vaultId: 'v1',
        websites: [site('https://bare.test')],
        fields: [
          { id: 'username', title: 'username', fieldType: 'Text', value: 'S3CRET-user' },
          { id: 'password', title: 'password', fieldType: 'Concealed', value: '' },
        ],
      },
      {
        id: 'nopass',
        title: 'No password',
        category: 'Login',
        vaultId: 'v1',
        websites: [site('https://bare.test')],
        fields: [{ id: 'username', title: 'username', fieldType: 'Text', value: 'S3CRET-user' }],
      },
    ]);
    for (const itemId of ['bare', 'nopass']) {
      const reply = await ask(f, revealLogin(itemId, 'https://bare.test'));
      expect(reply).toEqual({ kind: 'code', code: 'no-field' });
      expect(JSON.stringify(reply)).not.toContain('S3CRET');
    }
  });

  it('refuses an item that is not a login, before it reads any website', async () => {
    const f = fakeSdk();
    f.setItems([
      ...itemsFixture(),
      {
        id: 'pw',
        title: 'Password item',
        category: 'Password',
        vaultId: 'v1',
        websites: [site('https://github.com')],
        fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-pw' }],
      },
    ]);
    for (const itemId of ['exa', 'card', 'pw']) {
      const reply = await ask(f, revealLogin(itemId, 'https://github.com'));
      expect(reply).toEqual({ kind: 'code', code: 'not-allowed' });
      expect(JSON.stringify(reply)).not.toContain('S3CRET');
    }
  });

  it('never fills a website that names a user or a password', async () => {
    const f = fakeSdk();
    f.setItems([
      {
        id: 'nas',
        title: 'NAS',
        category: 'Login',
        vaultId: 'v1',
        websites: [site('https://admin:hunter2@nas.example.com')],
        fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-nas' }],
      },
    ]);
    expect(await ask(f, revealLogin('nas', 'https://nas.example.com'))).toEqual({ kind: 'code', code: 'not-for-site' });
  });

  it('answers a failed read with a code only, and tells a gone item apart', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    f.fail('items.get Personal v1 github', new Error('IPC operation failed: -3 secret-ish 42'));
    const off = await ask(f, revealLogin('github', 'https://github.com'));
    expect(off).toEqual({ kind: 'code', code: 'link-off' });
    expect(JSON.stringify(off)).not.toContain('secret-ish');
    expect(await ask(f, revealLogin('gone', 'https://github.com'))).toEqual({ kind: 'code', code: 'not-found' });
    expect(await ask(f, revealCode('gone', 'https://github.com'))).toEqual({ kind: 'code', code: 'not-found' });
  });
});

describe('reveal-code', () => {
  const withTotp = (field: Partial<FakeField>): FakeItem[] => [
    {
      id: 'otp',
      title: 'OTP',
      category: 'Login',
      vaultId: 'v1',
      websites: [site('https://otp.test')],
      fields: [
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-pw' },
        { id: 'totp', title: 'one-time password', fieldType: 'Totp', value: 'S3CRET-uri', ...field },
      ],
    },
  ];

  it("gives the login's current one-time code, as 1Password computed it, to an origin it fills", async () => {
    const f = fakeSdk();
    expect(await ask(f, revealCode('github', 'https://github.com'))).toEqual({
      kind: 'code-secret',
      code: 'S3CRET-482913',
    });
    const away = await ask(f, revealCode('github', 'https://evil.test'));
    expect(away).toEqual({ kind: 'code', code: 'not-for-site' });
    expect(JSON.stringify(away)).not.toContain('S3CRET');
  });

  it('answers no-field with no code field or no computed code, and failed when 1Password could not compute it', async () => {
    const cases: Array<[FakeItem[], HelperCode]> = [
      [withTotp({ details: undefined }), 'no-field'],
      [withTotp({ details: { type: 'Otp', content: {} } }), 'no-field'],
      [withTotp({ details: { type: 'Otp', content: { code: '' } } }), 'no-field'],
      [withTotp({ details: { type: 'SshKey', content: { code: 'S3CRET-ssh' } } }), 'no-field'],
      [withTotp({ details: { type: 'Otp', content: { errorMessage: 'bad secret' } } }), 'failed'],
      [withTotp({ details: { type: 'Otp', content: { code: 'S3CRET-1', errorMessage: 'stale' } } }), 'failed'],
      [withTotp({ fieldType: 'Text', details: { type: 'Otp', content: { code: 'S3CRET-2' } } }), 'no-field'],
    ];
    for (const [items, expected] of cases) {
      const f = fakeSdk();
      f.setItems(items);
      const reply = await ask(f, revealCode('otp', 'https://otp.test'));
      expect(reply).toEqual({ kind: 'code', code: expected });
      expect(JSON.stringify(reply)).not.toContain('S3CRET');
      expect(JSON.stringify(reply)).not.toContain('bad secret');
    }
  });

  it('refuses an item that is not a login', async () => {
    const f = fakeSdk();
    expect(await ask(f, revealCode('exa', 'https://api.exa.ai'))).toEqual({ kind: 'code', code: 'not-allowed' });
  });
});

const resolveKey = (
  itemId: string,
  fieldId: string,
  sectionId: string | null = null,
  vaultId = 'v1',
): HelperRequest => ({
  op: 'resolve-key',
  account: 'Personal',
  vaultId,
  itemId,
  sectionId,
  fieldId,
});

describe('resolve-key', () => {
  it('gives the value of one field of a key item, found by its section and its id', async () => {
    const f = fakeSdk();
    expect(await ask(f, resolveKey('exa', 'credential'))).toEqual({ kind: 'key-secret', value: 'S3CRET-key' });
    expect(await ask(f, resolveKey('exa', 'host', 'details'))).toEqual({
      kind: 'key-secret',
      value: 'https://api.exa.ai',
    });
    expect(await ask(f, resolveKey('wifi', NOTES_FIELD.id, null, 'v2'))).toEqual({
      kind: 'key-secret',
      value: 'S3CRET-note',
    });
    expect(f.calls.filter((name) => name.startsWith('items.get'))).toEqual([
      'items.get Personal v1 exa',
      'items.get Personal v1 exa',
      'items.get Personal v2 wifi',
    ]);
  });

  it('refuses a login, an item of a category Portato does not use, and a one-time code field, with no value', async () => {
    const f = fakeSdk();
    for (const request of [
      resolveKey('github', 'password'),
      resolveKey('github', 'username'),
      resolveKey('linear', 'password', null, 'v2'),
      resolveKey('card', 'number'),
      resolveKey('exa', 'otp2'),
    ]) {
      const reply = await ask(f, request);
      expect(reply).toEqual({ kind: 'code', code: 'not-allowed' });
      expect(JSON.stringify(reply)).not.toContain('S3CRET');
    }
  });

  it('answers no-field for a field at another place, none at all, or an empty one', async () => {
    const f = fakeSdk();
    f.setItems([
      ...itemsFixture(),
      {
        id: 'empty',
        title: 'Empty key',
        category: 'ApiCredentials',
        vaultId: 'v1',
        websites: [],
        fields: [{ id: 'credential', title: 'credential', fieldType: 'Concealed', value: '' }],
      },
    ]);
    for (const request of [
      resolveKey('exa', 'host'),
      resolveKey('exa', 'credential', 'details'),
      resolveKey('exa', 'nothing'),
      resolveKey('empty', 'credential'),
    ]) {
      expect(await ask(f, request)).toEqual({ kind: 'code', code: 'no-field' });
    }
  });

  it('answers a failed read with a code only, and tells a gone item apart', async () => {
    const f = fakeSdk();
    f.fail('items.get Personal v1 exa', new Error('IPC operation failed: -3 secret-ish 42'));
    const off = await ask(f, resolveKey('exa', 'credential'));
    expect(off).toEqual({ kind: 'code', code: 'link-off' });
    expect(JSON.stringify(off)).not.toContain('secret-ish');
    expect(await ask(f, resolveKey('gone', 'credential'))).toEqual({ kind: 'code', code: 'not-found' });
  });

  it('runs in the one queue, and answers timed-out with no SDK call once its deadline passed', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    const before = f.calls.length;
    const late = f.helper.handle(resolveKey('exa', 'credential'), f.clock.now - 1);
    await f.drain();
    expect(await late).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls.length).toBe(before);
    const first = f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline());
    const second = f.helper.handle(resolveKey('exa', 'credential'), f.deadline());
    await f.drain();
    expect((await first).kind).toBe('vaults');
    expect(await second).toEqual({ kind: 'key-secret', value: 'S3CRET-key' });
    expect(f.most()).toBe(1);
  });
});

describe('the reveal ops in the queue', () => {
  it('run one SDK call at a time with every other op, across accounts', async () => {
    const f = fakeSdk();
    const replies = [
      f.helper.handle(revealLogin('github', 'https://github.com'), f.deadline()),
      f.helper.handle({ op: 'items', account: 'Work', kind: 'logins' }, f.deadline()),
      f.helper.handle(revealCode('github', 'https://github.com'), f.deadline()),
      f.helper.handle(connect('Work'), f.deadline()),
    ];
    await f.drain();
    expect((await Promise.all(replies)).map((reply) => reply.kind)).toEqual([
      'login-secret',
      'items',
      'code-secret',
      'ok',
    ]);
    expect(f.most()).toBe(1);
  });

  it('answer timed-out, with no SDK call, once their deadline passed in the queue', async () => {
    const f = fakeSdk();
    const first = f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline());
    const stale = f.helper.handle(revealLogin('github', 'https://github.com'), f.clock.now + 1_000);
    await flush();
    f.clock.now += 2_000;
    await f.drain();
    expect((await first).kind).toBe('vaults');
    expect(await stale).toEqual({ kind: 'code', code: 'timed-out' });
    expect(f.calls.some((name) => name.startsWith('items.get'))).toBe(false);
  });

  // Mutation: `resolve-key` does not pass `cancel` to the queue and the read → a stopped turn's key read still reads.
  it('answer timed-out, with no SDK call, once cancelled while queued, and read no item once cancelled while the client is made; a key read too', async () => {
    for (const reveal of [
      revealLogin('github', 'https://github.com'),
      revealCode('github', 'https://github.com'),
      resolveKey('exa', 'credential'),
    ]) {
      // Another account's call holds the queue: the reveal would have to make its own client, a 1Password prompt.
      const f = fakeSdk();
      const first = f.helper.handle({ op: 'vaults', account: 'Work' }, f.deadline());
      const cancel = new AbortController();
      const queued = f.helper.handle(reveal, f.deadline(), cancel.signal);
      await flush();
      cancel.abort();
      await f.drain();
      expect((await first).kind).toBe('vaults');
      expect(await queued).toEqual({ kind: 'code', code: 'timed-out' });
      expect(f.calls).toEqual(['createClient Work', 'vaults.list Work']);

      const g = fakeSdk();
      const setup = new AbortController();
      const making = g.helper.handle(reveal, g.deadline(), setup.signal);
      await flush();
      expect(g.calls).toEqual(['createClient Personal']);
      setup.abort();
      await g.drain();
      expect(await making).toEqual({ kind: 'code', code: 'timed-out' });
      expect(g.calls).toEqual(['createClient Personal']);
      // The client 1Password made stays for the next call.
      expect(g.helper.accounts()).toEqual(['Personal']);
    }
  });

  it('read and answer as asked when the cancel comes after the item was read, and a write ignores it', async () => {
    const f = fakeSdk();
    const late = new AbortController();
    const reply = f.helper.handle(revealLogin('github', 'https://github.com'), f.deadline(), late.signal);
    await flush();
    f.held.shift()?.release();
    await flush();
    expect(f.calls).toEqual(['createClient Personal', 'items.get Personal v1 github']);
    late.abort();
    await f.drain();
    expect((await reply).kind).toBe('login-secret');
    const g = fakeSdk({ passwordUpdate: true });
    const gone = new AbortController();
    gone.abort();
    const write = (request: HelperRequest): Promise<HelperReply> => g.helper.handle(request, g.deadline(), gone.signal);
    const created = write({
      op: 'create-login',
      account: 'Personal',
      vaultId: null,
      title: 'example.com',
      username: 'octo',
      password: 'S3CRET-typed',
      url: 'https://www.example.com',
    });
    const made = write({
      op: 'make-login',
      account: 'Personal',
      vaultId: null,
      title: 'example.com',
      username: 'octo',
      url: 'https://www.example.com',
    });
    const updated = write({
      op: 'update-password',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      password: 'S3CRET-new',
      origin: 'https://github.com',
    });
    await g.drain();
    expect((await created).kind).toBe('created');
    expect((await made).kind).toBe('made');
    expect(await updated).toEqual({ kind: 'ok' });
  });
});

describe('a read that writes nothing, which MAIN cancels', () => {
  const TIMED_OUT = { kind: 'code', code: 'timed-out' };
  const READS: HelperRequest[] = [
    connect('Personal'),
    { op: 'vaults', account: 'Personal' },
    { op: 'items', account: 'Personal', kind: 'logins' },
    { op: 'usernames', account: 'Personal', items: [{ vaultId: 'v1', itemId: 'github' }] },
    { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' },
  ];

  // Mutation: one of these does not pass `cancel` to the queue, or clientFor does not check it → a Connect prompts.
  it('answers timed-out with no SDK call once cancelled while queued, and makes no SDK call after the client', async () => {
    for (const read of READS) {
      const f = fakeSdk();
      const first = f.helper.handle({ op: 'vaults', account: 'Work' }, f.deadline());
      const cancel = new AbortController();
      const queued = f.helper.handle(read, f.deadline(), cancel.signal);
      await flush();
      cancel.abort();
      await f.drain();
      expect((await first).kind).toBe('vaults');
      expect(await queued, read.op).toEqual(TIMED_OUT);
      expect(f.calls, read.op).toEqual(['createClient Work', 'vaults.list Work']);

      const g = fakeSdk();
      const setup = new AbortController();
      const making = g.helper.handle(read, g.deadline(), setup.signal);
      await flush();
      expect(g.calls).toEqual(['createClient Personal']);
      setup.abort();
      await g.drain();
      expect(await making, read.op).toEqual(TIMED_OUT);
      expect(g.calls, read.op).toEqual(['createClient Personal']);
      // The client 1Password made stays for the next call: no second approval.
      expect(g.helper.accounts()).toEqual(['Personal']);
    }
  });

  // Mutation: clientFor does not check `cancel` before createClient → a cancel that came while the SDK loaded prompts.
  it('asks 1Password for no client once cancelled while the SDK loads', async () => {
    for (const read of READS) {
      let loaded: (sdk: HelperSdk<FakeAuth>) => void = () => {};
      const made: string[] = [];
      const helper = createOnePasswordHelper<FakeAuth>({
        loadSdk: () =>
          new Promise((resolve) => {
            loaded = resolve;
          }),
        integrationVersion: '0.0.32',
        now: () => 0,
      });
      const cancel = new AbortController();
      const reply = helper.handle(read, 60_000, cancel.signal);
      await flush();
      cancel.abort();
      loaded({
        createClient: (config) => {
          made.push(config.auth.accountName);
          return Promise.reject(new Error('no client'));
        },
        DesktopAuth: FakeAuth,
        ...ERRORS,
        Secrets: { generatePassword: () => ({ password: 'unused' }) },
      });
      expect(await reply, read.op).toEqual(TIMED_OUT);
      expect(made, read.op).toEqual([]);
    }
  });

  // Mutation: items, usernames or describe skip the cancel check inside their loop → they read on for nobody.
  it('starts no SDK call after a cancel that comes between its calls', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    f.calls.length = 0;
    const cancel = new AbortController();
    const listed = f.helper.handle({ op: 'items', account: 'Personal', kind: 'logins' }, f.deadline(), cancel.signal);
    await flush();
    f.held.shift()?.release();
    await flush();
    expect(f.held.map((call) => call.name)).toEqual(['items.list Personal v1']);
    cancel.abort();
    await f.drain();
    expect(await listed).toEqual(TIMED_OUT);
    expect(f.calls).toEqual(['vaults.list Personal', 'items.list Personal v1']);

    f.calls.length = 0;
    const places = Array.from({ length: GET_ALL_MAX + 1 }, (_, at) => ({ vaultId: 'v1', itemId: `id${at}` }));
    const chunked = new AbortController();
    const usernames = f.helper.handle(
      { op: 'usernames', account: 'Personal', items: places },
      f.deadline(),
      chunked.signal,
    );
    await flush();
    chunked.abort();
    await f.drain();
    expect(await usernames).toEqual(TIMED_OUT);
    expect(f.calls).toEqual(['items.getAll Personal v1']);

    f.calls.length = 0;
    f.answerGetAll(() => 'not a list');
    const single = new AbortController();
    const oneByOne = f.helper.handle(
      {
        op: 'usernames',
        account: 'Personal',
        items: [
          { vaultId: 'v1', itemId: 'github' },
          { vaultId: 'v1', itemId: 'exa' },
        ],
      },
      f.deadline(),
      single.signal,
    );
    await flush();
    f.held.shift()?.release();
    await flush();
    expect(f.held.map((call) => call.name)).toEqual(['items.get Personal v1 github']);
    single.abort();
    await f.drain();
    expect(await oneByOne).toEqual(TIMED_OUT);
    expect(f.calls).toEqual(['items.getAll Personal v1', 'items.get Personal v1 github']);

    f.calls.length = 0;
    f.fail('items.get Personal v1 github', new Error('boom'));
    const failed = new AbortController();
    const described = f.helper.handle(
      { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' },
      f.deadline(),
      failed.signal,
    );
    await flush();
    failed.abort();
    await f.drain();
    expect(await described).toEqual(TIMED_OUT);
    expect(f.calls).toEqual(['items.get Personal v1 github']);
  });

  // Mutation: a joined Connect stops on its first caller's cancel → a Connect still waited for answers timed-out.
  it('a Connect several callers joined goes on while one of them waits, and stops once all of them cancelled', async () => {
    const f = fakeSdk();
    const a = new AbortController();
    const first = f.helper.handle(connect('Personal'), f.deadline(), a.signal);
    const b = new AbortController();
    const joined = f.helper.handle(connect('Personal'), f.deadline(), b.signal);
    const plain = f.helper.handle(connect('Personal'), f.deadline());
    await flush();
    a.abort();
    await f.drain();
    expect(await first).toEqual({ kind: 'ok' });
    expect(await joined).toEqual({ kind: 'ok' });
    expect(await plain).toEqual({ kind: 'ok' });
    expect(f.calls).toEqual(['createClient Personal', 'vaults.list Personal']);

    const g = fakeSdk();
    const c = new AbortController();
    const one = g.helper.handle(connect('Personal'), g.deadline(), c.signal);
    const d = new AbortController();
    const two = g.helper.handle(connect('Personal'), g.deadline(), d.signal);
    await flush();
    c.abort();
    d.abort();
    // A Connect asked once every caller left starts its own, and finds the client 1Password made meanwhile.
    const after = g.helper.handle(connect('Personal'), g.deadline(), new AbortController().signal);
    await g.drain();
    expect(await one).toEqual(TIMED_OUT);
    expect(await two).toEqual(TIMED_OUT);
    expect(await after).toEqual({ kind: 'ok' });
    expect(g.calls).toEqual(['createClient Personal', 'vaults.list Personal']);

    const sent: unknown[] = [];
    const h = fakeSdk();
    const port = helperPort(h.helper, (answer) => sent.push(structuredClone(answer)));
    port({ id: 1, request: connect('Personal'), deadline: h.deadline() });
    port({ id: 2, request: connect('Personal'), deadline: h.deadline() });
    port({ cancel: 1 });
    await h.drain();
    expect(sent).toEqual([
      { id: 1, reply: { kind: 'ok' } },
      { id: 2, reply: { kind: 'ok' } },
    ]);
  });
});

describe("the helper's end of MAIN's channel", () => {
  it('runs each call and answers it by id; a cancel stops the call it names before 1Password reads the item', async () => {
    const f = fakeSdk();
    const sent: unknown[] = [];
    const port = helperPort(f.helper, (answer) => sent.push(structuredClone(answer)));
    port({ id: 1, request: { op: 'vaults', account: 'Personal' }, deadline: f.deadline() });
    port({ id: 2, request: revealLogin('github', 'https://github.com'), deadline: f.deadline() });
    port({ id: 3, request: revealCode('github', 'https://github.com'), deadline: f.deadline() });
    port({ cancel: 2 });
    // Not a call it runs: an unknown id, a cancel of another shape, noise.
    port({ cancel: 99 });
    port({ cancel: 3, extra: true });
    port('noise');
    await f.drain();
    expect(sent.map((one) => readHelperAnswer(one))).toEqual([
      { id: 1, reply: expect.objectContaining({ kind: 'vaults' }) },
      { id: 2, reply: { kind: 'code', code: 'timed-out' } },
      { id: 3, reply: expect.objectContaining({ kind: 'code-secret' }) },
    ]);
    expect(f.calls.filter((name) => name.startsWith('items.get'))).toEqual(['items.get Personal v1 github']);
    // A cancel after the answer reaches nothing.
    port({ cancel: 3 });
    expect(sent).toHaveLength(3);
  });

  it('reads a cancel with exactly its one key', () => {
    expect(readHelperCancel({ cancel: 4 })).toBe(4);
    for (const bad of [null, 4, { cancel: '4' }, { cancel: 1.5 }, { cancel: 4, id: 4 }, { id: 4 }, []]) {
      expect(readHelperCancel(bad), JSON.stringify(bad)).toBeNull();
    }
    expect(readHelperCall({ cancel: 4 })).toBeNull();
  });
});

describe('create-login, make-login and update-password', () => {
  const createLogin = (vaultId: string | null, username: string | null = 'octo'): HelperRequest => ({
    op: 'create-login',
    account: 'Personal',
    vaultId,
    title: 'example.com',
    username,
    password: 'S3CRET-typed',
    url: 'https://www.example.com',
  });
  const makeLogin = (vaultId: string | null): HelperRequest => ({
    op: 'make-login',
    account: 'Personal',
    vaultId,
    title: 'example.com',
    username: 'octo',
    url: 'https://www.example.com',
  });
  const update = (password: string, origin = 'https://github.com'): HelperRequest => ({
    op: 'update-password',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'github',
    password,
    origin,
  });

  it('creates a login in the personal vault for a null vault, with its two fields and one website', async () => {
    const f = fakeSdk();
    const reply = await ask(f, createLogin(null));
    expect(reply).toEqual({ kind: 'created', vaultId: 'v1', itemId: 'new-item', vault: 'Personal' });
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
    expect(f.creates).toEqual([
      {
        category: 'Login',
        vaultId: 'v1',
        title: 'example.com',
        fields: [
          { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
          { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-typed' },
        ],
        websites: [{ url: 'https://www.example.com', label: 'website', autofillBehavior: 'AnywhereOnWebsite' }],
      },
    ]);
    expect(f.calls).toEqual(['createClient Personal', 'vaults.list Personal', 'items.create Personal']);
    expect(f.recipes).toEqual([]);
  });

  it('creates in the vault named, leaves the username empty for none, and answers not-found for a vault not listed', async () => {
    const f = fakeSdk();
    expect(await ask(f, createLogin('v2', null))).toEqual({
      kind: 'created',
      vaultId: 'v2',
      itemId: 'new-item',
      vault: 'Shared',
    });
    const login = { title: 'example.com', password: 'S3CRET-typed', url: 'https://www.example.com' };
    expect(f.creates).toEqual([newLoginParams({ ...login, vaultId: 'v2', username: null })]);
    expect((f.creates[0] as { fields: Array<{ value: string }> }).fields[0]?.value).toBe('');
    expect(await ask(f, createLogin('v9'))).toEqual({ kind: 'code', code: 'not-found' });
    expect(f.creates).toHaveLength(1);
  });

  it('makes a password with the fixed recipe, saves it, and gives it back to MAIN only', async () => {
    const f = fakeSdk();
    const reply = await ask(f, makeLogin(null));
    expect(MAKE_RECIPE).toEqual({
      type: 'Random',
      parameters: { length: 20, includeDigits: true, includeSymbols: true },
    });
    expect(f.recipes).toEqual([MAKE_RECIPE]);
    expect(reply).toEqual({
      kind: 'made',
      vaultId: 'v1',
      itemId: 'new-item',
      vault: 'Personal',
      password: 'S3CRET-made-password',
    });
    const fields = (f.creates[0] as { fields: Array<{ id: string; value: string }> }).fields;
    expect(fields.find((field) => field.id === 'password')?.value).toBe('S3CRET-made-password');
    expect(readHelperReply(structuredClone(reply))).toBeNull();
  });

  it('saves nothing when the made password is not a password', async () => {
    for (const made of [null, {}, { password: '' }, { password: 7 }, { password: 'x'.repeat(4097) }]) {
      const f = fakeSdk();
      f.generate(made);
      expect(await ask(f, makeLogin(null))).toEqual({ kind: 'code', code: 'failed' });
      expect(f.creates).toEqual([]);
    }
  });

  it('answers lost once 1Password was asked to save, unless its error shows it saved nothing, and never the SDK text', async () => {
    const lost: Array<[string, unknown]> = [
      ['an error it does not name', new Error('S3CRET-typed went wrong')],
      ['a broken channel', new Error('IPC operation failed: -4')],
      ['an IPC code it does not know', new Error('IPC operation failed: -31')],
    ];
    const refused: Array<[string, unknown, HelperCode]> = [
      ['1Password not reachable', new Error('IPC operation failed: -3'), 'link-off'],
      ['the session expired', new DesktopSessionExpiredError('S3CRET-typed'), 'expired'],
      ['too many calls', new RateLimitExceededError('S3CRET-typed'), 'rate-limited'],
    ];
    for (const request of [createLogin(null), makeLogin(null)]) {
      for (const [why, error] of lost) {
        const f = fakeSdk();
        f.fail('items.create Personal', error);
        const reply = await ask(f, request);
        expect(reply, `${request.op} ${why}`).toEqual({ kind: 'lost' });
      }
      for (const [why, error, expected] of refused) {
        const f = fakeSdk();
        f.fail('items.create Personal', error);
        expect(await ask(f, request), `${request.op} ${why}`).toEqual({ kind: 'code', code: expected });
      }
      // 1Password saved it and answered with nothing the helper can name the item by.
      for (const answer of [null, {}, { id: '' }, { id: 7 }, 'saved']) {
        const f = fakeSdk();
        f.answerCreate(answer);
        expect(await ask(f, request), `${request.op} ${JSON.stringify(answer)}`).toEqual({ kind: 'lost' });
        expect(f.creates).toHaveLength(1);
      }
    }
    // Before 1Password was asked to save, a failure keeps its code.
    const f = fakeSdk();
    f.fail('vaults.list Personal', new Error('IPC operation failed: -4'));
    expect(await ask(f, createLogin(null))).toEqual({ kind: 'code', code: 'channel' });
    f.fail('vaults.list Personal', new Error('S3CRET-typed went wrong'));
    expect(await ask(f, makeLogin(null))).toEqual({ kind: 'code', code: 'failed' });
    expect(f.creates).toEqual([]);
  });

  it('with updates on, answers lost once 1Password was asked to put the password, unless its error shows it saved nothing', async () => {
    for (const error of [new Error('S3CRET-new went wrong'), new Error('IPC operation failed: -4')]) {
      const f = fakeSdk({ passwordUpdate: true });
      f.fail('items.put Personal', error);
      expect(await ask(f, update('S3CRET-new'))).toEqual({ kind: 'lost' });
      // No look for a gone item after the put: the answer is already that the outcome is not known.
      expect(f.calls).toEqual(['createClient Personal', 'items.get Personal v1 github', 'items.put Personal']);
    }
    const f = fakeSdk({ passwordUpdate: true });
    f.fail('items.put Personal', new RateLimitExceededError('S3CRET-new'));
    expect(await ask(f, update('S3CRET-new'))).toEqual({ kind: 'code', code: 'rate-limited' });
  });

  it('refuses update-password while updates are off, with no SDK call', async () => {
    expect(PASSWORD_UPDATE_ENABLED).toBe(false);
    const f = fakeSdk();
    expect(await ask(f, update('S3CRET-new'))).toEqual({ kind: 'code', code: 'not-allowed' });
    expect(f.calls).toEqual([]);
    expect(f.puts).toEqual([]);
  });

  it('with updates on, writes only the password field of a login for the site, and keeps every other part', async () => {
    const f = fakeSdk({ passwordUpdate: true });
    const reply = await ask(f, update('S3CRET-new'));
    expect(reply).toEqual({ kind: 'ok' });
    expect(f.puts).toHaveLength(1);
    const put = f.puts[0] as { id: string; notes: string; fields: Array<{ id: string; value: string }> };
    const github = f.items().find((item) => item.id === 'github');
    expect(put.id).toBe('github');
    expect(put.notes).toBe('S3CRET-notes');
    expect(put.fields).toEqual(
      github?.fields.map((field) => (field.id === 'password' ? { ...field, value: 'S3CRET-new' } : field)),
    );
  });

  it('with updates on, answers unchanged, not-for-site and not-allowed with no put', async () => {
    const cases: Array<[HelperRequest, HelperCode]> = [
      [update('S3CRET-password'), 'unchanged'],
      [update('S3CRET-new', 'https://evil.test'), 'not-for-site'],
      [{ ...update('S3CRET-new'), itemId: 'exa' } as HelperRequest, 'not-allowed'],
    ];
    for (const [request, expected] of cases) {
      const f = fakeSdk({ passwordUpdate: true });
      expect(await ask(f, request)).toEqual({ kind: 'code', code: expected });
      expect(f.puts).toEqual([]);
    }
  });

  it('reads the three ops with exactly their keys, and the relay refuses them', () => {
    const good: HelperRequest[] = [createLogin(null), createLogin('v2', null), makeLogin(null), makeLogin('v1')];
    good.push(update('S3CRET-new'));
    for (const request of good) {
      expect(readHelperRequest(request)).toEqual(request);
      expect(readRelayRequest(request)).toBeNull();
    }
    for (const bad of [
      { ...createLogin(null), password: '' },
      { ...createLogin(null), password: 'x'.repeat(4097) },
      { ...createLogin(null), title: '' },
      { ...createLogin(null), title: 'a\nb' },
      { ...createLogin(null), username: '' },
      { ...createLogin(null), url: '' },
      { ...createLogin(null), vaultId: '' },
      { ...createLogin(null), extra: 1 },
      { ...makeLogin(null), password: 'S3CRET' },
      { op: 'make-login', account: 'Personal', vaultId: null, title: 't', url: 'https://x.test' },
      { ...update('S3CRET-new'), origin: '' },
      { ...update('S3CRET-new'), password: '' },
      { ...update('S3CRET-new'), vaultId: null },
      { op: 'update-password', account: 'Personal', vaultId: 'v1', itemId: 'github', password: 'S3CRET-new' },
    ]) {
      expect(readHelperRequest(bad)).toBeNull();
      expect(readRelayRequest(bad)).toBeNull();
    }
  });
});

describe('a value reply, read by the dashboard', () => {
  it('is refused by the reader every Control Panel reply goes through', async () => {
    const f = fakeSdk();
    for (const request of [
      revealLogin('github', 'https://github.com'),
      revealCode('github', 'https://github.com'),
      resolveKey('exa', 'credential'),
    ]) {
      const reply = await ask(f, request);
      expect(['login-secret', 'code-secret', 'key-secret']).toContain(reply.kind);
      expect(readHelperReply(structuredClone(reply))).toBeNull();
    }
  });

  it('is read by the key reader only when it is a linked key, which takes no login value', async () => {
    const f = fakeSdk();
    const key = await ask(f, resolveKey('exa', 'credential'));
    expect(readKeyReply(structuredClone(key))).toEqual({ kind: 'key-secret', value: 'S3CRET-key' });
    const refused = await ask(f, resolveKey('github', 'password'));
    expect(readKeyReply(structuredClone(refused))).toEqual({ kind: 'code', code: 'not-allowed' });
    for (const request of [revealLogin('github', 'https://github.com'), revealCode('github', 'https://github.com')]) {
      expect(readKeyReply(structuredClone(await ask(f, request)))).toBeNull();
    }
    for (const bad of [
      { kind: 'key-secret', value: '' },
      { kind: 'key-secret', value: 7 },
      { kind: 'key-secret', value: 'S3CRET', field: 'credential' },
      { kind: 'items', items: [] },
      { kind: 'ok' },
    ]) {
      expect(readKeyReply(bad)).toBeNull();
    }
    expect(readKeyReply({ kind: 'stopped', message: 'gone' })).toEqual({ kind: 'stopped', message: 'gone' });
  });

  it('takes the codes a reveal answers, which carry no value', async () => {
    const f = fakeSdk();
    for (const request of [
      revealLogin('github', 'https://evil.test'),
      revealLogin('exa', 'https://github.com'),
      revealCode('linear', 'https://linear.app', 'v2'),
    ]) {
      const reply = await ask(f, request);
      expect(reply.kind).toBe('code');
      expect(readHelperReply(structuredClone(reply))).toEqual(reply);
    }
  });
});

describe('loginParts', () => {
  const field = (id: string, title: string, fieldType: string, sectionId: string | null = null): LoginField => ({
    id,
    title,
    fieldType,
    sectionId,
  });

  it('takes the built-in ids first', () => {
    const fields = [
      field('a', 'Email', 'Email'),
      field('username', 'user', 'Text'),
      field('b', 'Password', 'Concealed'),
      field('password', 'pw', 'Concealed'),
      field('t', 'code', 'Totp', 's1'),
    ];
    expect(loginParts({ fields })).toEqual({ username: fields[1], password: fields[3], totp: fields[4] });
  });

  it('falls back to unsectioned fields named for what they hold', () => {
    for (const title of ['Username', 'EMAIL', 'e-mail', 'User name', 'login']) {
      const fields = [field('a', title, 'Text'), field('b', 'Password', 'Concealed')];
      expect(loginParts({ fields })).toEqual({ username: fields[0], password: fields[1], totp: null });
    }
    const email = [field('a', 'email', 'Email')];
    expect(loginParts({ fields: email }).username).toBe(email[0]);
  });

  it('ignores a field in a section, of the wrong kind, or with another name', () => {
    const fields = [
      field('a', 'username', 'Text', 'more'),
      field('b', 'password', 'Concealed', 'more'),
      field('c', 'username', 'Concealed'),
      field('d', 'password', 'Text'),
      field('e', 'account', 'Text'),
      field('password', 'password', 'Text'),
      field('username', 'username', 'Concealed'),
    ];
    expect(loginParts({ fields })).toEqual({ username: null, password: null, totp: null });
  });

  it('finds no password in a login that has none', () => {
    const fields = [field('username', 'username', 'Text')];
    expect(loginParts({ fields }).password).toBeNull();
  });
});

describe('error codes', () => {
  it('maps the typed errors, the IPC codes, and anything else', () => {
    const cases: Array<[unknown, HelperCode]> = [
      [new DesktopSessionExpiredError('x'), 'expired'],
      [new AuthExpiredError('x'), 'expired'],
      [new RateLimitExceededError('x'), 'rate-limited'],
      [new Error('IPC operation failed: -3'), 'link-off'],
      [new Error('ipc operation failed:-2'), 'link-off'],
      [new Error('IPC operation failed: -4'), 'channel'],
      [new Error('IPC operation failed: -31'), 'failed'],
      [new Error('IPC operation failed: 3'), 'failed'],
      [new Error('denied'), 'failed'],
      ['IPC operation failed: -3', 'link-off'],
    ];
    for (const [error, expected] of cases) expect(helperCode(ERRORS, error)).toBe(expected);
    expect(helperCode(null, new DesktopSessionExpiredError('x'))).toBe('failed');
    expect(ipcFailureCode('IPC operation failed: -3 secret-ish 42')).toBe(-3);
    expect(ipcFailureCode('operation failed: -3')).toBeNull();
  });

  it('answers a metadata op with the code only, never the SDK text', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    f.fail('items.get Personal v1 github', new Error('IPC operation failed: -3 secret-ish 42'));
    const reply = await ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' });
    expect(reply).toEqual({ kind: 'code', code: 'link-off' });
    expect(JSON.stringify(reply)).not.toContain('secret-ish');
    expect(f.helper.accounts()).toEqual(['Personal']);
  });

  it('drops the client on a broken channel (-4), so the next op makes a new one', async () => {
    const f = fakeSdk();
    await ask(f, connect('Personal'));
    f.fail('vaults.list Personal', new Error('IPC operation failed: -4'));
    expect(await ask(f, { op: 'vaults', account: 'Personal' })).toEqual({ kind: 'code', code: 'channel' });
    expect(f.helper.accounts()).toEqual([]);
    expect((await ask(f, { op: 'vaults', account: 'Personal' })).kind).toBe('vaults');
    expect(f.created).toHaveLength(2);
  });

  it('answers a failed createClient or SDK load for a metadata op with a code', async () => {
    const f = fakeSdk();
    f.fail('createClient Personal', new RateLimitExceededError('Too many requests'));
    expect(await ask(f, { op: 'items', account: 'Personal', kind: 'keys' })).toEqual({
      kind: 'code',
      code: 'rate-limited',
    });
    const helper = createOnePasswordHelper<FakeAuth>({
      loadSdk: () => Promise.reject(new Error('Cannot find module /secret/path')),
      integrationVersion: '0.0.32',
      now: () => 0,
    });
    expect(await helper.handle({ op: 'vaults', account: 'Personal' }, 1)).toEqual({ kind: 'code', code: 'failed' });
  });
});

describe('the calls', () => {
  it('reads a request with exactly its keys', () => {
    const good: HelperRequest[] = [
      { op: 'connect', account: 'Personal' },
      { op: 'forget', account: 'A1' },
      { op: 'vaults', account: 'A1' },
      { op: 'items', account: 'A1', kind: 'logins' },
      { op: 'items', account: 'A1', kind: 'keys' },
      { op: 'usernames', account: 'A1', items: [{ vaultId: 'v1', itemId: 'i1' }] },
      { op: 'describe', account: 'A1', vaultId: 'v1', itemId: 'i1' },
      { op: 'resolve-key', account: 'A1', vaultId: 'v1', itemId: 'i1', sectionId: null, fieldId: 'f1' },
      { op: 'resolve-key', account: 'A1', vaultId: 'v1', itemId: 'i1', sectionId: 's1', fieldId: 'f1' },
    ];
    for (const request of good) {
      expect(readHelperRequest(request)).toEqual(request);
      expect(readRelayRequest(request)).toEqual(request);
    }
    for (const bad of [
      null,
      { op: 'connect' },
      { op: 'connect', account: '' },
      { op: 'connect', account: 'a\u0000b' },
      { op: 'connect', account: 'x'.repeat(129) },
      { op: 'resolve', account: 'Personal' },
      { op: 'connect', account: 'Personal', reference: 'x' },
      { op: 'vaults', account: 'P', kind: 'logins' },
      { op: 'items', account: 'P' },
      { op: 'items', account: 'P', kind: 'cards' },
      { op: 'items', account: 'P', kind: 'logins', vaultId: 'v1' },
      { op: 'usernames', account: 'P', items: [] },
      { op: 'usernames', account: 'P', items: [{ vaultId: 'v1', itemId: 'i1' }], kind: 'logins' },
      { op: 'describe', account: 'P', vaultId: 'v1' },
      { op: 'describe', account: 'P', vaultId: '', itemId: 'i1' },
      { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'x'.repeat(129) },
      { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'i\n1' },
      { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'i1', field: 'password' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'i1', fieldId: 'f1' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'i1', sectionId: '', fieldId: 'f1' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'i1', sectionId: null, fieldId: '' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'i1', sectionId: 7, fieldId: 'f1' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'i1', sectionId: null, fieldId: 'f\n1' },
      { op: 'resolve-key', account: 'P', vaultId: 'v1', itemId: 'i1', sectionId: null, fieldId: 'f1', origin: 'x' },
    ]) {
      expect(readHelperRequest(bad)).toBeNull();
      expect(readRelayRequest(bad)).toBeNull();
    }
  });

  it('reads the ops only MAIN may send with exactly their keys, and refuses them on the relay', () => {
    for (const op of ['reveal-login', 'reveal-code'] as const) {
      const reveal = { op, account: 'a', vaultId: 'v', itemId: 'i', origin: 'https://x.test' };
      expect(readHelperRequest(reveal)).toEqual(reveal);
      expect(readRelayRequest(reveal)).toBeNull();
      for (const bad of [
        { op, account: 'a', vaultId: 'v', itemId: 'i' },
        { ...reveal, origin: '' },
        { ...reveal, origin: 'x'.repeat(2049) },
        { ...reveal, origin: 'https://x.test\n' },
        { ...reveal, origin: 7 },
        { ...reveal, itemId: '' },
        { ...reveal, field: 'password' },
      ]) {
        expect(readHelperRequest(bad)).toBeNull();
      }
      expect(readHelperCall({ id: 1, request: reveal, deadline: 5 })).toEqual({ id: 1, request: reveal, deadline: 5 });
    }
  });

  it('reads a call with exactly an id, a request and a deadline, and an answer by id', () => {
    const request = { op: 'connect', account: 'P' };
    expect(readHelperCall({ id: 3, request, deadline: 5 })).toEqual({ id: 3, request, deadline: 5 });
    for (const bad of [
      { id: 3, request },
      { id: '3', request, deadline: 5 },
      { id: 3, request, deadline: '5' },
      { id: 3, request, deadline: 1.5 },
      { id: 3, request: { op: 'nope', account: 'P' }, deadline: 5 },
      { id: 3, request, deadline: 5, extra: 1 },
    ]) {
      expect(readHelperCall(bad)).toBeNull();
    }
    expect(readHelperAnswer({ id: 3, reply: { kind: 'ok' } })).toEqual({ id: 3, reply: { kind: 'ok' } });
    expect(readHelperAnswer({ id: 3 })).toBeNull();
    expect(readHelperAnswer({ id: 1.5, reply: null })).toBeNull();
  });

  it('lets a relay reply back only when its kind belongs to the op', () => {
    const failed = { kind: 'code', code: 'failed' };
    const item = { kind: 'item', item: {} };
    expect(relayReply('describe', item)).toBe(item);
    expect(relayReply('connect', item)).toEqual(failed);
    expect(relayReply('describe', { kind: 'login-secret', username: null, password: 'S3CRET' })).toEqual(failed);
    const made = { kind: 'made', vaultId: 'v1', itemId: 'i1', vault: 'Personal', password: 'S3CRET' };
    const usernames = { kind: 'usernames', usernames: [] };
    expect(relayReply('usernames', usernames)).toBe(usernames);
    expect(relayReply('items', usernames)).toEqual(failed);
    expect(relayReply('usernames', { kind: 'items', items: [] })).toEqual(failed);
    for (const op of ['connect', 'forget', 'vaults', 'items', 'usernames', 'describe'] as const) {
      expect(relayReply(op, made)).toEqual(failed);
      expect(relayReply(op, { kind: 'created', vaultId: 'v1', itemId: 'i1', vault: 'Personal' })).toEqual(failed);
    }
    expect(relayReply('vaults', 'S3CRET')).toEqual(failed);
    expect(relayReply('forget', null)).toEqual(failed);
    expect(relayReply('items', [{ kind: 'items' }])).toEqual(failed);
    const stopped = { kind: 'stopped', message: 'gone' };
    for (const op of ['connect', 'forget', 'vaults', 'items', 'usernames', 'describe', 'resolve-key'] as const) {
      expect(relayReply(op, stopped)).toBe(stopped);
    }
    const key = { kind: 'key-secret', value: 'S3CRET' };
    expect(relayReply('resolve-key', key)).toBe(key);
    for (const op of ['connect', 'forget', 'vaults', 'items', 'usernames', 'describe'] as const) {
      expect(relayReply(op, key)).toEqual(failed);
    }
    for (const value of [made, { kind: 'login-secret', username: null, password: 'S3CRET' }, item]) {
      expect(relayReply('resolve-key', value)).toEqual(failed);
    }
  });

  it('matches the dashboard copy of the shapes, which has no op only MAIN may send and no login value reply', () => {
    expectTypeOf<RelayRequest>().toEqualTypeOf<OnePasswordHelperRequest>();
    expectTypeOf<HelperRequest>().toEqualTypeOf<RelayRequest | MainOnlyRequest>();
    expectTypeOf<RelayReply>().toEqualTypeOf<OnePasswordHelperReply>();
    expectTypeOf<HelperReply>().toEqualTypeOf<RelayReply | MainOnlyReply>();
    expectTypeOf<HelperCode>().toEqualTypeOf<OnePasswordHelperCode>();
  });
});

const USERNAMES_REQUEST: HelperRequest = {
  op: 'usernames',
  account: 'Personal',
  items: [
    { vaultId: 'v1', itemId: 'github' },
    { vaultId: 'v1', itemId: 'exa' },
    { vaultId: 'v2', itemId: 'linear' },
  ],
};

describe('every reply the helper makes, read by the dashboard', () => {
  /** Each scenario drives the real helper over the fake SDK and returns the reply. */
  const scenarios: Array<[string, (f: Fake) => Promise<HelperReply>]> = [
    ['connect ok', (f) => ask(f, connect('Personal'))],
    ['forget ok', (f) => f.helper.handle({ op: 'forget', account: 'Personal' }, f.deadline())],
    ['vaults', (f) => ask(f, { op: 'vaults', account: 'Personal' })],
    ['items logins', (f) => ask(f, { op: 'items', account: 'Personal', kind: 'logins' })],
    ['items keys', (f) => ask(f, { op: 'items', account: 'Personal', kind: 'keys' })],
    ['usernames', (f) => ask(f, USERNAMES_REQUEST)],
    ['describe login', (f) => ask(f, { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'github' })],
    ['describe key', (f) => ask(f, { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'exa' })],
    ['describe note', (f) => ask(f, { op: 'describe', account: 'P', vaultId: 'v2', itemId: 'wifi' })],
    ['describe not allowed', (f) => ask(f, { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'card' })],
    ['describe not found', (f) => ask(f, { op: 'describe', account: 'P', vaultId: 'v1', itemId: 'gone' })],
    ...(
      [
        ['typed expired', new DesktopSessionExpiredError('e')],
        ['typed auth expired', new AuthExpiredError('e')],
        ['typed rate limit', new RateLimitExceededError('e')],
        ['link off', new Error('IPC operation failed: -3')],
        ['channel', new Error('IPC operation failed: -4')],
        ['other text', new Error('words')],
      ] as const
    ).flatMap(([name, error]): Array<[string, (f: Fake) => Promise<HelperReply>]> => [
      [
        `connect ${name}`,
        (f) => {
          f.fail('vaults.list Personal', error);
          return ask(f, connect('Personal'));
        },
      ],
      [
        `vaults ${name}`,
        (f) => {
          f.fail('vaults.list Personal', error);
          return ask(f, { op: 'vaults', account: 'Personal' });
        },
      ],
      [
        `describe ${name}`,
        (f) => {
          f.fail('items.get Personal v1 github', error);
          return ask(f, { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' });
        },
      ],
      [
        `usernames ${name}`,
        (f) => {
          f.fail('items.getAll Personal v1', error);
          return ask(f, USERNAMES_REQUEST);
        },
      ],
    ]),
    [
      'busy',
      async (f) => {
        const replies = Array.from({ length: QUEUE_MAX + 1 }, () =>
          f.helper.handle({ op: 'vaults', account: 'Personal' }, f.deadline()),
        );
        const busy = await replies[QUEUE_MAX];
        await f.drain();
        await Promise.all(replies);
        if (busy === undefined) throw new Error('no reply');
        return busy;
      },
    ],
    [
      'timed out',
      async (f) => {
        const reply = f.helper.handle({ op: 'vaults', account: 'Personal' }, f.clock.now - 1);
        await f.drain();
        return reply;
      },
    ],
  ];

  it.each(scenarios)('%s', async (_name, run) => {
    const f = fakeSdk();
    const reply = await run(f);
    const read = readHelperReply(structuredClone(reply));
    expect(read).not.toBeNull();
    expect(read).toEqual(reply);
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
  });

  it('covers every code a metadata op can answer', async () => {
    const seen = new Set<string>();
    for (const [, run] of scenarios) {
      const reply = await run(fakeSdk());
      if (reply.kind === 'code') seen.add(reply.code);
    }
    expect([...seen].sort()).toEqual(
      [
        'busy',
        'channel',
        'expired',
        'failed',
        'link-off',
        'not-allowed',
        'not-found',
        'rate-limited',
        'timed-out',
      ].sort(),
    );
  });
});
