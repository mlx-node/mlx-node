/**
 * API keys in the Password book (`src/onepassword/book.ts`, `book-service.ts`, the key routes): a key is one field of
 * a 1Password item that is not a login, kept by reference with what it is for; the file holds no value; Add reads the
 * item with one `describe`; one key per provider; Remove and Remove of an account; the only read of a value
 * (`resolveKey`, through `readKeyReply`), which keeps and logs nothing. A fake helper answers with the reply shapes of
 * the desktop helper; a temp folder; no 1Password.
 */

import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import { failure, type ApiResponse } from '../src/api/errors.js';
import {
  bookFieldsQuery,
  bookKeyAddInput,
  bookKeyIdParam,
  KEY_HOST_GONE,
  KEY_LINK_FAILED,
  PasswordBookService,
} from '../src/onepassword/book-service.js';
import { BookStore, emptyBook, parseBook, readBookKey, serializeBook } from '../src/onepassword/book.js';
import {
  BOOK_KEYS_MAX,
  readHelperReply,
  readKeyReply,
  type BookKey,
  type BookKeyAddInput,
  type BookKeyUse,
  type BookLogin,
  type OnePasswordHelperItem,
  type OnePasswordHelperItemInfo,
  type OnePasswordHelperRequest,
} from '../src/onepassword/types.js';
import type { RemoteActionRequest, RemoteTokenLink, SavedRemoteHost } from '../src/remote/types.js';

const dirs: string[] = [];
afterEach(() => {
  vi.restoreAllMocks();
  for (const dir of dirs.splice(0)) {
    chmodSync(dir, 0o700);
    rmSync(dir, { recursive: true, force: true });
  }
});

function storePath(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-book-keys-'));
  dirs.push(dir);
  return join(dir, 'chat', 'password-book.json');
}

const KEY_VALUE = 'S3CRET-exa-key-7f3a';

function keyItem(vaultId: string, vault: string, itemId: string, title: string, category: 'api' | 'password' | 'note') {
  return { vaultId, vault, itemId, title, category, websites: [], username: null } satisfies OnePasswordHelperItem;
}

const KEY_LISTS: Record<string, OnePasswordHelperItem[]> = {
  Personal: [
    keyItem('v1', 'Personal', 'exa', 'Exa API', 'api'),
    keyItem('v1', 'Personal', 'brave', 'Brave', 'password'),
    keyItem('v2', 'Shared', 'wifi', 'Wi-Fi', 'note'),
  ],
  Work: [keyItem('w1', 'Work', 'firecrawl', 'Firecrawl', 'api')],
};

function keyInfo(vaultId: string, itemId: string, title: string): OnePasswordHelperItemInfo {
  return {
    vaultId,
    itemId,
    title,
    category: 'api',
    websites: [],
    username: null,
    methods: { password: false, otp: false },
    fields: [
      { id: 'credential', sectionId: null, title: 'credential', type: 'concealed' },
      { id: 'host', sectionId: 'details', title: 'host', type: 'url' },
    ],
  };
}

const INFOS: OnePasswordHelperItemInfo[] = [
  keyInfo('v1', 'exa', 'Exa API'),
  keyInfo('v1', 'brave', 'Brave'),
  keyInfo('w1', 'firecrawl', 'Firecrawl'),
  {
    vaultId: 'v1',
    itemId: 'github',
    title: 'GitHub',
    category: 'login',
    websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
    username: 'octo',
    methods: { password: true, otp: false },
    fields: [],
  },
];

const VAULTS: Record<string, Array<{ id: string; title: string; personal: boolean }>> = {
  Personal: [
    { id: 'v1', title: 'Personal', personal: true },
    { id: 'v2', title: 'Shared', personal: false },
  ],
  Work: [{ id: 'w1', title: 'Work', personal: false }],
};

function answerOf(request: OnePasswordHelperRequest): unknown {
  switch (request.op) {
    case 'items':
      return { kind: 'items', items: request.kind === 'keys' ? (KEY_LISTS[request.account] ?? []) : [] };
    case 'vaults':
      return { kind: 'vaults', vaults: VAULTS[request.account] ?? [] };
    case 'describe': {
      const item = INFOS.find((one) => one.vaultId === request.vaultId && one.itemId === request.itemId);
      return item === undefined ? { kind: 'code', code: 'not-found' } : { kind: 'item', item };
    }
    case 'resolve-key':
      return request.fieldId === 'credential'
        ? { kind: 'key-secret', value: `${KEY_VALUE}-${request.itemId}` }
        : { kind: 'code', code: 'no-field' };
    default:
      return { kind: 'ok' };
  }
}

function harness(
  options: {
    answer?: (request: OnePasswordHelperRequest) => unknown;
    control?: false;
    remote?: (request: RemoteActionRequest) => ApiResponse | Promise<ApiResponse>;
  } = {},
) {
  const path = storePath();
  let accounts = [
    { id: 'Personal', label: 'Personal' },
    { id: 'Work', label: 'Work' },
  ];
  const requests: OnePasswordHelperRequest[] = [];
  let changes = 0;
  const told: Array<BookKeyUse | null> = [];
  const answer = options.answer ?? answerOf;
  /** Each remote action MAIN got, and the book's keys on disk when it got it. */
  const remoteCalls: Array<{ request: RemoteActionRequest; keysOnDisk: number }> = [];
  const remote = options.remote;
  const service = new PasswordBookService({
    ...(remote === undefined
      ? {}
      : {
          remoteControl: async (request: RemoteActionRequest) => {
            let keysOnDisk = 0;
            try {
              keysOnDisk = parseBook(readFileSync(path, 'utf8')).keys.length;
            } catch {
              // No book file yet.
            }
            remoteCalls.push({ request: structuredClone(request), keysOnDisk });
            return remote(request);
          },
        }),
    storePath: path,
    control:
      options.control === false
        ? undefined
        : (request) => {
            requests.push(request);
            return Promise.resolve(structuredClone(answer(request)));
          },
    accounts: () => Promise.resolve(accounts),
    now: () => 1_000_000,
    onKeysChanged: (added) => {
      changes += 1;
      told.push(added);
    },
  });
  return {
    path,
    service,
    requests,
    ops: () => requests.map((request) => request.op),
    remoteCalls,
    changes: () => changes,
    /** What each `onKeysChanged` said was added. */
    told,
    setAccounts(next: Array<{ id: string; label: string }>): void {
      accounts = next;
    },
    fileText: () => readFileSync(path, 'utf8'),
    file: () => parseBook(readFileSync(path, 'utf8')),
  };
}

function exaInput(change: Partial<BookKeyAddInput> = {}): BookKeyAddInput {
  return {
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'exa',
    sectionId: null,
    fieldId: 'credential',
    use: { kind: 'provider', provider: 'exa' },
    ...change,
  };
}

function bookKey(n: number, change: Partial<BookKey> = {}): BookKey {
  return {
    id: `pb_${(0x100 + n).toString(16).padStart(8, '0')}`,
    account: 'Personal',
    vaultId: 'v1',
    itemId: `item-${n}`,
    sectionId: null,
    fieldId: 'credential',
    item: `Key ${n}`,
    field: 'credential',
    vault: 'Personal',
    use: { kind: 'provider', provider: 'exa' },
    addedAt: 1,
    ...change,
  };
}

function bookLogin(n: number): BookLogin {
  return {
    id: `pb_${(0x100 + n).toString(16).padStart(8, '0')}`,
    account: 'Personal',
    vaultId: 'v9',
    itemId: `login-${n}`,
    title: `Login ${n}`,
    username: null,
    vault: 'Old',
    websites: [],
    methods: { password: true, otp: false, passkey: false },
    addedAt: 1,
  };
}

describe('API keys in the book file', () => {
  it('reads a key with exactly its fields, and refuses an unknown provider, a host with no id or a bad place', () => {
    expect(readBookKey(bookKey(1))).toEqual(bookKey(1));
    expect(readBookKey({ ...bookKey(1), sectionId: 'details', extra: 'x' })).toEqual(
      bookKey(1, { sectionId: 'details' }),
    );
    const remote = bookKey(1, { use: { kind: 'remote', hostId: 'mlx-serve-1' } });
    expect(readBookKey({ ...remote, use: { ...remote.use, extra: 1 } })).toEqual(remote);
    for (const bad of [
      { ...bookKey(1), use: { kind: 'remote', hostId: '' } },
      { ...bookKey(1), use: { kind: 'remote' } },
      { ...bookKey(1), use: { kind: 'remote', hostId: 'h\n1' } },
      { ...bookKey(1), use: { kind: 'provider', provider: 'duckduckgo' } },
      { ...bookKey(1), use: { kind: 'provider' } },
      { ...bookKey(1), sectionId: '' },
      { ...bookKey(1), fieldId: '' },
      { ...bookKey(1), fieldId: 'f\n1' },
      { ...bookKey(1), item: 'x'.repeat(257) },
      { ...bookKey(1), id: 'pk_00000001' },
      { ...bookKey(1), addedAt: Number.NaN },
    ]) {
      expect(readBookKey(bad)).toBeNull();
    }
  });

  it('drops a key whose id a login has, a second key for one use, and keys past the limit', () => {
    const exa = bookKey(1);
    const sameUse = bookKey(2);
    const brave = bookKey(3, { use: { kind: 'provider', provider: 'brave' } });
    const clash = bookKey(4, { use: { kind: 'provider', provider: 'firecrawl' } });
    const text = JSON.stringify({ v: 1, logins: [bookLogin(4)], keys: [exa, sameUse, brave, clash, 'x'] });
    expect(parseBook(text).keys).toEqual([exa, brave]);
    const many = Array.from({ length: BOOK_KEYS_MAX + 3 }, (_, i) =>
      bookKey(i + 1, { use: { kind: 'provider', provider: 'exa' } }),
    );
    // One per use: a file can hold at most one key per provider.
    expect(parseBook(JSON.stringify({ v: 1, logins: [], keys: many })).keys).toHaveLength(1);
    expect(parseBook(JSON.stringify({ v: 1, logins: [] })).keys).toEqual([]);
  });

  it('writes only the key fields: a value or an op:// path a caller carries never reaches the disk', () => {
    const smuggled = { ...bookKey(1), value: KEY_VALUE, reference: 'op://Personal/Exa API/credential' } as BookKey;
    const text = serializeBook({ ...emptyBook(), keys: [smuggled] });
    expect(text).not.toContain(KEY_VALUE);
    expect(text).not.toContain('op://');
    expect(JSON.parse(text)).toMatchObject({ keys: [bookKey(1)] });
  });
});

describe('the API key list and an item fields', () => {
  it('lists the key items of every account, kept apart from the logins, with the ones the book links', async () => {
    const h = harness();
    await h.service.addKey(exaInput());
    const listed = await h.service.candidates('keys');
    expect(listed.kind).toBe('keys');
    expect(listed.accounts.map((account) => [account.account, account.items.map((item) => item.itemId)])).toEqual([
      ['Personal', ['exa', 'brave', 'wifi']],
      ['Work', ['firecrawl']],
    ]);
    expect(listed.accounts[0]?.items.map((item) => item.inBook)).toEqual([true, false, false]);
    expect(h.requests.filter((request) => request.op === 'items')).toEqual([
      { op: 'items', account: 'Personal', kind: 'keys' },
      { op: 'items', account: 'Work', kind: 'keys' },
    ]);
    // A key list is not a login list: Peek's save vaults and the agents' items still come from the logins.
    expect(await h.service.saveVaults()).toEqual([
      { account: 'Personal', vaultId: null, label: 'Personal' },
      { account: 'Work', vaultId: null, label: 'Personal' },
    ]);
    expect(h.service.keptItem('Personal', 'v1', 'exa')).toBeNull();
  });

  it('describes one key item by its fields, never a value, and refuses a login', async () => {
    const h = harness();
    expect(await h.service.describeKey('Personal', 'v1', 'exa')).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      title: 'Exa API',
      fields: [
        { id: 'credential', sectionId: null, title: 'credential', type: 'concealed' },
        { id: 'host', sectionId: 'details', title: 'host', type: 'url' },
      ],
    });
    await expect(h.service.describeKey('Personal', 'v1', 'github')).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    await expect(h.service.describeKey('Personal', 'v1', 'gone')).rejects.toMatchObject({
      code: 'E_NOT_FOUND',
      reason: 'not-found',
    });
    const before = h.requests.length;
    await expect(h.service.describeKey('Nobody', 'v1', 'exa')).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect(h.requests).toHaveLength(before);
    await expect(harness({ control: false }).service.describeKey('Personal', 'v1', 'exa')).rejects.toMatchObject({
      code: 'E_UNAVAILABLE',
    });
  });
});

describe('addKey', () => {
  it('links one field to a provider with the item, field and vault titles 1Password answered', async () => {
    const h = harness();
    const state = await h.service.addKey(exaInput());
    expect(h.ops()).toEqual(['describe', 'vaults']);
    const id = state.keys[0]?.id ?? '';
    // The id has the book's own form: the route's id reader takes it.
    expect(bookKeyIdParam(id)).toBe(id);
    expect(state.keys).toEqual([
      {
        id,
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'exa',
        sectionId: null,
        fieldId: 'credential',
        item: 'Exa API',
        field: 'credential',
        vault: 'Personal',
        use: { kind: 'provider', provider: 'exa' },
        addedAt: 1_000_000,
      },
    ]);
    expect(h.file().keys).toEqual(state.keys);
    expect(h.changes()).toBe(1);
    // A sectioned field, for another provider, with the vault title from the kept key list.
    await h.service.candidates('keys');
    const ops = h.requests.length;
    const next = await h.service.addKey(
      exaInput({
        itemId: 'brave',
        sectionId: 'details',
        fieldId: 'host',
        use: { kind: 'provider', provider: 'brave' },
      }),
    );
    expect(h.ops().slice(ops)).toEqual(['describe']);
    expect(next.keys.map((key) => [key.use, key.sectionId, key.field])).toEqual([
      [{ kind: 'provider', provider: 'exa' }, null, 'credential'],
      [{ kind: 'provider', provider: 'brave' }, 'details', 'host'],
    ]);
    expect(h.changes()).toBe(2);
  });

  it('keeps one key per provider: the same link again changes nothing, another answers 409', async () => {
    const h = harness();
    await h.service.addKey(exaInput());
    const asked = h.requests.length;
    expect((await h.service.addKey(exaInput())).keys).toHaveLength(1);
    expect(h.requests).toHaveLength(asked);
    expect(h.changes()).toBe(1);
    await expect(h.service.addKey(exaInput({ itemId: 'brave' }))).rejects.toMatchObject({
      code: 'E_CONFLICT',
      reason: 'onepassword-key-in-use',
    });
    expect(h.requests).toHaveLength(asked);
  });

  it('refuses a server use outside the desktop app, a login and a field the item does not have, adding nothing', async () => {
    const h = harness();
    await expect(h.service.addKey(exaInput({ use: { kind: 'remote', hostId: 'h1' } }))).rejects.toMatchObject({
      code: 'E_UNAVAILABLE',
      reason: 'no-remote-control',
    });
    expect(h.requests).toEqual([]);
    await expect(h.service.addKey(exaInput({ itemId: 'github' }))).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    await expect(h.service.addKey(exaInput({ fieldId: 'otp' }))).rejects.toMatchObject({ reason: 'no-field' });
    await expect(h.service.addKey(exaInput({ itemId: 'gone' }))).rejects.toMatchObject({ reason: 'not-found' });
    expect((await h.service.state()).keys).toEqual([]);
    expect(h.changes()).toBe(0);
  });

  it('answers 404 for an account that is not saved, and adds nothing when it is removed meanwhile', async () => {
    const h = harness();
    await expect(h.service.addKey(exaInput({ account: 'Nobody' }))).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect(h.requests).toEqual([]);

    let release: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const seen: string[] = [];
    const state = { removed: false };
    const service = new PasswordBookService({
      storePath: storePath(),
      control: async (request) => {
        seen.push(request.op);
        if (request.op === 'vaults') await gate;
        return structuredClone(answerOf(request));
      },
      accounts: () => Promise.resolve(state.removed ? [] : [{ id: 'Personal', label: 'Personal' }]),
    });
    const adding = service.addKey(exaInput());
    while (!seen.includes('vaults')) await new Promise((resolve) => setImmediate(resolve));
    state.removed = true;
    release();
    await expect(adding).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect((await service.state()).keys).toEqual([]);
  });

  // Mutation: no saved check right before the vault titles are read → 1Password is asked for a removed account.
  it('asks 1Password nothing more once the account is removed after the item was described', async () => {
    const seen: string[] = [];
    const state = { removed: false };
    const service = new PasswordBookService({
      storePath: storePath(),
      control: (request) => {
        seen.push(request.op);
        if (request.op === 'describe') state.removed = true;
        return Promise.resolve(structuredClone(answerOf(request)));
      },
      accounts: () => Promise.resolve(state.removed ? [] : [{ id: 'Personal', label: 'Personal' }]),
    });
    await expect(service.addKey(exaInput())).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect(seen).toEqual(['describe']);
    expect((await service.state()).keys).toEqual([]);
  });

  it('mints an id that no login has', async () => {
    const h = harness();
    const logins = Array.from({ length: 3 }, (_, i) => bookLogin(i + 1));
    await new BookStore(h.path).change(() => ({ ...emptyBook(), logins }));
    const state = await h.service.addKey(exaInput());
    expect(state.keys).toHaveLength(1);
    expect(logins.map((login) => login.id)).not.toContain(state.keys[0]?.id);
    expect(state.logins.map((login) => login.id)).toEqual(logins.map((login) => login.id));
  });
});

describe('removeKey and Remove of an account', () => {
  it('removes a key by id, tells the providers, and answers 404 for an unknown one', async () => {
    const h = harness();
    const [key] = (await h.service.addKey(exaInput())).keys;
    expect((await h.service.removeKey(key!.id)).keys).toEqual([]);
    expect(h.file().keys).toEqual([]);
    expect(h.changes()).toBe(2);
    expect(h.told).toEqual([{ kind: 'provider', provider: 'exa' }, null]);
    await expect(h.service.removeKey(key!.id)).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    // A login's Remove does not take a key id.
    const [again] = (await h.service.addKey(exaInput())).keys;
    await expect(h.service.remove(again!.id)).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect((await h.service.state()).keys).toHaveLength(1);
  });

  it("drops the account's keys with its logins, and tells the providers only when a key went", async () => {
    const h = harness();
    await h.service.addKey(exaInput());
    await h.service.addKey(
      exaInput({
        account: 'Work',
        vaultId: 'w1',
        itemId: 'firecrawl',
        use: { kind: 'provider', provider: 'firecrawl' },
      }),
    );
    expect(h.changes()).toBe(2);
    await h.service.forgetAccount('Personal');
    expect(h.file().keys.map((key) => key.account)).toEqual(['Work']);
    expect(h.changes()).toBe(3);
    expect(h.told.at(-1)).toBeNull();
    await h.service.forgetAccount('Nobody');
    expect(h.changes()).toBe(3);
  });

  it('lists the provider links from the book alone', async () => {
    const h = harness();
    expect(await h.service.providerLinks()).toEqual(new Map());
    const [key] = (await h.service.addKey(exaInput())).keys;
    const asked = h.requests.length;
    expect(await h.service.providerLinks()).toEqual(new Map([['exa', key!.id]]));
    expect(h.requests).toHaveLength(asked);
  });
});

describe('resolveKey', () => {
  it('reads the linked value with one resolve-key, and keeps it nowhere: not on disk, not in a state, not in a log', async () => {
    const logged = [
      vi.spyOn(console, 'log'),
      vi.spyOn(console, 'info'),
      vi.spyOn(console, 'warn'),
      vi.spyOn(console, 'error'),
      vi.spyOn(console, 'debug'),
    ];
    const h = harness();
    const [key] = (await h.service.addKey(exaInput({ sectionId: null }))).keys;
    expect(await h.service.resolveKey(key!.id)).toEqual({ value: `${KEY_VALUE}-exa` });
    expect(h.requests.at(-1)).toEqual({
      op: 'resolve-key',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      sectionId: null,
      fieldId: 'credential',
    });
    for (const text of [h.fileText(), JSON.stringify(await h.service.state()), JSON.stringify(h.service)]) {
      expect(text).not.toContain(KEY_VALUE);
    }
    for (const spy of logged) expect(spy).not.toHaveBeenCalled();
  });

  it('answers the code, never a value, for a refusal, a stopped helper, a login value or a throw', async () => {
    const cases: Array<[unknown, unknown]> = [
      [{ kind: 'code', code: 'not-allowed' }, { code: 'not-allowed' }],
      [{ kind: 'stopped', message: 'gone' }, { code: 'failed' }],
      [{ kind: 'login-secret', username: null, password: 'S3CRET' }, { code: 'failed' }],
      [{ kind: 'key-secret', value: '' }, { code: 'failed' }],
      [{ kind: 'item', item: INFOS[0] }, { code: 'failed' }],
    ];
    for (const [reply, expected] of cases) {
      const h = harness({ answer: (request) => (request.op === 'resolve-key' ? reply : answerOf(request)) });
      const [key] = (await h.service.addKey(exaInput())).keys;
      expect(await h.service.resolveKey(key!.id)).toEqual(expected);
    }
    const thrown = new PasswordBookService({
      storePath: storePath(),
      control: () => Promise.reject(new Error(`helper said ${KEY_VALUE}`)),
      accounts: () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]),
    });
    expect(await thrown.resolveKey('pb_00000000')).toEqual({ code: 'not-found' });
  });

  it('answers not-found for a key or an account the book no longer has, asking 1Password nothing', async () => {
    const h = harness();
    const [key] = (await h.service.addKey(exaInput())).keys;
    const asked = h.requests.length;
    expect(await h.service.resolveKey('pb_00000000')).toEqual({ code: 'not-found' });
    h.setAccounts([{ id: 'Work', label: 'Work' }]);
    expect(await h.service.resolveKey(key!.id)).toEqual({ code: 'not-found' });
    expect(h.requests).toHaveLength(asked);
    expect(await harness({ control: false }).service.resolveKey(key!.id)).toEqual({ code: 'failed' });
  });

  it('is the only reader of a key value: the reader every other reply goes through refuses it', () => {
    const reply = { kind: 'key-secret', value: KEY_VALUE };
    expect(readHelperReply(reply)).toBeNull();
    expect(readKeyReply(reply)).toEqual(reply);
  });
});

describe('the key route inputs', () => {
  it('takes {account, vaultId, itemId, sectionId, fieldId, use} with exact keys', () => {
    const input = exaInput();
    expect(bookKeyAddInput(input)).toEqual(input);
    expect(bookKeyAddInput({ ...input, sectionId: 'details' })).toEqual({ ...input, sectionId: 'details' });
    expect(bookKeyAddInput({ ...input, use: { kind: 'remote', hostId: 'h1' } })).toEqual({
      ...input,
      use: { kind: 'remote', hostId: 'h1' },
    });
    const { sectionId: _section, ...noSection } = input;
    for (const bad of [
      null,
      [],
      noSection,
      { ...input, extra: 1 },
      { ...input, account: '' },
      { ...input, vaultId: 'v\n1' },
      { ...input, sectionId: '' },
      { ...input, fieldId: 7 },
      { ...input, use: null },
      { ...input, use: { kind: 'provider', provider: 'duckduckgo' } },
      { ...input, use: { kind: 'provider', provider: 'exa', extra: 1 } },
      { ...input, use: { kind: 'remote', hostId: '' } },
      { ...input, use: { kind: 'other' } },
      { ...input, value: KEY_VALUE },
    ]) {
      expect(() => bookKeyAddInput(bad)).toThrow(expect.objectContaining({ code: 'E_BAD_REQUEST' }));
    }
  });

  it('takes exactly ?account=&vaultId=&itemId=, and a key id or 404', () => {
    expect(bookFieldsQuery(new URLSearchParams('account=Personal&vaultId=v1&itemId=exa'))).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
    });
    for (const bad of [
      '',
      'account=Personal&vaultId=v1',
      'account=Personal&vaultId=v1&itemId=exa&x=1',
      'account=Personal&account=Work&vaultId=v1&itemId=exa',
      'account=&vaultId=v1&itemId=exa',
      'account=Personal&vaultId=&itemId=exa',
    ]) {
      expect(() => bookFieldsQuery(new URLSearchParams(bad))).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
    expect(bookKeyIdParam('pb_0a1b2c3d')).toBe('pb_0a1b2c3d');
    for (const bad of [undefined, 'keys', 'pb_0A1B2C3D']) {
      expect(() => bookKeyIdParam(bad)).toThrow(expect.objectContaining({ code: 'E_NOT_FOUND' }));
    }
  });

  it('serve the key list, the fields, Add and Remove through the route table', async () => {
    const h = harness();
    const ctx = { passwordBook: h.service } as unknown as MainApiContext;
    const call = (method: string, path: string, body: unknown = null) => {
      const url = new URL(path, 'http://localhost');
      return dispatchMain(ctx, { method, pathname: url.pathname, query: url.searchParams, body });
    };
    expect(await call('GET', '/api/onepassword/book/candidates?kind=keys')).toMatchObject({
      ok: true,
      body: { kind: 'keys' },
    });
    expect(await call('GET', '/api/onepassword/book/fields?account=Personal&vaultId=v1&itemId=exa')).toMatchObject({
      ok: true,
      body: { title: 'Exa API' },
    });
    expect(
      await call('POST', '/api/onepassword/book/keys', { ...exaInput(), use: { kind: 'remote', hostId: 'h1' } }),
    ).toMatchObject({ status: 503 });
    const added = await call('POST', '/api/onepassword/book/keys', exaInput());
    expect(added).toMatchObject({ ok: true, body: { keys: [{ item: 'Exa API' }] } });
    const id = h.file().keys[0]!.id;
    expect(await call('DELETE', `/api/onepassword/book/${id}`)).toMatchObject({ status: 404 });
    expect(await call('DELETE', `/api/onepassword/book/keys/${id}`)).toMatchObject({ ok: true, body: { keys: [] } });
    expect(await call('DELETE', `/api/onepassword/book/keys/${id}`)).toMatchObject({ status: 404 });
    for (const text of [JSON.stringify(added), h.fileText()]) expect(text).not.toContain(KEY_VALUE);
  });
});

describe("a server's bearer token", () => {
  const OK: ApiResponse = { ok: true, status: 200, body: null };
  const LINK = { account: 'Personal', vaultId: 'v1', itemId: 'exa', sectionId: null, fieldId: 'credential' };

  function serverInput(hostId = 'mlx-serve-1'): BookKeyAddInput {
    return exaInput({ use: { kind: 'remote', hostId } });
  }

  /** A saved server as MAIN tells it, holding `link`. */
  function linked(
    hostId: string,
    link: RemoteTokenLink | null = LINK,
  ): Pick<SavedRemoteHost, 'hostId' | 'kind' | 'tokenLink'> {
    return { hostId, kind: 'mlx-serve', tokenLink: link };
  }

  it('sets the link in MAIN once the book file holds the key, with ids only, and tells the change', async () => {
    const h = harness({ remote: () => OK });
    const state = await h.service.addKey(serverInput());
    expect(h.remoteCalls).toEqual([
      { request: { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK }, keysOnDisk: 1 },
    ]);
    expect(state.keys.map((key) => key.use)).toEqual([{ kind: 'remote', hostId: 'mlx-serve-1' }]);
    expect(h.file().keys).toEqual(state.keys);
    expect(h.told).toEqual([{ kind: 'remote', hostId: 'mlx-serve-1' }]);
    // The link names where the value lives; no call read it.
    expect(h.ops()).toEqual(['describe', 'vaults']);
    expect(JSON.stringify(h.remoteCalls)).not.toContain(KEY_VALUE);
    expect(h.fileText()).not.toContain(KEY_VALUE);
  });

  it('keeps one key per server: the same link again adds no row but sends MAIN the link again, another key answers 409', async () => {
    let answer: ApiResponse = OK;
    const h = harness({ remote: () => answer });
    await h.service.addKey(serverInput());
    const told = h.told.length;
    expect((await h.service.addKey(serverInput())).keys).toHaveLength(1);
    await expect(h.service.addKey({ ...serverInput(), itemId: 'brave' })).rejects.toMatchObject({
      code: 'E_CONFLICT',
      reason: 'onepassword-key-in-use',
    });
    expect(h.remoteCalls.map((call) => call.request)).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK },
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK },
    ]);
    expect(h.told).toHaveLength(told);
    // The same Add again asks 1Password nothing, and a link MAIN does not take is the route's error; the key stays.
    const asked = h.requests.length;
    answer = failure('E_TIMEOUT', 'Remote action timed out waiting for main process.');
    await expect(h.service.addKey(serverInput())).rejects.toMatchObject({ reason: KEY_LINK_FAILED });
    expect(h.requests).toHaveLength(asked);
    expect(h.file().keys).toHaveLength(1);
    answer = OK;
    // A key for another server is its own use.
    await h.service.addKey(serverInput('mlx-serve-2'));
    expect(h.remoteCalls.at(-1)?.request).toEqual({ action: 'set-token-link', hostId: 'mlx-serve-2', link: LINK });
  });

  it('adds nothing when MAIN refuses: a server no longer saved, or one that takes no token', async () => {
    const gone = harness({ remote: () => failure('E_NOT_FOUND', 'Saved host "mlx-serve-1" not found.') });
    await expect(gone.service.addKey(serverInput())).rejects.toMatchObject({
      code: 'E_NOT_FOUND',
      reason: KEY_HOST_GONE,
    });
    expect((await gone.service.state()).keys).toEqual([]);
    expect(gone.changes()).toBe(0);
    const portato = harness({ remote: () => failure('E_BAD_REQUEST', 'Only an mlx serve server takes a token.') });
    await expect(portato.service.addKey(serverInput())).rejects.toMatchObject({
      code: 'E_BAD_REQUEST',
      reason: KEY_LINK_FAILED,
    });
    expect((await portato.service.state()).keys).toEqual([]);
    const thrown = harness({ remote: () => Promise.reject(new Error('channel closed')) });
    await expect(thrown.service.addKey(serverInput())).rejects.toMatchObject({ reason: KEY_LINK_FAILED });
    expect((await thrown.service.state()).keys).toEqual([]);
    expect(thrown.file().keys).toEqual([]);
  });

  it('asks MAIN nothing when the book cannot be written, so MAIN never holds a link no row lists', async () => {
    const h = harness({ remote: () => OK });
    const folder = join(h.path, '..');
    mkdirSync(folder, { recursive: true });
    chmodSync(folder, 0o500);
    try {
      await expect(h.service.addKey(serverInput())).rejects.toBeDefined();
    } finally {
      chmodSync(folder, 0o700);
    }
    expect(h.remoteCalls).toEqual([]);
    expect((await h.service.state()).keys).toEqual([]);
  });

  it('keeps the key in the book when MAIN refuses and the book cannot be put back: a row, never a hidden link', async () => {
    const folder = { path: '' };
    const h = harness({
      remote: () => {
        chmodSync(folder.path, 0o500);
        return failure('E_INTERNAL', 'Failed to save the token link.');
      },
    });
    folder.path = join(h.path, '..');
    try {
      await expect(h.service.addKey(serverInput())).rejects.toMatchObject({ reason: KEY_LINK_FAILED });
    } finally {
      chmodSync(folder.path, 0o700);
    }
    expect(h.file().keys.map((key) => key.use)).toEqual([{ kind: 'remote', hostId: 'mlx-serve-1' }]);
    expect(h.changes()).toBe(0);
  });

  it('clears the link in MAIN before Remove drops the key; a Remove MAIN does not take keeps it', async () => {
    let answer: ApiResponse = OK;
    const h = harness({ remote: () => answer });
    const [key] = (await h.service.addKey(serverInput())).keys;
    answer = failure('E_TIMEOUT', 'Remote action timed out waiting for main process.');
    await expect(h.service.removeKey(key!.id)).rejects.toMatchObject({ code: 'E_TIMEOUT', reason: KEY_LINK_FAILED });
    expect(h.file().keys).toHaveLength(1);
    answer = OK;
    expect((await h.service.removeKey(key!.id)).keys).toEqual([]);
    expect(h.remoteCalls.slice(1)).toEqual([
      { request: { action: 'set-token-link', hostId: 'mlx-serve-1', link: null }, keysOnDisk: 1 },
      { request: { action: 'set-token-link', hostId: 'mlx-serve-1', link: null }, keysOnDisk: 1 },
    ]);
    expect(h.told.at(-1)).toBeNull();
  });

  it('removes the key of a server MAIN no longer has, and asks MAIN nothing for a web search key', async () => {
    let answer: ApiResponse = OK;
    const h = harness({ remote: () => answer });
    const [server] = (await h.service.addKey(serverInput())).keys;
    const [, exa] = (await h.service.addKey(exaInput())).keys;
    answer = failure('E_NOT_FOUND', 'Saved host "mlx-serve-1" not found.');
    expect((await h.service.removeKey(server!.id)).keys.map((key) => key.id)).toEqual([exa!.id]);
    const asked = h.remoteCalls.length;
    expect((await h.service.removeKey(exa!.id)).keys).toEqual([]);
    expect(h.remoteCalls).toHaveLength(asked);
  });

  it("clears the links of a removed account's server keys before it drops them, with its other keys", async () => {
    const h = harness({ remote: () => OK });
    await h.service.addKey(serverInput());
    await h.service.addKey(exaInput());
    await h.service.addKey({ ...serverInput('mlx-serve-2'), account: 'Work', vaultId: 'w1', itemId: 'firecrawl' });
    await h.service.forgetAccount('Personal');
    expect(h.file().keys.map((key) => key.use)).toEqual([{ kind: 'remote', hostId: 'mlx-serve-2' }]);
    expect(h.remoteCalls.at(-1)).toEqual({
      request: { action: 'set-token-link', hostId: 'mlx-serve-1', link: null },
      keysOnDisk: 3,
    });
    expect(h.told.at(-1)).toBeNull();
  });

  it("keeps a removed account's server key whose link MAIN did not clear, so its Remove can clear it later", async () => {
    let answer: ApiResponse | Error = OK;
    const h = harness({ remote: () => (answer instanceof Error ? Promise.reject(answer) : answer) });
    await h.service.addKey(serverInput());
    await h.service.addKey(serverInput('mlx-serve-3'));
    await h.service.addKey(exaInput());
    for (const refusal of [
      failure('E_INTERNAL', 'Failed to save the token link.'),
      failure('E_UNAVAILABLE', 'Remote manager is not initialized.'),
      failure('E_TIMEOUT', 'Remote action timed out waiting for main process.'),
      new Error('channel closed'),
    ]) {
      answer = refusal;
      await h.service.forgetAccount('Personal');
      expect(h.file().keys.map((key) => key.use)).toEqual([
        { kind: 'remote', hostId: 'mlx-serve-1' },
        { kind: 'remote', hostId: 'mlx-serve-3' },
      ]);
    }
    // A server MAIN no longer has holds no link: its key goes.
    answer = failure('E_NOT_FOUND', 'Saved host "mlx-serve-3" not found.');
    await h.service.forgetAccount('Personal');
    expect(h.file().keys.map((key) => key.use)).toEqual([]);
    expect(h.remoteCalls.at(-1)?.request).toEqual({ action: 'set-token-link', hostId: 'mlx-serve-3', link: null });
  });

  // Mutations: `keepHosts` reads no account list, drops the key before MAIN took the clear, or never clears it → the
  // removed account's key is linked back in MAIN, stays, or goes while MAIN still reads its token.
  it("never links back a server key of a removed account: clears MAIN's link, then the key goes", async () => {
    const TIMEOUT = failure('E_TIMEOUT', 'Remote action timed out waiting for main process.');
    let answer: ApiResponse = OK;
    const h = harness({ remote: () => answer });
    await h.service.addKey(serverInput());
    await h.service.addKey({ ...serverInput('mlx-serve-2'), account: 'Work', vaultId: 'w1', itemId: 'firecrawl' });
    h.setAccounts([{ id: 'Work', label: 'Work' }]);
    // The Remove's unlink timed out, so the key stayed; MAIN cleared the link late.
    answer = TIMEOUT;
    await h.service.forgetAccount('Personal');
    expect(h.file().keys.map((key) => key.use.kind === 'remote' && key.use.hostId)).toEqual([
      'mlx-serve-1',
      'mlx-serve-2',
    ]);
    const asked = h.remoteCalls.length;
    const work = { ...LINK, account: 'Work', vaultId: 'w1', itemId: 'firecrawl' };
    await h.service.keepHosts([linked('mlx-serve-1', null), linked('mlx-serve-2', work)]);
    expect(h.remoteCalls.slice(asked)).toEqual([]);
    expect(h.file().keys.map((key) => key.use.kind === 'remote' && key.use.hostId)).toEqual(['mlx-serve-2']);
    expect(h.told.at(-1)).toBeNull();

    // MAIN still holds the link: it is cleared first, and the key goes only once MAIN took the clear.
    answer = OK;
    const again = harness({ remote: () => answer });
    await again.service.addKey(serverInput());
    again.setAccounts([{ id: 'Work', label: 'Work' }]);
    answer = TIMEOUT;
    const before = again.remoteCalls.length;
    await again.service.keepHosts([linked('mlx-serve-1')]);
    expect(again.remoteCalls.slice(before).map((call) => call.request)).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: null },
    ]);
    expect(again.file().keys).toHaveLength(1);
    answer = OK;
    await again.service.keepHosts([linked('mlx-serve-1')]);
    const clear = { action: 'set-token-link', hostId: 'mlx-serve-1', link: null };
    expect(again.remoteCalls.slice(before).map((call) => call.request)).toEqual([clear, clear]);
    expect(again.file().keys).toEqual([]);

    // The only key left, MAIN holding no link: it still goes, with no call.
    const last = harness({ remote: () => OK });
    await last.service.addKey(serverInput());
    last.setAccounts([]);
    const calls = last.remoteCalls.length;
    await last.service.keepHosts([linked('mlx-serve-1', null)]);
    expect(last.remoteCalls).toHaveLength(calls);
    expect(last.file().keys).toEqual([]);
  });

  it('drops the key of a server forgotten in MAIN, asking MAIN nothing, and keeps the rest', async () => {
    const h = harness({ remote: () => OK });
    await h.service.addKey(serverInput());
    await h.service.addKey(serverInput('mlx-serve-2'));
    await h.service.addKey(exaInput());
    const asked = h.remoteCalls.length;
    const told = h.told.length;
    await h.service.keepHosts([linked('mlx-serve-1'), linked('mlx-serve-2'), linked('studio', null)]);
    expect(h.file().keys).toHaveLength(3);
    expect(h.told).toHaveLength(told);
    await h.service.keepHosts([linked('mlx-serve-2')]);
    expect(h.file().keys.map((key) => key.use)).toEqual([
      { kind: 'remote', hostId: 'mlx-serve-2' },
      { kind: 'provider', provider: 'exa' },
    ]);
    expect(h.told.at(-1)).toBeNull();
    // The same server saved again is a new server: its key is added again, as one row.
    await h.service.addKey(serverInput('mlx-serve-1b'));
    expect(h.file().keys.filter((key) => key.use.kind === 'remote')).toHaveLength(2);
    expect(h.remoteCalls).toHaveLength(asked + 1);
  });

  it('sends MAIN a link it missed: a restart between the book write and MAIN is repaired by the next hosts update', async () => {
    const path = storePath();
    const accounts = () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]);
    const control = (request: OnePasswordHelperRequest) => Promise.resolve(structuredClone(answerOf(request)));
    // The first Control Panel stops once the book file holds the key, before MAIN gets the link.
    let stop!: () => void;
    const stopped = new Promise<void>((resolve) => {
      stop = resolve;
    });
    const first = new PasswordBookService({
      storePath: path,
      control,
      accounts,
      remoteControl: () => {
        stop();
        return new Promise<ApiResponse>(() => {});
      },
    });
    void first.addKey(serverInput());
    await stopped;
    const onDisk = () => parseBook(readFileSync(path, 'utf8')).keys.map((key) => key.use);
    expect(onDisk()).toEqual([{ kind: 'remote', hostId: 'mlx-serve-1' }]);
    // The next one reads the same file; MAIN holds no link for the server.
    const calls: RemoteActionRequest[] = [];
    let answer: ApiResponse = failure('E_TIMEOUT', 'Remote action timed out waiting for main process.');
    const second = new PasswordBookService({
      storePath: path,
      control,
      accounts,
      remoteControl: (request) => {
        calls.push(structuredClone(request));
        return Promise.resolve(answer);
      },
    });
    const update = [linked('mlx-serve-1', null), linked('mlx-serve-2', null)];
    // A link MAIN does not take is swallowed, and sent again on the next update.
    await expect(second.keepHosts(update)).resolves.toBeUndefined();
    answer = OK;
    await second.keepHosts(update);
    expect(calls).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK },
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK },
    ]);
    // MAIN holds that link now, or the server takes no token: nothing to send, and the key stays.
    await second.keepHosts([linked('mlx-serve-1')]);
    await second.keepHosts([{ ...linked('mlx-serve-1', null), kind: 'portato' }]);
    expect(calls).toHaveLength(2);
    // MAIN holding another link is told the book's.
    await second.keepHosts([linked('mlx-serve-1', { ...LINK, fieldId: 'other' })]);
    expect(calls.at(-1)).toEqual({ action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK });
    expect(onDisk()).toEqual([{ kind: 'remote', hostId: 'mlx-serve-1' }]);
    // The same Add on the restarted Control Panel sends the link again too, with no 1Password call.
    const before = calls.length;
    await second.addKey(serverInput());
    expect(calls.slice(before)).toEqual([{ action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK }]);
  });

  it('clears in MAIN a link no key names: MAIN took an Add whose answer the Control Panel lost', async () => {
    /** The links MAIN holds: it takes every set, whatever answer reaches the Control Panel. */
    const main = new Map<string, RemoteTokenLink | null>();
    let answer: ApiResponse = failure('E_TIMEOUT', 'Remote action timed out waiting for main process.');
    const h = harness({
      remote: (request) => {
        if (request.action === 'set-token-link') main.set(request.hostId, request.link);
        return answer;
      },
    });
    await expect(h.service.addKey(serverInput())).rejects.toMatchObject({ reason: KEY_LINK_FAILED });
    expect(h.file().keys).toEqual([]);
    expect(main.get('mlx-serve-1')).toEqual(LINK);
    answer = OK;
    await h.service.addKey(serverInput('mlx-serve-2'));
    const hosts = () => [...main].map(([hostId, link]) => linked(hostId, link));
    await h.service.keepHosts([...hosts(), linked('studio', null), { ...linked('box', null), kind: 'portato' }]);
    expect(h.remoteCalls.slice(2).map((call) => call.request)).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: null },
    ]);
    expect(main.get('mlx-serve-1')).toBeNull();
    expect(main.get('mlx-serve-2')).toEqual(LINK);
    // Nothing left to clear: the next update asks MAIN nothing, and a clear MAIN does not take waits for the next one.
    await h.service.keepHosts(hosts());
    expect(h.remoteCalls).toHaveLength(3);
    answer = failure('E_TIMEOUT', 'Remote action timed out waiting for main process.');
    const third = [...hosts(), linked('mlx-serve-3')];
    await expect(h.service.keepHosts(third)).resolves.toBeUndefined();
    await h.service.keepHosts(third);
    expect(h.remoteCalls.slice(3).map((call) => call.request)).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-3', link: null },
      { action: 'set-token-link', hostId: 'mlx-serve-3', link: null },
    ]);
    expect(h.file().keys.map((key) => key.use)).toEqual([{ kind: 'remote', hostId: 'mlx-serve-2' }]);
  });

  it("clears it too when MAIN's state with the link came before the Add put its key back out", async () => {
    let lose!: () => void;
    const asked = new Promise<void>((resolve) => {
      lose = resolve;
    });
    let answer!: (response: ApiResponse) => void;
    const h = harness({
      remote: (request) => {
        if (request.action !== 'set-token-link' || request.link === null) return OK;
        lose();
        return new Promise<ApiResponse>((resolve) => {
          answer = resolve;
        });
      },
    });
    const adding = h.service.addKey(serverInput());
    await asked;
    // MAIN took the link and told its state; the book file holds the key until MAIN's answer comes.
    expect(h.file().keys).toHaveLength(1);
    const keeping = h.service.keepHosts([linked('mlx-serve-1')]);
    answer(failure('E_TIMEOUT', 'Remote action timed out waiting for main process.'));
    await expect(adding).rejects.toMatchObject({ reason: KEY_LINK_FAILED });
    await keeping;
    expect(h.file().keys).toEqual([]);
    expect(h.remoteCalls.map((call) => call.request)).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK },
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: null },
    ]);
  });

  it('runs after a Remove queued before it, so an update from before the Remove sends no link back', async () => {
    let unlinking!: () => void;
    const asked = new Promise<void>((resolve) => {
      unlinking = resolve;
    });
    let release!: () => void;
    const h = harness({
      remote: (request) => {
        if (request.action !== 'set-token-link' || request.link !== null) return OK;
        unlinking();
        return new Promise<ApiResponse>((resolve) => {
          release = () => resolve(OK);
        });
      },
    });
    const [key] = (await h.service.addKey(serverInput())).keys;
    const removing = h.service.removeKey(key!.id);
    await asked;
    // MAIN cleared the link; the book file still lists the key until Remove writes.
    const keeping = h.service.keepHosts([linked('mlx-serve-1', null)]);
    release();
    await removing;
    await keeping;
    expect(h.remoteCalls.map((call) => call.request)).toEqual([
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: LINK },
      { action: 'set-token-link', hostId: 'mlx-serve-1', link: null },
    ]);
    expect(h.file().keys).toEqual([]);
  });

  it('never reads the token in the Control Panel: resolveKey refuses a server key with no call', async () => {
    const h = harness({ remote: () => OK });
    const [key] = (await h.service.addKey(serverInput())).keys;
    const asked = h.requests.length;
    expect(await h.service.resolveKey(key!.id)).toEqual({ code: 'not-allowed' });
    expect(h.requests).toHaveLength(asked);
    expect(await h.service.providerLinks()).toEqual(new Map());
  });

  it('removes a server key with no MAIN to tell outside the desktop app', async () => {
    const path = storePath();
    const key = bookKey(1, { use: { kind: 'remote', hostId: 'mlx-serve-1' } });
    await new BookStore(path).change(() => ({ ...emptyBook(), keys: [key] }));
    const service = new PasswordBookService({
      storePath: path,
      control: undefined,
      accounts: () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]),
    });
    expect((await service.removeKey(key.id)).keys).toEqual([]);
  });
});
