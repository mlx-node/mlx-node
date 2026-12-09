/**
 * The Password book (`src/onepassword/book.ts`, `book-service.ts`, `api/handlers/onepassword-book.ts`): the file read
 * and written whole, 0600, with no value; the item list asked one account at a time; Add all or nothing; Remove; the
 * switches; an account's Remove dropping its logins; the usernames read for the kept lists; the hint matcher; the route
 * inputs; the page's waiting calls over the real RPC client. A fake helper answers with the P01 reply shapes; a temp folder; no 1Password.
 */

import { chmodSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { MessageChannel } from 'node:worker_threads';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import { AccountStore } from '../src/onepassword/accounts.js';
import {
  BOOK_LIST_FRESH_MS,
  bookAddInput,
  bookCandidatesKind,
  bookIdParam,
  bookSettingsInput,
  bookUsernamesInput,
  PasswordBookService,
} from '../src/onepassword/book-service.js';
import {
  BOOK_DEFAULT_SETTINGS,
  BookStore,
  emptyBook,
  isBookId,
  mintBookId,
  parseBook,
  readBookLogin,
  serializeBook,
  type BookFile,
} from '../src/onepassword/book.js';
import { OnePasswordService } from '../src/onepassword/service.js';
import { siteVerdict } from '../src/onepassword/site-match.js';
import {
  BOOK_CALL_MS,
  BOOK_LOGINS_MAX,
  BOOK_PICKS_MAX,
  BOOK_USERNAMES_MAX,
  BOOK_WAIT_MS,
  type BookLogin,
  type OnePasswordHelperItem,
  type OnePasswordHelperItemInfo,
  type OnePasswordHelperRequest,
} from '../src/onepassword/types.js';
import { serveRuntimeOverPort } from '../src/rpc/host.js';
import { bindEventTargetPort } from '../src/rpc/port.js';
import { connectDashboardApi, DashboardApiError, disconnectDashboardApi } from '../ui/src/lib/api.js';
import { addToBook, bookCandidates, bookUsernames } from '../ui/src/lib/password-book-calls.js';

const dirs: string[] = [];
afterEach(() => {
  vi.useRealTimers();
  for (const dir of dirs.splice(0)) {
    chmodSync(dir, 0o700);
    rmSync(dir, { recursive: true, force: true });
  }
});

function storePath(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-password-book-'));
  dirs.push(dir);
  return join(dir, 'chat', 'password-book.json');
}

const tick = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

/** Lets promise chains and file I/O run until `check` holds, for at most 5 s; `vi.waitFor` would move fake clocks. */
async function until(check: () => boolean): Promise<void> {
  const end = performance.now() + 5_000;
  while (!check()) {
    if (performance.now() > end) throw new Error('condition never held');
    await tick();
  }
}

type Site = OnePasswordHelperItem['websites'][number];

const anywhere = (url: string): Site => ({ url, autofill: 'anywhere' });

function listItem(vaultId: string, vault: string, itemId: string, title: string, websites: Site[]) {
  return { vaultId, vault, itemId, title, category: 'login', websites, username: null } satisfies OnePasswordHelperItem;
}

function info(
  vaultId: string,
  itemId: string,
  title: string,
  websites: Site[],
  change: Partial<OnePasswordHelperItemInfo> = {},
): OnePasswordHelperItemInfo {
  return {
    vaultId,
    itemId,
    title,
    category: 'login',
    websites,
    username: 'octo',
    methods: { password: true, otp: false },
    fields: [],
    ...change,
  };
}

const LISTS: Record<string, OnePasswordHelperItem[]> = {
  Personal: [
    listItem('v1', 'Personal', 'github', 'GitHub', [anywhere('https://github.com')]),
    listItem('v1', 'Personal', 'router', 'Home router', [anywhere('http://192.168.1.1')]),
    listItem('v2', 'Shared', 'linear', 'Linear', [{ url: 'https://linear.app', autofill: 'exact' }]),
  ],
  Work: [listItem('w1', 'Work', 'figma', 'Figma', [anywhere('figma.com')])],
};

const INFOS: OnePasswordHelperItemInfo[] = [
  info('v1', 'github', 'GitHub', [anywhere('https://github.com')], { methods: { password: true, otp: true } }),
  info('v1', 'router', 'Home router', [anywhere('http://192.168.1.1')], { username: 'admin' }),
  info('v2', 'linear', 'Linear', [{ url: 'https://linear.app', autofill: 'exact' }], { username: null }),
  info('w1', 'figma', 'Figma', [anywhere('figma.com')]),
  info('v1', 'note', 'Wi-Fi', [], { category: 'note', username: null, fields: [] }),
];

const VAULTS: Record<string, Array<{ id: string; title: string; personal: boolean }>> = {
  Personal: [
    { id: 'v1', title: 'Personal', personal: true },
    { id: 'v2', title: 'Shared', personal: false },
  ],
  Work: [{ id: 'w1', title: 'Work', personal: false }],
};

/** The P01 reply a fake helper gives; a test may answer some calls itself or hold them. */
function answerOf(request: OnePasswordHelperRequest): unknown {
  switch (request.op) {
    case 'items':
      return { kind: 'items', items: LISTS[request.account] ?? [] };
    case 'usernames':
      return {
        kind: 'usernames',
        usernames: request.items.map(({ vaultId, itemId }) => {
          const item = INFOS.find((one) => one.vaultId === vaultId && one.itemId === itemId);
          return { vaultId, itemId, username: item?.category === 'login' ? item.username : null };
        }),
      };
    case 'vaults':
      return { kind: 'vaults', vaults: VAULTS[request.account] ?? [] };
    case 'describe': {
      const item = INFOS.find((one) => one.vaultId === request.vaultId && one.itemId === request.itemId);
      return item === undefined ? { kind: 'code', code: 'not-found' } : { kind: 'item', item };
    }
    default:
      return { kind: 'ok' };
  }
}

interface Held {
  request: OnePasswordHelperRequest;
  answer(reply: unknown): void;
}

function harness(
  options: {
    accounts?: Array<{ id: string; label: string }>;
    answer?: (request: OnePasswordHelperRequest) => unknown;
    hold?: boolean;
    control?: false;
    path?: string;
  } = {},
) {
  const path = options.path ?? storePath();
  const clock = { now: 1_000_000 };
  let accounts = options.accounts ?? [
    { id: 'Personal', label: 'Personal' },
    { id: 'WORK-UUID', label: 'work.1password.com' },
  ];
  const requests: OnePasswordHelperRequest[] = [];
  const held: Held[] = [];
  const answer = options.answer ?? answerOf;
  const control = (request: OnePasswordHelperRequest): Promise<unknown> => {
    requests.push(request);
    const mapped =
      request.op === 'connect' || request.op === 'forget' || request.op === 'switch'
        ? request
        : { ...request, account: request.account === 'WORK-UUID' ? 'Work' : request.account };
    if (options.hold === true) {
      return new Promise((resolve) => held.push({ request, answer: (reply) => resolve(structuredClone(reply)) }));
    }
    return Promise.resolve(structuredClone(answer(mapped)));
  };
  const service = new PasswordBookService({
    storePath: path,
    control: options.control === false ? undefined : control,
    accounts: () => Promise.resolve(accounts),
    now: () => clock.now,
  });
  return {
    path,
    clock,
    service,
    requests,
    held,
    ops: () => requests.map((request) => request.op),
    setAccounts(next: Array<{ id: string; label: string }>): void {
      accounts = next;
    },
    fileText: () => readFileSync(path, 'utf8'),
    file: () => parseBook(readFileSync(path, 'utf8')),
  };
}

const pick = (vaultId: string, itemId: string) => ({ vaultId, itemId });

function bookLogin(n: number, change: Partial<BookLogin> = {}): BookLogin {
  return {
    id: `pb_${n.toString(16).padStart(8, '0')}`,
    account: 'Personal',
    vaultId: 'v9',
    itemId: `item-${n}`,
    title: `Login ${n}`,
    username: null,
    vault: 'Old',
    websites: [anywhere(`https://site${n}.test`)],
    methods: { password: true, otp: false, passkey: false },
    addedAt: 1,
    ...change,
  };
}

describe('the book file', () => {
  it('mints ids of pb_ and 8 lowercase hex digits, never one already taken', () => {
    expect(isBookId('pb_0a1b2c3d')).toBe(true);
    for (const bad of ['pb_0A1B2C3D', 'pb_0a1b2c3', 'pb_0a1b2c3d4', 'xx_0a1b2c3d', 'pb_0a1b2c3g', 3, null]) {
      expect(isBookId(bad)).toBe(false);
    }
    const draws = [Buffer.from('0a1b2c3d', 'hex'), Buffer.from('deadbeef', 'hex')];
    expect(mintBookId(new Set(['pb_0a1b2c3d']), () => draws.shift() ?? Buffer.alloc(4))).toBe('pb_deadbeef');
    expect(isBookId(mintBookId(new Set()))).toBe(true);
  });

  it('reads v1 with bad and repeated logins dropped, switches defaulted, and anything else as an empty book', () => {
    const good = bookLogin(1);
    const text = JSON.stringify({
      v: 1,
      logins: [
        good,
        { ...bookLogin(2), id: 'pb_NOPE' },
        { ...bookLogin(3), websites: [{ url: 'https://x.test', autofill: 'always' }] },
        { ...bookLogin(4), methods: { password: true, otp: false } },
        { ...bookLogin(5), title: 'x'.repeat(257) },
        { ...bookLogin(6), id: good.id },
        { ...bookLogin(7), itemId: good.itemId, vaultId: good.vaultId },
        bookLogin(8, { username: 'me', value: 'S3CRET' } as Partial<BookLogin>),
      ],
      keys: [],
      settings: { peek: 'yes', agents: true },
      neverSave: ['bank.test', 'bank.test', '', 4],
    });
    expect(parseBook(text)).toEqual({
      logins: [good, bookLogin(8, { username: 'me' })],
      keys: [],
      settings: { peek: true, agents: true },
      neverSave: ['bank.test'],
    });
    for (const bad of ['', '{', 'null', '[]', '{"v":2,"logins":[]}', '{"v":1}']) {
      expect(parseBook(bad)).toEqual(emptyBook());
    }
    expect(emptyBook().settings).toEqual({ peek: true, agents: false });
    expect(BOOK_DEFAULT_SETTINGS).toEqual({ peek: true, agents: false });
  });

  it('keeps no login with a website that names a user or a password, with or without a scheme', () => {
    const good = bookLogin(1, {
      websites: [anywhere('https://nas.example.com'), anywhere('https://nas.example.com:5001')],
    });
    for (const url of [
      'https://admin:hunter2@nas.example.com',
      'admin:hunter2@nas.example.com',
      ' https://admin@nas.example.com',
    ]) {
      const login = bookLogin(2, { websites: [anywhere('https://ok.test'), anywhere(url)] });
      expect(readBookLogin(login)).toBeNull();
      expect(parseBook(JSON.stringify({ v: 1, logins: [good, login] })).logins).toEqual([good]);
    }
  });

  it('keeps each website as its origin, so a path written before goes on the next write, and leaves out one not http(s)', () => {
    const TOKEN = 'S3CRET-reset-9d1f';
    const stored = bookLogin(1, {
      websites: [
        { url: `https://login.example.com/reset/${TOKEN}?code=${TOKEN}#t=${TOKEN}`, autofill: 'exact' },
        anywhere('nas.example.com:5001/login'),
        anywhere(`android://com.example.app/${TOKEN}`),
      ],
    });
    const read = parseBook(JSON.stringify({ v: 1, logins: [stored] }));
    expect(read.logins.map((login) => login.websites)).toEqual([
      [{ url: 'https://login.example.com', autofill: 'exact' }, anywhere('https://nas.example.com:5001')],
    ]);
    expect(serializeBook(read)).not.toContain(TOKEN);
  });

  it('keeps at most the limit', () => {
    const logins = Array.from({ length: BOOK_LOGINS_MAX + 3 }, (_, i) => bookLogin(i + 1));
    expect(parseBook(serializeBook({ ...emptyBook(), logins })).logins).toHaveLength(BOOK_LOGINS_MAX);
  });

  it('writes only the book fields: a key a caller carries never reaches the disk', () => {
    const smuggled = { ...bookLogin(1), value: 'S3CRET', reference: 'op://Personal/GitHub/password' } as BookLogin;
    const text = serializeBook({
      logins: [smuggled],
      keys: [],
      settings: { peek: false, agents: true },
      neverSave: ['a.test'],
    });
    expect(text).not.toContain('S3CRET');
    expect(text).not.toContain('op://');
    expect(JSON.parse(text)).toEqual({
      v: 1,
      logins: [bookLogin(1)],
      keys: [],
      settings: { peek: false, agents: true },
      neverSave: ['a.test'],
    });
  });
});

describe('BookStore', () => {
  it('reads a missing file as an empty book, and round-trips a change through the file', async () => {
    const path = storePath();
    const store = new BookStore(path);
    expect(await store.read()).toEqual(emptyBook());
    const book: BookFile = {
      logins: [bookLogin(1), bookLogin(2)],
      keys: [],
      settings: { peek: false, agents: true },
      neverSave: [],
    };
    expect(await store.change(() => book)).toBe(true);
    expect(await store.read()).toEqual(book);
    expect(await new BookStore(path).read()).toEqual(book);
    expect(await store.change(() => null)).toBe(false);
  });

  it('hands out copies, so a caller cannot change the kept book', async () => {
    const store = new BookStore(storePath());
    await store.change(() => ({ ...emptyBook(), logins: [bookLogin(1)] }));
    const copy = await store.read();
    copy.logins[0]!.title = 'Changed';
    copy.settings.agents = true;
    expect(await store.read()).toEqual({ ...emptyBook(), logins: [bookLogin(1)] });
  });

  it('writes 0600 through a temp file and leaves no temp file behind', async () => {
    const path = storePath();
    const store = new BookStore(path);
    await store.change(() => ({ ...emptyBook(), logins: [bookLogin(1)] }));
    await store.change((book) => ({ ...book, logins: [...book.logins, bookLogin(2)] }));
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(readdirSync(dirname(path))).toEqual(['password-book.json']);
  });

  it('writes in call order when changes overlap', async () => {
    const path = storePath();
    const store = new BookStore(path);
    const add = (n: number) => store.change((book) => ({ ...book, logins: [...book.logins, bookLogin(n)] }));
    const drop = (n: number) =>
      store.change((book) => ({ ...book, logins: book.logins.filter((login) => login.title !== `Login ${n}`) }));
    await Promise.all([add(1), add(2), drop(1), add(3)]);
    expect(parseBook(readFileSync(path, 'utf8')).logins.map((login) => login.title)).toEqual(['Login 2', 'Login 3']);
  });

  it('keeps the old file and the kept book when a write fails, and the next change still runs', async () => {
    const path = storePath();
    const store = new BookStore(path);
    await store.change(() => ({ ...emptyBook(), logins: [bookLogin(1)] }));
    chmodSync(dirname(path), 0o500);
    await expect(store.change((book) => ({ ...book, logins: [...book.logins, bookLogin(2)] }))).rejects.toThrow();
    chmodSync(dirname(path), 0o700);
    expect(parseBook(readFileSync(path, 'utf8')).logins).toEqual([bookLogin(1)]);
    expect((await store.read()).logins).toEqual([bookLogin(1)]);
    await store.change((book) => ({ ...book, logins: [...book.logins, bookLogin(3)] }));
    expect(parseBook(readFileSync(path, 'utf8')).logins).toEqual([bookLogin(1), bookLogin(3)]);
  });

  it('reads a damaged file as an empty book and replaces it on the next change', async () => {
    const path = storePath();
    await new BookStore(path).change(() => ({ ...emptyBook(), logins: [bookLogin(1)] }));
    writeFileSync(path, '{not json');
    const store = new BookStore(path);
    expect(await store.read()).toEqual(emptyBook());
    await store.change((book) => ({ ...book, logins: [bookLogin(2)] }));
    expect(parseBook(readFileSync(path, 'utf8')).logins).toEqual([bookLogin(2)]);
  });
});

describe('the state', () => {
  it('says whether 1Password is reachable and an account is saved, with the default switches', async () => {
    expect(await harness().service.state()).toEqual({
      available: true,
      connected: true,
      settings: { peek: true, agents: false },
      logins: [],
      keys: [],
    });
    expect(await harness({ control: false, accounts: [] }).service.state()).toMatchObject({
      available: false,
      connected: false,
    });
  });

  it('shows each login with its first host, whether it can ever fill, and whether 1Password lost it', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'router')] });
    const [github, router] = (await h.service.state()).logins;
    expect(github).toMatchObject({ title: 'GitHub', host: 'github.com', https: true, missing: false });
    expect(router).toMatchObject({ title: 'Home router', host: '192.168.1.1', https: false, missing: false });
    h.service.markMissing(github!.id, true);
    expect((await h.service.state()).logins.map((login) => login.missing)).toEqual([true, false]);
    h.service.markMissing(github!.id, false);
    expect((await h.service.state()).logins.map((login) => login.missing)).toEqual([false, false]);
  });
});

describe('candidates', () => {
  it('asks each saved account in order, one call after the other, and keeps a failing account to itself', async () => {
    const h = harness({ hold: true });
    const listing = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    expect(h.held[0]!.request).toEqual({ op: 'items', account: 'Personal', kind: 'logins' });
    await tick();
    await tick();
    expect(h.held).toHaveLength(1);
    h.held[0]!.answer({ kind: 'code', code: 'link-off' });
    await until(() => h.held.length === 2);
    expect(h.held[1]!.request).toEqual({ op: 'items', account: 'WORK-UUID', kind: 'logins' });
    h.held[1]!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    expect(await listing).toEqual({
      kind: 'logins',
      accounts: [
        { account: 'Personal', label: 'Personal', items: [], error: 'link-off' },
        {
          account: 'WORK-UUID',
          label: 'work.1password.com',
          items: [
            {
              vaultId: 'w1',
              itemId: 'figma',
              title: 'Figma',
              username: null,
              host: 'figma.com',
              vault: 'Work',
              inBook: false,
            },
          ],
          error: null,
        },
      ],
    });
  });

  it('marks the items already in the book, by account, vault and item', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    const listed = await h.service.candidates('logins');
    expect(
      listed.accounts[0]!.items.map((item) => [item.title, item.username, item.host, item.vault, item.inBook]),
    ).toEqual([
      ['GitHub', null, 'github.com', 'Personal', true],
      ['Home router', null, '192.168.1.1', 'Personal', false],
      ['Linear', null, 'linear.app', 'Shared', false],
    ]);
    expect(listed.accounts[1]!.items.map((item) => item.inBook)).toEqual([false]);
  });

  it('reads a stopped helper, a reply of another kind, a value-carrying reply and a throw as failed', async () => {
    const replies: unknown[] = [
      { kind: 'stopped', message: 'The 1Password helper stopped.' },
      { kind: 'vaults', vaults: [] },
      { kind: 'login-secret', username: null, password: 'S3CRET' },
      { kind: 'items', items: [{ ...LISTS.Work![0], value: 'S3CRET' }] },
      { kind: 'items', items: [{ ...LISTS.Work![0], username: 'S3CRET' }] },
      { kind: 'usernames', usernames: [] },
    ];
    for (const reply of replies) {
      const h = harness({ accounts: [{ id: 'Work', label: 'Work' }], answer: () => reply });
      const listed = await h.service.candidates('logins');
      expect(listed.accounts).toEqual([{ account: 'Work', label: 'Work', items: [], error: 'failed' }]);
      expect(JSON.stringify(listed)).not.toContain('S3CRET');
    }
    const thrown = new PasswordBookService({
      storePath: storePath(),
      control: () => Promise.reject(new Error('IPC operation failed: -3 secret-ish')),
      accounts: () => Promise.resolve([{ id: 'Work', label: 'Work' }]),
    });
    const listed = await thrown.candidates('logins');
    expect(listed.accounts[0]!.error).toBe('failed');
    expect(JSON.stringify(listed)).not.toContain('secret-ish');
  });

  it('shares one wait across the accounts: the next account gets what is left of it', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const h = harness({ hold: true });
    const listing = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS - 20_000);
    h.held[0]!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    await until(() => h.held.length === 2);
    await vi.advanceTimersByTimeAsync(20_000 - 1);
    let done = false;
    void listing.then(() => {
      done = true;
    });
    await tick();
    expect(done).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    const listed = await listing;
    expect(listed.accounts.map((account) => account.error)).toEqual([null, 'timed-out']);
    // The late answer changes nothing.
    h.held[1]!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    await tick();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('asks no account once the wait is over, and stops its timer when the list ends sooner', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const h = harness({ hold: true });
    const listing = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS);
    const listed = await listing;
    expect(listed.accounts.map((account) => account.error)).toEqual(['timed-out', 'timed-out']);
    expect(h.held).toHaveLength(1);

    const quick = harness();
    await quick.service.candidates('logins');
    expect(vi.getTimerCount()).toBe(0);
  });

  it('answers 503 without the helper and lists nothing without an account', async () => {
    await expect(harness({ control: false }).service.candidates('logins')).rejects.toMatchObject({
      code: 'E_UNAVAILABLE',
      reason: 'onepassword-unavailable',
    });
    const h = harness({ accounts: [] });
    expect(await h.service.candidates('logins')).toEqual({ kind: 'logins', accounts: [] });
    expect(h.requests).toEqual([]);
  });
});

describe('usernames', () => {
  const ALL = [pick('v1', 'github'), pick('v1', 'router'), pick('v2', 'linear')];

  it('reads the usernames of logins of the kept list with one call, and later lists and Peek search carry them', async () => {
    const h = harness();
    await h.service.candidates('logins');
    h.requests.length = 0;
    const read = await h.service.usernames({ account: 'Personal', items: ALL });
    expect(h.requests).toEqual([{ op: 'usernames', account: 'Personal', items: ALL }]);
    expect(read).toEqual({
      usernames: [
        { vaultId: 'v1', itemId: 'github', username: 'octo' },
        { vaultId: 'v1', itemId: 'router', username: 'admin' },
        { vaultId: 'v2', itemId: 'linear', username: null },
      ],
    });
    expect(h.service.keptItem('Personal', 'v1', 'router')?.username).toBe('admin');
    expect((await h.service.loginItems()).map((list) => list.items.map((item) => item.username))).toEqual([
      ['octo', 'admin', null],
      [null],
    ]);
    h.requests.length = 0;
    const listed = await h.service.candidates('logins');
    expect(h.ops()).toEqual(['items', 'items']);
    expect(listed.accounts.map((account) => account.items.map((item) => item.username))).toEqual([
      ['octo', 'admin', null],
      [null],
    ]);
  });

  // Mutation: a later list carries every username read before, whatever its age → Peek search and the Add panel show a
  // username 1Password may no longer have, and never ask for it again.
  it('carries a username to a later list only while it was read less than BOOK_LIST_FRESH_MS ago', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.usernames({ account: 'Personal', items: [pick('v1', 'github')] });
    h.clock.now += BOOK_LIST_FRESH_MS - 1;
    const carried = await h.service.candidates('logins');
    expect(carried.accounts[0]!.items.map((item) => item.username)).toEqual(['octo', null, null]);
    // The carry keeps the time it was read, not the time of the list that carried it.
    h.clock.now += 1;
    const dropped = await h.service.candidates('logins');
    expect(dropped.accounts[0]!.items.map((item) => item.username)).toEqual([null, null, null]);
    expect(h.service.keptItem('Personal', 'v1', 'github')?.username).toBeNull();
    expect((await h.service.loginItems())[0]!.items.map((item) => item.username)).toEqual([null, null, null]);
    // Read again, it is carried again.
    await h.service.usernames({ account: 'Personal', items: [pick('v1', 'github')] });
    h.clock.now += BOOK_LIST_FRESH_MS - 1;
    const again = await h.service.candidates('logins');
    expect(again.accounts[0]!.items.map((item) => item.username)).toEqual(['octo', null, null]);
  });

  it('drops a pick of an account not saved, not in its kept list, or named twice, and asks nothing with none left', async () => {
    const h = harness();
    expect(await h.service.usernames({ account: 'Personal', items: [pick('v1', 'github')] })).toEqual({
      usernames: [],
    });
    await h.service.candidates('logins');
    h.requests.length = 0;
    expect(await h.service.usernames({ account: 'Nobody', items: [pick('v1', 'github')] })).toEqual({ usernames: [] });
    expect(
      await h.service.usernames({ account: 'Personal', items: [pick('v1', 'note'), pick('w1', 'figma')] }),
    ).toEqual({ usernames: [] });
    expect(h.requests).toEqual([]);
    await h.service.usernames({
      account: 'Personal',
      items: [pick('v1', 'note'), pick('v1', 'github'), pick('v1', 'github')],
    });
    expect(h.requests).toEqual([{ op: 'usernames', account: 'Personal', items: [pick('v1', 'github')] }]);
  });

  it('keeps and answers only the items it asked for, and nothing for an account removed meanwhile', async () => {
    const h = harness({
      answer: (request) =>
        request.op === 'usernames'
          ? {
              kind: 'usernames',
              usernames: [
                { vaultId: 'v1', itemId: 'github', username: 'octo' },
                { vaultId: 'v1', itemId: 'router', username: 'eve' },
              ],
            }
          : answerOf(request),
    });
    await h.service.candidates('logins');
    expect(await h.service.usernames({ account: 'Personal', items: [pick('v1', 'github')] })).toEqual({
      usernames: [{ vaultId: 'v1', itemId: 'github', username: 'octo' }],
    });
    expect(h.service.keptItem('Personal', 'v1', 'router')?.username).toBeNull();

    const g = harness({ hold: true });
    const listing = g.service.candidates('logins');
    await until(() => g.held.length === 1);
    g.held[0]!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    await until(() => g.held.length === 2);
    g.held[1]!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    await listing;
    const reading = g.service.usernames({ account: 'Personal', items: [pick('v1', 'github')] });
    await until(() => g.held.length === 3);
    g.setAccounts([{ id: 'WORK-UUID', label: 'work.1password.com' }]);
    g.held[2]!.answer(answerOf(g.held[2]!.request));
    expect(await reading).toEqual({ usernames: [] });
    expect(g.service.keptItem('Personal', 'v1', 'github')?.username).toBeNull();
  });

  it('keeps an answer in the list read again while it was asked, by vault and item', async () => {
    const h = harness({ hold: true });
    const first = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    h.held.shift()!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    await until(() => h.held.length === 1);
    h.held.shift()!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    await first;
    const reading = h.service.usernames({ account: 'Personal', items: [pick('v1', 'router')] });
    await until(() => h.held.length === 1);
    const asked = h.held.shift()!;
    const second = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    h.held.shift()!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    await until(() => h.held.length === 1);
    h.held.shift()!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    await second;
    asked.answer(answerOf(asked.request));
    expect(await reading).toEqual({ usernames: [{ vaultId: 'v1', itemId: 'router', username: 'admin' }] });
    expect(h.service.keptItem('Personal', 'v1', 'router')?.username).toBe('admin');
  });

  it('answers the code as the route error, any other reply as failed, and never a value', async () => {
    const cases: Array<[string, string]> = [
      ['link-off', 'E_UNAVAILABLE'],
      ['expired', 'E_UNAVAILABLE'],
      ['rate-limited', 'E_UNAVAILABLE'],
      ['timed-out', 'E_TIMEOUT'],
    ];
    for (const [code, apiCode] of cases) {
      const h = harness({
        answer: (request) => (request.op === 'usernames' ? { kind: 'code', code } : answerOf(request)),
      });
      await h.service.candidates('logins');
      await expect(h.service.usernames({ account: 'Personal', items: ALL })).rejects.toMatchObject({
        code: apiCode,
        reason: code,
      });
      expect(h.service.keptItem('Personal', 'v1', 'github')?.username).toBeNull();
    }
    for (const reply of [
      { kind: 'stopped', message: 'The 1Password helper stopped.' },
      { kind: 'items', items: [] },
      { kind: 'usernames', usernames: [{ vaultId: 'v1', itemId: 'github', username: 'octo', password: 'S3CRET' }] },
      { kind: 'login-secret', username: 'octo', password: 'S3CRET' },
    ]) {
      const h = harness({ answer: (request) => (request.op === 'usernames' ? reply : answerOf(request)) });
      await h.service.candidates('logins');
      const error: unknown = await h.service.usernames({ account: 'Personal', items: ALL }).catch((caught) => caught);
      expect(error).toMatchObject({ reason: 'failed' });
      expect(JSON.stringify(error)).not.toContain('S3CRET');
    }
    await expect(
      harness({ control: false }).service.usernames({ account: 'Personal', items: ALL }),
    ).rejects.toMatchObject({ code: 'E_UNAVAILABLE', reason: 'onepassword-unavailable' });
  });

  it("has the book's wait: no answer within it is timed-out, and its timer stops", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const h = harness({ hold: true });
    const listing = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    h.held.shift()!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    await until(() => h.held.length === 1);
    h.held.shift()!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    await listing;
    const reading = h.service.usernames({ account: 'Personal', items: ALL }).catch((error: unknown) => error);
    await until(() => h.held.length === 1);
    await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS);
    expect(await reading).toMatchObject({ code: 'E_TIMEOUT', reason: 'timed-out' });
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('add', () => {
  it('builds each login from one describe, with the vault title from the kept list', async () => {
    const h = harness();
    await h.service.candidates('logins');
    h.requests.length = 0;
    h.clock.now = 1_060_000;
    const state = await h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v2', 'linear')] });
    expect(h.requests).toEqual([
      { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'github' },
      { op: 'describe', account: 'Personal', vaultId: 'v2', itemId: 'linear' },
    ]);
    const [github, linear] = h.file().logins;
    expect(isBookId(github!.id) && isBookId(linear!.id) && github!.id !== linear!.id).toBe(true);
    expect(github).toEqual({
      id: github!.id,
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      title: 'GitHub',
      username: 'octo',
      vault: 'Personal',
      websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
      methods: { password: true, otp: true, passkey: false },
      addedAt: 1_060_000,
    });
    expect(linear).toMatchObject({
      vault: 'Shared',
      username: null,
      websites: [{ url: 'https://linear.app', autofill: 'exact' }],
    });
    expect(state.logins.map((login) => login.id)).toEqual([github!.id, linear!.id]);
  });

  it('asks for the vault titles once when the kept list is gone or older than 10 minutes', async () => {
    const h = harness();
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    expect(h.ops()).toEqual(['vaults', 'describe']);
    await h.service.candidates('logins');
    h.requests.length = 0;
    h.clock.now += BOOK_LIST_FRESH_MS - 1;
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'router')] });
    expect(h.ops()).toEqual(['describe']);
    h.requests.length = 0;
    h.clock.now += 1;
    await h.service.add({ account: 'Personal', picks: [pick('v2', 'linear')] });
    expect(h.ops()).toEqual(['vaults', 'describe']);
    expect(h.file().logins.map((login) => login.vault)).toEqual(['Personal', 'Personal', 'Shared']);
  });

  it('skips a pick already in the book and a pick named twice, asking 1Password nothing for them', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    h.requests.length = 0;
    await h.service.add({
      account: 'Personal',
      picks: [pick('v1', 'github'), pick('v1', 'router'), pick('v1', 'router')],
    });
    expect(h.requests).toEqual([{ op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'router' }]);
    h.requests.length = 0;
    const state = await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    expect(h.requests).toEqual([]);
    expect(state.logins.map((login) => login.title)).toEqual(['GitHub', 'Home router']);
  });

  it('refuses past the limit with 409 before asking 1Password', async () => {
    const path = storePath();
    const full = Array.from({ length: BOOK_LOGINS_MAX - 1 }, (_, i) => bookLogin(i + 1));
    await new BookStore(path).change(() => ({ ...emptyBook(), logins: full }));
    const h = harness({ path });
    await expect(
      h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'router')] }),
    ).rejects.toMatchObject({ code: 'E_CONFLICT', reason: 'onepassword-book-full' });
    expect(h.requests).toEqual([]);
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    expect(h.file().logins).toHaveLength(BOOK_LOGINS_MAX);
    h.requests.length = 0;
    await expect(h.service.add({ account: 'Personal', picks: [pick('v1', 'router')] })).rejects.toMatchObject({
      code: 'E_CONFLICT',
    });
    expect(h.requests).toEqual([]);
  });

  it('adds nothing when one pick fails: the code is the reason, never 1Password text', async () => {
    const cases: Array<[string, string, number]> = [
      ['link-off', 'E_UNAVAILABLE', 503],
      ['expired', 'E_UNAVAILABLE', 503],
      ['timed-out', 'E_TIMEOUT', 504],
      ['not-found', 'E_NOT_FOUND', 404],
    ];
    for (const [code, apiCode] of cases) {
      const h = harness({
        answer: (request) =>
          request.op === 'describe' && request.itemId === 'router' ? { kind: 'code', code } : answerOf(request),
      });
      await h.service.candidates('logins');
      await expect(
        h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'router')] }),
      ).rejects.toMatchObject({ code: apiCode, reason: code });
      expect((await h.service.state()).logins).toEqual([]);
    }
  });

  it('shares one wait across the vault titles and every describe, and adds nothing once it is over', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const h = harness({ hold: true });
    const adding = h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'router')] });
    const outcome = adding.catch((error: unknown) => error);
    await until(() => h.held.length === 1);
    await vi.advanceTimersByTimeAsync(60_000);
    h.held[0]!.answer(answerOf(h.held[0]!.request));
    await until(() => h.held.length === 2);
    await vi.advanceTimersByTimeAsync(50_000);
    h.held[1]!.answer(answerOf(h.held[1]!.request));
    await until(() => h.held.length === 3);
    await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS - 110_000);
    expect(await outcome).toMatchObject({ code: 'E_TIMEOUT', reason: 'timed-out' });
    expect(h.ops()).toEqual(['vaults', 'describe', 'describe']);
    expect((await h.service.state()).logins).toEqual([]);
  });

  it('refuses an item that is not a login with 400, and adds none of the picks', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await expect(
      h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'note')] }),
    ).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    expect((await h.service.state()).logins).toEqual([]);
  });

  it('refuses a describe for another item than the pick', async () => {
    const h = harness({
      answer: (request) => (request.op === 'describe' ? { kind: 'item', item: INFOS[0] } : answerOf(request)),
    });
    await h.service.candidates('logins');
    await expect(h.service.add({ account: 'Personal', picks: [pick('v1', 'router')] })).rejects.toMatchObject({
      reason: 'failed',
    });
  });

  it('answers 404 for an account that is not saved, asking 1Password nothing', async () => {
    const h = harness();
    await expect(h.service.add({ account: 'Nobody', picks: [pick('v1', 'github')] })).rejects.toMatchObject({
      code: 'E_NOT_FOUND',
    });
    expect(h.requests).toEqual([]);
    await expect(
      harness({ control: false }).service.add({ account: 'Personal', picks: [pick('v1', 'github')] }),
    ).rejects.toMatchObject({
      code: 'E_UNAVAILABLE',
    });
  });

  it('adds nothing when the account is removed while 1Password answers', async () => {
    const h = harness({ hold: true });
    const adding = h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    await until(() => h.held.length === 1);
    h.held[0]!.answer(answerOf(h.held[0]!.request));
    await until(() => h.held.length === 2);
    h.setAccounts([{ id: 'WORK-UUID', label: 'work.1password.com' }]);
    h.held[1]!.answer(answerOf(h.held[1]!.request));
    await expect(adding).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect((await h.service.state()).logins).toEqual([]);
  });

  it('keeps no value and no op:// path on disk, and takes no reply that carries one', async () => {
    const secretItem = {
      ...INFOS[0]!,
      fields: [{ id: 'password', sectionId: null, title: 'password', type: 'concealed', value: 'S3CRET' }],
    };
    const h = harness({
      answer: (request) => {
        if (request.op === 'describe' && request.itemId === 'router') return { kind: 'item', item: secretItem };
        if (request.op === 'describe' && request.itemId === 'linear') {
          return { kind: 'item', item: { ...INFOS[2]!, value: 'S3CRET', reference: 'op://Shared/Linear/password' } };
        }
        return answerOf(request);
      },
    });
    await h.service.candidates('logins');
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    for (const itemId of ['router', 'linear']) {
      await expect(h.service.add({ account: 'Personal', picks: [pick('v1', itemId)] })).rejects.toMatchObject({
        reason: 'failed',
      });
    }
    const text = h.fileText();
    expect(text).toContain('GitHub');
    expect(text).not.toContain('S3CRET');
    expect(text).not.toContain('op://');
  });
});

describe('remove, the switches and Remove of an account', () => {
  it('removes a login by id, and answers 404 for an unknown one', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'router')] });
    const [github] = (await h.service.state()).logins;
    h.service.markMissing(github!.id, true);
    expect((await h.service.remove(github!.id)).logins.map((login) => login.title)).toEqual(['Home router']);
    await expect(h.service.remove(github!.id)).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect(h.file().logins.map((login) => login.title)).toEqual(['Home router']);
  });

  it('changes only the switches it is given, and writes nothing when nothing changes', async () => {
    const h = harness();
    expect((await h.service.settings({ agents: true })).settings).toEqual({ peek: true, agents: true });
    expect((await h.service.settings({ peek: false })).settings).toEqual({ peek: false, agents: true });
    expect(h.file().settings).toEqual({ peek: false, agents: true });
    writeFileSync(h.path, '{not json');
    await h.service.settings({});
    await h.service.settings({ peek: false, agents: true });
    expect(h.fileText()).toBe('{not json');
  });

  it("drops the account's logins when OnePasswordService removes it, and only its", async () => {
    const accountsPath = join(dirname(storePath()), 'onepassword.json');
    const accounts = new AccountStore(accountsPath);
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    await accounts.put({ id: 'Work', label: 'Work', url: null, addedAt: 1 });
    const path = storePath();
    const book = new PasswordBookService({
      storePath: path,
      control: (request) => Promise.resolve(structuredClone(answerOf(request))),
      accounts: () => accounts.list(),
    });
    const forgets: string[] = [];
    const onePassword = new OnePasswordService({
      storePath: accountsPath,
      accounts,
      control: (request) => {
        if (request.op === 'status') return Promise.resolve({ kind: 'status', okAt: null });
        forgets.push(request.op);
        return Promise.resolve({ kind: 'ok' });
      },
      detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }),
      onRemove: (id) => book.forgetAccount(id),
    });
    await book.candidates('logins');
    await book.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v2', 'linear')] });
    await book.add({ account: 'Work', picks: [pick('w1', 'figma')] });
    const removed = await onePassword.remove('Personal');
    expect(removed.accounts.map((account) => account.id)).toEqual(['Work']);
    expect(forgets).toEqual(['forget']);
    const state = await book.state();
    expect(state.logins.map((login) => [login.account, login.title])).toEqual([['Work', 'Figma']]);
    expect(parseBook(readFileSync(path, 'utf8')).logins.map((login) => login.title)).toEqual(['Figma']);
    // Its kept list went too: the next Add of its items names the vault again.
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 2 });
    await book.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    expect((await book.state()).logins.map((login) => login.vault)).toEqual(['Work', 'Personal']);
    await expect(onePassword.remove('Nobody')).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
  });
});

describe('login and loginsFor', () => {
  it('finds a login by id, and the logins the hint matcher matches to an origin', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.add({
      account: 'Personal',
      picks: [pick('v1', 'github'), pick('v1', 'router'), pick('v2', 'linear')],
    });
    const [github, router, linear] = h.file().logins;
    expect(await h.service.login(github!.id)).toEqual(github);
    expect(await h.service.login('pb_00000000')).toBeNull();
    const titles = async (origin: string) => (await h.service.loginsFor(origin)).map((login) => login.title);
    expect(await titles('https://gist.github.com')).toEqual(['GitHub']);
    expect(await titles('https://linear.app')).toEqual(['Linear']);
    expect(await titles('https://app.linear.app')).toEqual([]);
    expect(await titles('http://github.com')).toEqual([]);
    expect(await titles('http://192.168.1.1')).toEqual([]);
    for (const login of [github!, router!, linear!]) {
      for (const origin of ['https://github.com', 'https://linear.app', 'http://192.168.1.1']) {
        const listed = (await h.service.loginsFor(origin)).some((one) => one.id === login.id);
        expect(listed).toBe(siteVerdict(login.websites, origin) === 'match');
      }
    }
  });
});

describe('an account no longer saved', () => {
  // Mutation: `login()` or `loginsFor()` read the file's rows without the saved check → its rows still show.
  it('has no login and no hint: rows its Remove did not drop yet are not used', async () => {
    const h = harness();
    await h.service.candidates('logins');
    await h.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    const [github] = h.file().logins;
    expect((await h.service.login(github!.id))?.title).toBe('GitHub');
    h.setAccounts([{ id: 'WORK-UUID', label: 'work.1password.com' }]);
    expect([await h.service.login(github!.id), await h.service.loginsFor('https://github.com')]).toEqual([null, []]);
    expect(h.file().logins).toHaveLength(1);
  });

  // Mutation: `candidates` keeps the list whatever the accounts are by then → the removed account's items come back.
  it('keeps no item list that 1Password answers after the account was removed', async () => {
    const h = harness({ hold: true });
    const listing = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    h.setAccounts([{ id: 'WORK-UUID', label: 'work.1password.com' }]);
    await h.service.forgetAccount('Personal');
    h.held[0]!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    await until(() => h.held.length === 2);
    h.held[1]!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
    expect((await listing).accounts.map((account) => account.account)).toEqual(['WORK-UUID']);
    expect(h.service.keptItem('Personal', 'v1', 'github')).toBeNull();
    expect((await h.service.loginItems()).map((list) => list.account)).toEqual(['WORK-UUID']);
  });
});

describe('an account removed while the book asks 1Password', () => {
  // Mutation: no saved check right before each helper call → 1Password is asked for an account just removed, which
  // can make it ask to sign in to that account again.
  it('asks nothing more of it: a list goes on with the other accounts, an Add stops with 404', async () => {
    const h = harness({ hold: true });
    const listing = h.service.candidates('logins');
    await until(() => h.held.length === 1);
    h.setAccounts([{ id: 'Personal', label: 'Personal' }]);
    h.held[0]!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
    let done = false;
    void listing.then(() => (done = true));
    await until(() => done || h.held.length === 2);
    expect(h.requests.map((request) => [request.op, 'account' in request ? request.account : null])).toEqual([
      ['items', 'Personal'],
    ]);
    expect((await listing).accounts.map((account) => account.account)).toEqual(['Personal']);

    const g = harness({ hold: true });
    const adding = g.service.add({ account: 'Personal', picks: [pick('v1', 'github'), pick('v1', 'router')] });
    await until(() => g.held.length === 1);
    expect(g.held[0]!.request.op).toBe('vaults');
    g.held[0]!.answer(answerOf(g.held[0]!.request));
    await until(() => g.held.length === 2);
    g.setAccounts([{ id: 'WORK-UUID', label: 'work.1password.com' }]);
    g.held[1]!.answer(answerOf(g.held[1]!.request));
    await expect(adding).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect(g.requests.map((request) => request.op)).toEqual(['vaults', 'describe']);

    // Removed while the vault titles were read: no item is described.
    const v = harness({ hold: true });
    const titled = v.service.add({ account: 'Personal', picks: [pick('v1', 'github')] });
    await until(() => v.held.length === 1);
    v.setAccounts([]);
    v.held[0]!.answer(answerOf(v.held[0]!.request));
    await expect(titled).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    expect(v.requests.map((request) => request.op)).toEqual(['vaults']);
  });

  // Mutation: the wait is not checked again after the saved check → a wait that ended meanwhile still asks 1Password.
  it('asks nothing when the wait ended while the saved accounts were read', async () => {
    let reads = 0;
    let release: (() => void) | null = null;
    const asked: string[] = [];
    const service = new PasswordBookService({
      storePath: storePath(),
      control: (request) => {
        asked.push(request.op);
        return Promise.resolve(structuredClone(answerOf(request)));
      },
      accounts: async () => {
        reads += 1;
        if (reads === 2) {
          await new Promise<void>((resolve) => {
            release = resolve;
          });
        }
        return [{ id: 'Personal', label: 'Personal' }];
      },
      waitMs: 1,
    });
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const listing = service.candidates('logins');
    await until(() => release !== null);
    vi.advanceTimersByTime(1);
    vi.useRealTimers();
    release!();
    expect((await listing).accounts.map((account) => account.error)).toEqual(['timed-out']);
    expect(asked).toEqual([]);
  });
});

describe('route inputs', () => {
  it('takes {account, picks} with exact keys and bounded picks', () => {
    expect(bookAddInput({ account: 'Personal', picks: [pick('v1', 'github')] })).toEqual({
      account: 'Personal',
      picks: [pick('v1', 'github')],
    });
    const tooMany = Array.from({ length: BOOK_PICKS_MAX + 1 }, (_, i) => pick('v1', `i${i}`));
    for (const bad of [
      null,
      [],
      'x',
      { account: 'Personal' },
      { account: 'Personal', picks: [] },
      { account: 'Personal', picks: tooMany },
      { account: ' Personal', picks: [pick('v1', 'a')] },
      { account: 'Personal', picks: [pick('v1', 'a')], extra: 1 },
      { account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'a', title: 'x' }] },
      { account: 'Personal', picks: [{ vaultId: 'v1' }] },
      { account: 'Personal', picks: [pick('', 'a')] },
      { account: 'Personal', picks: [pick('v1', 'a\nb')] },
      { account: 'Personal', picks: [pick('v1', 'x'.repeat(129))] },
    ]) {
      expect(() => bookAddInput(bad)).toThrow(expect.objectContaining({ code: 'E_BAD_REQUEST' }));
    }
    expect(bookAddInput({ account: 'Personal', picks: tooMany.slice(1) }).picks).toHaveLength(BOOK_PICKS_MAX);
  });

  it(`takes {account, items} with exact keys and 1 to ${BOOK_USERNAMES_MAX} items`, () => {
    expect(bookUsernamesInput({ account: 'Personal', items: [pick('v1', 'github')] })).toEqual({
      account: 'Personal',
      items: [pick('v1', 'github')],
    });
    const most = Array.from({ length: BOOK_USERNAMES_MAX }, (_, i) => pick('v1', `i${i}`));
    expect(bookUsernamesInput({ account: 'Personal', items: most }).items).toHaveLength(BOOK_USERNAMES_MAX);
    for (const bad of [
      null,
      [],
      { account: 'Personal' },
      { account: 'Personal', items: [] },
      { account: 'Personal', items: [...most, pick('v1', 'x')] },
      { account: ' Personal', items: [pick('v1', 'a')] },
      { account: 'Personal', items: [pick('v1', 'a')], kind: 'logins' },
      { account: 'Personal', picks: [pick('v1', 'a')] },
      { account: 'Personal', items: [{ vaultId: 'v1', itemId: 'a', username: 'x' }] },
      { account: 'Personal', items: [{ vaultId: 'v1' }] },
      { account: 'Personal', items: ['v1/a'] },
      { account: 'Personal', items: [pick('', 'a')] },
      { account: 'Personal', items: [pick('v1', 'a\nb')] },
      { account: 'Personal', items: [pick('v1', 'x'.repeat(129))] },
    ]) {
      expect(() => bookUsernamesInput(bad)).toThrow(expect.objectContaining({ code: 'E_BAD_REQUEST' }));
    }
  });

  it('takes the switches as booleans, each optional, nothing else', () => {
    expect(bookSettingsInput({})).toEqual({});
    expect(bookSettingsInput({ peek: false })).toEqual({ peek: false });
    expect(bookSettingsInput({ peek: true, agents: false })).toEqual({ peek: true, agents: false });
    for (const bad of [null, [], { peek: 'false' }, { agents: 1 }, { peek: true, other: true }]) {
      expect(() => bookSettingsInput(bad)).toThrow(expect.objectContaining({ code: 'E_BAD_REQUEST' }));
    }
  });

  it('takes exactly kind=logins or kind=keys, and a book id or 404', () => {
    expect(bookCandidatesKind(new URLSearchParams('kind=logins'))).toBe('logins');
    expect(bookCandidatesKind(new URLSearchParams('kind=keys'))).toBe('keys');
    for (const bad of ['', 'kind=cards', 'kind=logins&kind=logins', 'kind=logins&x=1', 'Kind=logins']) {
      expect(() => bookCandidatesKind(new URLSearchParams(bad))).toThrow(
        expect.objectContaining({ code: 'E_BAD_REQUEST' }),
      );
    }
    expect(bookIdParam('pb_0a1b2c3d')).toBe('pb_0a1b2c3d');
    for (const bad of [undefined, 'settings', 'pb_0A1B2C3D']) {
      expect(() => bookIdParam(bad)).toThrow(expect.objectContaining({ code: 'E_NOT_FOUND' }));
    }
  });
});

describe('the routes', () => {
  it('serve the book through the route table, and answer 503 without it', async () => {
    const h = harness();
    const ctx = { passwordBook: h.service } as unknown as MainApiContext;
    const call = (method: string, path: string, body: unknown = null) => {
      const url = new URL(path, 'http://localhost');
      return dispatchMain(ctx, { method, pathname: url.pathname, query: url.searchParams, body });
    };
    expect(await call('GET', '/api/onepassword/book')).toMatchObject({ ok: true, body: { logins: [] } });
    const listed = await call('GET', '/api/onepassword/book/candidates?kind=logins');
    expect(listed).toMatchObject({ ok: true, body: { kind: 'logins' } });
    expect(await call('GET', '/api/onepassword/book/candidates?kind=cards')).toMatchObject({ status: 400 });
    expect(
      await call('POST', '/api/onepassword/book/usernames', { account: 'Personal', items: [pick('v1', 'router')] }),
    ).toEqual({ ok: true, status: 200, body: { usernames: [{ vaultId: 'v1', itemId: 'router', username: 'admin' }] } });
    expect(await call('POST', '/api/onepassword/book/usernames', { account: 'Personal', items: [] })).toMatchObject({
      status: 400,
    });
    const added = await call('POST', '/api/onepassword/book', { account: 'Personal', picks: [pick('v1', 'github')] });
    expect(added).toMatchObject({ ok: true, body: { logins: [{ title: 'GitHub' }] } });
    expect(await call('PUT', '/api/onepassword/book/settings', { agents: true })).toMatchObject({
      ok: true,
      body: { settings: { peek: true, agents: true } },
    });
    expect(await call('DELETE', '/api/onepassword/book/settings')).toMatchObject({ status: 404 });
    expect(await call('DELETE', '/api/onepassword/book/pb_00000000')).toMatchObject({ status: 404 });
    const id = h.file().logins[0]!.id;
    expect(await call('DELETE', `/api/onepassword/book/${id}`)).toMatchObject({ ok: true, body: { logins: [] } });
    expect(await call('PUT', '/api/onepassword/book/settings', { peek: 'no' })).toMatchObject({ status: 400 });
    const bare = {} as unknown as MainApiContext;
    const none = await dispatchMain(bare, {
      method: 'GET',
      pathname: '/api/onepassword/book',
      query: new URLSearchParams(),
      body: null,
    });
    expect(none).toMatchObject({ ok: false, code: 'E_UNAVAILABLE' });
  });
});

describe('the page over the RPC client', () => {
  /** The page's API on one end of a real port, the book routes on the other. */
  function served(h: ReturnType<typeof harness>): () => void {
    const ctx = { passwordBook: h.service } as unknown as MainApiContext;
    const { port1, port2 } = new MessageChannel();
    port1.unref();
    port2.unref();
    const dispose = serveRuntimeOverPort(
      {
        call: (c) => {
          const url = new URL(c.path, 'http://localhost');
          return dispatchMain(ctx, { method: c.method, pathname: url.pathname, query: url.searchParams, body: c.body });
        },
        subscribe: () => () => {},
        watchLive: () => () => {},
      },
      bindEventTargetPort(port2),
    );
    connectDashboardApi(bindEventTargetPort(port1));
    return () => {
      disconnectDashboardApi();
      dispose();
    };
  }

  it("waits past the client's usual 35 s for a list and an Add that 1Password holds, and gets their answers", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const h = harness({ hold: true });
    const close = served(h);
    try {
      const listing = bookCandidates();
      await until(() => h.held.length === 1);
      await vi.advanceTimersByTimeAsync(40_000);
      h.held[0]!.answer(answerOf({ op: 'items', account: 'Personal', kind: 'logins' }));
      await until(() => h.held.length === 2);
      h.held[1]!.answer(answerOf({ op: 'items', account: 'Work', kind: 'logins' }));
      expect((await listing).accounts.map((account) => [account.account, account.error])).toEqual([
        ['Personal', null],
        ['WORK-UUID', null],
      ]);

      const adding = addToBook({ account: 'Personal', picks: [pick('v1', 'github')] });
      await until(() => h.held.length === 3);
      await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS - 1_000);
      h.held[2]!.answer(answerOf(h.held[2]!.request));
      expect((await adding).logins.map((login) => login.title)).toEqual(['GitHub']);

      const reading = bookUsernames({ account: 'Personal', items: [pick('v1', 'github')] });
      await until(() => h.held.length === 4);
      await vi.advanceTimersByTimeAsync(40_000);
      h.held[3]!.answer(answerOf(h.held[3]!.request));
      expect(await reading).toEqual({ usernames: [{ vaultId: 'v1', itemId: 'github', username: 'octo' }] });
    } finally {
      close();
    }
  });

  it("gets the server's own answer when the whole wait runs out, never the client's timeout", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    expect(BOOK_CALL_MS).toBeGreaterThan(BOOK_WAIT_MS);
    const h = harness({ hold: true });
    const close = served(h);
    try {
      const listing = bookCandidates();
      await until(() => h.held.length === 1);
      await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS);
      expect((await listing).accounts.map((account) => account.error)).toEqual(['timed-out', 'timed-out']);

      const adding = addToBook({ account: 'Personal', picks: [pick('v1', 'github')] }).catch((error: unknown) => error);
      await until(() => h.held.length === 2);
      await vi.advanceTimersByTimeAsync(BOOK_WAIT_MS);
      const error = await adding;
      expect(error).toBeInstanceOf(DashboardApiError);
      expect(error).toMatchObject({ code: 'E_TIMEOUT', reason: 'timed-out' });
      expect(h.held.map((held) => held.request.op)).toEqual(['items', 'vaults']);
    } finally {
      close();
    }
  });
});
