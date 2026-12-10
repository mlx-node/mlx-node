/**
 * The Password book over the real 1Password helper: the dashboard's `PasswordBookService` sends its calls through MAIN's
 * own reader (`readRelayRequest`) to the real `createOnePasswordHelper` with a fake SDK, and the replies come back
 * through MAIN's reply check (`relayReply`), each crossing a `structuredClone` as on the MessagePort. The stored logins
 * are built from what the helper actually answers, and the book file holds no value. The page's own view rules
 * (`password-book-view.ts`) then read the states the service answers. An API key is linked the same way: listed,
 * described by its fields, stored by reference; its value is read only by `resolveKey`, through `readKeyReply`. The
 * real `@1password/sdk` is never loaded here.
 */

import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { PasswordBookService, type BookLogin } from '@mlx-node/dashboard';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  accountRemoveNote,
  bookLinkLine,
  candidateRows,
  defaultKeyField,
  keyAddInput,
  keyFieldOptions,
  keyRowModel,
  loginRowModel,
} from '../../dashboard/ui/src/lib/password-book-view.js';
import { createOnePasswordHelper, NOTES_FIELD, type HelperClient, type HelperSdk } from '../src/onepassword/helper.js';
import { readRelayRequest, relayReply } from '../src/onepassword/protocol.js';

class DesktopSessionExpiredError extends Error {}
class RateLimitExceededError extends Error {}
class AuthExpiredError extends Error {}
class FakeAuth {
  constructor(readonly accountName: string) {}
}

interface FakeField {
  id: string;
  title: string;
  sectionId?: string;
  fieldType: string;
  value: string;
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
}

const site = (url: string, autofillBehavior: string) => ({ url, label: 'website', autofillBehavior });

const VAULTS = [
  { id: 'v1', title: 'Personal', vaultType: 'personal', description: '', activeItemCount: 3 },
  { id: 'v2', title: 'Shared', vaultType: 'userCreated', description: '', activeItemCount: 1 },
];

const ITEMS: FakeItem[] = [
  {
    id: 'github',
    title: 'GitHub',
    category: 'Login',
    vaultId: 'v1',
    websites: [site('https://github.com', 'AnywhereOnWebsite'), site('https://old.github.com', 'Never')],
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-password' },
      { id: 'otp1', title: 'one-time password', sectionId: 'more', fieldType: 'Totp', value: 'S3CRET-totp' },
    ],
    notes: 'S3CRET-notes op://Personal/GitHub/password',
  },
  {
    id: 'bank',
    title: 'Example Bank',
    category: 'Login',
    vaultId: 'v1',
    websites: [site('bank.example.com', 'ExactDomain')],
    fields: [
      { id: 'f1', title: 'Email', fieldType: 'Email', value: 'alex@example.com' },
      { id: 'f2', title: 'Password', fieldType: 'Concealed', value: 'S3CRET-bank' },
    ],
  },
  {
    id: 'wifi',
    title: 'Wi-Fi',
    category: 'SecureNote',
    vaultId: 'v1',
    websites: [],
    fields: [],
    notes: 'S3CRET-note',
  },
  {
    id: 'linear',
    title: 'Linear',
    category: 'Login',
    vaultId: 'v2',
    websites: [site('https://linear.app', 'ExactDomain')],
    fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: '' }],
  },
];

/** A fake SDK that answers at once, from the items above; `fail` makes the next call of that name throw. */
function fakeSdk() {
  const failures = new Map<string, Error>();
  /** The name of every SDK call, in order. */
  const calls: string[] = [];
  let items = structuredClone(ITEMS);
  const call = <T>(name: string, answer: () => T): Promise<T> => {
    calls.push(name);
    const failure = failures.get(name);
    if (failure !== undefined) {
      failures.delete(name);
      return Promise.reject(failure);
    }
    try {
      return Promise.resolve(answer());
    } catch (error) {
      return Promise.reject(error);
    }
  };
  /** An item as `items.get` and `items.getAll` answer it: every field with its value. */
  const whole = (item: FakeItem) => ({
    ...structuredClone(item),
    sections: [],
    notes: item.notes ?? '',
    tags: [],
    version: 1,
    files: [],
  });
  const clientOf = (account: string): HelperClient => ({
    vaults: { list: () => call(`vaults.list ${account}`, () => structuredClone(VAULTS)) },
    items: {
      list: (vaultId) =>
        call(`items.list ${account}`, () =>
          items
            .filter((item) => item.vaultId === vaultId)
            .map(({ fields: _fields, notes: _notes, ...overview }) => ({
              ...structuredClone(overview),
              tags: [],
              state: 'active',
            })),
        ),
      get: (vaultId, itemId) =>
        call(`items.get ${account}`, () => {
          const item = items.find((one) => one.vaultId === vaultId && one.id === itemId);
          if (item === undefined) throw new Error('item not found');
          return whole(item);
        }),
      getAll: (vaultId, itemIds) =>
        call(`items.getAll ${account}`, () => ({
          individualResponses: itemIds.map((itemId) => {
            const item = items.find((one) => one.vaultId === vaultId && one.id === itemId);
            return item === undefined ? { error: { type: 'itemNotFound' } } : { content: whole(item) };
          }),
        })),
      create: () => call(`items.create ${account}`, () => Promise.reject(new Error('no create here'))),
      put: () => call(`items.put ${account}`, () => Promise.reject(new Error('no put here'))),
    },
  });
  const sdk: HelperSdk<FakeAuth> = {
    createClient: (config) => call('createClient', () => clientOf(config.auth.accountName)),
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
  return {
    sdk,
    calls,
    fail(name: string, error: Error): void {
      failures.set(name, error);
    },
    remove(itemId: string): void {
      items = items.filter((item) => item.id !== itemId);
    },
    add(item: FakeItem): void {
      items = [...items, item];
    },
  };
}

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function seam(accounts = [{ id: 'Personal', label: 'Personal' }]) {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-book-seam-'));
  dirs.push(dir);
  const path = join(dir, 'chat', 'password-book.json');
  const fake = fakeSdk();
  const helper = createOnePasswordHelper({
    loadSdk: () => Promise.resolve(fake.sdk),
    integrationVersion: '0.0.32',
    now: Date.now,
  });
  const ignored: unknown[] = [];
  /** Each relayed reply as the Control Panel got it, as JSON. */
  const replies: string[] = [];
  const book = new PasswordBookService({
    storePath: path,
    control: async (request) => {
      // MAIN reads the panel's call with its own reader, and passes back only the reply kinds that call may get.
      const relayed = readRelayRequest(structuredClone(request));
      if (relayed === null) {
        ignored.push(request);
        return new Promise(() => {});
      }
      const reply = await helper.handle(relayed, Date.now() + 60_000);
      const relayedReply = structuredClone(relayReply(relayed.op, structuredClone(reply)));
      replies.push(JSON.stringify(relayedReply));
      return relayedReply;
    },
    accounts: () => Promise.resolve(accounts),
  });
  return { book, fake, helper, ignored, replies, fileText: () => readFileSync(path, 'utf8') };
}

describe('the Password book over the real helper', () => {
  it('lists the logins with no item read whole, then reads the usernames asked for and keeps them for later lists', async () => {
    const s = seam();
    const listed = await s.book.candidates('logins');
    expect(s.fake.calls.filter((name) => name.startsWith('items.get'))).toEqual([]);
    expect(listed.accounts[0]?.items.map((item) => item.username)).toEqual([null, null, null]);
    const picks = [
      { vaultId: 'v1', itemId: 'github' },
      { vaultId: 'v1', itemId: 'bank' },
      { vaultId: 'v2', itemId: 'linear' },
      { vaultId: 'v1', itemId: 'wifi' },
    ];
    const read = await s.book.usernames({ account: 'Personal', items: picks });
    expect(read).toEqual({
      usernames: [
        { vaultId: 'v1', itemId: 'github', username: 'octo' },
        { vaultId: 'v1', itemId: 'bank', username: 'alex@example.com' },
        { vaultId: 'v2', itemId: 'linear', username: null },
      ],
    });
    expect(s.fake.calls.filter((name) => name.startsWith('items.get'))).toEqual([
      'items.getAll Personal',
      'items.getAll Personal',
    ]);
    const again = await s.book.candidates('logins');
    expect(again.accounts[0]?.items.map((item) => [item.itemId, item.username])).toEqual([
      ['github', 'octo'],
      ['bank', 'alex@example.com'],
      ['linear', null],
    ]);
    expect(s.replies.join('\n')).not.toContain('S3CRET');
    expect(JSON.stringify([listed, read, again])).not.toContain('S3CRET');
  });

  it('reads usernames one by one after a getAll error, and fails the read only when the session ended', async () => {
    const s = seam();
    await s.book.candidates('logins');
    s.fake.fail('items.getAll Personal', new Error('secret-ish'));
    const read = await s.book.usernames({ account: 'Personal', items: [{ vaultId: 'v1', itemId: 'bank' }] });
    expect(read).toEqual({ usernames: [{ vaultId: 'v1', itemId: 'bank', username: 'alex@example.com' }] });
    expect(s.fake.calls.filter((name) => name.startsWith('items.get'))).toEqual([
      'items.getAll Personal',
      'items.get Personal',
    ]);

    const off = seam();
    await off.book.candidates('logins');
    off.fake.fail('items.getAll Personal', new Error('IPC operation failed: -3 secret-ish'));
    await expect(
      off.book.usernames({ account: 'Personal', items: [{ vaultId: 'v1', itemId: 'bank' }] }),
    ).rejects.toMatchObject({ reason: 'link-off' });
    const listed = await off.book.candidates('logins');
    expect(listed.accounts[0]?.items.map((item) => item.username)).toEqual([null, null, null]);
    expect(JSON.stringify(listed)).not.toContain('secret-ish');
  });

  it('lists the logins the helper reads, and stores what its describe answers', async () => {
    const s = seam();
    const listed = await s.book.candidates('logins');
    expect(listed).toEqual({
      kind: 'logins',
      accounts: [
        {
          account: 'Personal',
          label: 'Personal',
          error: null,
          items: [
            {
              vaultId: 'v1',
              itemId: 'github',
              title: 'GitHub',
              username: null,
              host: 'github.com',
              vault: 'Personal',
              inBook: false,
            },
            {
              vaultId: 'v1',
              itemId: 'bank',
              title: 'Example Bank',
              username: null,
              host: 'bank.example.com',
              vault: 'Personal',
              inBook: false,
            },
            {
              vaultId: 'v2',
              itemId: 'linear',
              title: 'Linear',
              username: null,
              host: 'linear.app',
              vault: 'Shared',
              inBook: false,
            },
          ],
        },
      ],
    });

    const state = await s.book.add({
      account: 'Personal',
      picks: [
        { vaultId: 'v1', itemId: 'github' },
        { vaultId: 'v1', itemId: 'bank' },
        { vaultId: 'v2', itemId: 'linear' },
      ],
    });
    const stored = JSON.parse(s.fileText()) as { logins: BookLogin[] };
    const shape = (login: BookLogin) => ({
      title: login.title,
      username: login.username,
      vault: login.vault,
      websites: login.websites,
      methods: login.methods,
    });
    expect(stored.logins.map(shape)).toEqual([
      {
        title: 'GitHub',
        username: 'octo',
        vault: 'Personal',
        websites: [
          { url: 'https://github.com', autofill: 'anywhere' },
          { url: 'https://old.github.com', autofill: 'never' },
        ],
        methods: { password: true, otp: true, passkey: false },
      },
      {
        title: 'Example Bank',
        username: 'alex@example.com',
        vault: 'Personal',
        websites: [{ url: 'https://bank.example.com', autofill: 'exact' }],
        methods: { password: true, otp: false, passkey: false },
      },
      {
        title: 'Linear',
        username: null,
        vault: 'Shared',
        websites: [{ url: 'https://linear.app', autofill: 'exact' }],
        methods: { password: false, otp: false, passkey: false },
      },
    ]);
    expect(state.logins.map((login) => [login.title, login.host, login.https])).toEqual([
      ['GitHub', 'github.com', true],
      ['Example Bank', 'bank.example.com', true],
      ['Linear', 'linear.app', true],
    ]);
    expect((await s.book.candidates('logins')).accounts[0]?.items.map((item) => item.inBook)).toEqual([
      true,
      true,
      true,
    ]);
    expect(s.ignored).toEqual([]);
  });

  it('keeps no value and no op:// path on disk or in any answer', async () => {
    const s = seam();
    const listed = await s.book.candidates('logins');
    const state = await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    expect(s.replies.length).toBeGreaterThan(0);
    for (const text of [...s.replies, s.fileText(), JSON.stringify(listed), JSON.stringify(state)]) {
      expect(text).not.toContain('S3CRET');
      expect(text).not.toContain('op://');
    }
  });

  it('keeps no password from a website and no username from a field that is not text', async () => {
    const s = seam();
    s.fake.add({
      id: 'nas',
      title: 'NAS',
      category: 'Login',
      vaultId: 'v1',
      websites: [
        site('https://admin:hunter2@nas.example.com', 'AnywhereOnWebsite'),
        site('https://nas.example.com:5001', 'ExactDomain'),
      ],
      fields: [
        { id: 'username', title: 'username', fieldType: 'Concealed', value: 'S3CRET-user' },
        { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-nas' },
      ],
    });
    const listed = await s.book.candidates('logins');
    const state = await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'nas' }] });
    expect(state.logins.map((login) => [login.username, login.host, login.websites])).toEqual([
      [null, 'nas.example.com', [{ url: 'https://nas.example.com:5001', autofill: 'exact' }]],
    ]);
    for (const text of [s.fileText(), JSON.stringify(listed), JSON.stringify(state)]) {
      for (const word of ['hunter2', 'admin', 'S3CRET']) expect(text).not.toContain(word);
    }
  });

  it('keeps no path, query or fragment of a website in a reply, on disk or in the state, and still fills its origin', async () => {
    const s = seam();
    const TOKEN = 'S3CRET-reset-9d1f';
    s.fake.add({
      id: 'reset',
      title: 'Reset',
      category: 'Login',
      vaultId: 'v1',
      websites: [
        site(`https://login.example.com/reset/${TOKEN}?code=${TOKEN}#t=${TOKEN}`, 'ExactDomain'),
        site(`android://com.example.app/${TOKEN}`, 'AnywhereOnWebsite'),
      ],
      fields: [{ id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-pw' }],
    });
    const listed = await s.book.candidates('logins');
    const state = await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'reset' }] });
    expect(state.logins.map((login) => [login.host, login.https, login.websites])).toEqual([
      ['login.example.com', true, [{ url: 'https://login.example.com', autofill: 'exact' }]],
    ]);
    expect(s.replies.length).toBeGreaterThan(0);
    for (const text of [...s.replies, s.fileText(), JSON.stringify(listed), JSON.stringify(state)]) {
      expect(text).not.toContain(TOKEN);
    }
    expect((await s.book.loginsFor('https://login.example.com')).map((login) => login.title)).toEqual(['Reset']);
    const revealed = await s.helper.handle(
      { op: 'reveal-login', account: 'Personal', vaultId: 'v1', itemId: 'reset', origin: 'https://login.example.com' },
      Date.now() + 60_000,
    );
    expect(revealed.kind).toBe('login-secret');
  });

  it('refuses an item that is not a login, and adds none of the picks', async () => {
    const s = seam();
    await s.book.candidates('logins');
    await expect(
      s.book.add({
        account: 'Personal',
        picks: [
          { vaultId: 'v1', itemId: 'github' },
          { vaultId: 'v1', itemId: 'wifi' },
        ],
      }),
    ).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    expect((await s.book.state()).logins).toEqual([]);
  });

  it('answers the helper codes, never the SDK text: link off for a list, not found for a gone item', async () => {
    const s = seam([
      { id: 'Personal', label: 'Personal' },
      { id: 'Work', label: 'Work' },
    ]);
    s.fake.fail('items.list Personal', new Error('IPC operation failed: -3 secret-ish 42'));
    const listed = await s.book.candidates('logins');
    expect(listed.accounts.map((account) => [account.account, account.error, account.items.length])).toEqual([
      ['Personal', 'link-off', 0],
      ['Work', null, 3],
    ]);
    expect(JSON.stringify(listed)).not.toContain('secret-ish');

    s.fake.remove('bank');
    await expect(s.book.add({ account: 'Work', picks: [{ vaultId: 'v1', itemId: 'bank' }] })).rejects.toMatchObject({
      code: 'E_NOT_FOUND',
      reason: 'not-found',
    });
    expect((await s.book.state()).logins).toEqual([]);
  });
});

describe('the Password book page over the real service', () => {
  const ROUTER: FakeItem = {
    id: 'router',
    title: 'Home router',
    category: 'Login',
    vaultId: 'v1',
    websites: [site('http://192.168.1.1', 'ExactDomain')],
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: 'admin' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: 'S3CRET-router' },
    ],
  };

  it('shows the panel list, the rows and the link line that the real states make', async () => {
    const s = seam();
    s.fake.add(ROUTER);
    const listed = structuredClone(await s.book.candidates('logins'));
    expect(
      candidateRows(listed, '').flatMap((group) => group.rows.map((row) => [row.title, row.host, row.note])),
    ).toEqual([
      ['GitHub', 'github.com', 'Personal'],
      ['Example Bank', 'bank.example.com', 'Personal'],
      ['Home router', '192.168.1.1', 'Personal'],
      ['Linear', 'linear.app', 'Shared'],
    ]);
    expect(candidateRows(listed, 'EXAMPLE')[0]?.rows.map((row) => row.title)).toEqual(['Example Bank']);

    const before = structuredClone(await s.book.state());
    expect(bookLinkLine(before)).toBe('Empty');

    const state = structuredClone(
      await s.book.add({
        account: 'Personal',
        picks: [
          { vaultId: 'v1', itemId: 'github' },
          { vaultId: 'v1', itemId: 'bank' },
          { vaultId: 'v1', itemId: 'router' },
          { vaultId: 'v2', itemId: 'linear' },
        ],
      }),
    );
    expect(state.logins.map(loginRowModel)).toEqual([
      {
        letter: 'G',
        title: 'GitHub',
        username: 'octo',
        line: 'github.com · Personal',
        warn: false,
        chips: ['Password', 'One-time code'],
      },
      {
        letter: 'E',
        title: 'Example Bank',
        username: 'alex@example.com',
        line: 'bank.example.com · Personal',
        warn: false,
        chips: ['Password'],
      },
      {
        letter: 'H',
        title: 'Home router',
        username: 'admin',
        line: 'http://192.168.1.1 · Personal',
        warn: true,
        chips: ['Password'],
      },
      { letter: 'L', title: 'Linear', username: null, line: 'linear.app · Shared', warn: false, chips: [] },
    ]);
    expect(bookLinkLine(state)).toBe('4 logins');
    expect(accountRemoveNote(state, 'Personal')).toBe(
      'Portato forgets this account. Nothing changes in 1Password. Portato also forgets its 4 Password book items.',
    );

    const again = structuredClone(await s.book.candidates('logins'));
    expect(candidateRows(again, '')[0]?.rows.map((row) => [row.note, row.disabled])).toEqual([
      ['In the book', true],
      ['In the book', true],
      ['In the book', true],
      ['In the book', true],
    ]);
    for (const text of [JSON.stringify(state), JSON.stringify(again), s.fileText()]) {
      expect(text).not.toContain('S3CRET');
    }
    expect(s.ignored).toEqual([]);
  });
});

describe('API keys over the real helper', () => {
  const EXA: FakeItem = {
    id: 'exa',
    title: 'Exa API',
    category: 'ApiCredentials',
    vaultId: 'v1',
    websites: [],
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: 'me' },
      { id: 'credential', title: 'credential', fieldType: 'Concealed', value: 'S3CRET-exa-key' },
      { id: 'host', title: 'host', sectionId: 'details', fieldType: 'Url', value: 'https://api.exa.ai' },
    ],
  };

  it('lists the key items, describes one by its fields, and links the picked field with no value on disk', async () => {
    const s = seam();
    s.fake.add(EXA);
    const listed = structuredClone(await s.book.candidates('keys'));
    expect(
      candidateRows(listed, '').flatMap((group) => group.rows.map((row) => [row.title, row.note, row.disabled])),
    ).toEqual([
      ['Wi-Fi', 'Personal', false],
      ['Exa API', 'Personal', false],
    ]);

    const described = structuredClone(await s.book.describeKey('Personal', 'v1', 'exa'));
    expect(described).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      title: 'Exa API',
      fields: [
        { id: 'username', sectionId: null, title: 'username', type: 'text' },
        { id: 'credential', sectionId: null, title: 'credential', type: 'concealed' },
        { id: 'host', sectionId: 'details', title: 'host', type: 'url' },
      ],
    });
    expect(keyFieldOptions(described.fields).map((option) => [option.title, option.note])).toEqual([
      ['username', 'Text'],
      ['credential', 'Concealed'],
      ['host', 'Address'],
    ]);
    const input = keyAddInput(described, described.fields, defaultKeyField(described.fields), 'exa');
    expect(input).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      sectionId: null,
      fieldId: 'credential',
      use: { kind: 'provider', provider: 'exa' },
    });

    const state = structuredClone(await s.book.addKey(input!));
    expect(state.keys.map((key) => keyRowModel(key))).toEqual([
      {
        label: 'Exa search key',
        server: null,
        line: 'Personal › Exa API › credential',
        group: 'Web search',
        name: 'Exa search key',
      },
    ]);
    expect(bookLinkLine(state)).toBe('1 API key');
    const again = structuredClone(await s.book.candidates('keys'));
    expect(candidateRows(again, '')[0]?.rows.map((row) => [row.title, row.note, row.disabled])).toEqual([
      ['Wi-Fi', 'Personal', false],
      ['Exa API', 'In the book', false],
    ]);
    for (const text of [JSON.stringify(listed), JSON.stringify(described), JSON.stringify(state), s.fileText()]) {
      expect(text).not.toContain('S3CRET');
      expect(text).not.toContain('op://');
    }
    expect(s.ignored).toEqual([]);
  });

  it("links a Secure Note's text, which the SDK keeps in notes apart from the fields, and reads it through the relay", async () => {
    const s = seam();
    const described = structuredClone(await s.book.describeKey('Personal', 'v1', 'wifi'));
    expect(described.fields).toEqual([{ id: NOTES_FIELD.id, sectionId: null, title: 'notes', type: 'concealed' }]);
    const input = keyAddInput(described, described.fields, defaultKeyField(described.fields), 'brave');
    expect(input).toMatchObject({ itemId: 'wifi', sectionId: null, fieldId: NOTES_FIELD.id });
    const state = structuredClone(await s.book.addKey(input!));
    expect(state.keys.map((key) => keyRowModel(key))).toEqual([
      {
        label: 'Brave search key',
        server: null,
        line: 'Personal › Wi-Fi › notes',
        group: 'Web search',
        name: 'Brave search key',
      },
    ]);
    expect(await s.book.resolveKey(state.keys[0]!.id)).toEqual({ value: 'S3CRET-note' });
    for (const text of [JSON.stringify(described), JSON.stringify(state), s.fileText()]) {
      expect(text).not.toContain('S3CRET');
    }
    expect(s.ignored).toEqual([]);
  });

  it('reads the linked value once through the relay, and refuses a login field with a code only', async () => {
    const s = seam();
    s.fake.add(EXA);
    const [exa] = (
      await s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'exa',
        sectionId: null,
        fieldId: 'credential',
        use: { kind: 'provider', provider: 'exa' },
      })
    ).keys;
    expect(await s.book.resolveKey(exa!.id)).toEqual({ value: 'S3CRET-exa-key' });
    expect(s.fileText()).not.toContain('S3CRET');

    // A login is not a key item: its describe never becomes a link, so no resolve-key reaches its password.
    await expect(
      s.book.addKey({
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'github',
        sectionId: null,
        fieldId: 'password',
        use: { kind: 'provider', provider: 'brave' },
      }),
    ).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });

    s.fake.remove('exa');
    expect(await s.book.resolveKey(exa!.id)).toEqual({ code: 'not-found' });
    expect(s.ignored).toEqual([]);
  });
});
